# D:\Github\Mk-project\AI-Picker\train.py
"""
训练主入口脚本
用法：
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --resume checkpoints/best_model.pt
    python train.py --config configs/config.yaml --use-mock   # 使用模拟数据验证流程
"""

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from loguru import logger

# 将src目录加入搜索路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from utils.config import load_config, save_config
from utils.logger import setup_logger
from models.factory import build_model, get_device
from data.preprocessor import WaveformPreprocessor
from data.dataset import DiTingDataset, MockDataset
from data.iquique_adapter import IquiqueDataset
from data.splitter import DataSplitter
from training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="地震AI震相拾取训练脚本")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="配置文件路径")
    parser.add_argument("--resume", type=str, default=None,
                        help="从检查点恢复训练的路径")
    parser.add_argument("--use-mock", action="store_true",
                        help="使用模拟数据（无需真实数据集，用于验证流程）")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最大样本数（调试时用小子集，如 --max-samples 1000）")
    parser.add_argument("--device", type=str, default=None,
                        help="训练设备（覆盖config中的设置）")
    return parser.parse_args()


def _detect_dataset_type(raw_dir: str):
    """
    自动检测数据集类型

    Returns:
        ("iquique", data_dir)  或  ("diting", hdf5_path)
    """
    # Iquique 检测：子目录中包含 metadata.csv + waveforms.hdf5
    iquique_dir = os.path.join(raw_dir, "iquique")
    if os.path.isdir(iquique_dir):
        meta = os.path.join(iquique_dir, "metadata.csv")
        h5 = os.path.join(iquique_dir, "waveforms.hdf5")
        if os.path.exists(meta) and os.path.exists(h5):
            return "iquique", iquique_dir

    # DiTing 检测：raw_dir 下直接有 .hdf5 文件
    hdf5_files = [f for f in os.listdir(raw_dir) if f.endswith(".hdf5")]
    if hdf5_files:
        return "diting", os.path.join(raw_dir, hdf5_files[0])

    return None, None


def build_dataloaders(cfg: dict, use_mock: bool, max_samples: int = None):
    """
    构建训练和验证数据加载器

    策略：
    - use_mock=True: 生成合成数据（调试模式，无需下载数据集）
    - use_mock=False: 从谛听HDF5文件加载，自动划分训练/验证集

    Args:
        cfg: 配置字典
        use_mock: 是否使用模拟数据
        max_samples: 最大样本数限制

    Returns:
        (train_loader, val_loader)
    """
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    preprocessor = WaveformPreprocessor(
        sampling_rate=data_cfg["sampling_rate"],
        filter_low=data_cfg["filter_low"],
        filter_high=data_cfg["filter_high"],
        window_before_p=data_cfg["window_before_p"],
        window_after_p=data_cfg["window_after_p"],
        normalize=data_cfg["normalize"],
    )

    if use_mock:
        # 模拟数据集（快速验证训练流程）
        n = max_samples or 2000
        train_size = int(n * 0.8)
        val_size = n - train_size
        logger.info(f"使用模拟数据: 训练{train_size}条, 验证{val_size}条")

        train_dataset = MockDataset(size=train_size, preprocessor=preprocessor, augment=True)
        val_dataset = MockDataset(size=val_size, preprocessor=preprocessor, augment=False)

    else:
        # 真实数据集：自动检测 DiTing / Iquique 格式
        raw_dir = data_cfg["raw_dir"]
        splits_dir = data_cfg["splits_dir"]

        ds_type, ds_path = _detect_dataset_type(raw_dir)
        if ds_type is None:
            logger.error(f"未在 {raw_dir} 找到数据！请确保存在 Iquique 子目录或 .hdf5 文件")
            sys.exit(1)

        logger.info(f"检测到数据集类型: {ds_type} → {ds_path}")

        # 若划分文件不存在，执行划分
        train_ids_path = os.path.join(splits_dir, "train_ids.json")
        if not os.path.exists(train_ids_path):
            logger.info("数据划分文件不存在，开始划分数据集...")
            splitter = DataSplitter(
                train_ratio=data_cfg["train_ratio"],
                val_ratio=data_cfg["val_ratio"],
                test_ratio=data_cfg["test_ratio"],
                random_seed=data_cfg["random_seed"],
            )
            if ds_type == "iquique":
                meta_path = os.path.join(ds_path, "metadata.csv")
                splitter.split_from_metadata_csv(meta_path, output_dir=splits_dir, max_samples=max_samples)
            else:
                splitter.split_from_hdf5(ds_path, splits_dir, max_samples=max_samples)

        train_ids = DataSplitter.load_split(splits_dir, "train")
        val_ids = DataSplitter.load_split(splits_dir, "val")

        if ds_type == "iquique":
            train_dataset = IquiqueDataset(
                data_dir=ds_path,
                event_ids=train_ids,
                preprocessor=preprocessor,
                augment=True,
                label_sigma=cfg["training"].get("label_sigma", 10),
            )
            val_dataset = IquiqueDataset(
                data_dir=ds_path,
                event_ids=val_ids,
                preprocessor=preprocessor,
                augment=False,
                label_sigma=cfg["training"].get("label_sigma", 10),
            )
        else:
            train_dataset = DiTingDataset(
                hdf5_path=ds_path,
                event_ids=train_ids,
                preprocessor=preprocessor,
                augment=True,
                label_sigma=cfg["training"].get("label_sigma", 10),
            )
            val_dataset = DiTingDataset(
                hdf5_path=ds_path,
                event_ids=val_ids,
                preprocessor=preprocessor,
                augment=False,
                label_sigma=cfg["training"].get("label_sigma", 10),
            )

    # DataLoader配置（Windows + HDF5使用单进程避免多进程文件句柄冲突）
    batch_size = train_cfg["batch_size"]
    num_workers = 0  # Windows下多进程DataLoader与HDF5不兼容

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,  # 验证时不需要梯度，可以加大batch
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(f"DataLoader构建完成: 训练{len(train_dataset)}条, 验证{len(val_dataset)}条")
    return train_loader, val_loader


def main():
    """训练主函数"""
    args = parse_args()

    # 加载配置
    cfg = load_config(args.config)
    if args.device:
        cfg["training"]["device"] = args.device

    # 初始化日志
    setup_logger(
        log_dir=cfg["training"].get("log_dir", "logs"),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )

    logger.info("=" * 60)
    logger.info(f"  地震AI震相拾取训练启动")
    logger.info(f"  模型: {cfg['model']['name']}")
    logger.info(f"  配置: {args.config}")
    logger.info("=" * 60)

    # 保存本次实验配置
    save_config(cfg, os.path.join(cfg["training"]["log_dir"], "experiment_config.yaml"))

    # 构建模型
    model = build_model(cfg)

    # 构建数据集
    train_loader, val_loader = build_dataloaders(cfg, args.use_mock, args.max_samples)

    # 训练
    trainer = Trainer(model, cfg)
    trainer.fit(train_loader, val_loader, resume_from=args.resume)

    logger.info("训练完成！检查点保存在: checkpoints/best_model.pt")


if __name__ == "__main__":
    main()
