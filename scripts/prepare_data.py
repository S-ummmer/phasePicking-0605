# D:\Github\Mk-project\AI-Picker\scripts\prepare_data.py
"""
数据准备脚本 — 支持两种模式：

1. HDF5 键名哈希划分（适合谛听等无预划分的数据集）：
    python scripts/prepare_data.py --hdf5 data/raw/DiTing.hdf5 --config configs/config.yaml

2. metadata CSV 读取已有划分（适合 Iquique 等 SeisBench 数据集）：
    python scripts/prepare_data.py --source iquique
    python scripts/prepare_data.py --source iquique --max-samples 2000
    python scripts/prepare_data.py --hdf5 data/raw/iquique/waveforms.hdf5 --metadata data/raw/iquique/metadata.csv
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import argparse
from utils.config import load_config
from utils.logger import setup_logger
from data.splitter import DataSplitter
from loguru import logger


# 内置 source 快捷方式
SOURCE_PRESETS = {
    "iquique": {
        "hdf5": "data/raw/iquique/waveforms.hdf5",
        "metadata": "data/raw/iquique/metadata.csv",
        "mode": "metadata_csv",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="数据集准备 — 将原始 HDF5/metadata 划分为 train/val/test"
    )
    parser.add_argument("--source", type=str, default=None,
                        choices=list(SOURCE_PRESETS.keys()),
                        help="预设数据源快捷方式（如 iquique）")
    parser.add_argument("--hdf5", type=str, default=None,
                        help="HDF5 文件路径（谛听模式必填）")
    parser.add_argument("--metadata", type=str, default=None,
                        help="metadata CSV 路径（SeisBench 模式）")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最大样本数（调试用，None=全部）")
    return parser.parse_args()


def main():
    args = parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # --- resolve source preset ---
    if args.source:
        preset = SOURCE_PRESETS[args.source]
        args.hdf5 = args.hdf5 or preset.get("hdf5")
        args.metadata = args.metadata or preset.get("metadata")
        # 转成项目根目录下的绝对路径
        if args.hdf5:
            args.hdf5 = os.path.join(project_root, args.hdf5)
        if args.metadata:
            args.metadata = os.path.join(project_root, args.metadata)
        logger.info(f"使用预设 source: {args.source} → hdf5={args.hdf5}, metadata={args.metadata}")

    # --- load config ---
    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    splitter = DataSplitter(
        train_ratio=data_cfg["train_ratio"],
        val_ratio=data_cfg["val_ratio"],
        test_ratio=data_cfg["test_ratio"],
        random_seed=data_cfg["random_seed"],
    )

    # --- choose strategy ---
    if args.metadata and os.path.exists(args.metadata):
        # SeisBench 模式：读取 metadata.csv 中已有的 split 列
        logger.info(f"模式: metadata_csv（读取已有划分）→ {args.metadata}")
        splits = splitter.split_from_metadata_csv(
            csv_path=args.metadata,
            trace_name_column="trace_name",
            split_column="split",
            output_dir=data_cfg["splits_dir"],
            max_samples=args.max_samples,
        )
    elif args.hdf5:
        # 谛听模式：按 HDF5 键名哈希划分
        logger.info(f"模式: hdf5_hash（按键名哈希划分）→ {args.hdf5}")
        splits = splitter.split_from_hdf5(
            hdf5_path=args.hdf5,
            output_dir=data_cfg["splits_dir"],
            max_samples=args.max_samples,
        )
    else:
        logger.error("请指定 --hdf5（谛听模式）或 --source/--metadata（SeisBench 模式）")
        sys.exit(1)

    # --- stats ---
    stats = DataSplitter.get_split_stats(data_cfg["splits_dir"])
    logger.info(f"\n数据集划分统计:\n{stats.to_string()}")


if __name__ == "__main__":
    main()
