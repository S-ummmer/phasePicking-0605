# D:\Github\Mk-project\AI-Picker\evaluate.py
"""
评估主入口脚本
用法：
    python evaluate.py --config configs/config.yaml --checkpoint checkpoints/best_model.pt
    python evaluate.py --config configs/config.yaml --checkpoint checkpoints/best_model.pt --optimize-threshold
    python evaluate.py --config configs/config.yaml --checkpoint checkpoints/best_model.pt --use-mock
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from utils.config import load_config
from utils.logger import setup_logger
from utils.visualizer import plot_waveform_with_picks, plot_confusion_heatmap
from models.factory import build_model, load_checkpoint, get_device
from data.preprocessor import WaveformPreprocessor
from data.dataset import DiTingDataset, MockDataset
from data.iquique_adapter import IquiqueDataset
from data.splitter import DataSplitter
from postprocessing.picker import PostProcessor
from evaluation.metrics import PhaseMetrics, ThresholdOptimizer, PickResult


def parse_args():
    parser = argparse.ArgumentParser(description="震相拾取模型评估脚本")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型检查点文件路径")
    parser.add_argument("--optimize-threshold", action="store_true",
                        help="执行阈值网格搜索优化")
    parser.add_argument("--use-mock", action="store_true",
                        help="使用模拟数据评估")
    parser.add_argument("--n-visualize", type=int, default=20,
                        help="可视化样本数量")
    return parser.parse_args()


@torch.no_grad()
def run_inference(model, loader, device, model_name: str):
    """
    对测试集执行批量推理，收集概率曲线和标注信息

    Args:
        model: 已加载权重的模型
        loader: 测试数据加载器
        device: 计算设备
        model_name: 模型名称（phasenet/eqtransformer）

    Returns:
        (p_probs_list, s_probs_list, true_p_times, true_s_times, event_ids)
    """
    model.eval()
    p_probs_list, s_probs_list = [], []
    true_p_times, true_s_times = [], []
    event_ids = []
    snrs = []

    from tqdm import tqdm
    for batch in tqdm(loader, desc="推理中"):
        waveform = batch["waveform"].to(device)

        if model_name == "phasenet":
            probs = model(waveform)  # (B, 3, T)
            p_probs = probs[:, 0, :].cpu().numpy()
            s_probs = probs[:, 1, :].cpu().numpy()
        else:
            outputs = model(waveform)
            p_probs = outputs["p_prob"][:, 0, :].cpu().numpy()
            s_probs = outputs["s_prob"][:, 0, :].cpu().numpy()

        sr = 100  # 采样率
        for i in range(waveform.shape[0]):
            p_probs_list.append(p_probs[i])
            s_probs_list.append(s_probs[i])

            p_idx = batch["p_idx"][i].item()
            s_idx = batch["s_idx"][i].item()
            true_p_times.append(p_idx / sr)
            true_s_times.append(s_idx / sr if s_idx >= 0 else None)
            event_ids.append(batch["event_id"][i])
            snrs.append(batch["snr"][i].item())

    return p_probs_list, s_probs_list, true_p_times, true_s_times, event_ids, snrs


def main():
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg.get("evaluation", {})
    post_cfg = cfg.get("postprocessing", {})

    setup_logger(log_dir=cfg["training"].get("log_dir", "logs"), log_filename="evaluate.log")
    logger.info(f"开始评估: checkpoint={args.checkpoint}")

    # 构建模型并加载权重
    model = build_model(cfg)
    device = get_device(cfg["training"].get("device", "auto"))
    load_checkpoint(model, args.checkpoint, device=device)
    model = model.to(device)
    model_name = cfg["model"]["name"].lower()

    # 构建测试集
    data_cfg = cfg["data"]
    preprocessor = WaveformPreprocessor(
        sampling_rate=data_cfg["sampling_rate"],
        filter_low=data_cfg["filter_low"],
        filter_high=data_cfg["filter_high"],
        window_before_p=data_cfg["window_before_p"],
        window_after_p=data_cfg["window_after_p"],
        normalize=data_cfg["normalize"],
    )

    if args.use_mock:
        test_dataset = MockDataset(size=500, preprocessor=preprocessor, augment=False)
    else:
        # 自动检测数据集类型
        raw_dir = data_cfg["raw_dir"]
        iquique_dir = os.path.join(raw_dir, "iquique")
        if os.path.isdir(iquique_dir) and os.path.exists(os.path.join(iquique_dir, "metadata.csv")):
            # Iquique 格式
            test_ids = DataSplitter.load_split(data_cfg["splits_dir"], "test")
            test_dataset = IquiqueDataset(
                data_dir=iquique_dir,
                event_ids=test_ids,
                preprocessor=preprocessor,
                augment=False,
            )
        else:
            # DiTing 格式
            hdf5_path = os.path.join(raw_dir,
                                     next(f for f in os.listdir(raw_dir) if f.endswith(".hdf5")))
            test_ids = DataSplitter.load_split(data_cfg["splits_dir"], "test")
            test_dataset = DiTingDataset(
                hdf5_path=hdf5_path,
                event_ids=test_ids,
                preprocessor=preprocessor,
                augment=False,
            )

    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

    # 批量推理
    logger.info(f"测试集: {len(test_dataset)} 条样本")
    p_probs_list, s_probs_list, true_p_times, true_s_times, event_ids, snrs = \
        run_inference(model, test_loader, device, model_name)

    # 阈值优化（可选）
    if args.optimize_threshold:
        logger.info("开始阈值网格搜索...")
        optimizer = ThresholdOptimizer(
            p_range=(eval_cfg.get("threshold_grid", {}).get("p_min", 0.3),
                     eval_cfg.get("threshold_grid", {}).get("p_max", 0.95)),
            s_range=(eval_cfg.get("threshold_grid", {}).get("s_min", 0.2),
                     eval_cfg.get("threshold_grid", {}).get("s_max", 0.95)),
            step=eval_cfg.get("threshold_grid", {}).get("step", 0.05),
        )
        opt_result = optimizer.optimize(
            p_probs_list, s_probs_list, true_p_times, true_s_times, event_ids
        )
        p_threshold = opt_result["best_p_threshold"]
        s_threshold = opt_result["best_s_threshold"]
        logger.info(f"最优阈值: P={p_threshold:.2f}, S={s_threshold:.2f}")

        # 保存热力图
        heatmap_path = os.path.join(cfg["results"]["figures_dir"], "threshold_heatmap.png")
        os.makedirs(cfg["results"]["figures_dir"], exist_ok=True)
        plot_confusion_heatmap(opt_result["grid"], save_path=heatmap_path)
    else:
        p_threshold = post_cfg.get("p_threshold", 0.7)
        s_threshold = post_cfg.get("s_threshold", 0.6)

    # 后处理
    post_processor = PostProcessor(
        p_threshold=p_threshold,
        s_threshold=s_threshold,
        merge_window=post_cfg.get("merge_window", 5),
        ps_delay_min=post_cfg.get("ps_delay_min", 0.5),
        ps_delay_max=post_cfg.get("ps_delay_max", 60.0),
        sampling_rate=data_cfg["sampling_rate"],
    )

    pick_results_raw = post_processor.process_batch(
        np.array(p_probs_list), np.array(s_probs_list)
    )

    # 构建评估结果
    pick_results = [
        PickResult(
            event_id=event_ids[i],
            pred_p_time=pick_results_raw[i]["p_time"],
            pred_s_time=pick_results_raw[i]["s_time"],
            pred_p_prob=pick_results_raw[i]["p_prob"],
            pred_s_prob=pick_results_raw[i]["s_prob"],
            true_p_time=true_p_times[i],
            true_s_time=true_s_times[i],
            snr=snrs[i],
        )
        for i in range(len(event_ids))
    ]

    # 计算指标
    metrics_calc = PhaseMetrics(
        p_tolerance=eval_cfg.get("p_tolerance", 0.1),
        s_tolerance=eval_cfg.get("s_tolerance", 0.2),
    )
    metrics = metrics_calc.compute(pick_results)
    metrics_calc.print_report(metrics)

    # 保存评估报告
    os.makedirs(cfg["results"]["reports_dir"], exist_ok=True)
    report_path = os.path.join(cfg["results"]["reports_dir"], "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "p_threshold": p_threshold,
            "s_threshold": s_threshold,
            "metrics": metrics,
            "n_samples": len(pick_results),
        }, f, indent=2, default=str)
    logger.info(f"评估报告已保存: {report_path}")

    # 可视化部分样本
    if args.n_visualize > 0:
        fig_dir = cfg["results"]["figures_dir"]
        os.makedirs(fig_dir, exist_ok=True)
        for i in range(min(args.n_visualize, len(test_dataset))):
            item = test_dataset[i]
            r = pick_results[i]
            pred_p_idx = int(r.pred_p_time * data_cfg["sampling_rate"]) if r.pred_p_time else None
            pred_s_idx = int(r.pred_s_time * data_cfg["sampling_rate"]) if r.pred_s_time else None

            plot_waveform_with_picks(
                waveform=item["waveform"].numpy(),
                p_prob=p_probs_list[i],
                s_prob=s_probs_list[i],
                true_p_idx=item["p_idx"],
                true_s_idx=item["s_idx"] if item["s_idx"] >= 0 else None,
                pred_p_idx=pred_p_idx,
                pred_s_idx=pred_s_idx,
                title=f"样本 {r.event_id} (SNR={snrs[i]:.1f}dB)",
                save_path=os.path.join(fig_dir, f"sample_{i:04d}.png"),
            )
        logger.info(f"波形可视化图已保存至: {fig_dir}")


if __name__ == "__main__":
    main()
