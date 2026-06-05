# D:\Github\Mk-project\AI-Picker\predict.py
"""
推理预测脚本
对新波形数据执行震相拾取，输出P/S波到时

用法：
    python predict.py --waveform data/raw/sample.npz --checkpoint checkpoints/best_model.pt
    python predict.py --hdf5 data/raw/DiTing.hdf5 --event-id event123 --checkpoint checkpoints/best_model.pt
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from utils.config import load_config
from utils.logger import setup_logger
from utils.visualizer import plot_waveform_with_picks
from models.factory import build_model, load_checkpoint, get_device
from data.preprocessor import WaveformPreprocessor
from postprocessing.picker import PostProcessor


def parse_args():
    parser = argparse.ArgumentParser(description="震相拾取推理脚本")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--waveform", type=str, default=None,
                        help="输入波形文件路径(.npz格式，含'data'键)")
    parser.add_argument("--hdf5", type=str, default=None,
                        help="HDF5数据文件路径")
    parser.add_argument("--event-id", type=str, default=None,
                        help="要预测的事件ID（配合--hdf5使用）")
    parser.add_argument("--output", type=str, default="results/prediction.json",
                        help="预测结果输出路径")
    parser.add_argument("--visualize", action="store_true",
                        help="是否生成可视化图")
    return parser.parse_args()


def load_waveform(args) -> np.ndarray:
    """
    从文件加载波形数据，返回 (3, N) 数组

    支持格式：
    - .npz: numpy压缩格式，需含'data'键
    - .npy: 直接加载
    - HDF5 + event_id: 从谛听数据集加载
    """
    if args.waveform:
        if args.waveform.endswith(".npz"):
            data = np.load(args.waveform)
            waveform = data["data"]
        else:
            waveform = np.load(args.waveform)
        logger.info(f"波形加载成功: {waveform.shape}")
        return waveform

    elif args.hdf5 and args.event_id:
        import h5py
        with h5py.File(args.hdf5, "r") as f:
            waveform = f[f"data/{args.event_id}/data"][:]
        logger.info(f"从HDF5加载事件 {args.event_id}: {waveform.shape}")
        return waveform.astype(np.float32)

    else:
        logger.error("需要指定 --waveform 或 (--hdf5 + --event-id)")
        sys.exit(1)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    setup_logger(log_dir=cfg["training"].get("log_dir", "logs"), log_filename="predict.log")

    # 加载模型
    model = build_model(cfg)
    device = get_device(cfg["training"].get("device", "auto"))
    load_checkpoint(model, args.checkpoint, device=device)
    model = model.to(device)
    model.eval()
    model_name = cfg["model"]["name"].lower()

    # 加载波形
    waveform = load_waveform(args)
    if waveform.ndim == 2 and waveform.shape[0] != 3:
        waveform = waveform.T  # 自动转置为(3, N)格式

    # 预处理（这里假设P波大约在波形中间，实际使用时可传入先验P波位置）
    data_cfg = cfg["data"]
    preprocessor = WaveformPreprocessor(
        sampling_rate=data_cfg["sampling_rate"],
        filter_low=data_cfg["filter_low"],
        filter_high=data_cfg["filter_high"],
        window_before_p=data_cfg["window_before_p"],
        window_after_p=data_cfg["window_after_p"],
        normalize=data_cfg["normalize"],
    )

    # 估计P波位置（若无先验信息，使用波形中点）
    estimated_p = waveform.shape[1] // 2
    wf_processed, _, new_p, _ = preprocessor.process(waveform, estimated_p)

    # 推理
    with torch.no_grad():
        x = torch.from_numpy(wf_processed).float().unsqueeze(0).to(device)
        if model_name == "phasenet":
            probs = model(x)  # (1, 3, T)
            p_prob = probs[0, 0].cpu().numpy()
            s_prob = probs[0, 1].cpu().numpy()
        else:
            outputs = model(x)
            p_prob = outputs["p_prob"][0, 0].cpu().numpy()
            s_prob = outputs["s_prob"][0, 0].cpu().numpy()

    # 后处理
    post_cfg = cfg.get("postprocessing", {})
    post_processor = PostProcessor(
        p_threshold=post_cfg.get("p_threshold", 0.7),
        s_threshold=post_cfg.get("s_threshold", 0.6),
        merge_window=post_cfg.get("merge_window", 5),
        ps_delay_min=post_cfg.get("ps_delay_min", 0.5),
        ps_delay_max=post_cfg.get("ps_delay_max", 60.0),
        sampling_rate=data_cfg["sampling_rate"],
    )

    result = post_processor.picker.pick(p_prob, s_prob, data_cfg["sampling_rate"])
    result = post_processor.apply_ps_constraint(result)

    # 输出结果
    output = {
        "event_id": args.event_id or os.path.basename(args.waveform or ""),
        "p_arrival_time": result["p_time"],
        "s_arrival_time": result["s_time"],
        "p_confidence": result["p_prob"],
        "s_confidence": result["s_prob"],
    }
    logger.info(f"预测结果: {json.dumps(output, indent=2)}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"预测结果已保存: {args.output}")

    # 可视化
    if args.visualize:
        fig_path = args.output.replace(".json", ".png")
        plot_waveform_with_picks(
            waveform=wf_processed,
            p_prob=p_prob,
            s_prob=s_prob,
            pred_p_idx=result["p_idx"],
            pred_s_idx=result["s_idx"],
            title=output["event_id"],
            save_path=fig_path,
        )
        logger.info(f"可视化图已保存: {fig_path}")


if __name__ == "__main__":
    main()
