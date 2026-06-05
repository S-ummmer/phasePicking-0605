# D:\Github\Mk-project\AI-Picker\scripts\explore_data.py
"""
数据探索脚本
- DiTing 格式（Group结构，含 data/p_arrival_sample 等属性）
- SeisBench 桶格式（Dataset数组 + metadata.csv）

用法：
    python scripts/explore_data.py --hdf5 data/raw/iquique/waveforms.hdf5
    python scripts/explore_data.py --hdf5 data/raw/DiTing.hdf5
"""

import os
import sys
import argparse
import h5py
import pandas as pd
import numpy as np
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from utils.visualizer import plot_waveform_with_picks
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="数据集探索脚本")
    parser.add_argument("--hdf5", type=str, required=True, help="HDF5 文件路径")
    parser.add_argument("--metadata", type=str, default=None,
                        help="SeisBench 格式的 metadata.csv 路径（默认自动探测同目录）")
    parser.add_argument("--n-samples", type=int, default=5, help="可视化样本数")
    parser.add_argument("--output-dir", type=str, default="results/figures/explore")
    return parser.parse_args()


def _parse_trace_name(trace_name: str):
    """
    解析 SeisBench trace_name 为 bucket路径 + row索引 + 时间长度

    trace_name 格式: "bucket0$0,:3,:15564"
      - $ 前 = bucket名
      - $ 后 = 逗号分隔的三段: row_idx, :channels, :time_len

    返回: (bucket_path, row_idx, time_len)
    """
    if "$" not in trace_name:
        raise ValueError(f"无法解析 trace_name: {trace_name}")
    bucket, slice_spec = trace_name.split("$", 1)
    segments = slice_spec.split(",")
    row_idx = int(segments[0])
    time_str = segments[2]
    if time_str.startswith(":"):
        time_len = int(time_str[1:])
    else:
        time_len = int(time_str.split(":")[-1])
    return f"data/{bucket}", row_idx, time_len


def _detect_format(data_group):
    """检测数据格式：DiTing (Group) 还是 SeisBench (Dataset)"""
    keys = list(data_group.keys())
    if not keys:
        return "empty"
    sample = data_group[keys[0]]
    if isinstance(sample, h5py.Dataset):
        return "seisbench"
    elif isinstance(sample, h5py.Group):
        return "diting"
    return "unknown"


def explore_diting(data_group, n_samples, output_dir):
    """探索 DiTing 格式（每个 key 是一个 Group，含 data/p_arrival_sample 等数据集）"""
    keys = list(data_group.keys())
    total = len(keys)
    logger.info(f"[DiTing格式] 数据集总样本数: {total:,}")

    snrs = []
    ps_delays = []
    has_s = 0

    sample_keys = keys[:min(n_samples * 100, total)]

    for i, key in enumerate(sample_keys):
        grp = data_group[key]
        if i < n_samples:
            logger.info(f"\n--- 样本 {key} ---")
            for k in grp.keys():
                v = grp[k][()]
                if isinstance(v, np.ndarray):
                    logger.info(f"  {k}: shape={v.shape}, dtype={v.dtype}")
                else:
                    logger.info(f"  {k}: {v}")

        try:
            p = grp["p_arrival_sample"][()]
            snr = grp.get("snr_db", None)
            if snr:
                snrs.append(float(snr[()]))
            s_val = grp.get("s_arrival_sample", None)
            if s_val:
                s = float(s_val[()])
                if not np.isnan(s) and s > 0:
                    has_s += 1
                    ps_delays.append((s - p) / 100)
        except Exception:
            pass

    logger.info(f"\n统计信息（前{len(sample_keys)}条）:")
    logger.info(f"  有S波标注: {has_s} ({100*has_s/len(sample_keys):.1f}%)")
    if snrs:
        logger.info(f"  SNR(dB): mean={np.mean(snrs):.1f}, median={np.median(snrs):.1f}, "
                    f"range=[{np.min(snrs):.1f}, {np.max(snrs):.1f}]")
    if ps_delays:
        logger.info(f"  P-S时差(s): mean={np.mean(ps_delays):.2f}, median={np.median(ps_delays):.2f}, "
                    f"range=[{np.min(ps_delays):.2f}, {np.max(ps_delays):.2f}]")

    # 可视化
    for i, key in enumerate(keys[:n_samples]):
        try:
            grp = data_group[key]
            wf = grp["data"][:]
            p_idx = int(grp["p_arrival_sample"][()])
            s_idx = None
            if "s_arrival_sample" in grp:
                s_val = float(grp["s_arrival_sample"][()])
                if not np.isnan(s_val) and s_val > 0:
                    s_idx = int(s_val)
            snr = float(grp["snr_db"][()]) if "snr_db" in grp else 0.0

            plot_waveform_with_picks(
                waveform=wf,
                true_p_idx=p_idx,
                true_s_idx=s_idx,
                title=f"{key} (SNR={snr:.1f}dB)",
                save_path=os.path.join(output_dir, f"sample_{i:03d}_{key}.png"),
            )
        except Exception as e:
            logger.warning(f"可视化失败 {key}: {e}")

    logger.info(f"波形图已保存至: {output_dir}")


def explore_seisbench(hdf5_path, data_group, metadata_path, n_samples, output_dir):
    """
    探索 SeisBench 桶格式
    - HDF5: /data/bucket{N} → Dataset (rows, 3, time_len)
    - CSV: trace_name, trace_P_arrival_sample, trace_S_arrival_sample, split, ...
    """
    # 加载元数据
    if not os.path.exists(metadata_path):
        logger.error(f"元数据文件不存在: {metadata_path}")
        return

    df = pd.read_csv(metadata_path)
    total = len(df)
    logger.info(f"[SeisBench桶格式] metadata 总行数: {total:,}")

    # 统计桶信息
    bucket_keys = list(data_group.keys())
    bucket_shapes = {}
    for bk in bucket_keys:
        ds = data_group[bk]
        if isinstance(ds, h5py.Dataset):
            bucket_shapes[bk] = ds.shape
    logger.info(f"HDF5 桶: {len(bucket_keys)} 个")
    for bk in sorted(bucket_shapes.keys(), key=lambda x: int(x.replace("bucket", ""))):
        logger.info(f"  /data/{bk}: {bucket_shapes[bk]}")

    # 解析 trace_name 验证可读性
    sample_rows = df.head(n_samples)
    logger.info(f"\n--- 前 {n_samples} 条 trace_name ---")
    for i, row in sample_rows.iterrows():
        tn = row["trace_name"]
        try:
            bp, ri, tl = _parse_trace_name(tn)
            logger.info(f"  #{i}: {tn} → 桶={bp}, row={ri}, time_len={tl}")
        except Exception as e:
            logger.warning(f"  #{i}: {tn} → 解析失败: {e}")

    # 统计信息
    p_col = "trace_P_arrival_sample"
    s_col = "trace_S_arrival_sample"
    sr_col = "trace_sampling_rate_hz"

    if p_col in df.columns:
        p_vals = df[p_col].dropna()
        logger.info(f"\n统计信息（全量 {total:,} 条）:")
        logger.info(f"  P波标注: {len(p_vals)} ({100*len(p_vals)/total:.1f}%)")

    if s_col in df.columns:
        s_vals = df[s_col].dropna()
        has_s_count = len(s_vals[s_vals > 0]) if len(s_vals) > 0 else 0
        logger.info(f"  S波标注: {has_s_count} ({100*has_s_count/total:.1f}%)")

    if p_col in df.columns and s_col in df.columns:
        # 计算 P-S 时差（用采样率转为秒）
        sr = df[sr_col].iloc[0] if sr_col in df.columns else 100.0
        mask = df[s_col].notna() & (df[s_col] > 0)
        if mask.sum() > 0:
            ps_delays = (df.loc[mask, s_col] - df.loc[mask, p_col]) / sr
            logger.info(f"  采样率: {sr} Hz")
            logger.info(f"  P-S时差(s): mean={ps_delays.mean():.2f}, median={ps_delays.median():.2f}, "
                        f"min={ps_delays.min():.2f}, max={ps_delays.max():.2f}")

    # split 分布
    if "split" in df.columns:
        split_counts = df["split"].value_counts()
        logger.info(f"  split分布: {dict(split_counts)}")

    # 可视化前 n_samples 条
    logger.info(f"\n可视化 {n_samples} 条波形...")
    with h5py.File(hdf5_path, "r") as f:
        for i, (_, row) in enumerate(sample_rows.iterrows()):
            try:
                tn = row["trace_name"]
                bp, ri, time_len = _parse_trace_name(tn)

                # 读取波形: (3, time_len)
                waveform = np.asarray(f[bp][ri, :3, :time_len], dtype=np.float32)

                p_idx = int(row.get(p_col, 0) or 0)
                s_raw = row.get(s_col, None)
                s_idx = int(s_raw) if (s_raw is not None and not pd.isna(s_raw) and s_raw > 0) else None

                # 构造标题
                sr = row.get(sr_col, 100.0)
                title = f"{tn[:60]} (P={p_idx/sr:.1f}s"
                if s_idx is not None:
                    title += f", S={s_idx/sr:.1f}s"
                title += ")"

                plot_waveform_with_picks(
                    waveform=waveform,
                    true_p_idx=p_idx,
                    true_s_idx=s_idx,
                    title=title,
                    save_path=os.path.join(output_dir, f"sample_{i:03d}.png"),
                )
            except Exception as e:
                logger.warning(f"可视化 #{i} 失败: {e}")

    logger.info(f"波形图已保存至: {output_dir}")


def explore_hdf5(hdf5_path: str, metadata_path: str = None, n_samples: int = 5,
                 output_dir: str = "results/figures/explore"):
    # 统一转为项目根目录下的绝对路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with h5py.File(hdf5_path, "r") as f:
        data_grp = f.get("data", f)
        fmt = _detect_format(data_grp)
        logger.info(f"检测数据格式: {fmt}")

        if fmt == "seisbench":
            # 自动探测 metadata.csv
            if metadata_path is None:
                metadata_path = os.path.join(os.path.dirname(hdf5_path), "metadata.csv")
            explore_seisbench(hdf5_path, data_grp, metadata_path, n_samples, output_dir)
        elif fmt == "diting":
            explore_diting(data_grp, n_samples, output_dir)
        else:
            logger.error(f"不支持的数据格式: {fmt}")


def main():
    args = parse_args()
    # 快速脚本用控制台日志（不写文件，避免 enqueue 提前退出问题）
    logger.remove()
    logger.add(sys.stdout, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
               colorize=True)
    explore_hdf5(args.hdf5, args.metadata, args.n_samples, args.output_dir)


if __name__ == "__main__":
    main()
