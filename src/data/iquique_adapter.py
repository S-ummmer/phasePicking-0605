# D:\Github\Mk-project\AI-Picker\src\data\iquique_adapter.py
"""
Iquique 数据集适配器
将 SeisBench 格式的 Iquique 数据集桥接到 AI-Picker 项目的 Dataset 接口

Iquique 数据集 (Woollam et al., 2019):
  - 智利北部 Iquique 地区余震序列
  - ~1.3万条三分量波形，100Hz采样
  - 全部带人工拾取P/S波到时标注
  - SeisBench 格式:
    __getitem__(idx) → {"X": ndarray(3, N), "y": {"trace_P_arrival_sample": int, "trace_S_arrival_sample": int}, ...}
    metadata.csv 列: trace_name, trace_category, trace_P_arrival_sample, trace_S_arrival_sample,
                     trace_sampling_rate_hz, source_magnitude, source_latitude, source_longitude, ...

适配流程:
  SeisBench Iquique → IquiqueDataset._load_item() → SeismicDataset.__getitem__() → 训练/评估
"""

import os
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset as TorchDataset
from loguru import logger
from typing import List, Optional, Dict, Any
from pathlib import Path

from .dataset import SeismicDataset
from .preprocessor import WaveformPreprocessor


class IquiqueDataset(SeismicDataset):
    """
    Iquique 数据集适配器
    通过绕行 SeisBench 自动下载机制，直接从已缓存的 HDF5/CSV 读取数据

    支持的缓存路径优先级:
      1. SEISBENCH_CACHE_ROOT 环境变量
      2. 项目目录 data/raw/iquique/
      3. seisbench 默认缓存路径

    Args:
        data_dir: Iquique 缓存目录路径
        event_ids: 该分片包含的记录索引列表 (0-based indices into metadata)
        preprocessor: 波形预处理器
        augment: 是否启用数据增强
        label_sigma: 标签高斯展宽sigma
    """

    def __init__(
        self,
        data_dir: str,
        event_ids: List,  # 支持 str (trace_name) 或 int (metadata行索引)
        preprocessor: WaveformPreprocessor,
        augment: bool = False,
        label_sigma: int = 10,
    ):
        super().__init__(preprocessor, augment, label_sigma)
        self.data_dir = Path(data_dir)

        # 加载元数据
        metadata_path = self.data_dir / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"metadata.csv not found at {metadata_path}. "
                f"请确保 Iquique 数据集已下载到 {self.data_dir}"
            )

        self.metadata = pd.read_csv(metadata_path)
        logger.info(f"IquiqueDataset: 从 {metadata_path} 加载了 {len(self.metadata)} 条元数据")

        # 判断 event_ids 类型并统一转为 metadata 行索引
        if event_ids and isinstance(event_ids[0], str):
            # trace_name 字符串 → 查 metadata 找到对应的行索引
            trace_to_idx = {str(tn): i for i, tn in enumerate(self.metadata["trace_name"])}
            self.event_ids = []
            missing = 0
            for eid in event_ids:
                eid_str = str(eid)
                if eid_str in trace_to_idx:
                    self.event_ids.append(trace_to_idx[eid_str])
                else:
                    missing += 1
            if missing:
                logger.warning(f"  {missing}/{len(event_ids)} 条 trace_name 在 metadata 中未找到")
        else:
            # 整数索引
            self.event_ids = [int(e) for e in event_ids]

        logger.info(f"  当前分片包含 {len(self.event_ids)} 条记录")

        # 延迟打开 HDF5（避免多进程冲突）
        self._hdf5 = None

    @property
    def hdf5(self):
        """延迟打开 HDF5 文件"""
        if self._hdf5 is None:
            import h5py
            hdf5_path = self.data_dir / "waveforms.hdf5"
            if not hdf5_path.exists():
                raise FileNotFoundError(
                    f"waveforms.hdf5 not found at {hdf5_path}. "
                    f"请确保 Iquique 数据集已完整下载到 {self.data_dir}"
                )
            self._hdf5 = h5py.File(str(hdf5_path), "r")
        return self._hdf5

    def __len__(self):
        return len(self.event_ids)

    @staticmethod
    def _parse_trace_name(trace_name: str):
        """
        解析 trace_name 为 bucket名 + 切片信息

        trace_name 格式: "bucket0$0,:3,:15564"
          - $ 前 = bucket名
          - $ 后 = 逗号分隔的三段: row_idx, :channels, :time_len

        返回: (bucket_path, row_idx, time_len)
        """
        if "$" not in trace_name:
            raise ValueError(f"无法解析 trace_name: {trace_name}")
        bucket, slice_spec = trace_name.split("$", 1)
        segments = slice_spec.split(",")
        if len(segments) < 3:
            raise ValueError(f"trace_name 切片段不足3段: {trace_name}")
        row_idx = int(segments[0])
        # 第三段 :15564 → 15564
        time_str = segments[2]
        if time_str.startswith(":"):
            time_len = int(time_str[1:])
        else:
            # 可能是 "0:15564" 格式
            parts = time_str.split(":")
            time_len = int(parts[-1])
        return f"data/{bucket}", row_idx, time_len

    def _load_item(self, idx: int) -> Dict[str, Any]:
        """
        加载第 idx 条 Iquique 记录

        Iquique HDF5 结构 (SeisBench 桶格式):
          /data/bucket{N}  → shape (n_traces, 3, padded_len), float64
          trace_name = "bucket{N}$row,:3,:actual_len"
          波形读取: hdf5["data/bucket{N}"][row, :3, :actual_len]

        转换到项目格式:
          {"waveform": ndarray(3, N), "p_sample": int, "s_sample": int, ...}
        """
        row = self.metadata.iloc[self.event_ids[idx]]
        trace_name = str(row.get("trace_name", f"bucket0${self.event_ids[idx]},:3,:6001"))

        # 从 HDF5 读取波形 (桶格式)
        try:
            bucket_path, row_idx, time_len = self._parse_trace_name(trace_name)
            waveform = self.hdf5[bucket_path][row_idx, :3, :time_len]
            waveform = np.asarray(waveform, dtype=np.float32)
        except Exception as e:
            logger.warning(f"读取 Iquique 波形 #{self.event_ids[idx]} ({trace_name}) 失败: {e}，返回零波形")
            waveform = np.zeros((3, 6001), dtype=np.float32)

        # 桶格式已确保: (3, time_len), float32
        # 防御性: 如果只有1或2通道，补齐到3通道
        if waveform.shape[0] == 2:
            extra = np.zeros((1, waveform.shape[1]), dtype=np.float32)
            waveform = np.concatenate([waveform, extra], axis=0)
        elif waveform.shape[0] == 1:
            waveform = np.broadcast_to(waveform, (3, waveform.shape[1]))

        # 读取 P/S 波到时
        p_sample = row.get("trace_P_arrival_sample", None)
        s_sample = row.get("trace_S_arrival_sample", None)

        # 处理缺失值
        try:
            p_sample = int(p_sample) if pd.notna(p_sample) else None
        except (ValueError, TypeError):
            p_sample = None

        try:
            s_sample = int(s_sample) if pd.notna(s_sample) else None
        except (ValueError, TypeError):
            s_sample = None

        # 构造 event_id
        trace_name = row.get("trace_name", f"iquique_{self.event_ids[idx]:06d}")
        event_id = str(trace_name).replace("/", "_").replace(" ", "_")

        return {
            "waveform": waveform,
            "p_sample": p_sample,
            "s_sample": s_sample,
            "snr": row.get("trace_snr_db", None),
            "event_id": event_id,
        }

    def close(self):
        """关闭 HDF5 文件"""
        if self._hdf5 is not None:
            self._hdf5.close()
            self._hdf5 = None
