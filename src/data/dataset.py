# D:\Github\Mk-project\AI-Picker\src\data\dataset.py
"""
地震数据集模块
支持谛听(DiTing)数据集(HDF5格式)和通用地震数据集的加载与管理

谛听数据集结构：
  data_H5.hdf5:
    /data/
      <event_id>/
        data: numpy array (3, N) 三分量波形
        p_arrival_sample: P波到时采样点
        s_arrival_sample: S波到时采样点（可能为NaN）
        snr_db: 信噪比
        ...
"""

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from loguru import logger
from typing import List, Optional, Dict, Any

from .preprocessor import WaveformPreprocessor


class SeismicDataset(Dataset):
    """
    通用地震数据集基类（PyTorch Dataset）

    子类需要实现 _load_item(idx) 方法返回原始波形和标注信息
    """

    def __init__(
        self,
        preprocessor: WaveformPreprocessor,
        augment: bool = False,
        label_sigma: int = 10,
    ):
        """
        Args:
            preprocessor: 波形预处理器实例
            augment: 是否启用数据增强（训练时True，评估时False）
            label_sigma: 标签高斯展宽sigma
        """
        self.preprocessor = preprocessor
        self.augment = augment
        self.label_sigma = label_sigma

    def _augment_waveform(
        self, waveform: np.ndarray, p_idx: int, s_idx: Optional[int]
    ):
        """
        数据增强策略：
        1. 随机时间平移（±200采样点），保持P/S相对位置
        2. 随机振幅缩放（0.5~2.0倍）
        3. 随机翻转垂直分量符号

        Args:
            waveform: shape (3, N)
            p_idx: P波索引
            s_idx: S波索引

        Returns:
            增强后的 (waveform, p_idx, s_idx)
        """
        # 若无 P 波标注，跳过增强
        if p_idx is None:
            return waveform, p_idx, s_idx

        # 1. 随机时间平移（在窗口内合理范围）
        shift = np.random.randint(-200, 201)
        p_new = p_idx + shift
        s_new = s_idx + shift if s_idx is not None else None
        # 确保P波仍在合理范围内（不超出原始波形）
        n = waveform.shape[1]
        if 0 <= p_new < n:
            p_idx = p_new
            s_idx = s_new

        # 2. 随机振幅缩放
        scale = np.random.uniform(0.5, 2.0)
        waveform = waveform * scale

        # 3. 随机翻转垂直分量极性（物理合理，地震仪可能安装方向不同）
        if np.random.rand() < 0.3:
            waveform[2] = -waveform[2]

        return waveform, p_idx, s_idx

    def __len__(self):
        raise NotImplementedError

    def _load_item(self, idx: int) -> Dict[str, Any]:
        """
        加载第idx条数据（子类实现）

        Returns:
            dict with keys:
                'waveform': np.ndarray (3, N)
                'p_sample': int
                's_sample': int or None
                'snr': float or None
                'event_id': str
        """
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回预处理后的单个样本

        Returns:
            dict:
                'waveform': FloatTensor (3, input_length)
                'label': FloatTensor (3, input_length)
                'p_idx': int  P波在切片中的位置
                's_idx': int  S波在切片中的位置（-1表示无S波标注）
                'snr': float
                'event_id': str
        """
        item = self._load_item(idx)
        waveform = item["waveform"]
        p_sample = item["p_sample"]
        s_sample = item.get("s_sample")
        snr = item.get("snr", 0.0)

        # 数据增强（仅训练集）
        if self.augment:
            waveform, p_sample, s_sample = self._augment_waveform(
                waveform, p_sample, s_sample
            )

        # 完整预处理
        wf_processed, label, new_p, new_s = self.preprocessor.process(
            waveform, p_sample, s_sample, self.label_sigma
        )

        return {
            "waveform": torch.from_numpy(wf_processed).float(),
            "label": torch.from_numpy(label).float(),
            "p_idx": new_p,
            "s_idx": new_s if new_s is not None else -1,
            "snr": float(snr) if snr is not None else 0.0,
            "event_id": item.get("event_id", str(idx)),
        }


class DiTingDataset(SeismicDataset):
    """
    谛听(DiTing)数据集加载器
    读取国家地震科学数据中心发布的HDF5格式数据集

    数据集包含：
    - ~109万条地震波形（三分量，100Hz采样）
    - ~13万条噪声数据
    - 每条数据带有专家标注的P/S波到时
    """

    def __init__(
        self,
        hdf5_path: str,
        event_ids: List[str],
        preprocessor: WaveformPreprocessor,
        augment: bool = False,
        label_sigma: int = 10,
        include_noise: bool = True,
    ):
        """
        Args:
            hdf5_path: 谛听HDF5文件路径
            event_ids: 该分片包含的事件ID列表
            preprocessor: 波形预处理器
            augment: 是否数据增强
            label_sigma: 标签高斯sigma
            include_noise: 是否包含噪声样本
        """
        super().__init__(preprocessor, augment, label_sigma)
        self.hdf5_path = hdf5_path
        self.event_ids = event_ids
        self.include_noise = include_noise

        # 延迟打开HDF5文件（避免多进程问题）
        self._file = None

        logger.info(
            f"DiTingDataset初始化: {len(event_ids)}条样本, "
            f"数据文件={os.path.basename(hdf5_path)}, augment={augment}"
        )

    def _get_file(self):
        """懒加载HDF5文件（多进程DataLoader兼容）"""
        if self._file is None:
            self._file = h5py.File(self.hdf5_path, "r")
        return self._file

    def __len__(self) -> int:
        return len(self.event_ids)

    def _load_item(self, idx: int) -> Dict[str, Any]:
        """
        从HDF5文件读取第idx条记录

        谛听数据集的HDF5结构：
          /data/<event_id>/
            - data: float32 array (3, N)  三分量波形
            - p_arrival_sample: int       P波到时采样索引
            - s_arrival_sample: int       S波到时（无S波时为-1或NaN）
            - snr_db: float               信噪比(dB)
        """
        event_id = self.event_ids[idx]
        f = self._get_file()

        try:
            grp = f[f"data/{event_id}"]
            waveform = grp["data"][:]  # shape (3, N)

            # 读取P波到时
            p_sample = int(grp["p_arrival_sample"][()])

            # 读取S波到时（可能不存在）
            s_sample = None
            if "s_arrival_sample" in grp:
                s_val = grp["s_arrival_sample"][()]
                if not np.isnan(s_val) and s_val > 0:
                    s_sample = int(s_val)

            # 读取信噪比
            snr = None
            if "snr_db" in grp:
                snr = float(grp["snr_db"][()])

            return {
                "waveform": waveform.astype(np.float32),
                "p_sample": p_sample,
                "s_sample": s_sample,
                "snr": snr,
                "event_id": event_id,
            }

        except Exception as e:
            logger.warning(f"读取事件 {event_id} 失败: {e}，返回零填充样本")
            # 返回零填充的安全样本，避免DataLoader崩溃
            return {
                "waveform": np.zeros((3, 6000), dtype=np.float32),
                "p_sample": 3000,  # 中间位置
                "s_sample": None,
                "snr": 0.0,
                "event_id": event_id,
            }

    def __del__(self):
        """析构时关闭HDF5文件"""
        if self._file is not None:
            self._file.close()


class MockDataset(SeismicDataset):
    """
    模拟数据集（用于单元测试和环境验证，无需真实数据）
    生成合成的P/S波地震波形，用于快速验证训练流程
    """

    def __init__(
        self,
        size: int = 1000,
        preprocessor: Optional[WaveformPreprocessor] = None,
        augment: bool = False,
    ):
        """
        Args:
            size: 模拟样本数量
            preprocessor: 预处理器（None时使用默认配置）
            augment: 是否数据增强
        """
        if preprocessor is None:
            preprocessor = WaveformPreprocessor()
        super().__init__(preprocessor, augment)
        self.size = size
        logger.info(f"MockDataset初始化: {size}条模拟样本")

    def __len__(self) -> int:
        return self.size

    def _load_item(self, idx: int) -> Dict[str, Any]:
        """生成合成地震波形（简单正弦叠加+随机噪声）"""
        rng = np.random.default_rng(idx)  # 固定种子保证可复现
        sr = self.preprocessor.sampling_rate
        n = 6000  # 60秒波形

        # 生成背景噪声
        noise = rng.normal(0, 0.05, (3, n)).astype(np.float32)

        # P波到时（随机在3000-4000之间）
        p_sample = rng.integers(3000, 4000)
        # S波到时（P波后100-800个采样点）
        s_sample = p_sample + rng.integers(100, 800)
        if s_sample >= n:
            s_sample = None

        # 合成P波（高频脉冲）
        t = np.arange(n)
        p_duration = int(0.3 * sr)  # 0.3秒P波包络
        p_env = np.exp(-((t - p_sample) ** 2) / (2 * (p_duration / 4) ** 2))
        p_wave = p_env * np.sin(2 * np.pi * 8 * t / sr)  # 8Hz

        # 合成S波（低频脉冲，垂直分量弱）
        waveform = noise.copy()
        if s_sample is not None and s_sample < n:
            s_duration = int(0.5 * sr)
            s_env = np.exp(-((t - s_sample) ** 2) / (2 * (s_duration / 4) ** 2))
            s_wave = s_env * np.sin(2 * np.pi * 5 * t / sr) * 1.5  # 5Hz，S波振幅更大

            waveform[0] += p_wave * 0.5 + s_wave * 0.3  # 垂直分量
            waveform[1] += p_wave * 0.3 + s_wave * 0.8  # 南北分量
            waveform[2] += p_wave * 0.2 + s_wave * 0.9  # 东西分量
        else:
            waveform[0] += p_wave

        return {
            "waveform": waveform,
            "p_sample": int(p_sample),
            "s_sample": int(s_sample) if s_sample is not None else None,
            "snr": float(rng.uniform(5, 30)),
            "event_id": f"mock_{idx:06d}",
        }
