# D:\Github\Mk-project\AI-Picker\src\data\preprocessor.py
"""
波形预处理模块
功能：对原始地震波形进行去趋势、去均值、带通滤波、切片、归一化处理

处理流程：
  原始波形 → 去趋势/去均值 → 带通滤波(1-20Hz) → 切片 → 归一化 → 训练就绪数据
"""

import numpy as np
from scipy import signal
from loguru import logger
from typing import Optional, Tuple


class WaveformPreprocessor:
    """
    地震波形预处理器

    Args:
        sampling_rate (int): 采样率，默认100Hz
        filter_low (float): 带通滤波下限频率(Hz)，默认1.0
        filter_high (float): 带通滤波上限频率(Hz)，默认20.0
        window_before_p (int): P波到时前保留的采样点数，默认500(=5s)
        window_after_p (int): P波到时后保留的采样点数，默认2500(=25s)
        normalize (bool): 是否对每个通道做归一化，默认True
    """

    def __init__(
        self,
        sampling_rate: int = 100,
        filter_low: float = 1.0,
        filter_high: float = 20.0,
        window_before_p: int = 500,
        window_after_p: int = 2500,
        normalize: bool = True,
    ):
        self.sampling_rate = sampling_rate
        self.filter_low = filter_low
        self.filter_high = filter_high
        self.window_before_p = window_before_p
        self.window_after_p = window_after_p
        self.normalize = normalize
        self.input_length = window_before_p + window_after_p  # 3000个采样点=30秒

        # 预先设计带通滤波器（4阶Butterworth）
        nyq = sampling_rate / 2.0
        self._sos = signal.butter(
            4,
            [filter_low / nyq, filter_high / nyq],
            btype="bandpass",
            output="sos",
        )
        logger.debug(
            f"WaveformPreprocessor初始化: SR={sampling_rate}Hz, "
            f"Bandpass=[{filter_low},{filter_high}]Hz, "
            f"WindowLen={self.input_length}pts"
        )

    def detrend_demean(self, waveform: np.ndarray) -> np.ndarray:
        """
        去线性趋势 + 去均值
        消除仪器漂移和直流偏置

        Args:
            waveform: shape (3, N) 三分量波形

        Returns:
            处理后的波形，shape (3, N)
        """
        result = waveform.copy().astype(np.float32)
        for i in range(result.shape[0]):
            # 先去线性趋势，再去均值（顺序很重要，避免边缘效应）
            result[i] = signal.detrend(result[i], type="linear")
            result[i] -= result[i].mean()
        return result

    def bandpass_filter(self, waveform: np.ndarray) -> np.ndarray:
        """
        带通滤波：保留1-20Hz的有效地震信号
        采用sosfiltfilt（零相位双向滤波），不引入相位失真

        Args:
            waveform: shape (3, N) 三分量波形

        Returns:
            滤波后的波形，shape (3, N)
        """
        result = np.zeros_like(waveform, dtype=np.float32)
        for i in range(waveform.shape[0]):
            result[i] = signal.sosfiltfilt(self._sos, waveform[i])
        return result

    def clip_around_p(
        self, waveform: np.ndarray, p_idx: int, s_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, int, Optional[int]]:
        """
        以P波到时为中心切片，截取固定长度窗口

        Args:
            waveform: shape (3, N)
            p_idx: P波到时在波形中的采样点索引
            s_idx: S波到时索引（可选）

        Returns:
            (切片波形, 新P波索引, 新S波索引)
            切片波形 shape (3, input_length)
        """
        n_samples = waveform.shape[1]

        # 若无 P 波标注，以波形中心为窗口中心（生成全噪声标签）
        if p_idx is None:
            p_idx = n_samples // 2
            s_idx = None

        start = p_idx - self.window_before_p
        end = p_idx + self.window_after_p

        # 若原始波形不够长，用零填充
        if start < 0 or end > n_samples:
            pad_left = max(0, -start)
            pad_right = max(0, end - n_samples)
            waveform = np.pad(waveform, ((0, 0), (pad_left, pad_right)), mode="constant")
            p_idx += pad_left
            if s_idx is not None:
                s_idx += pad_left
            start = p_idx - self.window_before_p
            end = p_idx + self.window_after_p

        clipped = waveform[:, start:end].copy()
        new_p_idx = self.window_before_p  # P波在切片中的位置固定为window_before_p

        new_s_idx = None
        if s_idx is not None:
            new_s_idx = s_idx - start  # S波在切片中的相对位置
            # 检查S波是否在切片范围内
            if not (0 <= new_s_idx < self.input_length):
                logger.warning(f"S波到时不在切片窗口内: s_idx={new_s_idx}")
                new_s_idx = None

        return clipped, new_p_idx, new_s_idx

    def normalize_waveform(self, waveform: np.ndarray) -> np.ndarray:
        """
        逐通道归一化：将每个通道除以其最大绝对值
        确保输入值域在[-1, 1]，有利于神经网络训练收敛

        Args:
            waveform: shape (3, N)

        Returns:
            归一化后的波形，shape (3, N)
        """
        result = waveform.copy()
        for i in range(result.shape[0]):
            max_val = np.max(np.abs(result[i]))
            if max_val > 1e-10:  # 防止除以零
                result[i] /= max_val
        return result

    def make_label(
        self, p_idx: int, s_idx: Optional[int], sigma: int = 10
    ) -> np.ndarray:
        """
        生成高斯形状的软标签（Gaussian label）
        比硬标签（one-hot）更平滑，有利于模型学习

        3通道标签：[P波概率, S波概率, 噪声概率]
        在每个时间步，三者之和为1

        Args:
            p_idx: P波位置（采样点索引）
            s_idx: S波位置（可选）
            sigma: 高斯标准差（采样点），默认10个点=0.1秒

        Returns:
            标签数组，shape (3, input_length)
            第0通道=P波概率，第1通道=S波概率，第2通道=噪声概率
        """
        t = np.arange(self.input_length, dtype=np.float32)
        labels = np.zeros((3, self.input_length), dtype=np.float32)

        # 若无 P 波标注，返回全噪声标签（第2通道=1.0）
        if p_idx is None:
            labels[2] = 1.0
            return labels

        # P波高斯标签
        p_label = np.exp(-((t - p_idx) ** 2) / (2 * sigma ** 2))

        # S波高斯标签
        s_label = np.zeros(self.input_length, dtype=np.float32)
        if s_idx is not None and 0 <= s_idx < self.input_length:
            s_label = np.exp(-((t - s_idx) ** 2) / (2 * sigma ** 2))

        labels[0] = p_label
        labels[1] = s_label
        # 噪声标签 = 1 - P - S（保证概率和为1）
        labels[2] = np.clip(1.0 - p_label - s_label, 0.0, 1.0)

        return labels

    def process(
        self,
        waveform: np.ndarray,
        p_sample: int,
        s_sample: Optional[int] = None,
        label_sigma: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray, int, Optional[int]]:
        """
        完整预处理流水线：一次调用完成所有处理步骤

        Args:
            waveform: 原始波形，shape (3, N)
            p_sample: P波到时采样索引
            s_sample: S波到时采样索引（可选）
            label_sigma: 标签高斯sigma

        Returns:
            (处理后波形, 标签, 新P波索引, 新S波索引)
            波形 shape (3, input_length)
            标签 shape (3, input_length)
        """
        # Step1: 去趋势去均值
        wf = self.detrend_demean(waveform)
        # Step2: 带通滤波
        wf = self.bandpass_filter(wf)
        # Step3: 以P波为中心切片
        wf, new_p, new_s = self.clip_around_p(wf, p_sample, s_sample)
        # Step4: 归一化
        if self.normalize:
            wf = self.normalize_waveform(wf)
        # Step5: 生成软标签
        label = self.make_label(new_p, new_s, sigma=label_sigma)

        return wf, label, new_p, new_s
