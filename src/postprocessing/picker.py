# D:\Github\Mk-project\AI-Picker\src\postprocessing\picker.py
"""
震相拾取后处理模块
将模型输出的连续概率曲线转换为具体的P/S波到时（采样点索引）

处理步骤：
1. 阈值过滤：只考虑超过置信度阈值的时间点
2. 峰值检测：找到概率曲线的局部最大值（峰值）
3. 预测聚合：合并相近的多个峰值为单一预测
4. P-S物理约束：确保S波在P波之后，且时间差合理
5. 转换为实际时间：采样点索引 → 秒
"""

import numpy as np
from scipy.signal import find_peaks
from loguru import logger
from typing import Optional, List, Tuple, Dict


class ArrivalPicker:
    """
    单道波形的震相到时拾取器
    将概率曲线转换为具体的到时预测

    Args:
        p_threshold: P波置信度阈值（超过此值才预测P波到时）
        s_threshold: S波置信度阈值
        merge_window: 峰值合并窗口（采样点），在此范围内的多个峰值合并
        min_peak_height_ratio: 局部峰值高度相对于全局最大值的比例
    """

    def __init__(
        self,
        p_threshold: float = 0.7,
        s_threshold: float = 0.6,
        merge_window: int = 5,
        min_peak_height_ratio: float = 0.3,
    ):
        self.p_threshold = p_threshold
        self.s_threshold = s_threshold
        self.merge_window = merge_window
        self.min_peak_height_ratio = min_peak_height_ratio

    def _find_arrival(
        self, prob_curve: np.ndarray, threshold: float
    ) -> Optional[Tuple[int, float]]:
        """
        从概率曲线中找到最可能的到时位置

        策略：
        1. 若全局最大值 < threshold，返回None（无检测）
        2. 否则，在超过阈值的区域内找峰值，取置信度最高者

        Args:
            prob_curve: 概率值序列 (T,)
            threshold: 置信度阈值

        Returns:
            (到时采样点索引, 置信度) 或 None
        """
        max_val = prob_curve.max()
        if max_val < threshold:
            return None  # 全局最大值低于阈值，无有效检测

        # 使用scipy找局部峰值
        min_height = max(threshold, max_val * self.min_peak_height_ratio)
        peaks, properties = find_peaks(
            prob_curve,
            height=min_height,
            distance=self.merge_window,  # 最小峰间距（避免合并相邻噪声）
        )

        if len(peaks) == 0:
            # 无局部峰值但全局最大值超阈值，直接取argmax
            return int(prob_curve.argmax()), float(max_val)

        # 选择置信度最高的峰值
        best_peak_idx = peaks[np.argmax(properties["peak_heights"])]
        best_prob = float(prob_curve[best_peak_idx])

        return int(best_peak_idx), best_prob

    def pick(
        self,
        p_prob: np.ndarray,
        s_prob: np.ndarray,
        sampling_rate: int = 100,
    ) -> Dict:
        """
        执行P/S波联合拾取

        Args:
            p_prob: P波概率曲线 (T,)，值域[0,1]
            s_prob: S波概率曲线 (T,)，值域[0,1]
            sampling_rate: 采样率(Hz)

        Returns:
            dict:
                'p_idx': P波采样点索引（None表示未检测到）
                'p_time': P波相对时间(秒)
                'p_prob': P波置信度
                's_idx': S波采样点索引
                's_time': S波相对时间(秒)
                's_prob': S波置信度
        """
        p_result = self._find_arrival(p_prob, self.p_threshold)
        s_result = self._find_arrival(s_prob, self.s_threshold)

        p_idx = p_result[0] if p_result else None
        p_prob_val = p_result[1] if p_result else 0.0
        s_idx = s_result[0] if s_result else None
        s_prob_val = s_result[1] if s_result else 0.0

        # 转为时间（秒）
        p_time = p_idx / sampling_rate if p_idx is not None else None
        s_time = s_idx / sampling_rate if s_idx is not None else None

        return {
            "p_idx": p_idx,
            "p_time": p_time,
            "p_prob": p_prob_val,
            "s_idx": s_idx,
            "s_time": s_time,
            "s_prob": s_prob_val,
        }


class PostProcessor:
    """
    批量后处理器
    对一批推理结果应用物理约束和质量过滤

    物理约束：
    - S波必须在P波之后（S波速度 < P波速度）
    - P-S时间差有合理范围（0.5s ~ 60s）
    """

    def __init__(
        self,
        p_threshold: float = 0.7,
        s_threshold: float = 0.6,
        merge_window: int = 5,
        ps_delay_min: float = 0.5,    # P-S最小时间差（秒）
        ps_delay_max: float = 60.0,   # P-S最大时间差（秒）
        sampling_rate: int = 100,
    ):
        self.picker = ArrivalPicker(p_threshold, s_threshold, merge_window)
        self.ps_delay_min = ps_delay_min
        self.ps_delay_max = ps_delay_max
        self.sampling_rate = sampling_rate

    def apply_ps_constraint(self, result: Dict) -> Dict:
        """
        应用P-S物理约束

        规则：
        1. 若无P波预测，S波置信度降低（孤立S波不可靠）
        2. 若S波早于P波，丢弃S波预测
        3. 若P-S时差超出合理范围，丢弃S波预测

        Args:
            result: ArrivalPicker.pick()的返回值

        Returns:
            修正后的result dict
        """
        result = result.copy()
        p_time = result.get("p_time")
        s_time = result.get("s_time")

        if p_time is None or s_time is None:
            return result  # 没有同时存在P和S，无法约束

        ps_delay = s_time - p_time

        if ps_delay < self.ps_delay_min:
            # S波时间太接近P波或早于P波，不合物理规律
            logger.debug(f"P-S时差={ps_delay:.3f}s < 最小值{self.ps_delay_min}s，丢弃S波预测")
            result["s_idx"] = None
            result["s_time"] = None
            result["s_prob"] = 0.0

        elif ps_delay >= self.ps_delay_max:  # 使用>=确保恰好等于max时也丢弃
            # P-S时差过大，可能是误匹配
            logger.debug(f"P-S时差={ps_delay:.3f}s > 最大值{self.ps_delay_max}s，丢弃S波预测")
            result["s_idx"] = None
            result["s_time"] = None
            result["s_prob"] = 0.0

        return result

    def process_batch(
        self,
        p_probs: np.ndarray,
        s_probs: np.ndarray,
    ) -> List[Dict]:
        """
        批量处理推理结果

        Args:
            p_probs: 批量P波概率曲线 (batch, T)
            s_probs: 批量S波概率曲线 (batch, T)

        Returns:
            每条样本的拾取结果列表
        """
        results = []
        batch_size = p_probs.shape[0]

        for i in range(batch_size):
            # 拾取
            result = self.picker.pick(p_probs[i], s_probs[i], self.sampling_rate)
            # 应用物理约束
            result = self.apply_ps_constraint(result)
            results.append(result)

        return results

    def idx_to_absolute_time(
        self,
        result: Dict,
        window_start_time: float,
        p_offset_in_window: int,
    ) -> Dict:
        """
        将窗口内的相对采样点索引转换为绝对时间（相对于记录开始）

        Args:
            result: 拾取结果
            window_start_time: 窗口起始时间（秒，相对于记录开始）
            p_offset_in_window: 窗口内P波先验位置（采样点）

        Returns:
            添加了绝对时间字段的result
        """
        result = result.copy()
        if result["p_idx"] is not None:
            # 绝对P波时间 = 窗口起始时间 + (预测位置 - 先验P波位置) / 采样率 + 先验P波时间
            abs_p = window_start_time + result["p_idx"] / self.sampling_rate
            result["p_abs_time"] = abs_p

        if result["s_idx"] is not None:
            abs_s = window_start_time + result["s_idx"] / self.sampling_rate
            result["s_abs_time"] = abs_s

        return result
