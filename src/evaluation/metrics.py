# D:\Github\Mk-project\AI-Picker\src\evaluation\metrics.py
"""
评估指标计算模块
实现比赛评分规则和标准机器学习指标

比赛评分规则：
  P波：误差≤0.1s得1分，0.1s~1.0s线性插值，>1.0s得0分
  S波：误差≤0.2s得1分，0.2s~2.0s线性插值，>2.0s得0分
  数量误差：识别数量相对误差≤5%不扣分，超出每多1%扣0.5分

标准指标：Precision / Recall / F1 / MAE（平均绝对误差）
"""

import numpy as np
import pandas as pd
from loguru import logger
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class PickResult:
    """单条波形的震相拾取结果（用于评估）"""
    event_id: str
    # 预测值（None表示未检测到）
    pred_p_time: Optional[float] = None  # P波预测时间（相对窗口，秒）
    pred_s_time: Optional[float] = None  # S波预测时间
    pred_p_prob: float = 0.0
    pred_s_prob: float = 0.0
    # 真实标注值（None表示无标注）
    true_p_time: Optional[float] = None
    true_s_time: Optional[float] = None
    # 信噪比（用于分组统计）
    snr: float = 0.0


class PhaseMetrics:
    """
    震相拾取评估指标计算器

    评估逻辑：
    - TP（True Positive）：预测到了，且到时误差在容忍范围内
    - FP（False Positive）：预测到了，但到时误差超范围 or 实际无震相
    - FN（False Negative）：实际有震相，但未预测到
    - TN（True Negative）：实际无震相，且未预测 → 通常不参与评估
    """

    def __init__(
        self,
        p_tolerance: float = 0.1,   # P波到时误差容忍阈值（秒）
        s_tolerance: float = 0.2,   # S波到时误差容忍阈值（秒）
    ):
        self.p_tolerance = p_tolerance
        self.s_tolerance = s_tolerance

    def compute(self, results: List[PickResult]) -> Dict[str, float]:
        """
        计算所有评估指标

        Args:
            results: 拾取结果列表

        Returns:
            指标字典，包含P波/S波的Precision/Recall/F1/MAE以及比赛得分
        """
        # ===== P波统计 =====
        p_tp = p_fp = p_fn = 0
        p_errors = []  # TP样本的P波误差（秒）

        for r in results:
            has_true_p = r.true_p_time is not None
            has_pred_p = r.pred_p_time is not None

            if has_true_p and has_pred_p:
                err = abs(r.pred_p_time - r.true_p_time)
                if err <= self.p_tolerance:
                    p_tp += 1
                    p_errors.append(err)
                else:
                    # 预测了但误差太大：算FP（误报）+ FN（漏报）
                    p_fp += 1
                    p_fn += 1
            elif has_true_p and not has_pred_p:
                p_fn += 1  # 漏报
            elif not has_true_p and has_pred_p:
                p_fp += 1  # 误报

        # ===== S波统计 =====
        s_tp = s_fp = s_fn = 0
        s_errors = []

        for r in results:
            has_true_s = r.true_s_time is not None
            has_pred_s = r.pred_s_time is not None

            if has_true_s and has_pred_s:
                err = abs(r.pred_s_time - r.true_s_time)
                if err <= self.s_tolerance:
                    s_tp += 1
                    s_errors.append(err)
                else:
                    s_fp += 1
                    s_fn += 1
            elif has_true_s and not has_pred_s:
                s_fn += 1
            elif not has_true_s and has_pred_s:
                s_fp += 1

        # ===== 计算P/R/F1 =====
        def prf1(tp, fp, fn):
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            return precision, recall, f1

        p_prec, p_rec, p_f1 = prf1(p_tp, p_fp, p_fn)
        s_prec, s_rec, s_f1 = prf1(s_tp, s_fp, s_fn)

        # ===== MAE =====
        p_mae = float(np.mean(p_errors)) if p_errors else float("nan")
        s_mae = float(np.mean(s_errors)) if s_errors else float("nan")

        # ===== 比赛得分计算 =====
        contest_score = self._compute_contest_score(results)

        metrics = {
            # P波指标
            "p_precision": p_prec,
            "p_recall": p_rec,
            "p_f1": p_f1,
            "p_mae": p_mae,
            "p_tp": p_tp, "p_fp": p_fp, "p_fn": p_fn,
            # S波指标
            "s_precision": s_prec,
            "s_recall": s_rec,
            "s_f1": s_f1,
            "s_mae": s_mae,
            "s_tp": s_tp, "s_fp": s_fp, "s_fn": s_fn,
            # 综合
            "mean_f1": (p_f1 + s_f1) / 2,
            "contest_score": contest_score,
        }

        return metrics

    def _compute_contest_score(self, results: List[PickResult]) -> float:
        """
        按比赛评分规则计算得分

        规则：
        P波误差≤0.1s → 1分
        P波误差0.1~1.0s → 线性得分 = (1.0-err)/(1.0-0.1)
        P波误差>1.0s → 0分

        S波误差≤0.2s → 1分
        S波误差0.2~2.0s → 线性得分 = (2.0-err)/(2.0-0.2)
        S波误差>2.0s → 0分

        数量惩罚：|预测数-真实数|/真实数 超过5%，每超1%扣0.5分
        """
        total_p_score = 0.0
        total_s_score = 0.0
        n_true_p = sum(1 for r in results if r.true_p_time is not None)
        n_true_s = sum(1 for r in results if r.true_s_time is not None)
        n_pred_p = sum(1 for r in results if r.pred_p_time is not None)
        n_pred_s = sum(1 for r in results if r.pred_s_time is not None)

        for r in results:
            # P波得分
            if r.true_p_time is not None and r.pred_p_time is not None:
                err = abs(r.pred_p_time - r.true_p_time)
                if err <= 0.1:
                    total_p_score += 1.0
                elif err <= 1.0:
                    total_p_score += (1.0 - err) / (1.0 - 0.1)

            # S波得分
            if r.true_s_time is not None and r.pred_s_time is not None:
                err = abs(r.pred_s_time - r.true_s_time)
                if err <= 0.2:
                    total_s_score += 1.0
                elif err <= 2.0:
                    total_s_score += (2.0 - err) / (2.0 - 0.2)

        # 平均得分（归一化到[0,1]）
        avg_p = total_p_score / max(n_true_p, 1)
        avg_s = total_s_score / max(n_true_s, 1)

        # 数量惩罚（P波）
        p_count_ratio = abs(n_pred_p - n_true_p) / max(n_true_p, 1)
        p_count_penalty = max(0.0, (p_count_ratio - 0.05) * 0.5 * 100) if p_count_ratio > 0.05 else 0.0

        # 最终分 = (P得分 + S得分) / 2 * 100 - 数量惩罚
        contest_score = (avg_p + avg_s) / 2 * 100 - p_count_penalty
        return max(0.0, contest_score)

    def print_report(self, metrics: Dict[str, float]):
        """打印格式化的评估报告"""
        logger.info("=" * 60)
        logger.info("           震相拾取评估报告")
        logger.info("=" * 60)
        logger.info(f"P波: Prec={metrics['p_precision']:.3f} | Rec={metrics['p_recall']:.3f} | F1={metrics['p_f1']:.3f} | MAE={metrics['p_mae']:.4f}s")
        logger.info(f"     TP={metrics['p_tp']} | FP={metrics['p_fp']} | FN={metrics['p_fn']}")
        logger.info(f"S波: Prec={metrics['s_precision']:.3f} | Rec={metrics['s_recall']:.3f} | F1={metrics['s_f1']:.3f} | MAE={metrics['s_mae']:.4f}s")
        logger.info(f"     TP={metrics['s_tp']} | FP={metrics['s_fp']} | FN={metrics['s_fn']}")
        logger.info(f"综合: MeanF1={metrics['mean_f1']:.3f} | 比赛估分={metrics['contest_score']:.1f}")
        logger.info("=" * 60)


class ThresholdOptimizer:
    """
    阈值优化器
    通过网格搜索找到最优P波和S波置信度阈值

    目标：最大化F1分数（或比赛估分）
    """

    def __init__(
        self,
        p_range: Tuple[float, float] = (0.3, 0.95),
        s_range: Tuple[float, float] = (0.2, 0.95),
        step: float = 0.05,
        p_tolerance: float = 0.1,
        s_tolerance: float = 0.2,
    ):
        """
        Args:
            p_range: P波阈值搜索范围
            s_range: S波阈值搜索范围
            step: 搜索步长
            p_tolerance: P波到时误差容忍值
            s_tolerance: S波到时误差容忍值
        """
        self.p_thresholds = np.arange(p_range[0], p_range[1] + step, step)
        self.s_thresholds = np.arange(s_range[0], s_range[1] + step, step)
        self.metrics_calc = PhaseMetrics(p_tolerance, s_tolerance)

    def optimize(
        self,
        p_probs_list: List[np.ndarray],
        s_probs_list: List[np.ndarray],
        true_p_times: List[Optional[float]],
        true_s_times: List[Optional[float]],
        event_ids: List[str],
        sampling_rate: int = 100,
        optimize_metric: str = "mean_f1",
    ) -> Dict:
        """
        网格搜索最优阈值

        Args:
            p_probs_list: 各样本P波概率曲线列表
            s_probs_list: 各样本S波概率曲线列表
            true_p_times: 真实P波时间列表
            true_s_times: 真实S波时间列表
            event_ids: 事件ID列表
            sampling_rate: 采样率
            optimize_metric: 优化目标指标

        Returns:
            {'best_p_threshold': ..., 'best_s_threshold': ..., 'best_metrics': ..., 'grid': DataFrame}
        """
        logger.info(
            f"开始阈值网格搜索: {len(self.p_thresholds)}×{len(self.s_thresholds)}"
            f"={len(self.p_thresholds)*len(self.s_thresholds)}组组合"
        )

        from postprocessing.picker import ArrivalPicker

        best_metric_val = -float("inf")
        best_p_thresh = self.p_thresholds[0]
        best_s_thresh = self.s_thresholds[0]
        best_metrics = {}
        grid_records = []

        for p_thr in self.p_thresholds:
            for s_thr in self.s_thresholds:
                picker = ArrivalPicker(p_threshold=p_thr, s_threshold=s_thr)

                pick_results = []
                for i, (p_prob, s_prob) in enumerate(zip(p_probs_list, s_probs_list)):
                    result = picker.pick(p_prob, s_prob, sampling_rate)
                    pick_results.append(PickResult(
                        event_id=event_ids[i],
                        pred_p_time=result["p_time"],
                        pred_s_time=result["s_time"],
                        pred_p_prob=result["p_prob"],
                        pred_s_prob=result["s_prob"],
                        true_p_time=true_p_times[i],
                        true_s_time=true_s_times[i],
                    ))

                metrics = self.metrics_calc.compute(pick_results)
                metric_val = metrics.get(optimize_metric, 0.0)

                grid_records.append({
                    "p_threshold": p_thr,
                    "s_threshold": s_thr,
                    **metrics,
                })

                if metric_val > best_metric_val:
                    best_metric_val = metric_val
                    best_p_thresh = p_thr
                    best_s_thresh = s_thr
                    best_metrics = metrics

        logger.info(
            f"最优阈值: P={best_p_thresh:.2f}, S={best_s_thresh:.2f} "
            f"({optimize_metric}={best_metric_val:.4f})"
        )

        return {
            "best_p_threshold": float(best_p_thresh),
            "best_s_threshold": float(best_s_thresh),
            "best_metrics": best_metrics,
            "grid": pd.DataFrame(grid_records),
        }
