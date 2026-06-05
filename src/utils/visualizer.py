# D:\Github\Mk-project\AI-Picker\src\utils\visualizer.py
"""
可视化工具模块
提供地震波形和训练过程的可视化函数

主要功能：
1. plot_waveform_with_picks: 绘制三分量波形及P/S波拾取结果
2. plot_training_curve: 绘制训练/验证损失曲线
3. plot_probability_curve: 绘制模型输出的概率曲线
4. plot_confusion_heatmap: 绘制阈值网格搜索热力图
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无GUI环境使用非交互后端
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional, Dict, List
from loguru import logger

# 设置中文字体（优先使用系统中文字体）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_waveform_with_picks(
    waveform: np.ndarray,
    p_prob: Optional[np.ndarray] = None,
    s_prob: Optional[np.ndarray] = None,
    true_p_idx: Optional[int] = None,
    true_s_idx: Optional[int] = None,
    pred_p_idx: Optional[int] = None,
    pred_s_idx: Optional[int] = None,
    sampling_rate: int = 100,
    title: str = "",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    绘制三分量波形 + 模型概率输出 + 震相到时标注

    布局：
      Row1-3: 垂直/南北/东西三分量波形（标注真实/预测到时）
      Row4:   P波概率曲线
      Row5:   S波概率曲线

    Args:
        waveform: shape (3, T) 三分量波形
        p_prob: P波概率曲线 (T,)
        s_prob: S波概率曲线 (T,)
        true_p_idx: 真实P波采样点索引（红色虚线）
        true_s_idx: 真实S波采样点索引（蓝色虚线）
        pred_p_idx: 预测P波采样点索引（红色实线）
        pred_s_idx: 预测S波采样点索引（蓝色实线）
        sampling_rate: 采样率
        title: 图标题
        save_path: 保存路径（None时不保存）

    Returns:
        matplotlib Figure对象
    """
    T = waveform.shape[1]
    t = np.arange(T) / sampling_rate  # 时间轴（秒）

    n_rows = 3 + (1 if p_prob is not None else 0) + (1 if s_prob is not None else 0)
    fig = plt.figure(figsize=(14, 2.5 * n_rows))
    gs = gridspec.GridSpec(n_rows, 1, hspace=0.4)

    channel_names = ["垂直分量 (Z)", "南北分量 (N)", "东西分量 (E)"]
    colors = ["#2c7bb6", "#1a9641", "#d7191c"]

    # 绘制三分量波形
    for i, (name, color) in enumerate(zip(channel_names, colors)):
        ax = fig.add_subplot(gs[i])
        ax.plot(t, waveform[i], color=color, linewidth=0.6, alpha=0.9)
        ax.set_ylabel(name, fontsize=9)
        ax.set_xlim([t[0], t[-1]])

        # 标注真实到时（虚线）
        if true_p_idx is not None:
            ax.axvline(true_p_idx / sampling_rate, color="red", linestyle="--",
                       linewidth=1.5, alpha=0.8, label="真实P" if i == 0 else "")
        if true_s_idx is not None:
            ax.axvline(true_s_idx / sampling_rate, color="blue", linestyle="--",
                       linewidth=1.5, alpha=0.8, label="真实S" if i == 0 else "")
        # 标注预测到时（实线）
        if pred_p_idx is not None:
            ax.axvline(pred_p_idx / sampling_rate, color="red", linestyle="-",
                       linewidth=1.5, alpha=0.7, label="预测P" if i == 0 else "")
        if pred_s_idx is not None:
            ax.axvline(pred_s_idx / sampling_rate, color="blue", linestyle="-",
                       linewidth=1.5, alpha=0.7, label="预测S" if i == 0 else "")

        if i == 0 and title:
            ax.set_title(title, fontsize=11, pad=4)
        if i == 0 and any([true_p_idx, true_s_idx, pred_p_idx, pred_s_idx]):
            ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

    row_offset = 3

    # P波概率曲线
    if p_prob is not None:
        ax = fig.add_subplot(gs[row_offset])
        ax.plot(t, p_prob, color="red", linewidth=0.8)
        ax.fill_between(t, 0, p_prob, alpha=0.3, color="red")
        ax.set_ylabel("P波概率", fontsize=9)
        ax.set_ylim([0, 1.05])
        ax.set_xlim([t[0], t[-1]])
        if pred_p_idx is not None:
            ax.axvline(pred_p_idx / sampling_rate, color="red", linestyle="-", linewidth=1.5)
        row_offset += 1

    # S波概率曲线
    if s_prob is not None:
        ax = fig.add_subplot(gs[row_offset])
        ax.plot(t, s_prob, color="blue", linewidth=0.8)
        ax.fill_between(t, 0, s_prob, alpha=0.3, color="blue")
        ax.set_ylabel("S波概率", fontsize=9)
        ax.set_ylim([0, 1.05])
        ax.set_xlim([t[0], t[-1]])
        if pred_s_idx is not None:
            ax.axvline(pred_s_idx / sampling_rate, color="blue", linestyle="-", linewidth=1.5)

    # 共享X轴标签
    fig.text(0.5, 0.02, "时间 (秒)", ha="center", fontsize=10)

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        logger.debug(f"波形图已保存: {save_path}")

    plt.close(fig)
    return fig


def plot_training_curve(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
    title: str = "训练损失曲线",
) -> plt.Figure:
    """
    绘制训练和验证损失曲线

    Args:
        train_losses: 每个epoch的训练损失列表
        val_losses: 每个epoch的验证损失列表
        save_path: 保存路径
        title: 图标题

    Returns:
        Figure对象
    """
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.plot(epochs, train_losses, "b-o", markersize=3, linewidth=1.5, label="训练损失", alpha=0.8)
    ax.plot(epochs, val_losses, "r-o", markersize=3, linewidth=1.5, label="验证损失", alpha=0.8)

    # 标注最低验证损失
    best_epoch = int(np.argmin(val_losses)) + 1
    best_loss = min(val_losses)
    ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.annotate(
        f"最优: epoch={best_epoch}\nloss={best_loss:.4f}",
        xy=(best_epoch, best_loss),
        xytext=(best_epoch + 2, best_loss * 1.1),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="gray"),
    )

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        logger.debug(f"训练曲线已保存: {save_path}")

    plt.close(fig)
    return fig


def plot_confusion_heatmap(
    grid_df,
    metric: str = "mean_f1",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    绘制阈值网格搜索结果热力图

    Args:
        grid_df: ThresholdOptimizer返回的grid DataFrame
        metric: 绘制的指标列名
        save_path: 保存路径

    Returns:
        Figure对象
    """
    import pandas as pd

    pivot = grid_df.pivot(index="p_threshold", columns="s_threshold", values=metric)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                   vmin=pivot.values.min(), vmax=pivot.values.max())
    plt.colorbar(im, ax=ax, label=metric)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.2f}" for v in pivot.columns], rotation=45, fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{v:.2f}" for v in pivot.index], fontsize=7)
    ax.set_xlabel("S波阈值", fontsize=11)
    ax.set_ylabel("P波阈值", fontsize=11)
    ax.set_title(f"阈值搜索热力图 ({metric})", fontsize=12)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return fig
