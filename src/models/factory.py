# D:\Github\Mk-project\AI-Picker\src\models\factory.py
"""
模型工厂模块
根据配置文件动态创建PhaseNet或EQTransformer模型实例
统一模型加载/保存接口
"""

import os
import torch
import torch.nn as nn
from loguru import logger
from typing import Optional, Union

from .phasenet import PhaseNet
from .eqtransformer import EQTransformer


def build_model(cfg: dict) -> nn.Module:
    """
    根据配置字典构建模型

    Args:
        cfg: 模型配置字典，需包含 cfg['model']['name']
             支持 'phasenet' | 'eqtransformer'

    Returns:
        nn.Module 模型实例

    Raises:
        ValueError: 不支持的模型名称
    """
    model_name = cfg["model"]["name"].lower()

    if model_name == "phasenet":
        pn_cfg = cfg["model"].get("phasenet", {})
        model = PhaseNet(
            in_channels=pn_cfg.get("in_channels", 3),
            filters=pn_cfg.get("filters", [8, 16, 16, 32, 32, 64, 64]),
            kernel_size=pn_cfg.get("kernel_size", 7),
            dropout=pn_cfg.get("dropout", 0.1),
        )
        logger.info("模型构建完成: PhaseNet")

    elif model_name == "eqtransformer":
        eq_cfg = cfg["model"].get("eqtransformer", {})
        model = EQTransformer(
            in_channels=eq_cfg.get("in_channels", 3),
            in_samples=eq_cfg.get("in_samples", 3000),
            res_cnn_n=eq_cfg.get("res_cnn_n", 7),
            lstm_blocks=eq_cfg.get("lstm_blocks", 3),
            drop_rate=eq_cfg.get("drop_rate", 0.1),
        )
        logger.info("模型构建完成: EQTransformer")

    else:
        raise ValueError(
            f"不支持的模型: {model_name}，可选: phasenet | eqtransformer"
        )

    return model


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    checkpoint_dir: str,
    filename: Optional[str] = None,
    extra_info: Optional[dict] = None,
) -> str:
    """
    保存模型检查点

    Args:
        model: 模型实例
        optimizer: 优化器
        epoch: 当前训练轮次
        val_loss: 验证损失
        checkpoint_dir: 保存目录
        filename: 文件名（None时自动生成）
        extra_info: 额外保存信息

    Returns:
        保存路径
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    if filename is None:
        filename = f"checkpoint_epoch{epoch:03d}_loss{val_loss:.4f}.pt"

    save_path = os.path.join(checkpoint_dir, filename)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "model_class": model.__class__.__name__,
    }
    if extra_info:
        checkpoint.update(extra_info)

    torch.save(checkpoint, save_path)
    logger.info(f"检查点已保存: {save_path}")
    return save_path


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> dict:
    """
    加载检查点权重到模型

    Args:
        model: 目标模型（将被加载权重）
        checkpoint_path: 检查点文件路径
        optimizer: 优化器（如需恢复训练状态则传入）
        device: 目标设备

    Returns:
        检查点信息字典（含epoch、val_loss等）
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(
        f"已加载检查点: {checkpoint_path} "
        f"(epoch={checkpoint.get('epoch', 'N/A')}, "
        f"val_loss={checkpoint.get('val_loss', 'N/A'):.4f})"
    )

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("已恢复优化器状态")

    return checkpoint


def get_device(device_str: str = "auto") -> torch.device:
    """
    解析设备字符串，返回torch.device

    Args:
        device_str: "auto" | "cpu" | "cuda" | "cuda:0" | "cuda:1"

    Returns:
        torch.device
    """
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    logger.info(f"使用设备: {device}")
    if device.type == "cuda":
        logger.info(f"  GPU: {torch.cuda.get_device_name(device)}")
        logger.info(f"  显存: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")

    return device
