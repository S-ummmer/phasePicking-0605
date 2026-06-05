# D:\Github\Mk-project\AI-Picker\src\utils\logger.py
"""
日志配置模块
使用loguru配置统一的日志格式，支持控制台彩色输出和文件轮转
"""

import os
import sys
from loguru import logger
from typing import Optional


def setup_logger(
    log_dir: str = "logs",
    log_level: str = "INFO",
    log_filename: str = "train.log",
    rotation: str = "10 MB",
    retention: str = "30 days",
) -> None:
    """
    初始化loguru日志系统

    配置：
    - 控制台：彩色格式，带时间戳和级别
    - 文件：详细格式（含文件名行号），自动轮转

    Args:
        log_dir: 日志文件保存目录
        log_level: 日志级别 DEBUG|INFO|WARNING|ERROR
        log_filename: 日志文件名
        rotation: 文件轮转大小或时间
        retention: 日志保留时长
    """
    # 移除默认的handler
    logger.remove()

    # 控制台处理器（彩色简洁格式）
    logger.add(
        sys.stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # 文件处理器（详细格式，带轮转）
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)
    logger.add(
        log_path,
        level=log_level,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} - {message}"
        ),
        rotation=rotation,
        retention=retention,
        encoding="utf-8",
        enqueue=True,  # 异步写入，不阻塞训练
    )

    logger.info(f"日志系统初始化完成 → 文件: {log_path}")
