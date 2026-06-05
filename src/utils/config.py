# D:\Github\Mk-project\AI-Picker\src\utils\config.py
"""
配置加载工具模块
统一处理YAML配置文件的加载、合并和验证
"""

import os
import yaml
from loguru import logger
from typing import Dict, Any, Optional
from dotenv import load_dotenv


def load_config(config_path: str, env_path: Optional[str] = None) -> Dict[str, Any]:
    """
    加载YAML配置文件，并用环境变量覆盖部分配置

    加载顺序：
    1. 读取基础YAML配置
    2. 加载.env文件（如果存在）
    3. 使用环境变量覆盖特定字段

    Args:
        config_path: YAML配置文件路径
        env_path: .env文件路径（None时在config所在目录寻找）

    Returns:
        合并后的配置字典

    Raises:
        FileNotFoundError: 配置文件不存在
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    # 加载.env
    if env_path is None:
        env_path = os.path.join(os.path.dirname(config_path), "..", ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
        logger.debug(f"已加载环境变量: {env_path}")

    # 读取YAML
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 用环境变量覆盖（支持路径占位符替换）
    env_overrides = {
        "DITING_DATA_DIR": ("data", "raw_dir"),
        "RANDOM_SEED": ("data", "random_seed"),
        "LOG_LEVEL": ("logging", "level"),
    }

    for env_key, cfg_keys in env_overrides.items():
        env_val = os.environ.get(env_key)
        if env_val is not None:
            # 递归设置嵌套键
            d = cfg
            for k in cfg_keys[:-1]:
                d = d.setdefault(k, {})
            # 类型转换
            orig = d.get(cfg_keys[-1])
            if isinstance(orig, int):
                env_val = int(env_val)
            elif isinstance(orig, float):
                env_val = float(env_val)
            d[cfg_keys[-1]] = env_val
            logger.debug(f"环境变量覆盖: {env_key} → cfg.{'.'.join(cfg_keys)} = {env_val}")

    logger.info(f"配置加载完成: {config_path}")
    return cfg


def save_config(cfg: Dict[str, Any], save_path: str):
    """
    保存配置到YAML文件（保存实验配置供复现）

    Args:
        cfg: 配置字典
        save_path: 输出路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    logger.info(f"配置已保存: {save_path}")
