# D:\Github\Mk-project\AI-Picker\src\data\__init__.py
# 数据处理模块入口
# 注意：dataset.py 依赖 torch，采用懒加载避免无 torch 环境时整包失败

from .preprocessor import WaveformPreprocessor
from .splitter import DataSplitter

def _load_dataset_classes():
    """懒加载依赖 torch 的 Dataset 类"""
    from .dataset import SeismicDataset, DiTingDataset, MockDataset
    from .iquique_adapter import IquiqueDataset
    return SeismicDataset, DiTingDataset, MockDataset, IquiqueDataset

__all__ = [
    "WaveformPreprocessor",
    "DataSplitter",
    "SeismicDataset",
    "DiTingDataset",
    "MockDataset",
    "IquiqueDataset",
]

# 兼容直接 from src.data import SeismicDataset 的用法（非 torch 环境会延迟到使用时才报错）
try:
    from .dataset import SeismicDataset, DiTingDataset, MockDataset
    from .iquique_adapter import IquiqueDataset
except ImportError:
    pass  # torch 未安装时跳过，仅预处理/划分功能可用

