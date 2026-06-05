# D:\Github\Mk-project\AI-Picker\src\data\splitter.py
"""
数据集划分模块
按地震事件划分训练/验证/测试集，确保同一地震的不同台站记录不跨集

划分原则：
- 按事件ID哈希划分，保证可复现
- 训练70% / 验证15% / 测试15%
- 同一地震事件的所有台站记录分在同一子集（防止数据泄露）
"""

import os
import json
import hashlib
import h5py
import numpy as np
import pandas as pd
from loguru import logger
from typing import Dict, List, Tuple, Optional


class DataSplitter:
    """
    地震数据集划分器

    支持两种模式：
    1. 从HDF5文件扫描并划分（适合谛听数据集）
    2. 从CSV索引文件划分
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ):
        """
        Args:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_seed: 随机种子（保证可复现）
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "三个比例之和必须等于1.0"
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        logger.info(
            f"DataSplitter初始化: train={train_ratio:.0%}, "
            f"val={val_ratio:.0%}, test={test_ratio:.0%}, seed={random_seed}"
        )

    def _hash_to_split(self, event_id: str) -> str:
        """
        使用事件ID的MD5哈希值确定分组
        确保同一事件ID始终映射到同一分组（可复现）

        Args:
            event_id: 事件唯一标识符

        Returns:
            "train" | "val" | "test"
        """
        # 加入种子值使不同seed产生不同划分
        hash_input = f"{self.random_seed}_{event_id}"
        digest = hashlib.md5(hash_input.encode()).hexdigest()
        # 取前8位十六进制转为[0,1)的浮点数
        ratio = int(digest[:8], 16) / 0xFFFFFFFF

        if ratio < self.train_ratio:
            return "train"
        elif ratio < self.train_ratio + self.val_ratio:
            return "val"
        else:
            return "test"

    def split_from_hdf5(
        self,
        hdf5_path: str,
        output_dir: str,
        max_samples: Optional[int] = None,
    ) -> Dict[str, List[str]]:
        """
        从谛听HDF5文件中读取所有事件ID，按哈希划分

        Args:
            hdf5_path: HDF5文件路径
            output_dir: 划分结果保存目录
            max_samples: 最大样本数（调试时用小子集）

        Returns:
            {'train': [...], 'val': [...], 'test': [...]}
        """
        logger.info(f"开始扫描HDF5文件: {hdf5_path}")

        splits = {"train": [], "val": [], "test": []}

        with h5py.File(hdf5_path, "r") as f:
            data_grp = f.get("data", f)  # 兼容不同HDF5结构
            all_keys = list(data_grp.keys())

        if max_samples is not None:
            # 固定种子随机采样子集
            rng = np.random.default_rng(self.random_seed)
            all_keys = rng.choice(all_keys, size=min(max_samples, len(all_keys)), replace=False).tolist()

        logger.info(f"共发现 {len(all_keys)} 条记录，开始按事件ID划分...")

        for key in all_keys:
            split_name = self._hash_to_split(key)
            splits[split_name].append(key)

        # 统计并打印分布
        for name, ids in splits.items():
            logger.info(f"  {name}: {len(ids):,} 条 ({len(ids)/len(all_keys):.1%})")

        # 保存划分结果到JSON文件
        os.makedirs(output_dir, exist_ok=True)
        for name, ids in splits.items():
            out_path = os.path.join(output_dir, f"{name}_ids.json")
            with open(out_path, "w") as f:
                json.dump(ids, f, indent=2)
            logger.info(f"  已保存: {out_path}")

        return splits

    def split_from_csv(
        self,
        csv_path: str,
        id_column: str = "event_id",
        output_dir: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """
        从CSV索引文件划分数据集

        Args:
            csv_path: CSV文件路径
            id_column: 事件ID所在列名
            output_dir: 输出目录（可选）

        Returns:
            {'train': [...], 'val': [...], 'test': [...]}
        """
        df = pd.read_csv(csv_path)
        all_ids = df[id_column].tolist()
        splits = {"train": [], "val": [], "test": []}

        for eid in all_ids:
            splits[self._hash_to_split(str(eid))].append(eid)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            for name, ids in splits.items():
                out_path = os.path.join(output_dir, f"{name}_ids.json")
                with open(out_path, "w") as f:
                    json.dump(ids, f, indent=2)

        return splits

    @staticmethod
    def load_split(splits_dir: str, split_name: str) -> List[str]:
        """
        从磁盘加载已保存的划分结果

        Args:
            splits_dir: 划分文件目录
            split_name: "train" | "val" | "test"

        Returns:
            事件ID列表
        """
        path = os.path.join(splits_dir, f"{split_name}_ids.json")
        with open(path, "r") as f:
            ids = json.load(f)
        logger.info(f"加载 {split_name} 集: {len(ids):,} 条")
        return ids

    def split_from_metadata_csv(
        self,
        csv_path: str,
        trace_name_column: str = "trace_name",
        split_column: str = "split",
        output_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> Dict[str, List[str]]:
        """
        从 SeisBench 格式的 metadata.csv 读取已有划分（不重新哈希）

        Iquique 等 SeisBench 数据集的 metadata.csv 已包含 split 列
        （值为 train / dev / test），直接读取并保存为 JSON。

        Args:
            csv_path: metadata.csv 路径
            trace_name_column: 波形标识列名（如 "trace_name"）
            split_column: 划分列名（如 "split"）
            output_dir: 输出目录（可选）
            max_samples: 最大样本数限制（调试用）

        Returns:
            {'train': [...], 'val': [...], 'test': [...]}
        """
        df = pd.read_csv(csv_path)
        logger.info(f"metadata 总行数: {len(df):,}")
        logger.info(f"split 分布: {df[split_column].value_counts().to_dict()}")

        if max_samples is not None and max_samples < len(df):
            rng = np.random.default_rng(self.random_seed)
            df = df.iloc[rng.choice(len(df), size=max_samples, replace=False)]
            logger.info(f"  采样 {max_samples} 条用于调试")

        splits = {"train": [], "val": [], "test": []}

        # dev → val 映射
        for _, row in df.iterrows():
            split_val = row[split_column]
            if split_val == "dev":
                split_val = "val"
            if split_val not in splits:
                continue  # 跳过未知值
            splits[split_val].append(row[trace_name_column])

        for name, ids in splits.items():
            logger.info(f"  {name}: {len(ids):,} 条 ({len(ids) / len(df):.1%})")

        # 保存
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            for name, ids in splits.items():
                out_path = os.path.join(output_dir, f"{name}_ids.json")
                with open(out_path, "w") as fo:
                    json.dump(ids, fo, indent=2)
                logger.info(f"  已保存: {out_path}")

        return splits

    @staticmethod
    def get_split_stats(splits_dir: str) -> pd.DataFrame:
        """
        统计各子集样本数量，生成汇总表

        Args:
            splits_dir: 划分文件目录

        Returns:
            DataFrame with columns [split, count, ratio]
        """
        records = []
        total = 0
        counts = {}
        for name in ["train", "val", "test"]:
            path = os.path.join(splits_dir, f"{name}_ids.json")
            if os.path.exists(path):
                with open(path) as f:
                    n = len(json.load(f))
                counts[name] = n
                total += n

        for name, n in counts.items():
            records.append({"split": name, "count": n, "ratio": n / total if total > 0 else 0})

        return pd.DataFrame(records)
