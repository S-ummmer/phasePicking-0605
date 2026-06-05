# D:\Github\Mk-project\AI-Picker\src\models\phasenet.py
"""
PhaseNet 模型实现
基于U-Net架构的地震震相拾取网络

网络结构：
  输入 (3×3000) → 下采样编码器(7层Conv) → 上采样解码器(7层DeConv) → 输出 (3×3000)
  输出为每个时间点属于[P波, S波, 噪声]的概率

参考论文：
  Zhu & Beroza (2019). "PhaseNet: A Deep-Neural-Network-Based Seismic Arrival-Time Picking Method"
  Geophysical Journal International.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from typing import List, Optional


class ConvBlock(nn.Module):
    """
    基础卷积块：Conv1d → BatchNorm → ReLU
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, padding: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class DownBlock(nn.Module):
    """
    编码器下采样块：ConvBlock → MaxPool(2)
    输出时间维度减半
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.pool = nn.MaxPool1d(2, stride=2)

    def forward(self, x: torch.Tensor):
        feat = self.conv(x)    # 保存skip connection
        down = self.pool(feat)
        return down, feat      # 下采样后 + 原始特征（用于skip）


class UpBlock(nn.Module):
    """
    解码器上采样块：ConvTranspose1d → Concat(skip) → ConvBlock
    通过跳跃连接融合编码器特征
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=2, stride=2)
        # 拼接skip后通道数翻倍，再压缩回out_ch
        self.conv = ConvBlock(out_ch * 2, out_ch, kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # 处理序列长度不对齐（池化可能导致奇偶差1）
        if x.shape[-1] != skip.shape[-1]:
            x = F.pad(x, (0, skip.shape[-1] - x.shape[-1]))
        x = torch.cat([x, skip], dim=1)  # 通道维度拼接
        return self.conv(x)


class PhaseNet(nn.Module):
    """
    PhaseNet: U-Net结构的地震震相拾取网络

    网络特点：
    - U-Net跳跃连接保留高分辨率时域特征
    - 输出3通道概率图（P/S/噪声）
    - Softmax保证各时间点概率和为1

    Args:
        in_channels (int): 输入通道数，默认3（三分量）
        filters (List[int]): 各层通道数，默认[8,16,16,32,32,64,64]
        kernel_size (int): 卷积核大小，默认7
        dropout (float): Dropout比率，默认0.1
    """

    def __init__(
        self,
        in_channels: int = 3,
        filters: Optional[List[int]] = None,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()

        if filters is None:
            filters = [8, 16, 16, 32, 32, 64, 64]

        self.in_channels = in_channels
        self.filters = filters
        n = len(filters)  # 编码器层数

        # ===== 编码器（下采样路径）=====
        self.down_blocks = nn.ModuleList()
        in_ch = in_channels
        for out_ch in filters:
            self.down_blocks.append(DownBlock(in_ch, out_ch, kernel_size))
            in_ch = out_ch

        # ===== 瓶颈层（最深特征）=====
        self.bottleneck = ConvBlock(filters[-1], filters[-1], kernel_size, kernel_size // 2)
        self.dropout = nn.Dropout(dropout)

        # ===== 解码器（上采样路径）=====
        self.up_blocks = nn.ModuleList()
        rev_filters = list(reversed(filters))
        for i, out_ch in enumerate(rev_filters):
            in_ch = rev_filters[i - 1] if i > 0 else filters[-1]
            self.up_blocks.append(UpBlock(in_ch, out_ch, kernel_size))

        # ===== 输出层 =====
        # 1×1卷积映射到3个类别（P波/S波/噪声）
        self.output_conv = nn.Conv1d(filters[0], 3, kernel_size=1)

        self._init_weights()
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"PhaseNet初始化完成，参数量: {total_params:,}")

    def _init_weights(self):
        """He初始化卷积权重，有利于ReLU网络训练"""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入波形，shape (batch, 3, 3000)

        Returns:
            每个时间点的相位概率，shape (batch, 3, 3000)
            通道0=P波概率, 通道1=S波概率, 通道2=噪声概率
            各时间点三通道之和为1（经过softmax）
        """
        # 编码器路径，保存skip features
        skip_features = []
        out = x
        for down_block in self.down_blocks:
            out, feat = down_block(out)
            skip_features.append(feat)

        # 瓶颈层
        out = self.bottleneck(out)
        out = self.dropout(out)

        # 解码器路径，逆序使用skip features
        for i, up_block in enumerate(self.up_blocks):
            skip = skip_features[-(i + 1)]
            out = up_block(out, skip)

        # 输出层：1×1卷积 + Softmax
        out = self.output_conv(out)
        out = torch.softmax(out, dim=1)  # 在通道维度做softmax

        return out

    def predict_arrivals(
        self,
        x: torch.Tensor,
        p_threshold: float = 0.7,
        s_threshold: float = 0.6,
    ) -> list:
        """
        推理时直接返回P/S波到时预测结果

        Args:
            x: 输入波形 (batch, 3, 3000) 或 (3, 3000)
            p_threshold: P波置信度阈值
            s_threshold: S波置信度阈值

        Returns:
            list of dict: [{'p_idx': int/None, 'p_prob': float, 's_idx': int/None, 's_prob': float}, ...]
        """
        was_single = x.dim() == 2
        if was_single:
            x = x.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            probs = self.forward(x)  # (batch, 3, 3000)

        results = []
        for b in range(probs.shape[0]):
            p_prob = probs[b, 0].cpu().numpy()
            s_prob = probs[b, 1].cpu().numpy()

            # 取概率最大的时间点
            p_idx = int(p_prob.argmax()) if p_prob.max() >= p_threshold else None
            s_idx = int(s_prob.argmax()) if s_prob.max() >= s_threshold else None

            results.append({
                "p_idx": p_idx,
                "p_prob": float(p_prob.max()),
                "s_idx": s_idx,
                "s_prob": float(s_prob.max()),
            })

        return results[0] if was_single else results
