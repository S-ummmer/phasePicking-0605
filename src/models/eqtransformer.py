# D:\Github\Mk-project\AI-Picker\src\models\eqtransformer.py
"""
EQTransformer 模型实现
基于Transformer的地震震相拾取与地震事件检测网络

网络结构：
  输入 → ResNet编码器 → BiLSTM序列建模 → 多头注意力 → 三个并行解码器头:
    - Detector head（地震检测）
    - P-picker head（P波到时）
    - S-picker head（S波到时）

参考论文：
  Mousavi et al. (2020). "Earthquake transformer—an attentive deep-learning model 
  for simultaneous earthquake detection and phase picking"
  Nature Communications.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from typing import Dict, Tuple, Optional


class ResidualBlock1D(nn.Module):
    """
    1D残差卷积块（ResNet风格）
    通过残差连接解决深层网络梯度消失问题
    结构：Conv → BN → ReLU → Conv → BN → (+input) → ReLU
    """
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual, inplace=True)


class ConvBNReLU(nn.Module):
    """基础卷积块：Conv1d + BN + ReLU"""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeqSelfAttention(nn.Module):
    """
    多头自注意力机制
    允许模型在整个时间序列中捕获长距离依赖

    原理：Query、Key、Value矩阵计算注意力权重，加权聚合特征
    """
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,  # (batch, seq, dim)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, time) 注意是CNN格式

        Returns:
            (batch, channels, time)
        """
        # CNN格式 → Attention格式: (batch, time, channels)
        x_t = x.transpose(1, 2)
        attn_out, _ = self.attn(x_t, x_t, x_t)
        # 残差 + LayerNorm
        out = self.norm(x_t + attn_out)
        # 恢复CNN格式
        return out.transpose(1, 2)


class DecoderHead(nn.Module):
    """
    EQTransformer解码器头（P波/S波/检测 各一个）
    结构：BiLSTM → 自注意力 → Conv → Sigmoid输出

    每个头单独学习特定震相的时序模式
    """
    def __init__(self, in_channels: int, lstm_hidden: int = 16, dropout: float = 0.1):
        super().__init__()
        # 双向LSTM捕获时序上下文
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        lstm_out_dim = lstm_hidden * 2  # 双向LSTM输出维度加倍

        # 自注意力
        self.attn = SeqSelfAttention(lstm_out_dim, num_heads=4, dropout=dropout)

        # 输出卷积（逐点，1×1等效）
        self.output_conv = nn.Sequential(
            nn.Conv1d(lstm_out_dim, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 1, kernel_size=1),
            nn.Sigmoid(),  # 输出0-1的概率
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, time)

        Returns:
            概率序列 (batch, 1, time)
        """
        # LSTM需要(batch, time, channels)格式
        x_t = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x_t)  # (batch, time, lstm_hidden*2)
        lstm_out = self.dropout(lstm_out)
        # 自注意力
        lstm_out = lstm_out.transpose(1, 2)  # 恢复CNN格式
        att_out = self.attn(lstm_out)
        # 输出概率
        return self.output_conv(att_out)


class EQTransformer(nn.Module):
    """
    EQTransformer：基于Transformer的地震震相拾取模型

    三个输出头：
    - detector: 地震事件检测概率 (batch, 1, T)
    - p_picker: P波到时概率曲线 (batch, 1, T)
    - s_picker: S波到时概率曲线 (batch, 1, T)

    Args:
        in_channels (int): 输入通道数（默认3，三分量）
        in_samples (int): 输入时间点数（默认3000）
        res_cnn_n (int): ResNet CNN块数量（默认7）
        lstm_blocks (int): 主LSTM层数（默认3）
        drop_rate (float): Dropout比率（默认0.1）
    """

    def __init__(
        self,
        in_channels: int = 3,
        in_samples: int = 3000,
        res_cnn_n: int = 7,
        lstm_blocks: int = 3,
        drop_rate: float = 0.1,
    ):
        super().__init__()

        # ===== 编码器：多尺度卷积特征提取 =====
        # 第一层：宽感受野卷积（捕获长距离波形模式）
        self.stem = ConvBNReLU(in_channels, 8, kernel_size=11)

        # 下采样编码器（逐步增加通道，减少时间分辨率）
        encoder_channels = [8, 16, 16, 32, 32, 64, 64]
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = 8
        for out_ch in encoder_channels:
            self.encoders.append(ConvBNReLU(in_ch, out_ch, kernel_size=7))
            self.pools.append(nn.MaxPool1d(2))
            in_ch = out_ch

        # ===== ResNet残差块（深层特征精炼）=====
        self.res_blocks = nn.Sequential(
            *[ResidualBlock1D(64, kernel_size=3, dropout=drop_rate) for _ in range(res_cnn_n)]
        )

        # ===== 上采样解码器（恢复时间分辨率）=====
        decoder_channels = [64, 32, 32, 16, 16, 8, 8]
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        in_ch = 64
        for out_ch in decoder_channels:
            self.upsamples.append(nn.Upsample(scale_factor=2, mode="linear", align_corners=False))
            self.decoders.append(ConvBNReLU(in_ch, out_ch, kernel_size=7))
            in_ch = out_ch

        # ===== 主干BiLSTM（全局时序建模）=====
        self.main_lstm = nn.LSTM(
            input_size=8,
            hidden_size=32,
            num_layers=lstm_blocks,
            batch_first=True,
            bidirectional=True,
            dropout=drop_rate if lstm_blocks > 1 else 0.0,
        )
        self.lstm_norm = nn.LayerNorm(64)  # 32*2=64

        # ===== 全局自注意力 =====
        self.global_attn = SeqSelfAttention(64, num_heads=8, dropout=drop_rate)

        # ===== 三个任务头 =====
        self.detector = DecoderHead(64, lstm_hidden=16, dropout=drop_rate)
        self.p_picker = DecoderHead(64, lstm_hidden=16, dropout=drop_rate)
        self.s_picker = DecoderHead(64, lstm_hidden=16, dropout=drop_rate)

        self._init_weights()
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"EQTransformer初始化完成，参数量: {total_params:,}")

    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入波形 (batch, 3, 3000)

        Returns:
            dict:
                'detect': 地震检测概率 (batch, 1, T)
                'p_prob': P波概率曲线 (batch, 1, T)
                's_prob': S波概率曲线 (batch, 1, T)
        """
        # 主干特征提取
        out = self.stem(x)
        for enc, pool in zip(self.encoders, self.pools):
            out = pool(enc(out))

        # ResNet深层特征
        out = self.res_blocks(out)

        # 上采样恢复分辨率
        for up, dec in zip(self.upsamples, self.decoders):
            out = dec(up(out))

        # 恢复到原始时间长度（因为多次MaxPool2可能差1）
        if out.shape[-1] != x.shape[-1]:
            out = F.interpolate(out, size=x.shape[-1], mode="linear", align_corners=False)

        # BiLSTM全局时序建模
        out_t = out.transpose(1, 2)  # (B, T, C)
        lstm_out, _ = self.main_lstm(out_t)
        lstm_out = self.lstm_norm(lstm_out)
        out = lstm_out.transpose(1, 2)  # (B, C, T)

        # 全局注意力
        out = self.global_attn(out)

        # 三头输出
        detect = self.detector(out)
        p_prob = self.p_picker(out)
        s_prob = self.s_picker(out)

        return {
            "detect": detect,
            "p_prob": p_prob,
            "s_prob": s_prob,
        }

    def predict_arrivals(
        self,
        x: torch.Tensor,
        p_threshold: float = 0.7,
        s_threshold: float = 0.6,
        detect_threshold: float = 0.5,
    ) -> list:
        """
        推理接口：返回P/S波到时预测

        Args:
            x: 输入波形 (batch, 3, 3000) 或 (3, 3000)
            p_threshold: P波阈值
            s_threshold: S波阈值
            detect_threshold: 地震检测阈值

        Returns:
            list of dict: [{'p_idx', 'p_prob', 's_idx', 's_prob', 'detected'}, ...]
        """
        was_single = x.dim() == 2
        if was_single:
            x = x.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            output = self.forward(x)

        results = []
        for b in range(x.shape[0]):
            detect_prob = output["detect"][b, 0].cpu().numpy()
            p_prob = output["p_prob"][b, 0].cpu().numpy()
            s_prob = output["s_prob"][b, 0].cpu().numpy()

            detected = float(detect_prob.max()) >= detect_threshold
            p_idx = int(p_prob.argmax()) if detected and p_prob.max() >= p_threshold else None
            s_idx = int(s_prob.argmax()) if detected and s_prob.max() >= s_threshold else None

            results.append({
                "p_idx": p_idx,
                "p_prob": float(p_prob.max()),
                "s_idx": s_idx,
                "s_prob": float(s_prob.max()),
                "detected": detected,
            })

        return results[0] if was_single else results
