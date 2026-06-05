# D:\Github\Mk-project\AI-Picker\src\training\loss.py
"""
损失函数模块
针对地震震相拾取任务的自定义损失函数

核心思路：
- 震相标注位置是稀疏的（只有少数时间点），类别极度不平衡
- 使用二元交叉熵(BCE) + Focal Loss缓解正负样本不均衡
- PhaseNet使用KL散度（因为输出是概率分布）
- EQTransformer三个头分别计算BCE损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


class PhaseNetLoss(nn.Module):
    """
    PhaseNet专用损失函数

    使用交叉熵损失（CE Loss）计算预测概率分布与软标签之间的差异
    相比MSE，CE更适合概率输出且对错误预测惩罚更强

    Loss = -sum(label * log(pred + eps))  (逐元素，然后求平均)
    """

    def __init__(self, eps: float = 1e-7):
        """
        Args:
            eps: 防止log(0)的小值
        """
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算损失

        Args:
            pred: 模型输出概率，shape (batch, 3, T)，值域[0,1]，各时间点通道和=1
            target: 软标签，shape (batch, 3, T)，值域[0,1]，各时间点通道和=1

        Returns:
            标量损失值
        """
        # 交叉熵：-sum(target * log(pred))
        loss = -torch.sum(target * torch.log(pred + self.eps), dim=1)  # (batch, T)
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss：解决正负样本极度不平衡问题
    对容易分类的样本降低权重，让模型专注于难分类的震相位置

    FL(p) = -alpha * (1-p)^gamma * log(p)

    其中：
    - gamma=2：对置信度高的样本降低权重（减少背景噪声的主导作用）
    - alpha：正样本权重（通常设为0.25-0.5）
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: 预测概率 (batch, 1, T)，值域[0,1]
            target: 二值标签 (batch, 1, T)，0或1

        Returns:
            标量Focal Loss
        """
        bce = F.binary_cross_entropy(pred, target, reduction="none")
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


class EQTransformerLoss(nn.Module):
    """
    EQTransformer三头损失函数
    三个任务头各自计算损失，加权求和

    总损失 = w_detect * L_detect + w_p * L_p + w_s * L_s

    权重设计：P/S拾取权重高于检测，因为比赛评分以到时精度为主
    """

    def __init__(
        self,
        w_detect: float = 0.2,
        w_p: float = 0.4,
        w_s: float = 0.4,
        use_focal: bool = True,
        focal_gamma: float = 2.0,
    ):
        """
        Args:
            w_detect: 检测头损失权重
            w_p: P波头损失权重
            w_s: S波头损失权重
            use_focal: 是否使用Focal Loss（推荐True）
            focal_gamma: Focal Loss的gamma参数
        """
        super().__init__()
        self.w_detect = w_detect
        self.w_p = w_p
        self.w_s = w_s

        if use_focal:
            self.criterion = FocalLoss(gamma=focal_gamma)
        else:
            self.criterion = nn.BCELoss()

    def forward(
        self,
        outputs: dict,
        targets: dict,
    ) -> tuple:
        """
        计算三头联合损失

        Args:
            outputs: 模型输出字典
                'detect': (batch, 1, T)
                'p_prob': (batch, 1, T)
                's_prob': (batch, 1, T)
            targets: 标签字典
                'detect': (batch, 1, T)  地震检测标签
                'p_label': (batch, 1, T) P波标签
                's_label': (batch, 1, T) S波标签

        Returns:
            (total_loss, loss_dict) 总损失和分项损失字典
        """
        l_detect = self.criterion(outputs["detect"], targets["detect"])
        l_p = self.criterion(outputs["p_prob"], targets["p_label"])
        l_s = self.criterion(outputs["s_prob"], targets["s_label"])

        total = self.w_detect * l_detect + self.w_p * l_p + self.w_s * l_s

        loss_dict = {
            "loss_total": total.item(),
            "loss_detect": l_detect.item(),
            "loss_p": l_p.item(),
            "loss_s": l_s.item(),
        }

        return total, loss_dict


def prepare_eqt_targets(label_batch: torch.Tensor) -> dict:
    """
    将PhaseNet格式的标签转换为EQTransformer格式

    PhaseNet标签: (batch, 3, T) → [P波, S波, 噪声]
    EQT需要: detect标签(有P或S波则为1), P波标签, S波标签

    Args:
        label_batch: (batch, 3, T)

    Returns:
        dict with 'detect', 'p_label', 's_label' all of shape (batch, 1, T)
    """
    p_label = label_batch[:, 0:1, :]  # 第0通道：P波
    s_label = label_batch[:, 1:2, :]  # 第1通道：S波
    # 检测标签：P波或S波任一超过阈值则认为有地震
    detect = torch.clamp(p_label + s_label, 0, 1)

    return {
        "detect": detect,
        "p_label": p_label,
        "s_label": s_label,
    }
