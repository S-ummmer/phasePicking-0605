# D:\Github\Mk-project\AI-Picker\src\training\trainer.py
"""
训练器模块
封装完整的训练循环：前向传播 → 计算损失 → 反向传播 → 优化器更新 → 学习率调度

功能：
- 支持PhaseNet和EQTransformer两种模型
- 自动检测GPU/CPU
- TensorBoard日志记录
- 检查点保存（保留top-k最优模型）
- 早停机制（防止过拟合）
- 训练进度条显示
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from loguru import logger
from tqdm import tqdm
from typing import Optional, Dict, Any

from training.loss import PhaseNetLoss, EQTransformerLoss, prepare_eqt_targets
from models.factory import save_checkpoint, get_device


class EarlyStopping:
    """
    早停机制：当验证损失不再下降时停止训练

    Args:
        patience: 允许连续多少个epoch没有改善
        min_delta: 认为有改善的最小变化量
    """

    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Returns:
            True表示应该停止训练
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            logger.debug(f"EarlyStopping计数: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(f"早停触发！连续{self.patience}个epoch验证损失未改善")
        return self.should_stop


class Trainer:
    """
    统一训练器
    支持PhaseNet（输出概率图）和EQTransformer（三头输出）

    使用方法：
        trainer = Trainer(model, cfg)
        trainer.fit(train_loader, val_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            model: PhaseNet或EQTransformer模型
            cfg: 配置字典（对应config.yaml的training节）
            device: 训练设备（None时自动检测）
        """
        self.model = model
        self.cfg = cfg
        self.train_cfg = cfg.get("training", {})
        self.model_name = cfg.get("model", {}).get("name", "phasenet").lower()

        # 设备配置
        self.device = device or get_device(self.train_cfg.get("device", "auto"))
        self.model = self.model.to(self.device)

        # 优化器
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.train_cfg.get("learning_rate", 1e-3),
            weight_decay=self.train_cfg.get("weight_decay", 1e-4),
        )

        # 学习率调度器
        self.scheduler = self._build_scheduler()

        # 损失函数（根据模型类型选择）
        if self.model_name == "phasenet":
            self.criterion = PhaseNetLoss()
        else:
            self.criterion = EQTransformerLoss()

        # 早停
        self.early_stopping = EarlyStopping(
            patience=self.train_cfg.get("early_stopping_patience", 15),
            min_delta=self.train_cfg.get("min_delta", 1e-4),
        )

        # TensorBoard
        log_dir = self.train_cfg.get("log_dir", "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

        # 状态追踪
        self.best_val_loss = float("inf")
        self.checkpoint_dir = self.train_cfg.get("checkpoint_dir", "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        logger.info(
            f"Trainer初始化完成: model={self.model_name}, device={self.device}, "
            f"lr={self.train_cfg.get('learning_rate', 1e-3)}"
        )

    def _build_scheduler(self):
        """根据配置构建学习率调度器"""
        scheduler_type = self.train_cfg.get("scheduler", "cosine")
        num_epochs = self.train_cfg.get("num_epochs", 100)

        if scheduler_type == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=num_epochs, eta_min=1e-6)
        elif scheduler_type == "step":
            return StepLR(self.optimizer, step_size=30, gamma=0.1)
        elif scheduler_type == "plateau":
            return ReduceLROnPlateau(self.optimizer, patience=5, factor=0.5, verbose=True)
        else:
            return None

    def _train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        训练一个epoch

        Args:
            loader: 训练数据加载器
            epoch: 当前epoch序号

        Returns:
            该epoch的平均损失字典
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
        for batch in pbar:
            waveform = batch["waveform"].to(self.device)   # (B, 3, T)
            label = batch["label"].to(self.device)          # (B, 3, T)

            self.optimizer.zero_grad()

            if self.model_name == "phasenet":
                # PhaseNet：直接前向，计算交叉熵
                pred = self.model(waveform)  # (B, 3, T)
                loss = self.criterion(pred, label)
                loss_dict = {"loss_total": loss.item()}
            else:
                # EQTransformer：三头输出
                outputs = self.model(waveform)
                targets = prepare_eqt_targets(label)
                loss, loss_dict = self.criterion(outputs, targets)

            loss.backward()
            # 梯度裁剪：防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss_dict["loss_total"]
            n_batches += 1

            pbar.set_postfix({"loss": f"{loss_dict['loss_total']:.4f}"})

        avg_loss = total_loss / max(n_batches, 1)
        return {"train_loss": avg_loss}

    @torch.no_grad()
    def _validate(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        验证一个epoch

        Args:
            loader: 验证数据加载器
            epoch: 当前epoch

        Returns:
            验证损失字典
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Val]", leave=False)
        for batch in pbar:
            waveform = batch["waveform"].to(self.device)
            label = batch["label"].to(self.device)

            if self.model_name == "phasenet":
                pred = self.model(waveform)
                loss = self.criterion(pred, label)
                loss_val = loss.item()
            else:
                outputs = self.model(waveform)
                targets = prepare_eqt_targets(label)
                loss, loss_dict = self.criterion(outputs, targets)
                loss_val = loss_dict["loss_total"]

            total_loss += loss_val
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return {"val_loss": avg_loss}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_from: Optional[str] = None,
    ):
        """
        主训练循环

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            resume_from: 检查点路径（继续训练）
        """
        start_epoch = 0
        num_epochs = self.train_cfg.get("num_epochs", 100)

        # 从检查点恢复
        if resume_from and os.path.exists(resume_from):
            from models.factory import load_checkpoint
            ckpt = load_checkpoint(self.model, resume_from, self.optimizer, self.device)
            start_epoch = ckpt.get("epoch", 0) + 1
            logger.info(f"从epoch {start_epoch} 继续训练")

        logger.info(f"开始训练: epochs={num_epochs}, batch_size={self.train_cfg.get('batch_size', 64)}")

        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.time()

            # 训练
            train_metrics = self._train_one_epoch(train_loader, epoch)
            # 验证
            val_metrics = self._validate(val_loader, epoch)

            # 合并指标
            metrics = {**train_metrics, **val_metrics}
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
            epoch_time = time.time() - epoch_start

            # 记录到TensorBoard
            for key, val in metrics.items():
                self.writer.add_scalar(key, val, epoch)

            # 打印日志
            logger.info(
                f"Epoch {epoch:03d}/{num_epochs} | "
                f"train_loss={metrics['train_loss']:.4f} | "
                f"val_loss={metrics['val_loss']:.4f} | "
                f"lr={metrics['lr']:.2e} | "
                f"time={epoch_time:.1f}s"
            )

            # 保存最优模型
            if metrics["val_loss"] < self.best_val_loss:
                self.best_val_loss = metrics["val_loss"]
                save_checkpoint(
                    self.model, self.optimizer, epoch, metrics["val_loss"],
                    self.checkpoint_dir, filename="best_model.pt",
                    extra_info={"metrics": metrics}
                )
                logger.info(f"  ★ 新最优模型！val_loss={metrics['val_loss']:.4f}")

            # 定期保存
            save_every = self.train_cfg.get("save_every_n_epochs", 10)
            if (epoch + 1) % save_every == 0:
                save_checkpoint(
                    self.model, self.optimizer, epoch, metrics["val_loss"],
                    self.checkpoint_dir,
                    extra_info={"metrics": metrics}
                )

            # 学习率更新
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(metrics["val_loss"])
                else:
                    self.scheduler.step()

            # 早停检查
            if self.early_stopping(metrics["val_loss"]):
                logger.info(f"早停触发，在epoch {epoch} 停止训练")
                break

        logger.info(f"训练完成！最优val_loss={self.best_val_loss:.4f}")
        self.writer.close()
