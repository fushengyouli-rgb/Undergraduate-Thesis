"""
轻量化 CNN-GRU 模型（匹配开题要求）

与参考代码 LightCNN_GRU 完全一致的简化版本：
- 深度可分离卷积（大幅降参）
- 1D通道注意力
- 简化GRU建模时序
- 严格控制参数量 ≤ 100000

输入格式：(B, C, L) 其中 C=1（单通道胎心信号）
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthSepConv1d(nn.Module):
    """
    深度可分离卷积1D（带ReLU激活函数）
    深度卷积 + 逐点卷积，大幅降低参数量
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size,
            stride=stride, padding=padding, groups=in_channels
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.relu(x)


class ChannelAttention1d(nn.Module):
    """
    1D通道注意力机制（开题要求）
    使用全局平均池化 + 全连接层生成通道权重
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


class LightCNNGRU(nn.Module):
    """
    轻量化 CNN-GRU 模型

    结构：
    - 3层深度可分离卷积 (16→24→32)
    - 1D通道注意力
    - 双层GRU建模时序
    - Dropout + 分类头

    参数量严格控制在 10万 以内
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        gru_hidden: int = 64,
        gru_layers: int = 1,
    ) -> None:
        super().__init__()

        # 3层深度可分离卷积
        self.conv1 = DepthSepConv1d(in_channels, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = DepthSepConv1d(16, 24, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = DepthSepConv1d(24, 32, kernel_size=3, padding=1)
        self.attention = ChannelAttention1d(32)
        self.pool3 = nn.MaxPool1d(2)

        # GRU建模时序
        self.gru = nn.GRU(
            input_size=32,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.2 if gru_layers > 1 else 0.0
        )

        # Dropout + 分类头
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(gru_hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: (B, C, L) 其中 C=1（单通道胎心信号）���L=256（时序长度）

        Returns:
            (B, num_classes) 的 logits
        """
        # CNN特征提取
        x = self.conv1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.attention(x)
        x = self.pool3(x)

        # 转换为 (B, T, C) 格式以适配GRU
        x = x.permute(0, 2, 1)

        # GRU时序建模
        _, h_n = self.gru(x)

        # Dropout + 分类
        h = self.dropout(h_n[-1])
        out = self.fc(h)

        return out


def count_trainable_parameters(model: nn.Module) -> int:
    """统计可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)