"""
数据增强模块：提供多种时序数据增强方法，用于提升模型泛化能力。

主要增强方法：
1. Mixup：线性插值两张样本及其标签，有效防止过拟合
2. Time Warping：时间轴随机扭曲
3. Magnitude Warping：幅度缩放扰动
4. Window Slice：随机窗口切片并补零
5. Random Crop & Pad：随机裁剪并填充
"""

from __future__ import annotations

import numpy as np
import torch


class MixupAugmenter:
    """Mixup 数据增强。

    Mixup 是一种数据无关的数据增强方法，通过对两个样本及其标签进行线性插值来生成新的训练样本。

    原理：
        x_new = λ * x_i + (1 - λ) * x_j
        y_new = λ * y_i + (1 - λ) * y_j

    其中 λ ~ Beta(α, α)，α 是超参数（通常 α ∈ [0.2, 0.4]）

    优点：
    1. 减少过拟合风险，提升泛化能力
    2. 提高模型对噪声标签的鲁棒性
    3. 改善模型对对抗样本的抵抗力
    4. 实现简单，计算开销小
    """

    def __init__(self, alpha: float = 0.3, num_classes: int = 2) -> None:
        """初始化 Mixup 增强器。

        参数
        ----
        alpha : float
            Beta 分布的参数，控制 λ 的分布范围。
            - α 越小，λ 越接近 0 或 1（更强的混合）
            - α 越大，λ 越接近 0.5（更平滑的混合）
            - 推荐范围：[0.2, 0.4]
        num_classes : int
            分类类别数，用于 One-Hot 编码标签
        """
        self.alpha = alpha
        self.num_classes = num_classes

    def __call__(
        self, x_batch: torch.Tensor, y_batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """对一批样本进行 Mixup 增强。

        参数
        ----
        x_batch : torch.Tensor, shape (N, C, L) 或 (N, L)
            输入张量，N=batch size, C=通道数, L=序列长度
        y_batch : torch.Tensor, shape (N,)
            类别标签，值为 0 到 num_classes-1

        返回
        ----
        (x_mixed, y_a, y_b, lam)
            x_mixed: Mixup 后的输入张量
            y_a: 原始标签（one-hot）
            y_b: 混合标签（one-hot）
            lam: 混合系数 λ
        """
        # 生成混合系数 λ ~ Beta(α, α)
        lam = np.random.beta(self.alpha, self.alpha)

        # 获取批次大小
        batch_size = x_batch.size(0)

        # 生成随机排列的索引，用于打乱样本配对
        index = torch.randperm(batch_size, device=x_batch.device)

        # 对输入进行线性插值
        x_mixed = lam * x_batch + (1 - lam) * x_batch[index]

        # 将标签转换为 One-Hot 编码
        # 这样可以在训练时使用加权交叉熵损失
        y_a = torch.zeros(batch_size, self.num_classes, device=x_batch.device)
        y_b = torch.zeros(batch_size, self.num_classes, device=x_batch.device)

        y_a.scatter_(1, y_batch.view(-1, 1), 1.0)
        y_b.scatter_(1, y_batch[index].view(-1, 1), 1.0)

        return x_mixed, y_a, y_b, lam


class TimeSeriesAugmenter:
    """时序数据增强器集合。

    提供多种针对时序数据的增强方法：
    1. Magnitude Warping：幅度缩放
    2. Time Warping：时间轴扭曲
    3. Random Crop & Pad：随机裁剪与填充
    4. Channel Dropout：随机丢弃某些通道
    """

    def __init__(
        self,
        sigma: float = 0.03,
        knot: int = 4,
        crop_ratio: tuple[float, float] = (0.9, 1.0),
        num_classes: int = 2,
    ) -> None:
        """初始化时序数据增强器。

        参数
        ----
        sigma : float
            幅度缩放的标准差（相对于数据范围）
        knot : int
            时间扭曲的锚点数量
        crop_ratio : tuple[float, float]
            随机裁剪的比例范围 (min_ratio, max_ratio)
        num_classes : int
            分类类别数
        """
        self.sigma = sigma
        self.knot = knot
        self.crop_ratio = crop_ratio
        self.num_classes = num_classes

    def magnitude_warp(self, x: np.ndarray, sigma: float = 0.03) -> np.ndarray:
        """幅度缩放增强。

        原理：
            x_new = x * (1 + ε)
            其中 ε ~ N(0, σ²)，即服从正态分布的随机扰动

        效果：
            - 模拟传感器增益变化
            - 增强模型对幅度变化的鲁棒性
        """
        seq_len = x.shape[-1]
        # 生成平滑的幅度缩放曲线
        knot_points = np.random.randint(2, self.knot + 2, size=self.knot)
        random_warps = np.random.normal(loc=1.0, scale=sigma, size=(x.shape[0], self.knot))
        warp_curve = np.zeros(seq_len)

        for i in range(self.knot):
            start = sum(knot_points[:i])
            end = start + knot_points[i]
            if end > seq_len:
                end = seq_len
            if start >= seq_len:
                break
            warp_curve[start:end] = random_warps[0, i] if len(random_warps.shape) > 1 else random_warps[i]

        # 平滑曲线（简单移动平均）
        warp_curve = np.convolve(warp_curve, np.ones(5) / 5, mode="same")
        warp_curve = np.clip(warp_curve, 0.5, 2.0)  # 限制缩放范围

        return x * warp_curve

    def time_warp(self, x: np.ndarray, sigma: float = 0.2) -> np.ndarray:
        """时间轴扭曲增强。

        原理：
            对时间轴进行非线性变换 t' = f(t)
            其中 f 是通过控制点插值得到的平滑单调函数

        效果：
            - 模拟心率变化的速度不均匀性
            - 增强对心律失常的鲁棒性
        """
        seq_len = x.shape[-1]
        # 生成随机扭曲位移
        random_warp = np.random.normal(loc=0, scale=sigma, size=(seq_len,))
        warp = np.cumsum(random_warp)
        warp = warp - warp[0]  # 确保起点不变
        warp = warp / warp[-1] * (seq_len - 1)  # 归一化到原始长度

        # 双线性插值进行时间重采样
        x_warped = np.zeros_like(x)
        for i in range(x.shape[0] if x.ndim > 1 else 1):
            src = x[i] if x.ndim > 1 else x
            indices = np.arange(seq_len)
            warped_indices = np.interp(indices, warp, indices)
            warped_indices = np.clip(warped_indices, 0, seq_len - 1).astype(int)
            x_warped[i] if x.ndim > 1 else x_warped
            x_warped = np.array([np.interp(warp, np.arange(seq_len), src)])

        return x_warped if x.ndim > 1 else x_warped[0]

    def random_crop_pad(self, x: np.ndarray) -> np.ndarray:
        """随机裁剪与填充增强。

        原理：
            随机选择一个子窗口，然后用零值或边界值填充到原始长度

        效果：
            - 模拟信号的非连续性
            - 增强模型对缺失数据的处理能力
        """
        seq_len = x.shape[-1]
        min_ratio, max_ratio = self.crop_ratio
        crop_len = int(seq_len * np.random.uniform(min_ratio, max_ratio))

        if crop_len >= seq_len:
            return x

        # 随机选择裁剪起始位置
        start = np.random.randint(0, seq_len - crop_len + 1)
        end = start + crop_len

        # 创建输出数组，用边界值填充
        x_cropped = np.zeros_like(x)
        x_cropped[..., start:end] = x[..., start:end]

        return x_cropped

    def channel_dropout(self, x: np.ndarray, dropout_prob: float = 0.1) -> np.ndarray:
        """通道随机丢弃增强。

        原理：
            以一定概率将某个通道置零，模拟传感器故障或数据缺失

        效果：
            - 增强模型对通道缺失的鲁棒性
            - 提高多通道输入模型的泛化能力
        """
        if x.shape[0] <= 1:  # 单通道不丢弃
            return x

        # 随机选择要丢弃的通道
        drop_mask = np.random.random(x.shape[0]) < dropout_prob
        x_aug = x.copy()
        x_aug[drop_mask] = 0

        return x_aug

    def __call__(self, x: np.ndarray, apply_all: bool = False) -> np.ndarray:
        """应用时序数据增强。

        参数
        ----
        x : np.ndarray, shape (C, L) 或 (L,)
            输入数据
        apply_all : bool
            是否应用所有增强方法（否则随机选择一种）

        返回
        ----
        np.ndarray
            增强后的数据
        """
        methods = [
            lambda x: self.magnitude_warp(x, self.sigma),
            lambda x: self.random_crop_pad(x),
        ]

        if apply_all:
            # 应用所有增强方法
            for method in methods:
                x = method(x)
        else:
            # 随机选择一种增强方法
            method = np.random.choice(methods)
            x = method(x)

        return x


def mixup_criterion(
    criterion: torch.nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """计算 Mixup 训练的加权损失。

    Mixup 的损失函数定义为：
        L = λ * L(y_a, pred) + (1 - λ) * L(y_b, pred)

    参数
    ----
    criterion : nn.Module
        损失函数（如 CrossEntropyLoss）
    pred : torch.Tensor
        模型预测的 logits
    y_a : torch.Tensor
        第一个样本的 One-Hot 标签
    y_b : torch.Tensor
        第二个样本的 One-Hot 标签
    lam : float
        混合系数

    返回
    ----
    torch.Tensor
        加权后的损失值
    """
    # 使用加权交叉熵计算损失
    # 注意：对于 One-Hot 标签，直接使用加权求和
    loss_a = criterion(pred, y_a)
    loss_b = criterion(pred, y_b)
    return lam * loss_a + (1 - lam) * loss_b
