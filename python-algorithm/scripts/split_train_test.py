#!/usr/bin/env python3
"""
CTU-chb 数据集划分脚本
按胎儿分组（record_id）划分训练/测试集，防止数据泄露
"""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from pathlib import Path

# ===================== 路径 =====================
current = Path(__file__).resolve().parent.parent
input_path = current / "data" / "processed" / "windows_w256_s128_dual.npz"
output_path = current / "data" / "processed" / "train_test_final.npz"

# ===================== 加载数据 =====================
print("加载切窗数据...")
data = np.load(input_path)
X = data["X"]
y = data["y"]
record_ids = data["record_ids"]

print(f"总样本: {len(X)} | 形状: {X.shape}")
print(f"正常: {(y==0).sum()} | 异常: {(y==1).sum()}")

# ===================== 按胎儿分组划分 =====================
print("\n按胎儿分组划分训练/测试集 (test_size=0.3)...")
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=record_ids))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# ===================== 统计 =====================
train_records = set(record_ids[train_idx])
test_records = set(record_ids[test_idx])
overlap = train_records & test_records

print(f"\n{'='*50}")
print(f"训练集: {X_train.shape} | 正常: {(y_train==0).sum()} | 异常: {(y_train==1).sum()}")
print(f"测试集: {X_test.shape} | 正常: {(y_test==0).sum()} | 异常: {(y_test==1).sum()}")
print(f"训练胎儿数: {len(train_records)} | 测试胎儿数: {len(test_records)}")
print(f"胎儿重叠数: {len(overlap)} (应为0)")

if overlap:
    print("⚠️ 警告：存在重叠胎儿，请检查！")
else:
    print("✅ 无数据泄露！")

# ===================== 保存 =====================
np.savez(output_path,
         X_train=X_train, X_test=X_test,
         y_train=y_train, y_test=y_test,
         train_record_ids=record_ids[train_idx],
         test_record_ids=record_ids[test_idx])

print(f"\n✅ 保存至: {output_path}")
