#!/usr/bin/env python3
"""
CTU-CHB 数据集切窗脚本
配置：窗口256，步长128（50%重叠）
输出：切窗后的数据保存为.npz文件（含胎儿ID）
"""
import numpy as np
import wfdb
import pandas as pd
from pathlib import Path
import json

# ===================== 切窗参数 =====================
INPUT_LEN = 256      # 窗口大小
STRIDE = 128          # 步长（50%重叠）
FS_HZ = 4.0          # CTU-CHB真实采样率：4Hz！！！

# ===================== 路径配置 =====================
current = Path(__file__).resolve().parent.parent
db_candidates = [
    current / "ctu-chb-intrapartum-cardiotocography-database-1.0.0",
    current.parent / "ctu-chb-intrapartum-cardiotocography-database-1.0.0",
]
db_root = None
for cand in db_candidates:
    if cand.exists():
        hea_files = list(cand.glob("*.hea"))
        if hea_files:
            db_root = cand
            break
        nested = cand / cand.name
        if nested.exists():
            nested_hea = list(nested.glob("*.hea"))
            if nested_hea:
                db_root = nested
                break

if db_root is None:
    raise FileNotFoundError("找不到CTU-CHB数据集")
print(f"数据集路径: {db_root}")
output_dir = current / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

# ===================== 加载标签 =====================
manifest_path = output_dir / "manifest.csv"
if not manifest_path.exists():
    raise FileNotFoundError("找不到manifest.csv，请先运行数据预处理")

manifest = pd.read_csv(manifest_path)
labels_dict = dict(zip(manifest['record_id'].astype(str), manifest['label_acidosis_risk']))

# ===================== 切窗处理 =====================
records = sorted({p.stem for p in db_root.glob("*.hea")})
print(f"找到 {len(records)} 条记录")

X_list, y_list, record_ids = [], [], []

for record_id in records:
    try:
        sig, meta = wfdb.rdsamp(str(db_root / record_id))
        fhr = sig[:, 0].astype(np.float64)
        valid_mask = fhr > 0

        if valid_mask.sum() < INPUT_LEN:
            continue

        fhr_valid = fhr[valid_mask]
        fhr_interp = np.interp(np.arange(len(fhr)), np.arange(len(fhr))[valid_mask], fhr_valid)

        label = int(labels_dict[record_id])
        for start in range(0, len(fhr_interp) - INPUT_LEN + 1, STRIDE):
            window = fhr_interp[start:start + INPUT_LEN]
            X_list.append(window)
            y_list.append(label)
            record_ids.append(record_id)  # 保存胎儿ID

    except Exception as e:
        print(f"  处理 {record_id} 时出错: {e}")
        continue

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int64)
record_ids = np.array(record_ids, dtype=str)  # 转数组

print(f"\n切窗后样本数: {len(X)}")
print(f"  正常样本: {(y == 0).sum()}")
print(f"  异常样本: {(y == 1).sum()}")

# ===================== 保存数据（新增record_ids） =====================
output_file = output_dir / f"windows_w{INPUT_LEN}_s{STRIDE}.npz"
np.savez(output_file, X=X, y=y, record_ids=record_ids)  #  ✅ 核心修改：保存胎儿ID

# 保存元数据
metadata = {
    "window_size": INPUT_LEN,
    "stride": STRIDE,
    "overlap_ratio": f"{(INPUT_LEN - STRIDE) / INPUT_LEN * 100:.0f}%",
    "num_samples": len(X),
    "normal_count": int((y == 0).sum()),
    "abnormal_count": int((y == 1).sum()),
    "fs_hz": FS_HZ,
}
meta_file = output_dir / f"windows_w{INPUT_LEN}_s{STRIDE}_meta.json"
with open(meta_file, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"\n数据已保存: {output_file}")