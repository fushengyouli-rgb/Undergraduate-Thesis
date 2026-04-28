#!/usr/bin/env python3
"""
CTU-chb 双通道切窗脚本（FHR+UC）
窗口256/步长128，输出双通道信号，适配论文预处理流程
"""
import numpy as np
import wfdb
import pandas as pd
from pathlib import Path
import json
from tqdm import tqdm

# ===================== 切窗参数 =====================
INPUT_LEN = 256
STRIDE = 128
FS_HZ = 4.0
FHR_MIN, FHR_MAX = 50, 200
UC_MIN, UC_MAX = 0, 100  # 宫缩压力正常范围

# ===================== 路径 =====================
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
        # 检查嵌套目录（数据集常有多层嵌套）
        nested = cand / cand.name
        if nested.exists():
            nested_hea = list(nested.glob("*.hea"))
            if nested_hea:
                db_root = nested
                break
if not db_root:
    raise FileNotFoundError("找不到CTU-chb数据集")

output_dir = current / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

# ===================== 标签 =====================
manifest = pd.read_csv(output_dir / "manifest.csv")
labels_dict = dict(zip(manifest.record_id.astype(str), manifest.label_acidosis_risk))

# ===================== 双通道切窗 =====================
records = sorted({f.stem for f in db_root.glob("*.hea")})
X_list, y_list, record_ids = [], [], []

for rid in tqdm(records, desc="切窗中"):
    try:
        sig, _ = wfdb.rdsamp(str(db_root/rid))
        fhr = sig[:, 0]  # 通道0：胎心率
        uc = sig[:, 1]   # 通道1：宫缩

        # 首次读取时打印通道范围确认
        if rid == records[0]:
            print(f"通道0(FHR)范围: [{fhr.min():.1f}, {fhr.max():.1f}]")
            print(f"通道1(UC)范围: [{uc.min():.1f}, {uc.max():.1f}]")

        fhr_mask = (fhr >= FHR_MIN) & (fhr <= FHR_MAX)
        uc_mask = (uc >= UC_MIN) & (uc <= UC_MAX)
        if fhr_mask.sum() < INPUT_LEN:
            continue

        # 插值补全缺失值（双通道独立处理）
        x = np.arange(len(fhr))
        fhr_clean = np.interp(x, x[fhr_mask], fhr[fhr_mask])
        uc_clean = np.interp(x, x[uc_mask], uc[uc_mask])

        # 堆叠双通道 (信号长度, 2)
        dual_sig = np.stack([fhr_clean, uc_clean], axis=1)

        label = labels_dict[rid]
        # 滑动窗口切分
        for s in range(0, len(dual_sig) - INPUT_LEN + 1, STRIDE):
            win = dual_sig[s:s+INPUT_LEN]
            X_list.append(win)
            y_list.append(label)
            record_ids.append(rid)

    # 优化1：单独处理标签缺失，更精准
    except KeyError:
        print(f"⚠️ {rid} 无对应标签，已跳过")
        continue
    except Exception as e:
        print(f"❌ {rid} 处理出错: {str(e)}")
        continue

# 转换为numpy数组
X = np.array(X_list, dtype=np.float32)  # shape: (N, 256, 2)
y = np.array(y_list, dtype=np.int64)
ids = np.array(record_ids)

# 归一化到 [0,1]
X[..., 0] = (X[..., 0] - FHR_MIN) / (FHR_MAX - FHR_MIN)
X[..., 1] = (X[..., 1] - UC_MIN) / (UC_MAX - UC_MIN)
X = np.clip(X, 0, 1)

# ===================== 保存数据 =====================
np.savez(output_dir / f"windows_w256_s128_dual.npz", X=X, y=y, record_ids=ids)

# 优化2：保存元数据（毕设加分项）
metadata = {
    "window_size": INPUT_LEN,
    "stride": STRIDE,
    "sample_rate": FS_HZ,
    "shape": str(X.shape),
    "total_samples": len(X),
    "normal_samples": int((y == 0).sum()),
    "abnormal_samples": int((y == 1).sum()),
    "channels": ["FHR", "UC"],
    "normalize": "MinMax [0,1]"
}
with open(output_dir / "window_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print(f"\n✅ 保存成功！最终数据形状: {X.shape}")
print(f"✅ 总样本：{len(X)} | 正常：{(y==0).sum()} | 异常：{(y==1).sum()}")