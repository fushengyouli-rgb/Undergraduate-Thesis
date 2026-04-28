"""
Flask 适配层：与 java-api 中 PythonInferenceClient 约定的 POST /infer 对齐。

完整接入预处理流水线与轻量化 CNN-GRU 推理，替换占位逻辑。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# ── 项目根目录（python-algorithm/）──────────────────────────────────
# 使用绝对路径确保无论从哪里启动都能正确定位
_repo = Path(__file__).resolve().parents[0]
# 兼容：从上级目录 python-xxx.py 启动的情况，向上多找一层
if _repo.name != "python-algorithm":
    _parent = _repo.parent
    if (_parent / "python-algorithm").exists():
        _repo = _parent / "python-algorithm"
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

from flask import Flask, jsonify, request

from fhr_preproc.filters import bandpass_sos_zero_phase
from fhr_preproc.missing import interpolate_nonpositive_1d
from models.factory import build_cnn_gru

# ───────────────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ───────────────────────────────────────────────────────────────────────────
# 全局推理状态（首次请求时懒加载，避免启动阻塞）
# ───────────────────────────────────────────────────────────────────────────
class InferenceEngine:
    """
    管理预处理配置、模型权重与设备，复用同一实例处理所有请求。
    """

    # 预处理超参（须与训练时完全一致）
    FS_HZ = 4.0          # CTU-CHB 采样率 Hz
    BANDPASS_LOW  = 0.05 # 带通下截止 Hz
    BANDPASS_HIGH = 0.48 # 带通上截止 Hz（< fs/2）
    BUTTER_ORDER  = 4
    WINDOW = 256         # 每窗采样点数（与训练 --window 256 一致）
    STRIDE = 128         # 步长（50%重叠）

    # 模型路径（由训练脚本 scripts/train_light_cnn_gru.py 生成）
    MODEL_PATH = _repo / "data" / "processed" / "best_light_cnn_gru.pt"

    def __init__(self) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self._device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self._model = None
        self._loaded = False

    def _build_input(self, fhr_raw: np.ndarray) -> torch.Tensor:
        """
        将原始 FHR 数组转换为 (1, C, L) 张量，预处理流程：
        1. 线性插值缺失值（≤0 → 前向/后向插值）
        2. 带通零相位滤波（抑制基线漂移与高频噪声）
        3. 填充/截断至固定窗长 WINDOW
        """
        # 1) 插值
        fhr = interpolate_nonpositive_1d(np.asarray(fhr_raw, dtype=np.float64))

        # 2) 带通
        fhr = bandpass_sos_zero_phase(
            fhr,
            fs_hz=self.FS_HZ,
            low_hz=self.BANDPASS_LOW,
            high_hz=self.BANDPASS_HIGH,
            order=self.BUTTER_ORDER,
        )

        # 3) 窗口对齐：不足 WINDOW 则头部填充（复制首值），超长则取末尾 WINDOW
        L = fhr.shape[0]
        if L < self.WINDOW:
            pad_len = self.WINDOW - L
            fhr = np.concatenate([np.full(pad_len, fhr[0], dtype=np.float64), fhr])
        elif L > self.WINDOW:
            fhr = fhr[-self.WINDOW:]

        # 4) → (C=1, L)  PyTorch Conv1d 需要 (B, C, L)
        x = np.asarray(fhr, dtype=np.float32)[np.newaxis, :]
        return torch.from_numpy(x).unsqueeze(0)        # (1, 1, WINDOW)

    def _sliding_window_inputs(self, fhr_raw: np.ndarray) -> list[torch.Tensor]:
        """
        滑动窗口切分策略：当数据不足 WINDOW 时，从信号尾部滑动生成多个重叠窗口，
        每个窗口独立推理后聚合结果，充分利用短序列的时间信息。

        返回：多个 (1, 1, WINDOW) 张量的列表
        """
        # 1) 插值
        fhr = interpolate_nonpositive_1d(np.asarray(fhr_raw, dtype=np.float64))

        # 2) 带通
        fhr = bandpass_sos_zero_phase(
            fhr,
            fs_hz=self.FS_HZ,
            low_hz=self.BANDPASS_LOW,
            high_hz=self.BANDPASS_HIGH,
            order=self.BUTTER_ORDER,
        )

        L = fhr.shape[0]
        inputs = []

        if L >= self.WINDOW:
            # 足够长：使用滑动窗口策略，从头到尾切分
            step = self.STRIDE
            for start in range(0, L - self.WINDOW + 1, step):
                window = fhr[start:start + self.WINDOW]
                x = np.asarray(window, dtype=np.float32)[np.newaxis, :]
                inputs.append(torch.from_numpy(x).unsqueeze(0))
        else:
            # 不足：使用更小的步长滑动
            step = max(1, self.WINDOW // 4)
            for start in range(L - self.WINDOW, -1, -step):
                window = fhr[start:start + self.WINDOW]
                # 如果起始位置<0，则头部填充
                if start < 0:
                    pad_len = -start
                    window = np.concatenate([
                        np.full(pad_len, fhr[0], dtype=np.float64),
                        fhr[:self.WINDOW - pad_len]
                    ])
                x = np.asarray(window, dtype=np.float32)[np.newaxis, :]
                inputs.append(torch.from_numpy(x).unsqueeze(0))

        return inputs

    def _aggregate_outputs(self, windows: list[torch.Tensor]) -> tuple[int, float]:
        """
        对多个窗口的推理结果进行聚合：
        - 置信度：取所有窗口 P(异常) 的平均值
        - 预测：若多数窗口预测为异常则判为异常，否则取置信度加权结果
        """
        with torch.no_grad():
            all_probs = []
            all_logits = []
            for x in windows:
                x = x.to(self._device)
                logits = self._model(x)
                probs = torch.softmax(logits, dim=1)
                all_probs.append(probs[0, 1].item())
                all_logits.append(logits[0])

            # 平均置信度
            avg_conf = sum(all_probs) / len(all_probs)

            # 投票机制：异常窗口占比
            abnormal_votes = sum(1 for p in all_probs if p > 0.5)
            vote_ratio = abnormal_votes / len(all_probs)

            # 综合判定
            if vote_ratio >= 0.5 and avg_conf > 0.55:
                abnormal_level = 2 if avg_conf > 0.80 else 1
            elif vote_ratio >= 0.5 or avg_conf > 0.65:
                abnormal_level = 1 if avg_conf > 0.50 else 0
            else:
                abnormal_level = 0

            return abnormal_level, avg_conf

    def _load(self) -> None:
        """懒加载模型权重（首次请求时调用）。"""
        if self._loaded:
            return

        if not self.MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"未找到模型文件 {self.MODEL_PATH}。"
                " 请先在 python-algorithm 目录下运行: python scripts/train_light_cnn_gru.py --epochs 5"
            )

        ckpt = torch.load(self.MODEL_PATH, map_location=self._device, weights_only=True)
        architecture = ckpt.get("architecture", "light")
        in_channels  = ckpt.get("in_channels", 1)

        self._model = build_cnn_gru(
            architecture,
            in_channels=in_channels,
            num_classes=2,
        ).to(self._device)
        self._model.load_state_dict(ckpt["model"], strict=True)
        self._model.eval()
        self._loaded = True

    @torch.no_grad()
    def run(self, fhr_raw: np.ndarray) -> tuple[int, float]:
        """
        执行完整推理流程。使用滑动窗口策略：
        - 数据充足：从头到尾以 STRIDE 步长滑动切分，多窗口结果聚合
        - 数据不足：使用更小步长从尾部滑动，聚合结果

        参数
        ----
        fhr_raw : array_like
            原始 FHR 采样序列（任意长度，点/s）。

        返回
        ----
        (abnormal_level, confidence)
            abnormal_level : 0=正常  1=可疑  2=异常（由阈值映射得到）
            confidence     : 0~1，正类（异常）概率
        """
        self._load()

        # 使用滑动窗口策略切分输入
        windows = self._sliding_window_inputs(fhr_raw)

        if len(windows) == 1:
            # 单窗口：直接推理
            x = windows[0].to(self._device)
            logits = self._model(x)
            probs = torch.softmax(logits, dim=1)
            conf = float(probs[0, 1].item())
            pred = int(logits.argmax(dim=1).item())

            if pred == 0 and conf < 0.55:
                abnormal_level = 0
            elif pred == 1 or conf > 0.65:
                abnormal_level = 2 if conf > 0.80 else 1
            else:
                abnormal_level = 0
        else:
            # 多窗口：聚合推理
            abnormal_level, conf = self._aggregate_outputs(windows)

        return abnormal_level, conf


# 全局单例
_engine: InferenceEngine | None = None


def get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine()
    return _engine


# ───────────────────────────────────────────────────────────────────────────
# Flask 路由
# ───────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """健康检查，供 Java 端或负载均衡探测使用。"""
    return jsonify({
        "status": "ok",
        "model_loaded": _engine is not None and _engine._loaded,
    })


@app.post("/infer")
def infer():
    """
    接收胎心 JSON（见 data/schemas/sample_telemetry.json），返回推理结果。

    请求体字段（均支持）：
        fhrSamples : list[float]   # 优先使用，FHR 数组（点/s 格式）
        fhrBpm     : float          # 兜底单值（仅当 fhrSamples 不存在时）

    响应体（须能被 Java AnalysisResult 反序列化）：
        abnormalLevel : int   # 0 正常 / 1 可疑 / 2 异常
        confidence     : float # 0~1，正类（异常）置信度
        detail         : str  # 推理过程摘要
    """
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "请求体必须是合法 JSON"}), 400

    # ── 提取 FHR 数据 ──────────────────────────────────────────────────────
    fhr_raw: list[float] | None = None

    if isinstance(payload, dict):
        # 优先 fhrSamples（数组），兜底 fhrBpm（单值）
        if "fhrSamples" in payload:
            raw = payload["fhrSamples"]
            if isinstance(raw, list):
                fhr_raw = [float(v) for v in raw if v is not None]
        elif "fhrBpm" in payload:
            val = payload["fhrBpm"]
            if val is not None:
                fhr_raw = [float(val)]

    if not fhr_raw or len(fhr_raw) < 4:          # 最少 4 点才做插值
        return jsonify({
            "abnormalLevel": -1,
            "confidence": 0.0,
            "detail": "数据不足：fhrSamples 长度至少需要 4 个点",
        }), 422

    # ── 推理 ───────────────────────────────────────────────────────────────
    try:
        eng = get_engine()
        level, conf = eng.run(np.array(fhr_raw, dtype=np.float64))

        level_desc = {0: "正常", 1: "可疑", 2: "异常"}.get(level, "未知")
        n_windows = eng.WINDOW
        strategy = "滑动窗口" if len(fhr_raw) < n_windows else "单窗推理"
        return jsonify({
            "abnormalLevel": level,
            "confidence": round(conf, 4),
            "detail": (
                f"轻量 CNN-GRU 推理完成 | "
                f"判定：{level_desc} | "
                f"P(异常)={conf:.1%} | "
                f"输入：{len(fhr_raw)} 点 [{strategy}]"
            ),
        })
    except FileNotFoundError as exc:
        return jsonify({
            "abnormalLevel": -2,
            "confidence": 0.0,
            "detail": str(exc),
        }), 503
    except Exception as exc:
        return jsonify({
            "abnormalLevel": -9,
            "confidence": 0.0,
            "detail": f"推理异常: {exc}",
        }), 500


# ───────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 开发模式：直接启动
    # 生产部署建议用 gunicorn:  gunicorn -w 2 -b 127.0.0.1:5000 app:app
    app.run(host="127.0.0.1", port=5000, debug=False)
