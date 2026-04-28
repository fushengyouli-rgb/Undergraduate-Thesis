"""
胎心信号异常检测 - Python Flask API服务
J2EE 跨技术栈接口层
"""

import numpy as np
from flask import Flask, jsonify, request
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# 配置
FS_HZ = 4.0
BANDPASS_LOW = 0.05
BANDPASS_HIGH = 0.48
BUTTER_ORDER = 4
WINDOW = 256

# 尝试导入TensorFlow（已训练好的模型）
_model = None
_model_loaded = False

def load_keras_model():
    """加载Keras模型"""
    global _model, _model_loaded
    try:
        import tensorflow as tf
        import os
        from pathlib import Path
        
        # 使用绝对路径
        repo = Path(__file__).resolve().parent
        model_path = repo / "models" / "strict_92k_model.h5"
        
        if model_path.exists():
            # 注册自定义层
            class ChannelAttention(tf.keras.layers.Layer):
                def __init__(self, channels, ratio=8, **kwargs):
                    super().__init__(**kwargs)
                    self.channels = channels
                    self.ratio = ratio
                def call(self, x):
                    avg_pool = tf.reduce_mean(x, axis=1, keepdims=True)
                    att = tf.keras.layers.Dense(self.channels // self.ratio, activation='relu')(avg_pool)
                    att = tf.keras.layers.Dense(self.channels, activation='sigmoid')(att)
                    return x + x * att
                def get_config(self):
                    config = super().get_config()
                    config.update({'channels': self.channels, 'ratio': self.ratio})
                    return config
            
            tf.keras.utils.get_custom_objects()['ChannelAttention'] = ChannelAttention
            _model = tf.keras.models.load_model(str(model_path), compile=False)
            _model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            _model_loaded = True
            print(f" Keras模型已加载，参数量: {_model.count_params():,}")
            return True
        else:
            print(f" 模型文件不存在: {model_path}")
    except Exception as e:
        print(f" Keras模型加载失败: {e}")
    return False

# 尝试加载模型
load_keras_model()

def bandpass_filter(data, low=0.05, high=0.48, order=4):
    """带通滤波"""
    nyq = FS_HZ / 2.0
    sos = signal.butter(order, [low/nyq, min(high/nyq, 0.99)], btype='band', output='sos')
    return signal.sosfiltfilt(sos, data)

def interpolate_signal(data):
    """线性插值缺失值"""
    result = np.array(data, dtype=float)
    for i in range(len(result)):
        if result[i] <= 0 or np.isnan(result[i]):
            if i == 0:
                result[i] = result[i+1] if i+1 < len(result) else 140.0
            else:
                result[i] = result[i-1]
    return result

@app.route("/health", methods=["GET"])
def health():
    """健康检查"""
    return jsonify({
        "status": "ok",
        "model_loaded": _model_loaded
    })

@app.route("/infer", methods=["POST"])
def infer():
    """胎心异常检测推理"""
    payload = request.get_json()
    if not payload:
        return jsonify({"error": "请求体必须是JSON"}), 400
    
    fhr_samples = payload.get("fhrSamples")
    if not fhr_samples or len(fhr_samples) < 4:
        return jsonify({
            "abnormalLevel": -1,
            "confidence": 0.0,
            "detail": "数据不足：需要至少4个采样点"
        }), 422
    
    try:
        if _model is not None:
            # 使用Keras模型推理
            result = infer_keras(fhr_samples)
        else:
            # 回退：简单规则判断
            result = infer_simple(fhr_samples)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            "abnormalLevel": -9,
            "confidence": 0.0,
            "detail": f"推理异常: {str(e)}"
        }), 500

def infer_keras(fhr_samples):
    """使用Keras模型推理"""
    import tensorflow as tf
    
    # 预处理
    fhr = interpolate_signal(fhr_samples)
    fhr_filt = bandpass_filter(fhr)
    
    # 归一化到[0,1]
    fhr_min, fhr_max = fhr_filt.min(), fhr_filt.max()
    fhr_norm = (fhr_filt - fhr_min) / (fhr_max - fhr_min + 1e-7)
    
    # 提取特征
    diff = np.diff(fhr_norm)
    sorted_fhr = np.sort(fhr_norm)
    baseline = np.mean(sorted_fhr[int(0.1*256):int(0.9*256)])
    short_var = np.sqrt(np.mean(diff**2))
    long_var = np.std(fhr_norm)
    accel = np.sum(diff > 0.02) / max(len(diff), 1)
    decel = np.sum(diff < -0.02) / max(len(diff), 1)
    hand_feat = np.array([baseline, short_var, long_var, accel, decel], dtype=np.float32)
    
    # 准备输入
    fhr_input = fhr_norm.reshape(1, 256, 1)
    uc_input = np.ones_like(fhr_input) * 0.5  # 简化的UC输入
    hand_input = hand_feat.reshape(1, 5)
    
    # 推理
    prob = _model.predict([fhr_input, uc_input, hand_input], verbose=0)[0][0]
    
    # 阈值判断
    THRESHOLD = 0.45
    if prob < THRESHOLD:
        level = 0  # 正常
    elif prob < 0.7:
        level = 1  # 可疑
    else:
        level = 2  # 异常
    
    level_desc = {0: "正常", 1: "可疑", 2: "异常"}.get(level, "未知")
    
    return {
        "abnormalLevel": level,
        "confidence": round(float(prob), 4),
        "detail": f"轻量 CNN-GRU 推理完成 | 判定：{level_desc} | P(异常)={prob:.1%} | 输入：{len(fhr_samples)} 点"
    }

def infer_simple(fhr_samples):
    """简单规则推理（无模型时使用）"""
    fhr = np.array(fhr_samples)
    mean_fhr = np.mean(fhr)
    std_fhr = np.std(fhr)
    
    # 简单规则：心率过高/过低或波动大
    conf = 0.1  # 基础置信度
    
    if mean_fhr < 100 or mean_fhr > 180:
        conf = 0.85
    elif mean_fhr < 110 or mean_fhr > 160:
        conf = 0.6
    elif std_fhr > 15:
        conf = 0.7
    
    level = 2 if conf > 0.7 else (1 if conf > 0.4 else 0)
    level_desc = {0: "正常", 1: "可疑", 2: "异常"}.get(level, "未知")
    
    return {
        "abnormalLevel": level,
        "confidence": round(conf, 4),
        "detail": f"简单规则推理 | 判定：{level_desc} | FHR均值={mean_fhr:.1f} | FHR标准差={std_fhr:.2f}"
    }

if __name__ == "__main__":
    print("=" * 60)
    print("胎心信号异常检测 - Python Flask API服务")
    print("=" * 60)
    print(f"  模型状态: {'已加载' if _model_loaded else '未加载（使用简单规则）'}")
    print(f"  端口: 5000")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
