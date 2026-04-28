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
WINDOW = 256
_model = None
THRESHOLD = 0.45

def load_model():
    """加载Keras模型"""
    global _model
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Model, regularizers
        
        # 定义与训练时完全一致的模型
        class ChannelAttention(layers.Layer):
            def __init__(self, channels, ratio=8, **kwargs):
                super().__init__(**kwargs)
                self.channels = channels
                self.ratio = ratio
                self.avg_pool = layers.GlobalAveragePooling1D()
                self.fc1 = layers.Dense(channels // ratio, activation='relu')
                self.fc2 = layers.Dense(channels, activation='sigmoid')
            def call(self, x):
                att = self.avg_pool(x)
                att = self.fc1(att)
                att = self.fc2(att)
                return x + x * tf.expand_dims(att, axis=1)
            def get_config(self):
                config = super().get_config()
                config.update({'channels': self.channels, 'ratio': self.ratio})
                return config
        
        tf.keras.utils.get_custom_objects()['ChannelAttention'] = ChannelAttention
        
        # 从HDF5加载权重
        from pathlib import Path
        model_path = Path(__file__).resolve().parent / "models" / "strict_92k_model.h5"
        
        # 重新构建模型结构
        input_fhr = layers.Input(shape=(256,1), name='fhr')
        x1 = layers.Conv1D(16, 1, padding='same', use_bias=False)(input_fhr)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.SeparableConv1D(16, 5, padding='same', dilation_rate=1)(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)
        x1 = layers.MaxPooling1D(2)(x1)
        x1 = layers.SeparableConv1D(32, 5, padding='same', dilation_rate=1)(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)
        x1 = layers.MaxPooling1D(2)(x1)
        x1 = layers.SeparableConv1D(48, 3, padding='same', dilation_rate=2)(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)
        x1 = layers.SeparableConv1D(48, 3, padding='same', dilation_rate=2)(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)
        x1 = layers.MaxPooling1D(2)(x1)
        x1 = ChannelAttention(48)(x1)
        
        input_uc = layers.Input(shape=(256,1), name='uc')
        x2 = layers.Conv1D(8, 7, padding='same', activation='relu')(input_uc)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.MaxPooling1D(4)(x2)
        x2 = layers.Conv1D(16, 5, padding='same', activation='relu')(x2)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.GlobalAveragePooling1D()(x2)
        
        x1 = layers.GRU(48, return_sequences=True, reset_after=True)(x1)
        x1 = layers.GRU(32, reset_after=True)(x1)
        
        input_hand = layers.Input(shape=(5,), name='hand')
        h = layers.Dense(16, activation='relu')(input_hand)
        h = layers.Dropout(0.3)(h)
        
        concat = layers.Concatenate()([x1, x2, h])
        concat = layers.Dropout(0.5)(concat)
        outputs = layers.Dense(1, activation='sigmoid')(concat)
        
        _model = Model(inputs=[input_fhr, input_uc, input_hand], outputs=outputs)
        
        # 加载权重
        _model.load_weights(str(model_path))
        _model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        print(f" Keras模型已加载，参数量: {_model.count_params():,}")
        return True
        
    except Exception as e:
        print(f" Keras模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

# 尝试加载模型
load_model()

def bandpass_filter(data):
    """带通滤波"""
    nyq = FS_HZ / 2.0
    b, a = signal.butter(4, [0.5/nyq, min(1.9/nyq, 0.99)], btype='band')
    return signal.filtfilt(b, a, data)

@app.route("/health", methods=["GET"])
def health():
    """健康检查"""
    return jsonify({
        "status": "ok",
        "model_loaded": _model is not None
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
            result = infer_keras(fhr_samples)
        else:
            result = infer_simple(fhr_samples)
        
        return jsonify(result)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "abnormalLevel": -9,
            "confidence": 0.0,
            "detail": f"推理异常: {str(e)}"
        }), 500

def infer_keras(fhr_samples):
    """使用Keras模型推理"""
    # 预处理
    fhr_raw = np.array(fhr_samples) * 150 + 50
    fhr_filt = bandpass_filter(fhr_raw)
    
    # 归一化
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
    uc_input = np.ones_like(fhr_input) * 0.5
    hand_input = hand_feat.reshape(1, 5)
    
    # 推理
    prob = _model.predict([fhr_input, uc_input, hand_input], verbose=0)[0][0]
    
    # 判断
    if prob < THRESHOLD:
        level = 0
    elif prob < 0.7:
        level = 1
    else:
        level = 2
    
    level_desc = {0: "正常", 1: "可疑", 2: "异常"}.get(level, "未知")
    
    return {
        "abnormalLevel": level,
        "confidence": round(float(prob), 4),
        "detail": f"轻量 CNN-GRU 推理完成 | 判定：{level_desc} | P(异常)={prob:.1%} | 输入：{len(fhr_samples)} 点"
    }

def infer_simple(fhr_samples):
    """简单规则推理"""
    fhr = np.array(fhr_samples)
    mean_fhr = np.mean(fhr)
    std_fhr = np.std(fhr)
    
    conf = 0.1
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
    print(f"  模型状态: {'已加载' if _model else '未加载（使用简单规则）'}")
    print(f"  端口: 5000")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
