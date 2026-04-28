#!/usr/bin/env python3
"""
胎心信号异常检测 - 端到端测试演示系统
模拟设备输入端 -> 算法模型 -> 模拟设备输出端
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers
from pathlib import Path
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

FS = 4.0
THRESHOLD = 0.45
L1_REG = 1e-5

# ===================== 自定义层（必须与训练时一致） =====================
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

# 注册自定义对象
tf.keras.utils.get_custom_objects()['ChannelAttention'] = ChannelAttention

current = Path(__file__).resolve().parent.parent
model_path = current / "models" / "strict_92k_model.h5"
data_path = current / "data" / "processed" / "train_test_final.npz"

print("加载模型和数据...")
model = tf.keras.models.load_model(model_path, compile=False)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

data = np.load(data_path)
X_test = data["X_test"]
y_test = data["y_test"]
print(f"测试集样本数: {len(y_test)}")
print(f"异常样本数: {np.sum(y_test)}")

# ===================== 2. 信号预处理函数 =====================
def preprocess_signal(fhr_norm, uc_norm):
    """预处理胎心信号和宫缩信号"""
    fhr_raw = fhr_norm * 150 + 50
    uc_raw = uc_norm * 100

    nyq = FS / 2.0
    b_fhr, a_fhr = signal.butter(4, [0.5/nyq, min(1.9/nyq, 0.99)], btype='band')
    b_uc, a_uc = signal.butter(2, 0.5/nyq, btype='low')

    fhr_filt = signal.filtfilt(b_fhr, a_fhr, fhr_raw)
    uc_filt = signal.filtfilt(b_uc, a_uc, uc_raw)

    fhr_clean = (fhr_filt - fhr_filt.min()) / (fhr_filt.max() - fhr_filt.min() + 1e-7)
    uc_clean = (uc_filt - uc_filt.min()) / (uc_filt.max() - uc_filt.min() + 1e-7)

    diff = np.diff(fhr_clean)
    baseline = np.mean(np.sort(fhr_clean)[int(0.1*256):int(0.9*256)])
    short_var = np.sqrt(np.mean(diff**2))
    long_var = np.std(fhr_clean)
    accel = np.sum(diff > 0.02) / max(len(diff), 1)
    decel = np.sum(diff < -0.02) / max(len(diff), 1)

    hand_feat = np.array([baseline, short_var, long_var, accel, decel], dtype=np.float32)
    return fhr_clean.reshape(1, 256, 1), uc_clean.reshape(1, 256, 1), hand_feat.reshape(1, 5)

# ===================== 3. 创建可视化界面 =====================
class EndToEndDemo:
    def __init__(self):
        self.current_idx = 0
        self.auto_mode = False
        self.auto_speed = 1.0

        # 创建图形
        self.fig = plt.figure(figsize=(16, 12))
        self.fig.suptitle('胎心信号异常检测 - 端到端测试系统', fontsize=16, fontweight='bold')

        # 创建网格布局
        gs = self.fig.add_gridspec(4, 3, height_ratios=[0.5, 2, 2, 1.5], hspace=0.4, wspace=0.3)

        # ===== 第一行：标题栏 =====
        # 输入端标题
        ax_input_title = self.fig.add_subplot(gs[0, 0])
        ax_input_title.text(0.5, 0.5, '📥 设备输入端\n(胎心监护仪)', ha='center', va='center',
                            fontsize=14, fontweight='bold', color='#2196F3')
        ax_input_title.axis('off')
        ax_input_title.set_facecolor('#E3F2FD')

        # 算法端标题
        ax_algo_title = self.fig.add_subplot(gs[0, 1])
        ax_algo_title.text(0.5, 0.5, '⚙️ 算法模型\n(AI异常检测)', ha='center', va='center',
                           fontsize=14, fontweight='bold', color='#FF9800')
        ax_algo_title.axis('off')
        ax_algo_title.set_facecolor('#FFF3E0')

        # 输出端标题
        ax_output_title = self.fig.add_subplot(gs[0, 2])
        ax_output_title.text(0.5, 0.5, '📤 设备输出端\n(检测结果)', ha='center', va='center',
                              fontsize=14, fontweight='bold', color='#4CAF50')
        ax_output_title.axis('off')
        ax_output_title.set_facecolor('#E8F5E9')

        # ===== 第二行：输入信号 =====
        # 胎心率信号
        ax_fhr = self.fig.add_subplot(gs[1, 0])
        ax_fhr.set_title('胎心率 (FHR)', fontsize=11, fontweight='bold')
        ax_fhr.set_ylabel('BPM', fontsize=10)
        ax_fhr.set_xlabel('时间 (样本点)', fontsize=9)
        ax_fhr.grid(True, alpha=0.3)
        ax_fhr.set_xlim(0, 256)
        ax_fhr.set_ylim(50, 200)
        self.line_fhr, = ax_fhr.plot([], [], 'b-', linewidth=1.5, label='FHR')
        self.ax_fhr = ax_fhr

        # 算法模型示意
        ax_model = self.fig.add_subplot(gs[1, 1])
        ax_model.text(0.5, 0.5, '🔍 模型推理中...', ha='center', va='center',
                       fontsize=12, transform=ax_model.transAxes)
        ax_model.text(0.5, 0.3, '双通道CNN+GRU\n参数量: 29,399', ha='center', va='center',
                       fontsize=10, transform=ax_model.transAxes, color='gray')
        ax_model.axis('off')
        ax_model.set_facecolor('#FFF8E1')
        self.ax_model = ax_model

        # 宫缩信号
        ax_uc = self.fig.add_subplot(gs[1, 2])
        ax_uc.set_title('宫缩压 (UC)', fontsize=11, fontweight='bold')
        ax_uc.set_ylabel('相对单位', fontsize=10)
        ax_uc.set_xlabel('时间 (样本点)', fontsize=9)
        ax_uc.grid(True, alpha=0.3)
        ax_uc.set_xlim(0, 256)
        ax_uc.set_ylim(0, 100)
        self.line_uc, = ax_uc.plot([], [], 'r-', linewidth=1.5, label='UC')
        self.ax_uc = ax_uc

        # ===== 第三行：结果显示 =====
        # 预测概率
        ax_prob = self.fig.add_subplot(gs[2, 0])
        ax_prob.set_title('异常概率', fontsize=11, fontweight='bold')
        ax_prob.set_xlim(0, 1)
        ax_prob.set_ylim(-0.5, 0.5)
        ax_prob.axis('off')
        self.prob_text = ax_prob.text(0.5, 0.3, '0%', ha='center', va='center',
                                       fontsize=36, fontweight='bold', color='blue')
        self.ax_prob = ax_prob

        # 诊断结果
        ax_result = self.fig.add_subplot(gs[2, 1])
        ax_result.set_title('诊断结论', fontsize=11, fontweight='bold')
        ax_result.axis('off')
        self.result_text = ax_result.text(0.5, 0.5, '正常', ha='center', va='center',
                                            fontsize=24, fontweight='bold', color='green')
        self.ax_result = ax_result

        # 真实验结果
        ax_truth = self.fig.add_subplot(gs[2, 2])
        ax_truth.set_title('真实验结果', fontsize=11, fontweight='bold')
        ax_truth.axis('off')
        self.truth_text = ax_truth.text(0.5, 0.5, '', ha='center', va='center',
                                         fontsize=16, fontweight='bold')
        self.ax_truth = ax_truth

        # ===== 第四行：控制按钮 =====
        ax_controls = self.fig.add_subplot(gs[3, :])
        ax_controls.axis('off')

        # 按钮位置
        btn_width = 0.08
        btn_height = 0.15
        btn_y = 0.3

        # 上一条
        ax_btn_prev = self.fig.add_axes([0.15, btn_y, btn_width, btn_height])
        btn_prev = Button(ax_btn_prev, '< 上一条')
        btn_prev.on_clicked(self.prev_sample)

        # 自动播放
        ax_btn_auto = self.fig.add_axes([0.25, btn_y, btn_width, btn_height])
        self.btn_auto = Button(ax_btn_auto, '>> 播放')
        self.btn_auto.on_clicked(self.toggle_auto)

        # 下一条
        ax_btn_next = self.fig.add_axes([0.35, btn_y, btn_width, btn_height])
        btn_next = Button(ax_btn_next, '下一条 >')
        btn_next.on_clicked(self.next_sample)

        # 随机跳转
        ax_btn_random = self.fig.add_axes([0.45, btn_y, btn_width, btn_height])
        btn_random = Button(ax_btn_random, '随机?')
        btn_random.on_clicked(self.random_sample)

        # 速度滑块
        ax_speed = self.fig.add_axes([0.55, btn_y + 0.05, 0.25, 0.05])
        self.speed_slider = Slider(ax_speed, '播放速度', 0.2, 3.0, valinit=1.0, valstep=0.1)
        self.speed_slider.on_changed(self.update_speed)

        # 状态信息
        self.status_text = ax_controls.text(0.5, 0.7, f'样本 1 / {len(y_test)}', ha='center', va='center',
                                             fontsize=12, fontweight='bold')
        self.info_text = ax_controls.text(0.5, 0.0, '', ha='center', va='center',
                                          fontsize=10, color='gray')

        # 参数量显示
        params = model.count_params()
        self.ax_model.texts[1].set_text(f'双通道CNN+GRU\n参数量: {params:,}')

        # 加载第一个样本
        self.update_display(0)

        # 定时器用于自动播放
        self.timer = self.fig.canvas.new_timer(interval=1000)
        self.timer.add_callback(self.auto_step)

    def update_display(self, idx):
        """更新显示"""
        self.current_idx = idx
        x_fhr_raw = X_test[idx, :, 0]
        x_uc_raw = X_test[idx, :, 1]
        true_label = y_test[idx]

        # 预处理
        fhr_clean, uc_clean, hand_feat = preprocess_signal(x_fhr_raw, x_uc_raw)

        # 模型预测
        prob = model.predict([fhr_clean, uc_clean, hand_feat], verbose=0)[0][0]
        pred_label = 1 if prob >= 0.45 else 0

        # 更新胎心率图
        fhr_bpm = x_fhr_raw * 150 + 50
        self.line_fhr.set_data(range(256), fhr_bpm)
        self.ax_fhr.relim()
        self.ax_fhr.autoscale_view()

        # 更新宫缩图
        uc_value = x_uc_raw * 100
        self.line_uc.set_data(range(256), uc_value)
        self.ax_uc.relim()
        self.ax_uc.autoscale_view()

        # 更新概率显示
        color = 'red' if prob >= 0.45 else 'green'
        self.prob_text.set_text(f'{prob*100:.1f}%')
        self.prob_text.set_color(color)

        # 更新诊断结果
        if pred_label == 0:
            self.result_text.set_text('[OK] 正常')
            self.result_text.set_color('green')
            self.ax_result.set_facecolor('#E8F5E9')
        else:
            self.result_text.set_text('[!!] 异常')
            self.result_text.set_color('red')
            self.ax_result.set_facecolor('#FFEBEE')

        # 更新真实验结果
        self.ax_truth.set_facecolor('#E0E0E0')
        if true_label == 0:
            self.truth_text.set_text(f'真实: 正常\n({"正确" if pred_label == 0 else "错误"})')
            self.truth_text.set_color('green' if pred_label == 0 else 'red')
        else:
            self.truth_text.set_text(f'真实: 异常\n({"正确" if pred_label == 1 else "错误"})')
            self.truth_text.set_color('red' if pred_label == 1 else 'red')

        # 更新状态
        self.status_text.set_text(f'样本 {idx + 1} / {len(y_test)}')
        self.info_text.set_text(
            f'模型预测: {"异常" if pred_label == 1 else "正常"} | '
            f'概率: {prob:.2%} | '
            f'真实验: {"异常" if true_label == 1 else "正常"}'
        )

        # 模型推理动画效果
        self.ax_model.set_facecolor('#FFF8E1')
        self.fig.canvas.draw()

    def prev_sample(self, event):
        """上一条"""
        idx = (self.current_idx - 1) % len(y_test)
        self.update_display(idx)

    def next_sample(self, event):
        """下一条"""
        idx = (self.current_idx + 1) % len(y_test)
        self.update_display(idx)

    def random_sample(self, event):
        """随机样本"""
        idx = np.random.randint(0, len(y_test))
        self.update_display(idx)

    def toggle_auto(self, event):
        """切换自动播放"""
        self.auto_mode = not self.auto_mode
        if self.auto_mode:
            self.btn_auto.label.set_text('|| 暂停')
            interval = int(1000 / self.auto_speed)
            self.timer.interval = interval
            self.timer.start()
        else:
            self.btn_auto.label.set_text('>> 播放')
            self.timer.stop()

    def auto_step(self):
        """自动步进"""
        if self.auto_mode:
            idx = (self.current_idx + 1) % len(y_test)
            self.update_display(idx)

    def update_speed(self, val):
        """更新播放速度"""
        self.auto_speed = val
        if self.auto_mode:
            self.timer.interval = int(1000 / val)

    def show(self):
        """显示界面"""
        plt.show()


# ===================== 4. 启动演示 =====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("胎心信号异常检测 - 端到端测试系统")
    print("="*60)
    print("\n操作说明:")
    print("  [< 上一条 / 下一条 >] : 逐条查看样本")
    print("  [自动播放]           : 自动切换样本")
    print("  [随机样本]           : 随机跳转到任意样本")
    print("  播放速度滑块         : 调整自动播放速度")
    print("\n显示内容:")
    print("  [设备输入端] : 胎心率(FHR)和宫缩压(UC)原始信号")
    print("  [算法模型]  : CNN+GRU双通道异常检测模型")
    print("  [设备输出端] : 异常概率和诊断结论")
    print("="*60 + "\n")

    demo = EndToEndDemo()
    demo.show()
