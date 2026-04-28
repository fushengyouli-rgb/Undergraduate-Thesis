/**
 * 胎心监护模拟器 - 前端主脚本
 * 功能：生成模拟胎心数据、绘制曲线、调用Java API、追踪数据链路
 */

// 配置参数
const CONFIG = {
    // 数据参数
    FHR_BASE: 140,           // 胎心基线 (bpm)
    FHR_VARIABILITY: 15,     // 基线变异幅度
    UC_BASE: 5,              // 宫缩基线
    SAMPLE_RATE: 4,          // 采样率 Hz (与Python脚本FS=4.0一致)
    WINDOW_SIZE: 256,        // 窗口大小
    POINTS_PER_SECOND: 4,    // 每秒采样点数
    
    // API配置
    API_BASE_URL: '/api/v1',
    PYTHON_API_URL: null,    // 从后端配置读取
    
    // UI状态
    MAX_POINTS_DISPLAY: 1024, // 显示的最大点数
};

// 全局状态
let state = {
    // 数据缓存
    fhrData: [],      // FHR数据数组 (bpm)
    ucData: [],       // UC数据数组
    timestamps: [],   // 时间戳 (秒)
    
    // 模拟状态
    isSimulating: false,
    simulationInterval: null,
    currentTime: 0,
    
    // 会话管理
    currentRecordId: null,
    analysisStatus: null, // 'PENDING', 'ANALYZING', 'COMPLETED', 'FAILED'
    
    // 连接状态
    apiConnected: false,
    pythonConnected: false,
};

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initCanvases();
    initEventListeners();
    checkConnections();
    addTraceLog('系统初始化完成', 'info');
});

/**
 * 初始化Canvas画布
 */
function initCanvases() {
    const fhrCanvas = document.getElementById('fhrCanvas');
    const ucCanvas = document.getElementById('ucCanvas');
    
    // 设置实际尺寸
    resizeCanvas(fhrCanvas);
    resizeCanvas(ucCanvas);
    
    window.addEventListener('resize', () => {
        resizeCanvas(fhrCanvas);
        resizeCanvas(ucCanvas);
        if (state.fhrData.length > 0) {
            drawCurves();
        }
    });
}

function resizeCanvas(canvas) {
    const container = canvas.parentElement;
    canvas.width = container.clientWidth;
    canvas.height = container.clientHeight;
}

/**
 * 初始化事件监听
 */
function initEventListeners() {
    // 生成模拟数据
    document.getElementById('btnGenerate').addEventListener('click', generateSimulatedData);
    
    // 开始/停止模拟
    document.getElementById('btnStartSim').addEventListener('click', startSimulation);
    document.getElementById('btnStopSim').addEventListener('click', stopSimulation);
    
    // 清空数据
    document.getElementById('btnClear').addEventListener('click', clearAllData);
    
    // 上传并分析
    document.getElementById('btnUploadAnalyze').addEventListener('click', uploadAndAnalyze);
    
    // 定时检查连接状态
    setInterval(checkConnections, 5000);
}

/**
 * 生成模拟胎心数据
 * 使用真实的生理参数生成逼真的FHR和UC信号
 */
function generateSimulatedData() {
    addTraceLog('生成模拟胎心数据...', 'info');
    
    // 清空旧数据
    state.fhrData = [];
    state.ucData = [];
    state.timestamps = [];
    state.currentTime = 0;
    
    const totalSeconds = 600; // 10分钟数据 (600秒 * 4点/秒 = 2400点)
    const numSamples = totalSeconds * CONFIG.POINTS_PER_SECOND;
    
    // 生成时间序列
    for (let i = 0; i < numSamples; i++) {
        const t = i / CONFIG.POINTS_PER_SECOND;
        state.timestamps.push(t);
        
        // === 1. 生成FHR (胎心率) ===
        let fhr = CONFIG.FHR_BASE;
        
        // 基线变异 (短周期变异 ~0.05-0.1Hz)
        fhr += Math.sin(2 * Math.PI * 0.1 * t) * (CONFIG.FHR_VARIABILITY * 0.5);
        fhr += Math.sin(2 * Math.PI * 0.25 * t) * (CONFIG.FHR_VARIABILITY * 0.3);
        
        // 加速 (偶发)
        if (Math.random() < 0.02) { // 2%概率
            const startIdx = i;
            for (let j = 0; j < 30; j++) { // 15秒加速
                if (i + j < numSamples) {
                    state.fhrData.push(fhr + 15 * Math.exp(-j * j / (2 * 10 * 10)));
                }
            }
            i += 29;
            continue;
        }
        
        // 减速 (偶发 - 模拟异常)
        if (Math.random() < 0.015) { // 1.5%概率
            const depth = 20 + Math.random() * 20; // 20-40 bpm下降
            const duration = 20 + Math.random() * 30; // 10-20秒
            for (let j = 0; j < duration; j++) {
                if (i + j < numSamples) {
                    state.fhrData.push(fhr - depth * Math.exp(-j * j / (2 * (duration/4) * (duration/4))));
                }
            }
            i += duration - 1;
            continue;
        }
        
        // 随机噪声
        fhr += (Math.random() - 0.5) * 8;
        
        // 限制范围
        fhr = Math.max(110, Math.min(160, fhr));
        state.fhrData.push(fhr);
        
        // === 2. 生成UC (宫缩压力) ===
        let uc = CONFIG.UC_BASE + Math.sin(2 * Math.PI * 0.05 * t) * 3; // 基础低频波动
        
        // 宫缩波 (每3-5分钟一次)
        const contractionPhase = (t % 300) / 300; // 5分钟周期
        if (contractionPhase < 0.15) { // 宫缩持续45秒
            uc += 30 * Math.sin(2 * Math.PI * contractionPhase / 0.15 * 0.5);
        }
        
        // 随机噪声
        uc += (Math.random() - 0.5) * 5;
        uc = Math.max(0, uc);
        state.ucData.push(uc);
    }
    
    // 更新UI
    document.getElementById('sampleCount').textContent = state.fhrData.length;
    document.getElementById('sampleDuration').textContent = totalSeconds + 's';
    document.getElementById('btnStartSim').disabled = false;
    
    // 绘制曲线
    drawCurves();
    addTraceLog(`生成了 ${numSamples} 个数据点 (${totalSeconds}秒)`, 'success');
}

/**
 * 开始实时模拟
 */
function startSimulation() {
    if (state.isSimulating) return;
    
    addTraceLog('开始实时模拟...', 'info');
    state.isSimulating = true;
    
    document.getElementById('btnStartSim').disabled = true;
    document.getElementById('btnStopSim').disabled = false;
    document.getElementById('btnGenerate').disabled = true;
    document.getElementById('btnUploadAnalyze').disabled = true;
    
    // 每250ms更新一次 (每秒4个点)
    state.simulationInterval = setInterval(() => {
        if (state.currentTime >= state.timestamps.length) {
            stopSimulation();
            return;
        }
        
        updateRealtimeInfo();
        scrollToLatest();
        
        state.currentTime++;
    }, 250);
}

/**
 * 停止模拟
 */
function stopSimulation() {
    if (!state.isSimulating) return;
    
    clearInterval(state.simulationInterval);
    state.isSimulating = false;
    
    addTraceLog('模拟停止', 'info');
    document.getElementById('btnStartSim').disabled = false;
    document.getElementById('btnStopSim').disabled = true;
    document.getElementById('btnGenerate').disabled = false;
    document.getElementById('btnUploadAnalyze').disabled = false;
}

/**
 * 更新实时信息显示
 */
function updateRealtimeInfo() {
    if (state.fhrData.length === 0) return;
    
    const idx = Math.min(state.currentTime, state.fhrData.length - 1);
    const currentFhr = state.fhrData[idx];
    const currentUc = state.ucData[idx];
    
    document.getElementById('realtimeFhr').textContent = 
        currentFhr.toFixed(1) + ' bpm';
    // 可以扩展显示UC值
}

/**
 * 滚动���最新数据
 */
function scrollToLatest() {
    // 可以实现在曲线上的扫描线效果
}

/**
 * 绘制双通道曲线
 */
function drawCurves() {
    const fhrCanvas = document.getElementById('fhrCanvas');
    const ucCanvas = document.getElementById('ucCanvas');
    
    drawSingleCurve(fhrCanvas, state.fhrData, '#00ff88', 60, 180);
    drawSingleCurve(ucCanvas, state.ucData, '#ff6b6b', 0, 60);
}

/**
 * 绘制单条曲线
 */
function drawSingleCurve(canvas, data, color, minY, maxY) {
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    
    // 清空
    ctx.clearRect(0, 0, width, height);
    
    if (data.length === 0) return;
    
    // 绘制网格
    drawGrid(ctx, width, height);
    
    // 计算显示范围
    const displayEnd = state.currentTime || data.length;
    const displayStart = Math.max(0, displayEnd - CONFIG.MAX_POINTS_DISPLAY);
    const visibleData = data.slice(displayStart, displayEnd);
    
    // 坐标转换
    const xScale = width / CONFIG.MAX_POINTS_DISPLAY;
    const yScale = height / (maxY - minY);
    
    // 绘制曲线
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    
    visibleData.forEach((value, i) => {
        const x = i * xScale;
        const y = height - (value - minY) * yScale;
        
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });
    
    ctx.stroke();
    
    // 绘制当前值标记
    if (state.isSimulating && visibleData.length > 0) {
        const lastIdx = visibleData.length - 1;
        const lastX = lastIdx * xScale;
        const lastY = height - (visibleData[lastIdx] - minY) * yScale;
        
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(lastX, lastY, 4, 0, Math.PI * 2);
        ctx.fill();
    }
}

/**
 * 绘制网格背景
 */
function drawGrid(ctx, width, height) {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
    ctx.lineWidth = 1;
    
    // 水平线
    for (let y = 0; y < height; y += 40) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
    }
    
    // 垂直线
    for (let x = 0; x < width; x += 40) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
    }
}

/**
 * 检查后端连接状态
 */
async function checkConnections() {
    try {
        // 检查Java API
        const apiResponse = await fetch(`${CONFIG.API_BASE_URL}/health`, {
            method: 'GET',
            headers: { 'Accept': 'application/json' }
        });
        state.apiConnected = apiResponse.ok;
        
        // Python连接状态通过Java API间接判断
        state.pythonConnected = state.apiConnected; // 简化处理
        
    } catch (error) {
        state.apiConnected = false;
        state.pythonConnected = false;
    }
    
    // 更新UI指示器
    updateConnectionIndicator();
}

/**
 * 更新连接状态显示
 */
function updateConnectionIndicator() {
    const indicator = document.getElementById('systemStatus');
    if (state.apiConnected && state.pythonConnected) {
        indicator.innerHTML = '<span class="dot"></span> 系统就绪';
        indicator.className = 'status-indicator connected';
    } else {
        indicator.innerHTML = '<span class="dot" style="background: #e74c3c;"></span> 连接异常';
        indicator.className = 'status-indicator error';
    }
}

/**
 * 上传数据并触发分析
 */
async function uploadAndAnalyze() {
    if (state.fhrData.length === 0) {
        alert('请先生成模拟数据！');
        return;
    }
    
    addTraceLog('开始上传数据...', 'info');
    document.getElementById('btnUploadAnalyze').disabled = true;
    document.getElementById('analysisStatus').textContent = '上传中...';
    
    try {
        // 步骤1: 上传遥测数据
        const uploadResponse = await fetch(`${CONFIG.API_BASE_URL}/telemetry`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                recordId: generateRecordId(),
                fhrSamples: state.fhrData.slice(0, 256).map(v => Math.round(v)), // 发送前256个点
                ucSamples: state.ucData.slice(0, 256).map(v => parseFloat(v.toFixed(2))),
                sampleRate: CONFIG.SAMPLE_RATE
            })
        });
        
        if (!uploadResponse.ok) throw new Error('上传失败');
        
        const uploadResult = await uploadResponse.json();
        state.currentRecordId = uploadResult.recordId;
        document.getElementById('recordIdDisplay').textContent = state.currentRecordId;
        
        addTraceLog(`数据上传成功 - RecordId: ${state.currentRecordId}`, 'success');
        document.getElementById('analysisStatus').textContent = '分析中...';
        
        // 步骤2: 触发分析
        const analyzeResponse = await fetch(`${CONFIG.API_BASE_URL}/analyze/${state.currentRecordId}`, {
            method: 'POST'
        });
        
        if (!analyzeResponse.ok) throw new Error('分析触发失败');
        
        addTraceLog('分析任务已提交', 'success');
        
        // 步骤3: 轮询结果
        pollAnalysisResult();
        
    } catch (error) {
        addTraceLog('错误: ' + error.message, 'error');
        document.getElementById('analysisStatus').textContent = '失败';
        document.getElementById('btnUploadAnalyze').disabled = false;
    }
}

/**
 * 轮询分析结果
 */
async function pollAnalysisResult() {
    const maxAttempts = 20;
    let attempts = 0;
    
    const poll = async () => {
        try {
            const response = await fetch(`${CONFIG.API_BASE_URL}/results/${state.currentRecordId}`);
            if (!response.ok) throw new Error('查询失败');
            
            const result = await response.json();
            
            if (result.status === 'COMPLETED') {
                // 分析完成
                displayAnalysisResult(result.result);
                addTraceLog('分析完成', 'success');
                document.getElementById('btnUploadAnalyze').disabled = false;
            } else if (result.status === 'FAILED') {
                // 分析失败
                addTraceLog('分析失败: ' + result.errorMessage, 'error');
                document.getElementById('analysisStatus').textContent = '失败';
                document.getElementById('btnUploadAnalyze').disabled = false;
            } else {
                // 仍在处理中
                attempts++;
                if (attempts < maxAttempts) {
                    setTimeout(poll, 1000);
                    addTraceLog(`轮询中... (${attempts}/${maxAttempts})`, 'info');
                } else {
                    throw new Error('超时');
                }
            }
        } catch (error) {
            addTraceLog('轮询错误: ' + error.message, 'error');
            document.getElementById('btnUploadAnalyze').disabled = false;
        }
    };
    
    poll();
}

/**
 * 显示分析结果
 */
function displayAnalysisResult(result) {
    if (!result) {
        addTraceLog('未获取到分析结果', 'error');
        return;
    }
    
    document.getElementById('analysisStatus').textContent = '完成';
    document.getElementById('resultSection').style.display = 'block';
    
    const riskLevel = document.getElementById('riskLevel');
    riskLevel.textContent = result.risk || 'NORMAL';
    riskLevel.className = 'risk-level ' + getRiskClass(result.anomaly);
    
    document.getElementById('confidenceValue').textContent = 
        (result.confidence * 100).toFixed(1) + '%';
    document.getElementById('resultDetail').textContent = result.detail || '无异常';
    
    // 计算API延迟
    const latency = Date.now() - (state.requestStartTime || Date.now());
    document.getElementById('apiLatency').textContent = latency + 'ms';
}

/**
 * 根据异常分数获取风险等级样式
 */
function getRiskClass(anomalyScore) {
    if (anomalyScore < 0.45) return 'normal';
    if (anomalyScore < 0.7) return 'warning';
    return 'danger';
}

/**
 * 添加链路追踪日志
 */
function addTraceLog(message, type = 'normal') {
    const traceLog = document.getElementById('traceLog');
    const timestamp = new Date().toLocaleTimeString();
    
    // 移除"等待"提示
    const emptyMsg = traceLog.querySelector('.trace-item.empty');
    if (emptyMsg) emptyMsg.remove();
    
    const item = document.createElement('div');
    item.className = `trace-item ${type}`;
    item.textContent = `[${timestamp}] ${message}`;
    
    traceLog.appendChild(item);
    traceLog.scrollTop = traceLog.scrollHeight;
}

/**
 * 清空所有数据
 */
function clearAllData() {
    stopSimulation();
    
    state.fhrData = [];
    state.ucData = [];
    state.timestamps = [];
    state.currentTime = 0;
    state.currentRecordId = null;
    state.analysisStatus = null;
    
    document.getElementById('sampleCount').textContent = '0';
    document.getElementById('sampleDuration').textContent = '0s';
    document.getElementById('realtimeFhr').textContent = '-- bpm';
    document.getElementById('recordIdDisplay').textContent = '--';
    document.getElementById('analysisStatus').textContent = '--';
    document.getElementById('resultSection').style.display = 'none';
    document.getElementById('traceLog').innerHTML = 
        '<div class="trace-item empty">等待数据传输...</div>';
    
    // 清空画布
    const fhrCanvas = document.getElementById('fhrCanvas');
    const ucCanvas = document.getElementById('ucCanvas');
    fhrCanvas.getContext('2d').clearRect(0, 0, fhrCanvas.width, fhrCanvas.height);
    ucCanvas.getContext('2d').clearRect(0, 0, ucCanvas.width, ucCanvas.height);
    
    addTraceLog('数据已清空', 'info');
}

/**
 * 生成记录ID
 */
function generateRecordId() {
    return 'rec_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
}

/**
 * 格式化时间
 */
function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}
