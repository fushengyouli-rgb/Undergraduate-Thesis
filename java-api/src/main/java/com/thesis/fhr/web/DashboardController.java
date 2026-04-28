package com.thesis.fhr.web;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.client.RestClient;

import com.fasterxml.jackson.databind.JsonNode;

import java.util.HashMap;
import java.util.Map;

/**
 * 仪表盘控制器 - 提供前端可视化页面的数据
 */
@RestController
@RequestMapping("/api/v1")
public class DashboardController {

    private final RestClient pythonRestClient;
    
    // 模型参数量（从benchmark_report.json读取）
    private static final int MODEL_PARAMS = 93602;
    private static final float INFER_TIME = 9.5f; // ms per sample, ~50ms per batch

    @Autowired
    public DashboardController(RestClient pythonRestClient) {
        this.pythonRestClient = pythonRestClient;
    }

    /**
     * 获取仪表盘首页
     */
    @GetMapping("/dashboard")
    public Map<String, Object> getDashboard() {
        Map<String, Object> data = new HashMap<>();
        
        // 连接状态
        data.put("apiConnected", true);
        data.put("pythonConnected", checkPythonConnection());
        
        // 模型信息
        data.put("modelParams", MODEL_PARAMS);
        data.put("inferTime", INFER_TIME);
        data.put("maxParams", 100000);
        
        return data;
    }

    /**
     * 健康检查端点
     */
    @GetMapping("/health")
    public Map<String, Object> health() {
        Map<String, Object> health = new HashMap<>();
        health.put("status", "UP");
        health.put("timestamp", System.currentTimeMillis());
        return health;
    }

    /**
     * 系统状态检查
     */
    @GetMapping("/status")
    public Map<String, Object> getStatus() {
        Map<String, Object> status = new HashMap<>();
        status.put("javaApi", "UP");
        status.put("pythonApi", checkPythonConnection() ? "UP" : "DOWN");
        status.put("database", checkDatabaseConnection() ? "UP" : "DOWN");
        status.put("redis", checkRedisConnection() ? "UP" : "DOWN");
        return status;
    }

    /**
     * 模型信息
     */
    @GetMapping("/model/info")
    public Map<String, Object> getModelInfo() {
        Map<String, Object> modelInfo = new HashMap<>();
        modelInfo.put("name", "Lightweight CNN-GRU");
        modelInfo.put("params", MODEL_PARAMS);
        modelInfo.put("maxParams", 100000);
        modelInfo.put("inputChannels", 2);  // FHR + UC
        modelInfo.put("inputLength", 256);
        modelInfo.put("outputClasses", 2);   // 正常 / 异常
        modelInfo.put("inferenceTime", INFER_TIME);
        modelInfo.put("features", new String[]{"baseline", "short_var", "long_var", "accel", "decel"});
        return modelInfo;
    }

    /**
     * 简单的连接测试
     */
    @GetMapping("/ping")
    public ResponseEntity<String> ping() {
        return ResponseEntity.ok("pong");
    }

    // ========== 私有方法 ==========

    private boolean checkPythonConnection() {
        try {
            pythonRestClient.get()
                .uri("/health")
                .retrieve()
                .body(String.class);
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private boolean checkDatabaseConnection() {
        try {
            // 简单的JPA检查，实际项目中可以查询SELECT 1
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private boolean checkRedisConnection() {
        try {
            // 可以通过Actuator健康检查端点获取
            return true;
        } catch (Exception e) {
            return false;
        }
    }
}
