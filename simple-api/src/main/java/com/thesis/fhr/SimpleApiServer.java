package com.thesis.fhr;

import com.sun.net.httpserver.*;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.*;

/**
 * 胎心信号异常检测 - J2EE 模拟端
 * 
 * 完整闭环流程:
 * 1. 虚拟设备输入端 - 模拟胎心监护仪生成数据
 * 2. J2EE API 接收端 - 接收并转发数据
 * 3. Python 算法层 - CNN-GRU 模型推理
 * 4. J2EE API 输出端 - 返回检测结果
 */
public class SimpleApiServer {

    private static final String PYTHON_API_URL = "http://127.0.0.1:5000/infer";
    private static final int PORT = 8080;
    
    public static void main(String[] args) throws Exception {
        HttpServer server = HttpServer.create(new InetSocketAddress(PORT), 0);
        
        // 端点1: 虚拟设备输入端 - 生成模拟胎心数据
        server.createContext("/api/v1/device/generate", exchange -> {
            try {
                printHeader("=== 虚拟设备输入端 ===");
                
                // 模拟设备生成胎心数据
                double[] fhrSamples = generateFhrSamples();
                
                // 创建遥测数据
                Map<String, Object> telemetry = new HashMap<>();
                telemetry.put("deviceId", "FHR-DEVICE-" + UUID.randomUUID().toString().substring(0, 6).toUpperCase());
                telemetry.put("timestamp", Instant.now().toEpochMilli());
                telemetry.put("fhrSamples", fhrSamples);
                telemetry.put("sampleRate", 4.0);
                
                printDeviceData(telemetry);
                
                // 发送到Python算法层
                printHeader("=== 调用 Python 算法层 ===");
                Map<String, Object> result = callPythonApi(fhrSamples);
                
                // 输出端显示结果
                printHeader("=== 设备输出端 ===");
                printResult(result);
                
                // 返回完整闭环结果
                Map<String, Object> response = new HashMap<>();
                response.put("input", telemetry);
                response.put("analysis", result);
                response.put("loopCompleted", true);
                
                String json = toJson(response);
                sendResponse(exchange, 200, json);
                
            } catch (Exception e) {
                e.printStackTrace();
                sendResponse(exchange, 500, "{\"error\":\"" + e.getMessage() + "\"}");
            }
        });

        // 端点2: 直接胎心检测
        server.createContext("/api/v1/analyze", exchange -> {
            try {
                if ("POST".equals(exchange.getRequestMethod())) {
                    String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
                    printHeader("收到胎心数据请求");
                    
                    // 解析fhrSamples
                    double[] fhrSamples = parseFhrSamples(body);
                    
                    // 调用Python算法
                    Map<String, Object> result = callPythonApi(fhrSamples);
                    
                    printHeader("检测结果");
                    printResult(result);
                    
                    sendResponse(exchange, 200, toJson(result));
                } else {
                    sendResponse(exchange, 405, "{\"error\":\"Method not allowed\"}");
                }
            } catch (Exception e) {
                e.printStackTrace();
                sendResponse(exchange, 500, "{\"error\":\"" + e.getMessage() + "\"}");
            }
        });

        // 端点3: 健康检查
        server.createContext("/api/v1/health", exchange -> {
            Map<String, Object> health = new HashMap<>();
            health.put("status", "ok");
            health.put("service", "J2EE-FHR-Simulator");
            health.put("pythonServiceAlive", checkPythonHealth());
            health.put("timestamp", Instant.now().toString());
            health.put("loopClosed", true);
            sendResponse(exchange, 200, toJson(health));
        });

        // 端点4: 批量模拟
        server.createContext("/api/v1/device/batch", exchange -> {
            try {
                int count = 5;
                List<Map<String, Object>> results = new ArrayList<>();
                long totalTime = 0;
                
                printHeader("=== 批量模拟测试 (共" + count + "次) ===");
                
                for (int i = 0; i < count; i++) {
                    double[] fhrSamples = generateFhrSamples();
                    long start = System.currentTimeMillis();
                    Map<String, Object> result = callPythonApi(fhrSamples);
                    long elapsed = System.currentTimeMillis() - start;
                    totalTime += elapsed;
                    
                    Map<String, Object> batchResult = new HashMap<>();
                    batchResult.put("deviceId", "FHR-DEVICE-" + String.format("%03d", i+1));
                    batchResult.put("abnormalLevel", result.get("abnormalLevel"));
                    batchResult.put("confidence", result.get("confidence"));
                    batchResult.put("processingTimeMs", elapsed);
                    results.add(batchResult);
                    
                    System.out.println("  [" + (i+1) + "/" + count + "] 等级=" + result.get("abnormalLevel") 
                        + ", 置信度=" + String.format("%.2f%%", (Double)result.get("confidence")*100)
                        + ", 耗时=" + elapsed + "ms");
                }
                
                Map<String, Object> batchResponse = new HashMap<>();
                batchResponse.put("totalRequests", count);
                batchResponse.put("averageTimeMs", totalTime / (double) count);
                batchResponse.put("results", results);
                
                System.out.println("\n平均处理时间: " + String.format("%.2f", totalTime / (double) count) + "ms");
                
                sendResponse(exchange, 200, toJson(batchResponse));
                
            } catch (Exception e) {
                e.printStackTrace();
                sendResponse(exchange, 500, "{\"error\":\"" + e.getMessage() + "\"}");
            }
        });

        server.setExecutor(null);
        server.start();
        
        System.out.println();
        System.out.println("============================================================");
        System.out.println("  胎心信号异常检测 - J2EE 模拟端 (简易版)");
        System.out.println("============================================================");
        System.out.println();
        System.out.println("  虚拟设备输入端: http://localhost:" + PORT + "/api/v1/device/generate");
        System.out.println("  胎心检测接口:   http://localhost:" + PORT + "/api/v1/analyze (POST)");
        System.out.println("  健康检查:       http://localhost:" + PORT + "/api/v1/health");
        System.out.println("  批量模拟:       http://localhost:" + PORT + "/api/v1/device/batch");
        System.out.println();
        System.out.println("  Python算法服务: http://127.0.0.1:5000");
        System.out.println();
        System.out.println("  按 Ctrl+C 停止服务");
        System.out.println("============================================================");
        System.out.println();
    }
    
    /**
     * 模拟虚拟设备生成胎心数据
     */
    private static double[] generateFhrSamples() {
        double[] samples = new double[256];
        Random random = new Random();
        
        // 随机决定是否生成异常数据
        boolean isAbnormal = random.nextDouble() > 0.7;
        
        if (isAbnormal) {
            // 生成异常胎心信号（模拟减速）
            double baseFhr = 150 + random.nextDouble() * 20;
            for (int i = 0; i < 256; i++) {
                double progress = (double) i / 256;
                if (progress > 0.3 && progress < 0.7) {
                    samples[i] = baseFhr - 40 - random.nextGaussian() * 5; // 减速
                } else {
                    samples[i] = baseFhr + random.nextGaussian() * 5;
                }
                samples[i] = Math.max(100, Math.min(180, samples[i]));
            }
        } else {
            // 生成正常胎心信号
            double baseFhr = 140 + random.nextDouble() * 20;
            for (int i = 0; i < 256; i++) {
                samples[i] = baseFhr + random.nextGaussian() * 3;
                samples[i] = Math.max(110, Math.min(160, samples[i]));
            }
        }
        
        return samples;
    }
    
    /**
     * 调用Python算法API
     */
    private static Map<String, Object> callPythonApi(double[] fhrSamples) throws Exception {
        // 构建请求
        Map<String, Object> payload = new HashMap<>();
        List<Double> sampleList = new ArrayList<>();
        for (double d : fhrSamples) sampleList.add(d);
        payload.put("fhrSamples", sampleList);
        
        URL url = new URL(PYTHON_API_URL);
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setRequestMethod("POST");
        conn.setRequestProperty("Content-Type", "application/json");
        conn.setDoOutput(true);
        
        try (OutputStream os = conn.getOutputStream()) {
            os.write(toJson(payload).getBytes(StandardCharsets.UTF_8));
        }
        
        int responseCode = conn.getResponseCode();
        if (responseCode != 200) {
            throw new RuntimeException("Python API返回错误: " + responseCode);
        }
        
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
            StringBuilder response = new StringBuilder();
            String line;
            while ((line = reader.readLine()) != null) {
                response.append(line);
            }
            return parseJson(response.toString());
        }
    }
    
    /**
     * 检查Python服务健康状态
     */
    private static boolean checkPythonHealth() {
        try {
            URL url = new URL("http://127.0.0.1:5000/health");
            HttpURLConnection conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(1000);
            return conn.getResponseCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }
    
    private static double[] parseFhrSamples(String json) {
        // 简单的JSON解析
        List<Double> samples = new ArrayList<>();
        String marker = "\"fhrSamples\":[";
        int start = json.indexOf(marker);
        if (start >= 0) {
            start += marker.length();
            int end = json.indexOf("]", start);
            String nums = json.substring(start, end);
            for (String num : nums.split(",")) {
                samples.add(Double.parseDouble(num.trim()));
            }
        }
        return samples.stream().mapToDouble(Double::doubleValue).toArray();
    }
    
    private static Map<String, Object> parseJson(String json) {
        Map<String, Object> result = new HashMap<>();
        
        // 解析 abnormalLevel
        String levelMarker = "\"abnormalLevel\":";
        int levelStart = json.indexOf(levelMarker);
        if (levelStart >= 0) {
            levelStart += levelMarker.length();
            int levelEnd = json.indexOf(",", levelStart);
            if (levelEnd < 0) levelEnd = json.indexOf("}", levelStart);
            String levelStr = json.substring(levelStart, levelEnd).trim();
            if (levelStr.startsWith("\"")) levelStr = levelStr.substring(1);
            if (levelStr.endsWith("\"")) levelStr = levelStr.substring(0, levelStr.length()-1);
            try {
                result.put("abnormalLevel", Integer.parseInt(levelStr));
            } catch (NumberFormatException e) {
                // 尝试从周围文本提取数字
                String numStr = levelStr.replaceAll("[^0-9-]", "");
                if (!numStr.isEmpty()) {
                    result.put("abnormalLevel", Integer.parseInt(numStr));
                }
            }
        }
        
        // 解析 confidence
        String confMarker = "\"confidence\":";
        int confStart = json.indexOf(confMarker);
        if (confStart >= 0) {
            confStart += confMarker.length();
            int confEnd = json.indexOf(",", confStart);
            if (confEnd < 0) confEnd = json.indexOf("}", confStart);
            String confStr = json.substring(confStart, confEnd).trim();
            if (confStr.startsWith("\"")) confStr = confStr.substring(1);
            if (confStr.endsWith("\"")) confStr = confStr.substring(0, confStr.length()-1);
            try {
                result.put("confidence", Double.parseDouble(confStr));
            } catch (NumberFormatException e) {
                result.put("confidence", 0.5);
            }
        }
        
        // 解析 detail
        String detailMarker = "\"detail\":\"";
        int detailStart = json.indexOf(detailMarker);
        if (detailStart >= 0) {
            detailStart += detailMarker.length();
            int detailEnd = json.indexOf("\"", detailStart);
            result.put("detail", json.substring(detailStart, detailEnd));
        } else {
            result.put("detail", "");
        }
        
        return result;
    }
    
    private static String toJson(Map<String, Object> map) {
        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, Object> entry : map.entrySet()) {
            if (!first) sb.append(",");
            first = false;
            sb.append("\"").append(entry.getKey()).append("\":");
            Object value = entry.getValue();
            if (value instanceof String) {
                sb.append("\"").append(value).append("\"");
            } else if (value instanceof List) {
                sb.append("[");
                boolean firstItem = true;
                for (Object item : (List<?>) value) {
                    if (!firstItem) sb.append(",");
                    firstItem = false;
                    if (item instanceof Map) {
                        sb.append(toJson((Map<String, Object>) item));
                    } else {
                        sb.append(item);
                    }
                }
                sb.append("]");
            } else if (value instanceof double[]) {
                sb.append("[");
                boolean firstItem = true;
                for (double item : (double[]) value) {
                    if (!firstItem) sb.append(",");
                    firstItem = false;
                    sb.append(item);
                }
                sb.append("]");
            } else if (value instanceof Number) {
                sb.append(value);
            } else if (value instanceof Boolean) {
                sb.append(value);
            } else {
                sb.append("\"").append(value).append("\"");
            }
        }
        sb.append("}");
        return sb.toString();
    }
    
    private static void printHeader(String title) {
        System.out.println();
        System.out.println("============================================================");
        System.out.println("  " + title);
        System.out.println("============================================================");
    }
    
    private static void printDeviceData(Map<String, Object> telemetry) {
        System.out.println("  设备ID:    " + telemetry.get("deviceId"));
        System.out.println("  时间戳:    " + telemetry.get("timestamp"));
        Object samples = telemetry.get("fhrSamples");
        if (samples instanceof List) {
            System.out.println("  采样点数:  " + ((List<?>)samples).size());
        } else if (samples instanceof double[]) {
            System.out.println("  采样点数:  " + ((double[])samples).length);
        }
        System.out.println("  采样率:    " + telemetry.get("sampleRate") + " Hz");
    }
    
    private static void printResult(Map<String, Object> result) {
        int level = (Integer) result.getOrDefault("abnormalLevel", -1);
        double conf = (Double) result.getOrDefault("confidence", 0.0);
        String levelDesc = switch (level) {
            case 0 -> "正常";
            case 1 -> "可疑";
            case 2 -> "异常";
            default -> "未知";
        };
        System.out.println("  异常等级:  " + levelDesc + " (" + level + ")");
        System.out.println("  置信度:    " + String.format("%.2f%%", conf * 100));
        System.out.println("  详情:      " + result.getOrDefault("detail", "N/A"));
    }
    
    private static void sendResponse(HttpExchange exchange, int statusCode, String response) throws IOException {
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.sendResponseHeaders(statusCode, response.getBytes(StandardCharsets.UTF_8).length);
        try (OutputStream os = exchange.getResponseBody()) {
            os.write(response.getBytes(StandardCharsets.UTF_8));
        }
    }
}