package com.thesis.fhr.web;

import com.thesis.fhr.domain.AnalysisResult;

public record ResultResponse(
		String recordId,
		String status,
		String message,
		AnalysisResult result,
		String nextStep
) {
	/**
	 * 步骤 3：获取结果
	 */
	public static ResultResponse from(String recordId, String status, AnalysisResult result, String message) {
		String displayMessage;
		String next = null;

		switch (status) {
			case "RECEIVED" -> {
				displayMessage = "📡 数据已接收，等待分析...";
				next = "请先调用 POST /api/v1/analyze/" + recordId + " 触发分析";
			}
			case "ANALYZING" -> {
				displayMessage = "🔄 模型分析中，请稍候...";
				next = "稍后重新访问 GET /api/v1/results/" + recordId + " 获取结果";
			}
			case "FAILED" -> {
				displayMessage = "❌ 分析失败: " + message;
				next = null;
			}
			case "DONE" -> {
				if (result != null) {
					String levelDesc = switch (result.abnormalLevel()) {
						case 0 -> "✅ 正常";
						case 1 -> "⚠️ 可疑";
						case 2 -> "🚨 异常";
						default -> "未知";
					};
					String confPercent = String.format("%.1f%%", result.confidence() * 100);
					displayMessage = levelDesc + " | 异常置信度: " + confPercent;
				} else {
					displayMessage = "✅ 分析完成";
				}
				next = null;
			}
			default -> {
				displayMessage = message != null ? message : "状态: " + status;
			}
		}

		return new ResultResponse(recordId, status, displayMessage, result, next);
	}
}
