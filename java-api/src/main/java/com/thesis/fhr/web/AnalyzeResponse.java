package com.thesis.fhr.web;

public record AnalyzeResponse(
		String recordId,
		String status,
		String message,
		String nextStep
) {
	/**
	 * 步骤 2：分析触发
	 */
	public static AnalyzeResponse analyzing(String recordId) {
		return new AnalyzeResponse(
				recordId,
				"ANALYZING",
				"🔄 正在调用 CNN-GRU 模型进行胎心分析，请稍候...",
				"请稍等几秒后访问 GET /api/v1/results/" + recordId + " 获取结果"
		);
	}

	/**
	 * 步骤 2 完成：分析完成
	 */
	public static AnalyzeResponse done(String recordId) {
		return new AnalyzeResponse(
				recordId,
				"DONE",
				"✅ 分析完成！",
				"请访问 GET /api/v1/results/" + recordId + " 查看详细结果"
		);
	}

	/**
	 * 冲突：正在分析中
	 */
	public static AnalyzeResponse conflict(String recordId) {
		return new AnalyzeResponse(
				recordId,
				"ANALYZING",
				"⏳ 该记录正在分析中，请稍候...",
				null
		);
	}
}
