package com.thesis.fhr.web;

import java.time.Instant;

public record TelemetryIngestResponse(
		String recordId,
		Instant receivedAt,
		String message,
		String nextStep,
		int sampleCount
) {
	/**
	 * 步骤 1：数据接收成功
	 */
	public static TelemetryIngestResponse received(String recordId, Instant receivedAt, int sampleCount) {
		return new TelemetryIngestResponse(
				recordId,
				receivedAt,
				"✅ 数据接收成功 | 共 " + sampleCount + " 个胎心采样点",
				"请访问 GET /api/v1/results/" + recordId + " 查看分析结果",
				sampleCount
		);
	}
}
