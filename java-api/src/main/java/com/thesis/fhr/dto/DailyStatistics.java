package com.thesis.fhr.dto;

import java.math.BigDecimal;
import java.time.Instant;

/**
 * 每日统计DTO
 */
public class DailyStatistics {

	private Instant statDate;
	private long totalSessions;
	private long completedSessions;
	private long failedSessions;
	private long abnormalCount;
	private long suspiciousCount;
	private long normalCount;
	private Double avgInferenceTimeMs;

	public DailyStatistics() {
	}

	public Instant getStatDate() {
		return statDate;
	}

	public void setStatDate(Instant statDate) {
		this.statDate = statDate;
	}

	public long getTotalSessions() {
		return totalSessions;
	}

	public void setTotalSessions(long totalSessions) {
		this.totalSessions = totalSessions;
	}

	public long getCompletedSessions() {
		return completedSessions;
	}

	public void setCompletedSessions(long completedSessions) {
		this.completedSessions = completedSessions;
	}

	public long getFailedSessions() {
		return failedSessions;
	}

	public void setFailedSessions(long failedSessions) {
		this.failedSessions = failedSessions;
	}

	public long getAbnormalCount() {
		return abnormalCount;
	}

	public void setAbnormalCount(long abnormalCount) {
		this.abnormalCount = abnormalCount;
	}

	public long getSuspiciousCount() {
		return suspiciousCount;
	}

	public void setSuspiciousCount(long suspiciousCount) {
		this.suspiciousCount = suspiciousCount;
	}

	public long getNormalCount() {
		return normalCount;
	}

	public void setNormalCount(long normalCount) {
		this.normalCount = normalCount;
	}

	public Double getAvgInferenceTimeMs() {
		return avgInferenceTimeMs;
	}

	public void setAvgInferenceTimeMs(Double avgInferenceTimeMs) {
		this.avgInferenceTimeMs = avgInferenceTimeMs;
	}

	/**
	 * 计算异常率
	 */
	public BigDecimal getAbnormalRate() {
		if (completedSessions == 0) {
			return BigDecimal.ZERO;
		}
		return BigDecimal.valueOf(abnormalCount).divide(
				BigDecimal.valueOf(completedSessions), 4, java.math.RoundingMode.HALF_UP);
	}

	/**
	 * 计算成功率
	 */
	public BigDecimal getSuccessRate() {
		if (totalSessions == 0) {
			return BigDecimal.ZERO;
		}
		return BigDecimal.valueOf(completedSessions).divide(
				BigDecimal.valueOf(totalSessions), 4, java.math.RoundingMode.HALF_UP);
	}
}
