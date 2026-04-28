package com.thesis.fhr.service;

import java.math.BigDecimal;
import java.util.List;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.cache.annotation.Cacheable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import com.thesis.fhr.domain.AnalysisResult;
import com.thesis.fhr.entity.AlertRecordEntity;
import com.thesis.fhr.entity.AlertRuleEntity;
import com.thesis.fhr.entity.AlertRuleEntity.AlertLevel;
import com.thesis.fhr.entity.AlertRuleEntity.ConditionType;
import com.thesis.fhr.entity.TelemetrySessionEntity;
import com.thesis.fhr.repository.AlertRecordRepository;
import com.thesis.fhr.repository.AlertRuleRepository;

import lombok.extern.slf4j.Slf4j;

/**
 * 告警服务
 */
@Service
@Slf4j
public class AlertService {

	private final AlertRuleRepository ruleRepository;
	private final AlertRecordRepository alertRepository;

	@Autowired
	public AlertService(AlertRuleRepository ruleRepository, AlertRecordRepository alertRepository) {
		this.ruleRepository = ruleRepository;
		this.alertRepository = alertRepository;
	}

	/**
	 * 检查并创建告警
	 */
	@Transactional
	public void checkAndCreateAlerts(TelemetrySessionEntity session, AnalysisResult result) {
		List<AlertRuleEntity> enabledRules = ruleRepository.findByIsEnabledTrue();

		for (AlertRuleEntity rule : enabledRules) {
			if (shouldTrigger(rule, result)) {
				createAlert(session, rule, result);
			}
		}
	}

	/**
	 * 判断是否应触发告警
	 */
	private boolean shouldTrigger(AlertRuleEntity rule, AnalysisResult result) {
		ConditionType conditionType = rule.getConditionType();
		double threshold = rule.getThresholdValue() != null ? rule.getThresholdValue() : 0;

		switch (conditionType) {
			case LEVEL:
				return result.abnormalLevel() >= threshold;
			case CONFIDENCE:
				return result.confidence() >= threshold;
			case CUSTOM:
				// 自定义规则：可以扩展更多判断逻辑
				return result.abnormalLevel() >= 1 && result.confidence() >= 0.6;
			default:
				return false;
		}
	}

	/**
	 * 创建告警记录
	 */
	private void createAlert(TelemetrySessionEntity session, AlertRuleEntity rule, AnalysisResult result) {
		AlertRecordEntity alert = new AlertRecordEntity();
		alert.setSession(session);
		alert.setRuleId(rule.getId());
		alert.setAlertLevel(rule.getAlertLevel());
		alert.setAlertMessage(buildAlertMessage(rule, result));
		alert.setTriggeredValue(BigDecimal.valueOf(
				rule.getConditionType() == ConditionType.LEVEL ? result.abnormalLevel() : result.confidence()));
		alert.setThreshold(BigDecimal.valueOf(rule.getThresholdValue()));
		alert.setStatus(AlertRecordEntity.Status.PENDING);
		alert.setNotified(false);

		alertRepository.save(alert);
		log.warn("触发告警: recordId={}, rule={}, level={}, confidence={}",
				session.getRecordId(), rule.getRuleName(), result.abnormalLevel(), result.confidence());
	}

	/**
	 * 构建告警消息
	 */
	private String buildAlertMessage(AlertRuleEntity rule, AnalysisResult result) {
		String levelDesc = switch (result.abnormalLevel()) {
			case 0 -> "正常";
			case 1 -> "可疑";
			case 2 -> "异常";
			default -> "未知";
		};

		return String.format("[%s] %s | 检测到胎心%s | 置信度: %.1f%% | 规则: %s",
				rule.getAlertLevel(), rule.getRuleName(), levelDesc,
				result.confidence() * 100, rule.getRuleName());
	}

	/**
	 * 获取会话的所有告警
	 */
	@Cacheable(value = "alerts", key = "#recordId")
	public List<AlertRecordEntity> getAlertsByRecordId(String recordId) {
		return alertRepository.findByRecordId(recordId);
	}

	/**
	 * 获取未处理的告警
	 */
	public List<AlertRecordEntity> getPendingAlerts() {
		return alertRepository.findByStatus(AlertRecordEntity.Status.PENDING);
	}

	/**
	 * 确认告警
	 */
	@Transactional
	public void acknowledgeAlert(Long alertId) {
		alertRepository.findById(alertId).ifPresent(alert -> {
			alert.setStatus(AlertRecordEntity.Status.ACKNOWLEDGED);
			alertRepository.save(alert);
		});
	}

	/**
	 * 解决告警
	 */
	@Transactional
	public void resolveAlert(Long alertId) {
		alertRepository.findById(alertId).ifPresent(alert -> {
			alert.setStatus(AlertRecordEntity.Status.RESOLVED);
			alert.setResolvedAt(java.time.Instant.now());
			alertRepository.save(alert);
		});
	}
}