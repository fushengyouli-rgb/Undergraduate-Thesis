package com.thesis.fhr.entity;

import java.time.Instant;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.Id;
import jakarta.persistence.PrePersist;
import jakarta.persistence.PreUpdate;
import jakarta.persistence.Table;

/**
 * 告警规则实体
 * 对应数据库表 alert_rule
 */
@Entity
@Table(name = "alert_rule")
public class AlertRuleEntity {

	@Id
	@Column(name = "id")
	private Integer id;

	@Column(name = "rule_name", length = 100, nullable = false)
	private String ruleName;

	@Enumerated(EnumType.STRING)
	@Column(name = "condition_type", length = 50, nullable = false)
	private ConditionType conditionType;

	@Column(name = "threshold_value", precision = 5, scale = 4)
	private Double thresholdValue;

	@Enumerated(EnumType.STRING)
	@Column(name = "alert_level", length = 20, nullable = false)
	private AlertLevel alertLevel;

	@Column(name = "is_enabled", nullable = false)
	private Boolean isEnabled = true;

	@Column(name = "notify_channels", columnDefinition = "JSON")
	private String notifyChannels;

	@Column(name = "created_at", nullable = false)
	private Instant createdAt;

	@Column(name = "updated_at", nullable = false)
	private Instant updatedAt;

	public AlertRuleEntity() {
	}

	@PrePersist
	protected void onCreate() {
		Instant now = Instant.now();
		if (createdAt == null) {
			createdAt = now;
		}
		if (updatedAt == null) {
			updatedAt = now;
		}
	}

	@PreUpdate
	protected void onUpdate() {
		updatedAt = Instant.now();
	}

	// Getters and Setters
	public Integer getId() {
		return id;
	}

	public void setId(Integer id) {
		this.id = id;
	}

	public String getRuleName() {
		return ruleName;
	}

	public void setRuleName(String ruleName) {
		this.ruleName = ruleName;
	}

	public ConditionType getConditionType() {
		return conditionType;
	}

	public void setConditionType(ConditionType conditionType) {
		this.conditionType = conditionType;
	}

	public Double getThresholdValue() {
		return thresholdValue;
	}

	public void setThresholdValue(Double thresholdValue) {
		this.thresholdValue = thresholdValue;
	}

	public AlertLevel getAlertLevel() {
		return alertLevel;
	}

	public void setAlertLevel(AlertLevel alertLevel) {
		this.alertLevel = alertLevel;
	}

	public Boolean getIsEnabled() {
		return isEnabled;
	}

	public void setIsEnabled(Boolean isEnabled) {
		this.isEnabled = isEnabled;
	}

	public String getNotifyChannels() {
		return notifyChannels;
	}

	public void setNotifyChannels(String notifyChannels) {
		this.notifyChannels = notifyChannels;
	}

	public Instant getCreatedAt() {
		return createdAt;
	}

	public void setCreatedAt(Instant createdAt) {
		this.createdAt = createdAt;
	}

	public Instant getUpdatedAt() {
		return updatedAt;
	}

	public void setUpdatedAt(Instant updatedAt) {
		this.updatedAt = updatedAt;
	}

	/**
	 * 条件类型枚举
	 */
	public enum ConditionType {
		LEVEL,
		CONFIDENCE,
		CUSTOM
	}

	/**
	 * 告警等级枚举
	 */
	public enum AlertLevel {
		INFO,
		WARNING,
		CRITICAL
	}
}
