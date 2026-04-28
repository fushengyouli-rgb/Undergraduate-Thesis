package com.thesis.fhr.entity;

import java.math.BigDecimal;
import java.time.Instant;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.PrePersist;
import jakarta.persistence.Table;

import com.thesis.fhr.entity.AlertRuleEntity.AlertLevel;

/**
 * 告警记录实体
 * 对应数据库表 alert_record
 */
@Entity
@Table(name = "alert_record")
public class AlertRecordEntity {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	@Column(name = "id")
	private Long id;

	@ManyToOne
	@JoinColumn(name = "record_id", referencedColumnName = "record_id", nullable = false)
	private TelemetrySessionEntity session;

	@Column(name = "rule_id")
	private Integer ruleId;

	@Enumerated(EnumType.STRING)
	@Column(name = "alert_level", length = 20, nullable = false)
	private AlertLevel alertLevel;

	@Column(name = "alert_message", columnDefinition = "TEXT", nullable = false)
	private String alertMessage;

	@Column(name = "triggered_value", precision = 8, scale = 4)
	private BigDecimal triggeredValue;

	@Column(name = "threshold", precision = 8, scale = 4)
	private BigDecimal threshold;

	@Enumerated(EnumType.STRING)
	@Column(name = "status", length = 20, nullable = false)
	private Status status = Status.PENDING;

	@Column(name = "notified", nullable = false)
	private Boolean notified = false;

	@Column(name = "created_at", nullable = false)
	private Instant createdAt;

	@Column(name = "resolved_at")
	private Instant resolvedAt;

	public AlertRecordEntity() {
	}

	@PrePersist
	protected void onCreate() {
		if (createdAt == null) {
			createdAt = Instant.now();
		}
	}

	// Getters and Setters
	public Long getId() {
		return id;
	}

	public void setId(Long id) {
		this.id = id;
	}

	public TelemetrySessionEntity getSession() {
		return session;
	}

	public void setSession(TelemetrySessionEntity session) {
		this.session = session;
	}

	public Integer getRuleId() {
		return ruleId;
	}

	public void setRuleId(Integer ruleId) {
		this.ruleId = ruleId;
	}

	public AlertLevel getAlertLevel() {
		return alertLevel;
	}

	public void setAlertLevel(AlertLevel alertLevel) {
		this.alertLevel = alertLevel;
	}

	public String getAlertMessage() {
		return alertMessage;
	}

	public void setAlertMessage(String alertMessage) {
		this.alertMessage = alertMessage;
	}

	public BigDecimal getTriggeredValue() {
		return triggeredValue;
	}

	public void setTriggeredValue(BigDecimal triggeredValue) {
		this.triggeredValue = triggeredValue;
	}

	public BigDecimal getThreshold() {
		return threshold;
	}

	public void setThreshold(BigDecimal threshold) {
		this.threshold = threshold;
	}

	public Status getStatus() {
		return status;
	}

	public void setStatus(Status status) {
		this.status = status;
	}

	public Boolean getNotified() {
		return notified;
	}

	public void setNotified(Boolean notified) {
		this.notified = notified;
	}

	public Instant getCreatedAt() {
		return createdAt;
	}

	public void setCreatedAt(Instant createdAt) {
		this.createdAt = createdAt;
	}

	public Instant getResolvedAt() {
		return resolvedAt;
	}

	public void setResolvedAt(Instant resolvedAt) {
		this.resolvedAt = resolvedAt;
	}

	/**
	 * 告警状态枚举
	 */
	public enum Status {
		PENDING,
		RESOLVED,
		ACKNOWLEDGED
	}
}
