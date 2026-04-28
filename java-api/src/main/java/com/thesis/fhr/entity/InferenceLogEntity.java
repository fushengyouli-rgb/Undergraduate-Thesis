package com.thesis.fhr.entity;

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

/**
 * 模型推理日志实体
 * 对应数据库表 inference_log
 */
@Entity
@Table(name = "inference_log")
public class InferenceLogEntity {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	@Column(name = "id")
	private Long id;

	@ManyToOne
	@JoinColumn(name = "record_id", referencedColumnName = "record_id", nullable = false)
	private TelemetrySessionEntity session;

	@Column(name = "timestamp", nullable = false)
	private Instant timestamp;

	@Enumerated(EnumType.STRING)
	@Column(name = "event_type", length = 50, nullable = false)
	private EventType eventType;

	@Column(name = "message", columnDefinition = "TEXT")
	private String message;

	@Column(name = "duration_ms")
	private Integer durationMs;

	@Column(name = "metadata", columnDefinition = "JSON")
	private String metadata;

	public InferenceLogEntity() {
	}

	@PrePersist
	protected void onCreate() {
		if (timestamp == null) {
			timestamp = Instant.now();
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

	public Instant getTimestamp() {
		return timestamp;
	}

	public void setTimestamp(Instant timestamp) {
		this.timestamp = timestamp;
	}

	public EventType getEventType() {
		return eventType;
	}

	public void setEventType(EventType eventType) {
		this.eventType = eventType;
	}

	public String getMessage() {
		return message;
	}

	public void setMessage(String message) {
		this.message = message;
	}

	public Integer getDurationMs() {
		return durationMs;
	}

	public void setDurationMs(Integer durationMs) {
		this.durationMs = durationMs;
	}

	public String getMetadata() {
		return metadata;
	}

	public void setMetadata(String metadata) {
		this.metadata = metadata;
	}

	/**
	 * 事件类型枚举
	 */
	public enum EventType {
		INGEST,
		ANALYZE_START,
		ANALYZE_COMPLETE,
		ANALYZE_ERROR
	}
}
