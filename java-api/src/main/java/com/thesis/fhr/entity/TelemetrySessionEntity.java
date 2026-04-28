package com.thesis.fhr.entity;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.List;

import jakarta.persistence.CascadeType;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.FetchType;
import jakarta.persistence.Id;
import jakarta.persistence.OneToMany;
import jakarta.persistence.PrePersist;
import jakarta.persistence.PreUpdate;
import jakarta.persistence.Table;

import com.thesis.fhr.domain.SessionStatus;

/**
 * 胎心遥测会话实体
 * 对应数据库表 telemetry_session
 */
@Entity
@Table(name = "telemetry_session")
public class TelemetrySessionEntity {

	@Id
	@Column(name = "id", length = 36, nullable = false)
	private String id;

	@Column(name = "record_id", length = 36, nullable = false, unique = true)
	private String recordId;

	@Column(name = "created_at", nullable = false)
	private Instant createdAt;

	@Column(name = "updated_at", nullable = false)
	private Instant updatedAt;

	@Enumerated(EnumType.STRING)
	@Column(name = "status", length = 20, nullable = false)
	private SessionStatus status;

	@Column(name = "sample_count", nullable = false)
	private Integer sampleCount;

	@Column(name = "fhr_samples", columnDefinition = "LONGTEXT", nullable = false)
	private String fhrSamples;

	@Column(name = "uc_samples", columnDefinition = "LONGTEXT")
	private String ucSamples;

	@Column(name = "gestational_age")
	private Integer gestationalAge;

	@Column(name = "maternal_age")
	private Integer maternalAge;

	@Column(name = "parity")
	private Integer parity;

	@Column(name = "has_epidural")
	private Boolean hasEpidural;

	@Column(name = "diagnosis", length = 500)
	private String diagnosis;

	@Column(name = "error_message", columnDefinition = "TEXT")
	private String errorMessage;

	@Column(name = "abnormal_level")
	private Integer abnormalLevel;

	@Column(name = "confidence", precision = 5, scale = 4)
	private BigDecimal confidence;

	@Column(name = "detail", columnDefinition = "TEXT")
	private String detail;

	@Column(name = "inference_time_ms")
	private Integer inferenceTimeMs;

	@Column(name = "model_version", length = 50)
	private String modelVersion;

	@Column(name = "processed_at")
	private Instant processedAt;

	@OneToMany(mappedBy = "recordId", cascade = CascadeType.ALL, fetch = FetchType.LAZY)
	private List<InferenceLogEntity> inferenceLogs;

	@OneToMany(mappedBy = "recordId", cascade = CascadeType.ALL, fetch = FetchType.LAZY)
	private List<AlertRecordEntity> alertRecords;

	public TelemetrySessionEntity() {
	}

	@PrePersist
	protected void onCreate() {
		if (createdAt == null) {
			createdAt = Instant.now();
		}
		if (updatedAt == null) {
			updatedAt = Instant.now();
		}
	}

	@PreUpdate
	protected void onUpdate() {
		updatedAt = Instant.now();
	}

	// Getters and Setters
	public String getId() {
		return id;
	}

	public void setId(String id) {
		this.id = id;
	}

	public String getRecordId() {
		return recordId;
	}

	public void setRecordId(String recordId) {
		this.recordId = recordId;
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

	public SessionStatus getStatus() {
		return status;
	}

	public void setStatus(SessionStatus status) {
		this.status = status;
	}

	public Integer getSampleCount() {
		return sampleCount;
	}

	public void setSampleCount(Integer sampleCount) {
		this.sampleCount = sampleCount;
	}

	public String getFhrSamples() {
		return fhrSamples;
	}

	public void setFhrSamples(String fhrSamples) {
		this.fhrSamples = fhrSamples;
	}

	public String getUcSamples() {
		return ucSamples;
	}

	public void setUcSamples(String ucSamples) {
		this.ucSamples = ucSamples;
	}

	public Integer getGestationalAge() {
		return gestationalAge;
	}

	public void setGestationalAge(Integer gestationalAge) {
		this.gestationalAge = gestationalAge;
	}

	public Integer getMaternalAge() {
		return maternalAge;
	}

	public void setMaternalAge(Integer maternalAge) {
		this.maternalAge = maternalAge;
	}

	public Integer getParity() {
		return parity;
	}

	public void setParity(Integer parity) {
		this.parity = parity;
	}

	public Boolean getHasEpidural() {
		return hasEpidural;
	}

	public void setHasEpidural(Boolean hasEpidural) {
		this.hasEpidural = hasEpidural;
	}

	public String getDiagnosis() {
		return diagnosis;
	}

	public void setDiagnosis(String diagnosis) {
		this.diagnosis = diagnosis;
	}

	public String getErrorMessage() {
		return errorMessage;
	}

	public void setErrorMessage(String errorMessage) {
		this.errorMessage = errorMessage;
	}

	public Integer getAbnormalLevel() {
		return abnormalLevel;
	}

	public void setAbnormalLevel(Integer abnormalLevel) {
		this.abnormalLevel = abnormalLevel;
	}

	public BigDecimal getConfidence() {
		return confidence;
	}

	public void setConfidence(BigDecimal confidence) {
		this.confidence = confidence;
	}

	public String getDetail() {
		return detail;
	}

	public void setDetail(String detail) {
		this.detail = detail;
	}

	public Integer getInferenceTimeMs() {
		return inferenceTimeMs;
	}

	public void setInferenceTimeMs(Integer inferenceTimeMs) {
		this.inferenceTimeMs = inferenceTimeMs;
	}

	public String getModelVersion() {
		return modelVersion;
	}

	public void setModelVersion(String modelVersion) {
		this.modelVersion = modelVersion;
	}

	public Instant getProcessedAt() {
		return processedAt;
	}

	public void setProcessedAt(Instant processedAt) {
		this.processedAt = processedAt;
	}

	public List<InferenceLogEntity> getInferenceLogs() {
		return inferenceLogs;
	}

	public void setInferenceLogs(List<InferenceLogEntity> inferenceLogs) {
		this.inferenceLogs = inferenceLogs;
	}

	public List<AlertRecordEntity> getAlertRecords() {
		return alertRecords;
	}

	public void setAlertRecords(List<AlertRecordEntity> alertRecords) {
		this.alertRecords = alertRecords;
	}
}
