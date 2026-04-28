package com.thesis.fhr.entity;

import java.math.BigDecimal;
import java.time.Instant;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.PrePersist;
import jakarta.persistence.Table;

/**
 * 模型版本管理实体
 * 对应数据库表 model_version
 */
@Entity
@Table(name = "model_version")
public class ModelVersionEntity {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	@Column(name = "id")
	private Integer id;

	@Column(name = "version", length = 50, nullable = false, unique = true)
	private String version;

	@Column(name = "model_path", length = 500, nullable = false)
	private String modelPath;

	@Column(name = "description", length = 500)
	private String description;

	@Column(name = "param_count")
	private Integer paramCount;

	@Column(name = "inference_time_ms", precision = 6, scale = 2)
	private BigDecimal inferenceTimeMs;

	@Column(name = "accuracy", precision = 5, scale = 4)
	private BigDecimal accuracy;

	@Column(name = "auc", precision = 5, scale = 4)
	private BigDecimal auc;

	@Column(name = "sensitivity", precision = 5, scale = 4)
	private BigDecimal sensitivity;

	@Column(name = "specificity", precision = 5, scale = 4)
	private BigDecimal specificity;

	@Column(name = "is_active", nullable = false)
	private Boolean isActive = false;

	@Column(name = "created_at", nullable = false)
	private Instant createdAt;

	public ModelVersionEntity() {
	}

	@PrePersist
	protected void onCreate() {
		if (createdAt == null) {
			createdAt = Instant.now();
		}
	}

	// Getters and Setters
	public Integer getId() {
		return id;
	}

	public void setId(Integer id) {
		this.id = id;
	}

	public String getVersion() {
		return version;
	}

	public void setVersion(String version) {
		this.version = version;
	}

	public String getModelPath() {
		return modelPath;
	}

	public void setModelPath(String modelPath) {
		this.modelPath = modelPath;
	}

	public String getDescription() {
		return description;
	}

	public void setDescription(String description) {
		this.description = description;
	}

	public Integer getParamCount() {
		return paramCount;
	}

	public void setParamCount(Integer paramCount) {
		this.paramCount = paramCount;
	}

	public BigDecimal getInferenceTimeMs() {
		return inferenceTimeMs;
	}

	public void setInferenceTimeMs(BigDecimal inferenceTimeMs) {
		this.inferenceTimeMs = inferenceTimeMs;
	}

	public BigDecimal getAccuracy() {
		return accuracy;
	}

	public void setAccuracy(BigDecimal accuracy) {
		this.accuracy = accuracy;
	}

	public BigDecimal getAuc() {
		return auc;
	}

	public void setAuc(BigDecimal auc) {
		this.auc = auc;
	}

	public BigDecimal getSensitivity() {
		return sensitivity;
	}

	public void setSensitivity(BigDecimal sensitivity) {
		this.sensitivity = sensitivity;
	}

	public BigDecimal getSpecificity() {
		return specificity;
	}

	public void setSpecificity(BigDecimal specificity) {
		this.specificity = specificity;
	}

	public Boolean getIsActive() {
		return isActive;
	}

	public void setIsActive(Boolean isActive) {
		this.isActive = isActive;
	}

	public Instant getCreatedAt() {
		return createdAt;
	}

	public void setCreatedAt(Instant createdAt) {
		this.createdAt = createdAt;
	}
}
