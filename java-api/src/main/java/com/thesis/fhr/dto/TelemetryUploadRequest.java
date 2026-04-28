package com.thesis.fhr.dto;

import java.util.List;

import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;

/**
 * 胎心数据上传请求DTO
 */
public class TelemetryUploadRequest {

	@NotEmpty(message = "胎心采样数据不能为空")
	private List<Double> fhrSamples;

	private List<Double> ucSamples;

	private Integer gestationalAge;

	private Integer maternalAge;

	private Integer parity;

	private Boolean hasEpidural;

	private String diagnosis;

	public TelemetryUploadRequest() {
	}

	public List<Double> getFhrSamples() {
		return fhrSamples;
	}

	public void setFhrSamples(List<Double> fhrSamples) {
		this.fhrSamples = fhrSamples;
	}

	public List<Double> getUcSamples() {
		return ucSamples;
	}

	public void setUcSamples(List<Double> ucSamples) {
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
}