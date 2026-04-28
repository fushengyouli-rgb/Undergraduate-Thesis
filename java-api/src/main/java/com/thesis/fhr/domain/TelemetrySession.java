package com.thesis.fhr.domain;

import java.time.Instant;

import com.fasterxml.jackson.databind.JsonNode;

public class TelemetrySession {

	private final String id;

	private final Instant createdAt;

	private final JsonNode payload;

	private volatile SessionStatus status;

	private volatile AnalysisResult result;

	private volatile String errorMessage;

	public TelemetrySession(String id, Instant createdAt, JsonNode payload) {
		this.id = id;
		this.createdAt = createdAt;
		this.payload = payload;
		this.status = SessionStatus.RECEIVED;
	}

	public String getId() {
		return id;
	}

	public Instant getCreatedAt() {
		return createdAt;
	}

	public JsonNode getPayload() {
		return payload;
	}

	public SessionStatus getStatus() {
		return status;
	}

	public void setStatus(SessionStatus status) {
		this.status = status;
	}

	public AnalysisResult getResult() {
		return result;
	}

	public void setResult(AnalysisResult result) {
		this.result = result;
	}

	public String getErrorMessage() {
		return errorMessage;
	}

	public void setErrorMessage(String errorMessage) {
		this.errorMessage = errorMessage;
	}

	public int getSampleCount() {
		if (payload != null && payload.has("fhrSamples") && payload.get("fhrSamples").isArray()) {
			return payload.get("fhrSamples").size();
		}
		return 0;
	}

}
