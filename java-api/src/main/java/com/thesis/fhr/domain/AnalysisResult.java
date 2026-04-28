package com.thesis.fhr.domain;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

/**
 * Mirrors the JSON returned by the Flask /infer endpoint.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record AnalysisResult(int abnormalLevel, double confidence, String detail) {
}
