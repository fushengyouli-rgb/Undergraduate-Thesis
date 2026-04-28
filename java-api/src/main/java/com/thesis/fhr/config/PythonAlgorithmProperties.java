package com.thesis.fhr.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "python.algorithm")
public class PythonAlgorithmProperties {

	/**
	 * Base URL of the Flask algorithm service (no trailing slash).
	 */
	private String baseUrl = "http://127.0.0.1:5000";

	public String getBaseUrl() {
		return baseUrl;
	}

	public void setBaseUrl(String baseUrl) {
		this.baseUrl = baseUrl;
	}

}
