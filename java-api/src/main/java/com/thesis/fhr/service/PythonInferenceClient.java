package com.thesis.fhr.service;

import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

import com.fasterxml.jackson.databind.JsonNode;
import com.thesis.fhr.domain.AnalysisResult;

@Service
public class PythonInferenceClient {

	private final RestClient pythonRestClient;

	public PythonInferenceClient(RestClient pythonRestClient) {
		this.pythonRestClient = pythonRestClient;
	}

	public AnalysisResult infer(JsonNode payload) {
		try {
			return pythonRestClient.post()
				.uri("/infer")
				.contentType(MediaType.APPLICATION_JSON)
				.body(payload)
				.retrieve()
				.body(AnalysisResult.class);
		}
		catch (RestClientException ex) {
			throw new PythonServiceException("调用 Python 算法服务失败: " + ex.getMessage(), ex);
		}
	}

}
