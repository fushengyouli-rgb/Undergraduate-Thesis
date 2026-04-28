package com.thesis.fhr.config;

import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.client.RestClient;

@Configuration
@EnableConfigurationProperties(PythonAlgorithmProperties.class)
public class RestClientConfig {

	@Bean
	RestClient pythonRestClient(PythonAlgorithmProperties properties) {
		return RestClient.builder().baseUrl(properties.getBaseUrl()).build();
	}

}
