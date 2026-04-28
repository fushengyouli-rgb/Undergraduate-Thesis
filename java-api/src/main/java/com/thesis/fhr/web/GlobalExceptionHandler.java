package com.thesis.fhr.exception;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.client.ResourceAccessException;

import lombok.extern.slf4j.Slf4j;

import java.time.Instant;
import java.util.HashMap;
import java.util.Map;

/**
 * 全局异常处理器
 */
@RestControllerAdvice
@Slf4j
public class GlobalExceptionHandler {

	@ExceptionHandler(NotFoundException.class)
	public ResponseEntity<ApiErrorResponse> handleNotFound(NotFoundException ex) {
		log.error("资源未找到: {}", ex.getMessage());
		return buildErrorResponse(HttpStatus.NOT_FOUND, "NOT_FOUND", ex.getMessage());
	}

	@ExceptionHandler(PythonServiceException.class)
	public ResponseEntity<ApiErrorResponse> handlePythonService(PythonServiceException ex) {
		log.error("Python服务调用失败: {}", ex.getMessage());
		return buildErrorResponse(HttpStatus.BAD_GATEWAY, "PYTHON_SERVICE_ERROR", ex.getMessage());
	}

	@ExceptionHandler(IllegalArgumentException.class)
	public ResponseEntity<ApiErrorResponse> handleIllegalArgument(IllegalArgumentException ex) {
		log.error("参数错误: {}", ex.getMessage());
		return buildErrorResponse(HttpStatus.BAD_REQUEST, "INVALID_ARGUMENT", ex.getMessage());
	}

	@ExceptionHandler(IllegalStateException.class)
	public ResponseEntity<ApiErrorResponse> handleIllegalState(IllegalStateException ex) {
		log.error("状态错误: {}", ex.getMessage());
		return buildErrorResponse(HttpStatus.CONFLICT, "STATE_CONFLICT", ex.getMessage());
	}

	@ExceptionHandler(ResourceAccessException.class)
	public ResponseEntity<ApiErrorResponse> handleResourceAccess(ResourceAccessException ex) {
		log.error("网络访问异常: {}", ex.getMessage());
		return buildErrorResponse(HttpStatus.SERVICE_UNAVAILABLE, "SERVICE_UNAVAILABLE", "无法连接到算法服务");
	}

	@ExceptionHandler(Exception.class)
	public ResponseEntity<ApiErrorResponse> handleGeneric(Exception ex) {
		log.error("系统异常: {}", ex.getMessage(), ex);
		return buildErrorResponse(HttpStatus.INTERNAL_SERVER_ERROR, "INTERNAL_ERROR", "系统内部错误");
	}

	/**
	 * 构建错误响应
	 */
	private ResponseEntity<ApiErrorResponse> buildErrorResponse(HttpStatus status, String errorCode, String message) {
		ApiErrorResponse error = ApiErrorResponse.builder()
				.timestamp(Instant.now())
				.status(status.value())
				.error(status.getReasonPhrase())
				.errorCode(errorCode)
				.message(message)
				.path("/api/v1")
				.build();

		return new ResponseEntity<>(error, status);
	}
}
