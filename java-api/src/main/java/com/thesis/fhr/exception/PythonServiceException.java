package com.thesis.fhr.exception;

import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.ResponseStatus;

/**
 * Python服务调用异常
 */
@ResponseStatus(HttpStatus.BAD_GATEWAY)
public class PythonServiceException extends RuntimeException {

	public PythonServiceException(String message) {
		super(message);
	}

	public PythonServiceException(String message, Throwable cause) {
		super(message, cause);
	}
}
