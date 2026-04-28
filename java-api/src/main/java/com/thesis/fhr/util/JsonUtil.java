package com.thesis.fhr.util;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * JSON工具类
 */
public class JsonUtil {

	private static final ObjectMapper objectMapper = new ObjectMapper();

	/**
	 * 解析JSON字符串为JsonNode
	 */
	public static JsonNode parse(String json) {
		try {
			return objectMapper.readTree(json);
		} catch (Exception e) {
			throw new IllegalArgumentException("无效的JSON格式: " + e.getMessage(), e);
		}
	}

	/**
	 * 将对象转换为JSON字符串
	 */
	public static String stringify(Object obj) {
		try {
			return objectMapper.writeValueAsString(obj);
		} catch (Exception e) {
			throw new IllegalArgumentException("对象序列化失败: " + e.getMessage(), e);
		}
	}

	/**
	 * 安全获取ObjectMapper实例
	 */
	public static ObjectMapper getObjectMapper() {
		return objectMapper;
	}
}
