package com.thesis.fhr.service;

import java.time.Duration;
import java.time.Instant;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.cache.annotation.CacheEvict;
import org.springframework.cache.annotation.Cacheable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import com.fasterxml.jackson.databind.JsonNode;
import com.thesis.fhr.domain.AnalysisResult;
import com.thesis.fhr.domain.SessionStatus;
import com.thesis.fhr.entity.TelemetrySessionEntity;
import com.thesis.fhr.exception.PythonServiceException;
import com.thesis.fhr.repository.TelemetrySessionRepository;

import lombok.extern.slf4j.Slf4j;

/**
 * 胎心分析服务（数据库持久化版）
 */
@Service
@Slf4j
public class AnalysisService {

	private final TelemetrySessionRepository sessionRepository;
	private final PythonInferenceClient pythonInferenceClient;
	private final AlertService alertService;

	@Autowired
	public AnalysisService(TelemetrySessionRepository sessionRepository,
						   PythonInferenceClient pythonInferenceClient,
						   AlertService alertService) {
		this.sessionRepository = sessionRepository;
		this.pythonInferenceClient = pythonInferenceClient;
		this.alertService = alertService;
	}

	/**
	 * 执行异步分析（通过@Async启用异步执行）
	 */
	@CacheEvict(value = "statistics", allEntries = true)
	public AnalysisResult analyze(String recordId) {
		long startTime = System.currentTimeMillis();

		// 查找会话
		TelemetrySessionEntity session = sessionRepository.findByRecordId(recordId)
				.orElseThrow(() -> new IllegalArgumentException("recordId不存在: " + recordId));

		// 状态检查
		if (session.getStatus() == SessionStatus.ANALYZING) {
			throw new IllegalStateException("会话正在分析中，请稍候...");
		}

		// 更新为分析中状态
		session.setStatus(SessionStatus.ANALYZING);
		session.setErrorMessage(null);
		sessionRepository.save(session);

		try {
			// 调用Python推理服务
			JsonNode payload = session.getFhrSamples() != null
					? com.thesis.fhr.util.JsonUtil.parse(session.getFhrSamples())
					: null;

			if (payload == null) {
				throw new IllegalArgumentException("会话数据为空");
			}

			AnalysisResult result = pythonInferenceClient.infer(payload);

			long inferenceTime = System.currentTimeMillis() - startTime;

			// 保存结果到数据库
			session.setStatus(SessionStatus.DONE);
			session.setAbnormalLevel(result.abnormalLevel());
			session.setConfidence(result.confidence());
			session.setDetail(result.detail());
			session.setProcessedAt(Instant.now());
			session.setInferenceTimeMs(inferenceTime);
			sessionRepository.save(session);

			// 检查是否需要触发告警
			alertService.checkAndCreateAlerts(session, result);

			log.info("分析完成 recordId={}, 耗时={}ms, 结果={}", recordId, inferenceTime, result);
			return result;

		} catch (PythonServiceException ex) {
			// Python服务调用失败
			session.setStatus(SessionStatus.FAILED);
			session.setErrorMessage(ex.getMessage());
			sessionRepository.save(session);
			log.error("分析失败 recordId={}, 错误={}", recordId, ex.getMessage(), ex);
			throw ex;
		} catch (Exception ex) {
			// 其他异常
			session.setStatus(SessionStatus.FAILED);
			session.setErrorMessage("分析异常: " + ex.getMessage());
			sessionRepository.save(session);
			log.error("分析异常 recordId={}, 错误={}", recordId, ex.getMessage(), ex);
			throw new RuntimeException("分析过程中发生异常", ex);
		}
	}
}
