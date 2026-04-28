package com.thesis.fhr.service;

import java.time.Instant;
import java.time.LocalDate;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.cache.annotation.CacheEvict;
import org.springframework.cache.annotation.Cacheable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import com.fasterxml.jackson.databind.JsonNode;
import com.thesis.fhr.domain.AnalysisResult;
import com.thesis.fhr.domain.SessionStatus;
import com.thesis.fhr.domain.TelemetrySession;
import com.thesis.fhr.entity.TelemetrySessionEntity;
import com.thesis.fhr.exception.PythonServiceException;
import com.thesis.fhr.repository.TelemetrySessionRepository;

@Service
@Transactional
public class TelemetrySessionService {

	private final TelemetrySessionRepository sessionRepository;
	private final PythonInferenceClient pythonInferenceClient;

	@Autowired
	public TelemetrySessionService(TelemetrySessionRepository sessionRepository,
									PythonInferenceClient pythonInferenceClient) {
		this.sessionRepository = sessionRepository;
		this.pythonInferenceClient = pythonInferenceClient;
	}

	/**
	 * 创建新会话并保存到数据库
	 */
	@CacheEvict(value = "statistics", allEntries = true)
	public TelemetrySession create(JsonNode payload) {
		String recordId = UUID.randomUUID().toString();
		Instant now = Instant.now();

		TelemetrySessionEntity entity = new TelemetrySessionEntity();
		entity.setId(UUID.randomUUID().toString());
		entity.setRecordId(recordId);
		entity.setCreatedAt(now);
		entity.setStatus(SessionStatus.RECEIVED);
		entity.setFhrSamples(payload.toString());
		entity.setSampleCount(extractSampleCount(payload));

		// 提取临床特征
		extractClinicalFeatures(payload, entity);

		TelemetrySessionEntity saved = sessionRepository.save(entity);
		return mapToDomain(saved);
	}

	/**
	 * 根据recordId查找会话
	 */
	@Cacheable(value = "session", key = "#recordId")
	@Transactional(readOnly = true)
	public Optional<TelemetrySession> findByRecordId(String recordId) {
		return sessionRepository.findByRecordId(recordId)
				.map(this::mapToDomain);
	}

	/**
	 * 更新会话状态为分析中
	 */
	@CacheEvict(value = "statistics", allEntries = true)
	public void markAnalyzing(String recordId) {
		sessionRepository.findByRecordId(recordId).ifPresent(entity -> {
			entity.setStatus(SessionStatus.ANALYZING);
			entity.setErrorMessage(null);
			sessionRepository.save(entity);
		});
	}

	/**
	 * 完成分析并保存结果
	 */
	@CacheEvict(value = "statistics", allEntries = true)
	public AnalysisResult completeAnalysis(String recordId, AnalysisResult result, long inferenceTimeMs) {
		Optional<TelemetrySessionEntity> opt = sessionRepository.findByRecordId(recordId);
		if (opt.isPresent()) {
			TelemetrySessionEntity entity = opt.get();
			entity.setStatus(SessionStatus.DONE);
			entity.setAbnormalLevel(result.abnormalLevel());
			entity.setConfidence(java.math.BigDecimal.valueOf(result.confidence()));
			entity.setDetail(result.detail());
			entity.setProcessedAt(Instant.now());
			entity.setInferenceTimeMs((int) inferenceTimeMs);
			TelemetrySessionEntity saved = sessionRepository.save(entity);
			return result;
		}
		return result;
	}

	/**
	 * 标记分析失败
	 */
	@CacheEvict(value = "statistics", allEntries = true)
	public void markFailed(String recordId, String errorMessage) {
		sessionRepository.findByRecordId(recordId).ifPresent(entity -> {
			entity.setStatus(SessionStatus.FAILED);
			entity.setErrorMessage(errorMessage);
			sessionRepository.save(entity);
		});
	}

	/**
	 * 查询历史记录（分页）
	 */
	@Cacheable(value = "history", key = "#pageable.pageNumber + '-' + #pageable.pageSize")
	@Transactional(readOnly = true)
	public List<TelemetrySessionEntity> findHistory(org.springframework.data.domain.Pageable pageable) {
		return sessionRepository.findAllByOrderByCreatedAtDesc(pageable).getContent();
	}

	/**
	 * 统计今日会话数
	 */
	@Cacheable(value = "statistics", key = "'today_count'")
	@Transactional(readOnly = true)
	public long countTodaySessions() {
		Instant startOfDay = Instant.now().truncatedTo(java.time.temporal.ChronoUnit.DAYS);
		return sessionRepository.countByCreatedAtBetween(startOfDay, Instant.now());
	}

	/**
	 * 统计异常率
	 */
	@Cacheable(value = "statistics", key = "'abnormal_rate'")
	@Transactional(readOnly = true)
	public double getAbnormalRate() {
		long abnormal = sessionRepository.countByAbnormalLevel(2);
		long suspicious = sessionRepository.countByAbnormalLevel(1);
		long totalCompleted = sessionRepository.countByAbnormalLevel(0) + abnormal + suspicious;

		if (totalCompleted == 0) {
			return 0.0;
		}
		return (double) (abnormal + suspicious) / totalCompleted;
	}

	/**
	 * 平均推理时间
	 */
	@Cacheable(value = "statistics", key = "'avg_inference_time'")
	@Transactional(readOnly = true)
	public Double getAverageInferenceTime() {
		Double avg = sessionRepository.averageInferenceTime();
		return avg != null ? avg : 0.0;
	}

	/**
	 * 转换为领域对象
	 */
	private TelemetrySession mapToDomain(TelemetrySessionEntity entity) {
		TelemetrySession session = new TelemetrySession(
				entity.getRecordId(),
				entity.getCreatedAt(),
				entity.getFhrSamples() != null ? com.thesis.fhr.util.JsonUtil.parse(entity.getFhrSamples()) : null
		);
		// 注意：由于TelemetrySession是domain类且字段是final的，这里需要额外处理
		// 实际应用中可能需要使用���射或创建新的构造函数
		// 为简化演示，此处仅返回新创建的Session对象（状态等信息需额外维护）
		return session;
	}

	/**
	 * 提取采样点数量
	 */
	private int extractSampleCount(JsonNode payload) {
		if (payload.has("fhrSamples") && payload.get("fhrSamples").isArray()) {
			return payload.get("fhrSamples").size();
		}
		return 0;
	}

	/**
	 * 提取临床特征
	 */
	private void extractClinicalFeatures(JsonNode payload, TelemetrySessionEntity entity) {
		if (payload.has("gestationalAge")) {
			entity.setGestationalAge(payload.get("gestationalAge").asInt());
		}
		if (payload.has("maternalAge")) {
			entity.setMaternalAge(payload.get("maternalAge").asInt());
		}
		if (payload.has("parity")) {
			entity.setParity(payload.get("parity").asInt());
		}
		if (payload.has("hasEpidural")) {
			entity.setHasEpidural(payload.get("hasEpidural").asBoolean());
		}
		if (payload.has("diagnosis")) {
			entity.setDiagnosis(payload.get("diagnosis").asText());
		}
	}
}
