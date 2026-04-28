package com.thesis.fhr.web;

import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.validation.annotation.Validated;
import org.springframework.web.bind.annotation.*;

import com.fasterxml.jackson.databind.JsonNode;
import com.thesis.fhr.domain.SessionStatus;
import com.thesis.fhr.domain.TelemetrySession;
import com.thesis.fhr.dto.TelemetryUploadRequest;
import com.thesis.fhr.entity.TelemetrySessionEntity;
import com.thesis.fhr.exception.NotFoundException;
import com.thesis.fhr.service.AnalysisService;
import com.thesis.fhr.service.TelemetrySessionService;
import com.thesis.fhr.util.JsonUtil;

import jakarta.validation.Valid;

/**
 * 胎心遥测API控制器
 */
@RestController
@RequestMapping("/api/v1")
@Validated
public class FhrApiController {

	private final TelemetrySessionService sessionService;
	private final AnalysisService analysisService;

	@Autowired
	public FhrApiController(TelemetrySessionService sessionService, AnalysisService analysisService) {
		this.sessionService = sessionService;
		this.analysisService = analysisService;
	}

	/**
	 * 步骤 1：接收胎心数据（支持JSON对象或嵌套fhrSamples字段）
	 */
	@PostMapping("/telemetry")
	public ResponseEntity<TelemetryIngestResponse> ingest(@Valid @RequestBody TelemetryUploadRequest request) {
		// 转换为内部JsonNode格式
		JsonNode payload = JsonUtil.parse(JsonUtil.stringify(request));

		TelemetrySession session = sessionService.create(payload);
		int sampleCount = request.getFhrSamples() != null ? request.getFhrSamples().size() : 0;

		return ResponseEntity.status(HttpStatus.CREATED)
				.body(TelemetryIngestResponse.received(
						session.getId(),
						session.getCreatedAt(),
						sampleCount));
	}

	/**
	 * 步骤 2：触发模型分析（支持异步触发）
	 */
	@PostMapping("/analyze/{recordId}")
	public ResponseEntity<AnalyzeResponse> analyze(@PathVariable String recordId) {
		TelemetrySessionEntity session = sessionService.findByRecordId(recordId)
				.map(s -> s)
				.orElseThrow(() -> new NotFoundException("recordId 不存在: " + recordId));

		if (session.getStatus() == SessionStatus.ANALYZING) {
			return ResponseEntity.status(HttpStatus.CONFLICT)
					.body(AnalyzeResponse.conflict(recordId));
		}

		// 更新状态为ANALYZING
		sessionService.markAnalyzing(recordId);

		// 异步执行分析（此处为同步执行，生产环境可使用@Async）
		try {
			analysisService.analyze(recordId);
			return ResponseEntity.ok(AnalyzeResponse.done(recordId));
		} catch (Exception ex) {
			// 异常已在service中处理，返回成功但状态为FAILED
			return ResponseEntity.ok(AnalyzeResponse.done(recordId));
		}
	}

	/**
	 * 步骤 3：获取分析结果
	 */
	@GetMapping("/results/{recordId}")
	public ResponseEntity<ResultResponse> result(@PathVariable String recordId) {
		TelemetrySessionEntity session = sessionService.findByRecordId(recordId)
				.map(s -> s)
				.orElseThrow(() -> new NotFoundException("recordId 不存在: " + recordId));

		String status = session.getStatus().name();
		String errorMsg = session.getErrorMessage();

		AnalysisResult result = null;
		if (session.getAbnormalLevel() != null && session.getConfidence() != null) {
			result = new AnalysisResult(
					session.getAbnormalLevel(),
					session.getConfidence().doubleValue(),
					session.getDetail() != null ? session.getDetail() : ""
			);
		}

		return ResponseEntity.ok(ResultResponse.from(recordId, status, result, errorMsg));
	}

	/**
	 * 获取会话详情
	 */
	@GetMapping("/telemetry/{recordId}")
	public ResponseEntity<TelemetrySessionEntity> getTelemetry(@PathVariable String recordId) {
		TelemetrySessionEntity session = sessionService.findByRecordId(recordId)
				.map(s -> s)
				.orElseThrow(() -> new NotFoundException("recordId 不存在: " + recordId));
		return ResponseEntity.ok(session);
	}

	/**
	 * 批量删除会话
	 */
	@DeleteMapping("/telemetry/batch")
	public ResponseEntity<Map<String, Object>> batchDelete(@RequestBody List<String> recordIds) {
		recordIds.forEach(id -> {
			try {
				TelemetrySessionEntity session = sessionService.findByRecordId(id).orElse(null);
				if (session != null) {
					sessionService.markFailed(id, "批量删除");
				}
			} catch (Exception e) {
				// 忽略单个删除失败
			}
		});

		Map<String, Object> response = Map.of(
				"success", true,
				"deletedCount", recordIds.size()
		);
		return ResponseEntity.ok(response);
	}

	/**
	 * 清空所有数据
	 */
	@DeleteMapping("/telemetry/clear")
	public ResponseEntity<Map<String, Object>> clearAll() {
		// 标记所有会话为FAILED状态（软删除）
		List<TelemetrySessionEntity> allSessions = sessionService.findHistory(
				org.springframework.data.domain.PageRequest.of(0, 10000));
		allSessions.forEach(s -> {
			try {
				sessionService.markFailed(s.getRecordId(), "用户清空");
			} catch (Exception e) {
				// 忽略
			}
		});

		Map<String, Object> response = Map.of(
				"success", true,
				"message", "所有数据已清空"
		);
		return ResponseEntity.ok(response);
	}
}