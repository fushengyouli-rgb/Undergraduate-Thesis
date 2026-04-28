package com.thesis.fhr.web;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.PageRequest;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import com.thesis.fhr.domain.AnalysisResult;
import com.thesis.fhr.entity.AlertRecordEntity;
import com.thesis.fhr.entity.ModelVersionEntity;
import com.thesis.fhr.entity.TelemetrySessionEntity;
import com.thesis.fhr.repository.ModelVersionRepository;
import com.thesis.fhr.service.AlertService;
import com.thesis.fhr.service.AnalysisService;
import com.thesis.fhr.service.TelemetrySessionService;

/**
 * 统计与历史管理控制器
 */
@RestController
@RequestMapping("/api/v1")
public class StatisticsController {

	private final TelemetrySessionService sessionService;
	private final AnalysisService analysisService;
	private final AlertService alertService;
	private final ModelVersionRepository modelVersionRepository;

	@Autowired
	public StatisticsController(TelemetrySessionService sessionService,
								AnalysisService analysisService,
								AlertService alertService,
								ModelVersionRepository modelVersionRepository) {
		this.sessionService = sessionService;
		this.analysisService = analysisService;
		this.alertService = alertService;
		this.modelVersionRepository = modelVersionRepository;
	}

	/**
	 * 获取统计数据概览
	 */
	@GetMapping("/statistics/overview")
	public ResponseEntity<Map<String, Object>> getOverview() {
		Map<String, Object> stats = new HashMap<>();
		stats.put("todaySessions", sessionService.countTodaySessions());
		stats.put("abnormalRate", sessionService.getAbnormalRate());
		stats.put("avgInferenceTimeMs", sessionService.getAverageInferenceTime());
		stats.put("pendingAlerts", alertService.getPendingAlerts().size());

		// 获取当前模型版本信息
		ModelVersionEntity activeModel = modelVersionRepository.findByIsActiveTrue();
		if (activeModel != null) {
			Map<String, Object> modelInfo = new HashMap<>();
			modelInfo.put("version", activeModel.getVersion());
			modelInfo.put("description", activeModel.getDescription());
			modelInfo.put("paramCount", activeModel.getParamCount());
			modelInfo.put("accuracy", activeModel.getAccuracy());
			modelInfo.put("auc", activeModel.getAuc());
			modelInfo.put("inferenceTimeMs", activeModel.getInferenceTimeMs());
			stats.put("activeModel", modelInfo);
		}

		return ResponseEntity.ok(stats);
	}

	/**
	 * 获取分析历史记录
	 */
	@GetMapping("/history")
	public ResponseEntity<List<TelemetrySessionEntity>> getHistory(
			@RequestParam(defaultValue = "0") int page,
			@RequestParam(defaultValue = "20") int size) {
		List<TelemetrySessionEntity> history = sessionService.findHistory(PageRequest.of(page, size));
		return ResponseEntity.ok(history);
	}

	/**
	 * 获取未处理告警列表
	 */
	@GetMapping("/alerts/pending")
	public ResponseEntity<List<AlertRecordEntity>> getPendingAlerts() {
		return ResponseEntity.ok(alertService.getPendingAlerts());
	}

	/**
	 * 获取指定记录的告警
	 */
	@GetMapping("/alerts/{recordId}")
	public ResponseEntity<List<AlertRecordEntity>> getAlertsByRecordId(@PathVariable String recordId) {
		return ResponseEntity.ok(alertService.getAlertsByRecordId(recordId));
	}

	/**
	 * 确认告警
	 */
	@PatchMapping("/alerts/{alertId}/acknowledge")
	public ResponseEntity<Map<String, Object>> acknowledgeAlert(@PathVariable Long alertId) {
		alertService.acknowledgeAlert(alertId);
		Map<String, Object> response = new HashMap<>();
		response.put("success", true);
		response.put("message", "告警已确认");
		return ResponseEntity.ok(response);
	}

	/**
	 * 解决告警
	 */
	@PatchMapping("/alerts/{alertId}/resolve")
	public ResponseEntity<Map<String, Object>> resolveAlert(@PathVariable Long alertId) {
		alertService.resolveAlert(alertId);
		Map<String, Object> response = new HashMap<>();
		response.put("success", true);
		response.put("message", "告警已解决");
		return ResponseEntity.ok(response);
	}

	/**
	 * 获取所有模型版本
	 */
	@GetMapping("/models")
	public ResponseEntity<List<ModelVersionEntity>> getAllModels() {
		return ResponseEntity.ok(modelVersionRepository.findAll());
	}

	/**
	 * 激活指定模型版本
	 */
	@PatchMapping("/models/{version}/activate")
	public ResponseEntity<Map<String, Object>> activateModel(@PathVariable String version) {
		List<ModelVersionEntity> models = modelVersionRepository.findAll();
		models.forEach(m -> m.setIsActive(m.getVersion().equals(version)));
		modelVersionRepository.saveAll(models);

		Map<String, Object> response = new HashMap<>();
		response.put("success", true);
		response.put("message", "模型已激活: " + version);
		return ResponseEntity.ok(response);
	}
}
