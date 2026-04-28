-- ============================================================
-- 胎心异常检测系统 - 数据库表结构
-- 基于MySQL 8.0
-- ============================================================

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 0;

-- -----------------------------------------------------
-- 表1：胎心遥测会话表（核心表）
-- -----------------------------------------------------
DROP TABLE IF EXISTS `telemetry_session`;
CREATE TABLE `telemetry_session` (
  `id` VARCHAR(36) NOT NULL COMMENT 'UUID主键',
  `record_id` VARCHAR(36) NOT NULL COMMENT '记录ID（对外暴露）',
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  `status` VARCHAR(20) NOT NULL DEFAULT 'RECEIVED' COMMENT '状态：RECEIVED/ANALYZING/DONE/FAILED',
  `sample_count` INT NOT NULL COMMENT '胎心采样点数',
  `fhr_samples` LONGTEXT NOT NULL COMMENT '胎心数据JSON数组',
  `uc_samples` LONGTEXT COMMENT '宫缩数据JSON数组（可选）',
  `gestational_age` INT COMMENT '孕周（天）',
  `maternal_age` INT COMMENT '孕妇年龄',
  `parity` INT COMMENT '产次',
  `has_epidural` BOOLEAN COMMENT '是否使用硬膜外麻醉',
  `diagnosis` VARCHAR(500) COMMENT '临床诊断描述',
  `error_message` TEXT COMMENT '错误信息（失败时）',
  `abnormal_level` INT COMMENT '异常等级：0正常/1可疑/2异常',
  `confidence` DECIMAL(5,4) COMMENT '置信度 0-1',
  `detail` TEXT COMMENT '详细分析结果',
  `inference_time_ms` INT COMMENT '推理耗时（毫秒）',
  `model_version` VARCHAR(50) COMMENT '模型版本',
  `processed_at` TIMESTAMP NULL COMMENT '处理完成时间',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_record_id` (`record_id`),
  KEY `idx_status` (`status`),
  KEY `idx_created_at` (`created_at`),
  KEY `idx_abnormal_level` (`abnormal_level`),
  KEY `idx_processed_at` (`processed_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='胎心遥测会话表';

-- -----------------------------------------------------
-- 表2：模型推理日志表
-- -----------------------------------------------------
DROP TABLE IF EXISTS `inference_log`;
CREATE TABLE `inference_log` (
  `id` BIGINT NOT NULL AUTO_INCREMENT COMMENT '自增主键',
  `record_id` VARCHAR(36) NOT NULL COMMENT '关联的record_id',
  `timestamp` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '日志时间',
  `event_type` VARCHAR(50) NOT NULL COMMENT '事件类型：INGEST/ANALYZE_START/ANALYZE_COMPLETE/ANALYZE_ERROR',
  `message` TEXT COMMENT '日志消息',
  `duration_ms` INT COMMENT '耗时（毫秒）',
  `metadata` JSON COMMENT '附加元数据JSON',
  PRIMARY KEY (`id`),
  KEY `idx_record_id` (`record_id`),
  KEY `idx_timestamp` (`timestamp`),
  KEY `idx_event_type` (`event_type`),
  CONSTRAINT `fk_inference_log_session` FOREIGN KEY (`record_id`) REFERENCES `telemetry_session` (`record_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='模型推理日志表';

-- -----------------------------------------------------
-- 表3：系统配置表
-- -----------------------------------------------------
DROP TABLE IF EXISTS `system_config`;
CREATE TABLE `system_config` (
  `config_key` VARCHAR(100) NOT NULL COMMENT '配置键',
  `config_value` TEXT NOT NULL COMMENT '配置值',
  `description` VARCHAR(500) COMMENT '配置描述',
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  `updated_by` VARCHAR(100) COMMENT '更新人',
  PRIMARY KEY (`config_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='系统配置表';

-- -----------------------------------------------------
-- 表4：模型版本表
-- -----------------------------------------------------
DROP TABLE IF EXISTS `model_version`;
CREATE TABLE `model_version` (
  `id` INT NOT NULL AUTO_INCREMENT COMMENT '自增主键',
  `version` VARCHAR(50) NOT NULL COMMENT '版本号',
  `model_path` VARCHAR(500) NOT NULL COMMENT '模型文件路径',
  `description` VARCHAR(500) COMMENT '版本描述',
  `param_count` INT COMMENT '参数量',
  `inference_time_ms` DECIMAL(6,2) COMMENT '平均推理时间（毫秒）',
  `accuracy` DECIMAL(5,4) COMMENT '准确率',
  `auc` DECIMAL(5,4) COMMENT 'AUC值',
  `sensitivity` DECIMAL(5,4) COMMENT '灵敏度',
  `specificity` DECIMAL(5,4) COMMENT '特异度',
  `is_active` BOOLEAN DEFAULT FALSE COMMENT '是否当前激活版本',
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_version` (`version`),
  KEY `idx_is_active` (`is_active`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='模型版本表';

-- -----------------------------------------------------
-- 表5：告警规则表
-- -----------------------------------------------------
DROP TABLE IF EXISTS `alert_rule`;
CREATE TABLE `alert_rule` (
  `id` INT NOT NULL AUTO_INCREMENT COMMENT '自增主键',
  `rule_name` VARCHAR(100) NOT NULL COMMENT '规则名称',
  `condition_type` VARCHAR(50) NOT NULL COMMENT '条件类型：LEVEL/CONFIDENCE/CUSTOM',
  `threshold_value` DECIMAL(5,4) COMMENT '阈值',
  `alert_level` VARCHAR(20) NOT NULL COMMENT '告警等级：INFO/WARNING/CRITICAL',
  `is_enabled` BOOLEAN DEFAULT TRUE COMMENT '是否启用',
  `notify_channels` JSON COMMENT '通知渠道JSON数组',
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='告警规则表';

-- -----------------------------------------------------
-- 表6：告警记录表
-- -----------------------------------------------------
DROP TABLE IF EXISTS `alert_record`;
CREATE TABLE `alert_record` (
  `id` BIGINT NOT NULL AUTO_INCREMENT COMMENT '自增主键',
  `record_id` VARCHAR(36) NOT NULL COMMENT '关联的record_id',
  `rule_id` INT COMMENT '触发的规则ID',
  `alert_level` VARCHAR(20) NOT NULL COMMENT '告警等级',
  `alert_message` TEXT NOT NULL COMMENT '告警内容',
  `triggered_value` DECIMAL(8,4) COMMENT '触发值',
  `threshold` DECIMAL(8,4) COMMENT '阈值',
  `status` VARCHAR(20) DEFAULT 'PENDING' COMMENT '状态：PENDING/RESOLVED/ACKNOWLEDGED',
  `notified` BOOLEAN DEFAULT FALSE COMMENT '是否已通知',
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  `resolved_at` TIMESTAMP NULL COMMENT '解决时间',
  PRIMARY KEY (`id`),
  KEY `idx_record_id` (`record_id`),
  KEY `idx_rule_id` (`rule_id`),
  KEY `idx_status` (`status`),
  CONSTRAINT `fk_alert_record_session` FOREIGN KEY (`record_id`) REFERENCES `telemetry_session` (`record_id`) ON DELETE CASCADE,
  CONSTRAINT `fk_alert_record_rule` FOREIGN KEY (`rule_id`) REFERENCES `alert_rule` (`id`) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='告警记录表';

-- -----------------------------------------------------
-- 初始化配置数据
-- -----------------------------------------------------
INSERT INTO `system_config` (`config_key`, `config_value`, `description`) VALUES
('threshold.abnormal', '0.45', '异常判定阈值（默认0.45）'),
('threshold.suspicious', '0.30', '可疑判定��值（默认0.30）'),
('inference.timeout', '30000', '推理超时时间（毫秒）'),
('model.version', 'strict_92k_v1.0', '当前模型版本'),
('retention.days', '90', '数据保留天数'),
('batch.size', '128', '批处理大小'),
('cache.ttl.seconds', '3600', 'Redis缓存TTL（秒）');

INSERT INTO `model_version` (`version`, `model_path`, `description`, `param_count`, `accuracy`, `auc`, `sensitivity`, `specificity`, `inference_time_ms`, `is_active`) VALUES
('strict_92k_v1.0', 'models/strict_92k_model.h5', '严格92k参数量版CNN-GRU', 29399, 0.5899, 0.5411, 0.4268, 0.6339, 49.95, TRUE);

INSERT INTO `alert_rule` (`rule_name`, `condition_type`, `threshold_value`, `alert_level`, `is_enabled`, `notify_channels`) VALUES
('高风险异常', 'LEVEL', 2.0000, 'CRITICAL', TRUE, '["EMAIL","SMS"]'),
('中风险可疑', 'LEVEL', 1.0000, 'WARNING', TRUE, '["EMAIL"]'),
('高置信度异常', 'CONFIDENCE', 0.8000, 'CRITICAL', TRUE, '["EMAIL","SMS"]'),
('低特异度警告', 'CUSTOM', 0.6000, 'WARNING', FALSE, '["EMAIL"]');

SET FOREIGN_KEY_CHECKS = 1;

-- ============================================================
-- 视图：统计报表视图
-- ============================================================
DROP VIEW IF EXISTS `v_daily_statistics`;
CREATE VIEW `v_daily_statistics` AS
SELECT
    DATE(created_at) as stat_date,
    COUNT(*) as total_sessions,
    SUM(CASE WHEN status = 'DONE' THEN 1 ELSE 0 END) as completed_sessions,
    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) as failed_sessions,
    SUM(CASE WHEN abnormal_level = 2 THEN 1 ELSE 0 END) as abnormal_count,
    SUM(CASE WHEN abnormal_level = 1 THEN 1 ELSE 0 END) as suspicious_count,
    SUM(CASE WHEN abnormal_level = 0 THEN 1 ELSE 0 END) as normal_count,
    AVG(inference_time_ms) as avg_inference_time_ms
FROM telemetry_session
GROUP BY DATE(created_at)
ORDER BY stat_date DESC;

-- ============================================================
-- 存储过程：清理过期数据
-- ============================================================
DELIMITER $$

DROP PROCEDURE IF EXISTS `sp_cleanup_old_records`$$
CREATE PROCEDURE `sp_cleanup_old_records`(
    IN retention_days INT
)
BEGIN
    DECLARE cutoff_date TIMESTAMP;

    SET cutoff_date = DATE_SUB(NOW(), INTERVAL retention_days DAY);

    -- 删除旧日志
    DELETE il FROM inference_log il
    LEFT JOIN telemetry_session ts ON il.record_id = ts.record_id
    WHERE ts.id IS NULL;

    -- 删除旧会话（软删除可改为UPDATE status）
    DELETE FROM telemetry_session
    WHERE created_at < cutoff_date
      AND status IN ('DONE', 'FAILED');

    COMMIT;
END$$

DELIMITER ;
