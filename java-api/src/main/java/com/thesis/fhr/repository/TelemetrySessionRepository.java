package com.thesis.fhr.repository;

import java.time.Instant;
import java.util.List;
import java.util.Optional;

import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.JpaSpecificationExecutor;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;

import com.thesis.fhr.entity.TelemetrySessionEntity;

@Repository
public interface TelemetrySessionRepository extends JpaRepository<TelemetrySessionEntity, String>, JpaSpecificationExecutor<TelemetrySessionEntity> {

	Optional<TelemetrySessionEntity> findByRecordId(String recordId);

	List<TelemetrySessionEntity> findByStatus(com.thesis.fhr.domain.SessionStatus status);

	Page<TelemetrySessionEntity> findAllByOrderByCreatedAtDesc(Pageable pageable);

	@Query("SELECT t FROM TelemetrySessionEntity t WHERE t.processedAt IS NOT NULL ORDER BY t.processedAt DESC")
	List<TelemetrySessionEntity> findCompletedSessions(org.springframework.data.domain.Pageable pageable);

	@Query("SELECT COUNT(t) FROM TelemetrySessionEntity t WHERE t.createdAt BETWEEN :start AND :end")
	long countByCreatedAtBetween(Instant start, Instant end);

	@Query("SELECT COUNT(t) FROM TelemetrySessionEntity t WHERE t.abnormalLevel = :level AND t.processedAt IS NOT NULL")
	long countByAbnormalLevel(Integer level);

	@Query("SELECT AVG(t.inferenceTimeMs) FROM TelemetrySessionEntity t WHERE t.inferenceTimeMs IS NOT NULL")
	Double averageInferenceTime();
}
