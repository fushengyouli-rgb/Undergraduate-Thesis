package com.thesis.fhr.repository;

import java.time.Instant;
import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;

import com.thesis.fhr.entity.InferenceLogEntity;
import com.thesis.fhr.entity.InferenceLogEntity.EventType;

@Repository
public interface InferenceLogRepository extends JpaRepository<InferenceLogEntity, Long> {

	List<InferenceLogEntity> findBySessionRecordIdOrderByTimestampDesc(String recordId);

	List<InferenceLogEntity> findByEventType(EventType eventType);

	@Query("SELECT COUNT(l) FROM InferenceLogEntity l WHERE l.eventType = :eventType AND l.timestamp BETWEEN :start AND :end")
	long countByEventTypeAndTimestampBetween(EventType eventType, Instant start, Instant end);
}
