package com.thesis.fhr.repository;

import java.time.Instant;
import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;

import com.thesis.fhr.entity.AlertRecordEntity;
import com.thesis.fhr.entity.AlertRecordEntity.Status;

@Repository
public interface AlertRecordRepository extends JpaRepository<AlertRecordEntity, Long> {

	List<AlertRecordEntity> findByStatus(Status status);

	@Query("SELECT a FROM AlertRecordEntity a WHERE a.session.recordId = :recordId ORDER BY a.createdAt DESC")
	List<AlertRecordEntity> findByRecordId(String recordId);

	@Query("SELECT COUNT(a) FROM AlertRecordEntity a WHERE a.createdAt BETWEEN :start AND :end")
	long countByCreatedAtBetween(Instant start, Instant end);
}
