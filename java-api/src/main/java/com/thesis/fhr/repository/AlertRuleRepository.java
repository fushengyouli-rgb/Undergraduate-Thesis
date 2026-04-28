package com.thesis.fhr.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import com.thesis.fhr.entity.AlertRuleEntity;

@Repository
public interface AlertRuleRepository extends JpaRepository<AlertRuleEntity, Integer> {

	List<AlertRuleEntity> findByIsEnabledTrue();
}
