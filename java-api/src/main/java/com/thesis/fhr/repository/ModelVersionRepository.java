package com.thesis.fhr.repository;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import com.thesis.fhr.entity.ModelVersionEntity;

@Repository
public interface ModelVersionRepository extends JpaRepository<ModelVersionEntity, Integer> {

	ModelVersionEntity findByIsActiveTrue();

	boolean existsByVersion(String version);
}
