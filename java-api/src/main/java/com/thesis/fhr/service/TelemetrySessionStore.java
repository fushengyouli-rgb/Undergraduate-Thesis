package com.thesis.fhr.service;

import java.time.Instant;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.springframework.stereotype.Service;

import com.fasterxml.jackson.databind.JsonNode;
import com.thesis.fhr.domain.TelemetrySession;

@Service
public class TelemetrySessionStore {

	private final Map<String, TelemetrySession> sessions = new ConcurrentHashMap<>();

	public TelemetrySession create(JsonNode payload) {
		String id = UUID.randomUUID().toString();
		TelemetrySession session = new TelemetrySession(id, Instant.now(), payload);
		sessions.put(id, session);
		return session;
	}

	public Optional<TelemetrySession> find(String id) {
		return Optional.ofNullable(sessions.get(id));
	}

}
