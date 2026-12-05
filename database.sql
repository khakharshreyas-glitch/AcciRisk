-- AcciRisk — Minimal Normalized MySQL Schema
-- Database: saferoute_simple
-- 4 tables: accidents (read-only historical data), users, predictions, investigations

CREATE DATABASE IF NOT EXISTS saferoute_simple
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE saferoute_simple;

-- 1. Historical US Accident records (treated as read-only at runtime)
CREATE TABLE IF NOT EXISTS accidents (
  id INT AUTO_INCREMENT PRIMARY KEY,
  source_id VARCHAR(32) NOT NULL UNIQUE,
  severity TINYINT NOT NULL,
  start_time DATETIME NULL,
  start_lat DECIMAL(9, 6) NOT NULL,
  start_lng DECIMAL(9, 6) NOT NULL,
  distance_mi DECIMAL(8, 3) NULL,
  street VARCHAR(255) NULL,
  city VARCHAR(120) NULL,
  county VARCHAR(120) NULL,
  state VARCHAR(10) NOT NULL,
  temperature_f DECIMAL(6, 2) NULL,
  humidity_pct DECIMAL(5, 2) NULL,
  visibility_mi DECIMAL(6, 2) NULL,
  weather_condition VARCHAR(120) NULL,
  sunrise_sunset VARCHAR(20) NULL,
  crossing TINYINT(1) NOT NULL DEFAULT 0,
  junction TINYINT(1) NOT NULL DEFAULT 0,
  traffic_signal TINYINT(1) NOT NULL DEFAULT 0,
  INDEX idx_accidents_lat_lng (start_lat, start_lng),
  INDEX idx_accidents_state_weather (state, weather_condition),
  INDEX idx_accidents_state_severity (state, severity)
);

-- 2. Application users (Road Users + authorized Safety Analysts)
CREATE TABLE IF NOT EXISTS users (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(150) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  role ENUM('road_user', 'safety_analyst') NOT NULL DEFAULT 'road_user',
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Saved ML predictions (kept completely separate from historical accidents)
CREATE TABLE IF NOT EXISTS predictions (
  id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  accident_datetime DATETIME NOT NULL,
  state VARCHAR(10) NOT NULL,
  latitude DECIMAL(9, 6) NOT NULL,
  longitude DECIMAL(9, 6) NOT NULL,
  temperature_f DECIMAL(6, 2) NULL,
  humidity_pct DECIMAL(5, 2) NULL,
  visibility_mi DECIMAL(6, 2) NULL,
  weather_condition VARCHAR(100) NOT NULL,
  predicted_severity TINYINT NOT NULL,
  analyst_notes TEXT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_predictions_user
    FOREIGN KEY (user_id) REFERENCES users(id)
    ON DELETE CASCADE,
  INDEX idx_predictions_created (created_at)
);

-- 4. Road-safety investigation queries & analyst responses
CREATE TABLE IF NOT EXISTS investigations (
  id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  title VARCHAR(150) NOT NULL,
  description TEXT NOT NULL,
  location VARCHAR(150) NULL,
  status ENUM('Pending', 'Resolved') NOT NULL DEFAULT 'Pending',
  analyst_response TEXT NULL,
  responder_id INT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  resolved_at TIMESTAMP NULL,
  CONSTRAINT fk_investigations_user
    FOREIGN KEY (user_id) REFERENCES users(id)
    ON DELETE CASCADE,
  CONSTRAINT fk_investigations_responder
    FOREIGN KEY (responder_id) REFERENCES users(id)
    ON DELETE SET NULL,
  INDEX idx_investigations_status (status)
);
