"""
AcciRisk — Road Accident Severity Prediction and Risk Factor Analysis (main.py)
Stack: FastAPI, mysql.connector, hashlib, Python dict + secrets, scikit-learn
"""

import hashlib
import json
import math
import os
import secrets
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import mysql.connector
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent


def load_env():
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            parts = line.split("=", 1)
            os.environ.setdefault(parts[0].strip(), parts[1].strip())


load_env()

def require_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


DB_CFG = {
    "host": os.getenv("DB_HOST", "127.0.0.1").strip() or "127.0.0.1",
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": require_env("DB_USER"),
    "password": require_env("DB_PASSWORD"),
    "database": require_env("DB_NAME"),
}
ANALYST_EMAIL = os.getenv("ANALYST_EMAIL", "").strip().lower()
ANALYST_PASSWORD = os.getenv("ANALYST_PASSWORD", "")
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "86400"))

model = joblib.load(BASE_DIR / "models" / "saferoute_best_model.joblib")
feature_names = joblib.load(BASE_DIR / "models" / "saferoute_features.joblib")
SESSIONS: Dict[str, Dict[str, Any]] = {}

SEVERITY_LABELS = {
    1: "Level 1 — Minimal Traffic Impact",
    2: "Level 2 — Moderate Traffic Impact",
    3: "Level 3 — Significant Traffic Impact",
    4: "Level 4 — Major / Severe Traffic Impact",
}
NUMERIC_COLS = [
    "Start_Lat", "Start_Lng", "Temperature(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)",
    "Wind_Speed(mph)", "Precipitation(in)", "Hour", "Month", "DayOfWeek", "Rush_Hour", "Weekend",
    "Hour_Sin", "Hour_Cos", "Month_Sin", "Month_Cos", "Night", "Low_Visibility", "Heavy_Rain",
    "Dark_Low_Visibility", "Temperature(F)_invalid", "Pressure(in)_invalid", "Visibility(mi)_invalid",
    "Wind_Speed(mph)_invalid", "Precipitation(in)_invalid",
]
ROAD_FLAGS = [
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway",
    "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal", "Turning_Loop",
]
PRESET_CITIES = {
    "los angeles, ca": {"lat": 34.0537, "lng": -118.2428, "label": "Los Angeles, CA"},
    "san diego, ca": {"lat": 32.7157, "lng": -117.1611, "label": "San Diego, CA"},
    "san francisco, ca": {"lat": 37.7749, "lng": -122.4194, "label": "San Francisco, CA"},
    "san jose, ca": {"lat": 37.3382, "lng": -121.8863, "label": "San Jose, CA"},
    "new york, ny": {"lat": 40.7128, "lng": -74.0060, "label": "New York, NY"},
    "philadelphia, pa": {"lat": 39.9526, "lng": -75.1652, "label": "Philadelphia, PA"},
    "dallas, tx": {"lat": 32.7763, "lng": -96.7969, "label": "Dallas, TX"},
    "fort worth, tx": {"lat": 32.7532, "lng": -97.3327, "label": "Fort Worth, TX"},
    "miami, fl": {"lat": 25.7742, "lng": -80.1936, "label": "Miami, FL"},
    "west palm beach, fl": {"lat": 26.7154, "lng": -80.0533, "label": "West Palm Beach, FL"},
    "houston, tx": {"lat": 29.7604, "lng": -95.3698, "label": "Houston, TX"},
    "austin, tx": {"lat": 30.2672, "lng": -97.7431, "label": "Austin, TX"},
}

app = FastAPI(
    title="AcciRisk — Road Accident Severity Prediction and Risk Factor Analysis",
    description="Predict Severity. Assess Risk. Prioritize Safety.",
    version="1.0.0",
)


# --- Database & Auth Helpers ---
def get_db():
    return mysql.connector.connect(
        host=DB_CFG["host"], port=DB_CFG["port"], user=DB_CFG["user"],
        password=DB_CFG["password"], database=DB_CFG["database"],
    )


def db_query(sql: str, params: tuple = (), fetch: str = "all", commit: bool = False):
    conn = get_db()
    cur = conn.cursor(dictionary=True)
    try:
        cur.execute(sql, params)
        if commit:
            conn.commit()
            return cur.lastrowid, cur.rowcount
        if fetch == "one":
            return cur.fetchone()
        return cur.fetchall()
    finally:
        cur.close()
        conn.close()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100000).hex()
    return salt + "$" + digest


def verify_password(password: str, stored: str) -> bool:
    if not stored or "$" not in stored:
        return False
    parts = stored.split("$", 1)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), parts[0].encode(), 100000).hex()
    return secrets.compare_digest(digest, parts[1])


def ensure_analyst():
    if not ANALYST_EMAIL or not ANALYST_PASSWORD:
        return
    row = db_query("SELECT id FROM users WHERE email = %s", (ANALYST_EMAIL,), fetch="one")
    if row is None:
        db_query(
            "INSERT INTO users (name, email, password_hash, role) VALUES (%s, %s, %s, 'safety_analyst')",
            ("Lead Toll Officer", ANALYST_EMAIL, hash_password(ANALYST_PASSWORD)),
            commit=True,
        )


ensure_analyst()


def create_session(user: Dict[str, Any]) -> str:
    now = time.time()
    expired = [tok for tok, sess in SESSIONS.items() if sess["expires_at"] <= now]
    for tok in expired:
        SESSIONS.pop(tok, None)
    tok = secrets.token_urlsafe(32)
    SESSIONS[tok] = {"user": user, "expires_at": now + SESSION_TTL_SECONDS}
    return tok


def get_token(auth: Optional[str]) -> str:
    if auth and auth.startswith("Bearer "):
        return auth[7:].strip()
    return ""


def require_auth(auth: Optional[str]) -> Dict[str, Any]:
    tok = get_token(auth)
    session = SESSIONS.get(tok)
    if not session:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if session["expires_at"] <= time.time():
        SESSIONS.pop(tok, None)
        raise HTTPException(status_code=401, detail="Session expired. Please sign in again.")
    return session["user"]


def require_analyst(auth: Optional[str]) -> Dict[str, Any]:
    user = require_auth(auth)
    if user["role"] != "safety_analyst":
        raise HTTPException(status_code=403, detail="Toll Officer / Admin role required.")
    return user


# --- Request Schemas ---
class RegisterReq(BaseModel):
    name: str
    email: str
    password: str


class LoginReq(BaseModel):
    email: str
    password: str


class SimplePredictReq(BaseModel):
    date_time: str
    state: str
    latitude: float
    longitude: float
    temperature: float
    humidity: float
    visibility: float
    weather_condition: str


class FullPredictReq(BaseModel):
    data: Dict[str, Any]


class RouteReq(BaseModel):
    start_location: str
    end_location: str


class InvCreateReq(BaseModel):
    title: str
    description: str
    location: Optional[str] = None


class InvUpdateReq(BaseModel):
    status: str
    analyst_response: str = ""


class NoteReq(BaseModel):
    analyst_notes: str = ""


# --- ML Prediction Helpers ---
def map_weather(text: str) -> str:
    w = (text or "Unknown").strip().lower()
    if "thunder" in w or "storm" in w:
        return "Storm"
    if "snow" in w or "sleet" in w or "ice" in w or "freezing" in w:
        return "Snow_Ice"
    if "rain" in w or "drizzle" in w or "shower" in w:
        return "Rain"
    if "fog" in w or "mist" in w or "haze" in w or "smoke" in w:
        return "Fog_Haze"
    if "cloud" in w or "overcast" in w:
        return "Cloudy"
    if "clear" in w or "fair" in w:
        return "Clear"
    return "Other_Unknown"


def build_feature_row(p: SimplePredictReq) -> Dict[str, Any]:
    try:
        dt = datetime.fromisoformat(p.date_time.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid date_time format.") from exc

    hr, mo, dow = dt.hour, dt.month, dt.weekday()
    night = 0
    light = "Day"
    if hr < 6 or hr >= 19:
        night = 1
        light = "Night"

    rush_hour = 0
    if (7 <= hr <= 9) or (16 <= hr <= 19):
        rush_hour = 1

    weekend = 0
    if dow >= 5:
        weekend = 1

    low_vis = 0.0
    if p.visibility < 3.0:
        low_vis = 1.0

    heavy_rain = 0.0
    w_low = p.weather_condition.lower()
    if "heavy rain" in w_low or "thunder" in w_low:
        heavy_rain = 1.0

    row: Dict[str, Any] = {
        "Start_Lat": float(p.latitude), "Start_Lng": float(p.longitude),
        "Temperature(F)": float(p.temperature), "Humidity(%)": float(p.humidity),
        "Pressure(in)": np.nan, "Visibility(mi)": float(p.visibility),
        "Wind_Speed(mph)": np.nan, "Precipitation(in)": np.nan,
        "Hour": hr, "Month": mo, "DayOfWeek": dow, "Rush_Hour": rush_hour, "Weekend": weekend,
        "Hour_Sin": math.sin(2 * math.pi * hr / 24), "Hour_Cos": math.cos(2 * math.pi * hr / 24),
        "Month_Sin": math.sin(2 * math.pi * mo / 12), "Month_Cos": math.cos(2 * math.pi * mo / 12),
        "Night": night, "Low_Visibility": low_vis, "Heavy_Rain": heavy_rain,
        "Dark_Low_Visibility": float(night * low_vis),
        "Temperature(F)_invalid": 0, "Pressure(in)_invalid": 0, "Visibility(mi)_invalid": 0,
        "Wind_Speed(mph)_invalid": 0, "Precipitation(in)_invalid": 0,
        "State": p.state.strip().upper(), "Wind_Direction": None,
        "Weather_Group": map_weather(p.weather_condition),
        "Sunrise_Sunset": light, "Civil_Twilight": light,
        "Nautical_Twilight": light, "Astronomical_Twilight": light,
    }
    for flag in ROAD_FLAGS:
        row[flag] = False
    return row


def run_ml(feature_dict: Dict[str, Any], mode: str) -> Dict[str, Any]:
    ordered: Dict[str, Any] = {}
    for col in feature_names:
        ordered[col] = feature_dict.get(col, None)

    df_in = pd.DataFrame([ordered], columns=feature_names)
    for col in NUMERIC_COLS:
        if col in df_in.columns:
            df_in[col] = pd.to_numeric(df_in[col], errors="coerce")

    pred = int(model.predict(df_in)[0])
    scores = None
    if hasattr(model, "decision_function"):
        raw = np.atleast_1d(model.decision_function(df_in)[0])
        scores = []
        for v in raw:
            scores.append(round(float(v), 4))

    return {
        "predicted_severity": pred,
        "severity_label": SEVERITY_LABELS.get(pred, "Level " + str(pred)),
        "model_name": "Linear SVM",
        "input_mode": mode,
        "decision_scores": scores,
        "disclaimer": "Academic decision-support output (traffic impact 1-4). Linear SVM scores are margins, not probabilities.",
    }


# --- Route Geometry & Exposure Helpers ---
def in_us(lat: float, lng: float) -> bool:
    return (24.0 <= lat <= 50.0) and (-125.0 <= lng <= -66.0)


def resolve_location(text: str) -> Dict[str, Any]:
    q = (text or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Location cannot be empty.")
    if q.lower() in PRESET_CITIES:
        return PRESET_CITIES[q.lower()]

    if "," in q:
        raw_parts = q.split(",")
        if len(raw_parts) == 2:
            try:
                lat, lng = float(raw_parts[0].strip()), float(raw_parts[1].strip())
                if not in_us(lat, lng):
                    raise HTTPException(status_code=400, detail="Coordinates outside continental US scope.")
                return {"lat": lat, "lng": lng, "label": f"{lat:.4f}, {lng:.4f}"}
            except ValueError:
                pass

    r = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"format": "json", "countrycodes": "us", "limit": 1, "q": q},
        headers={"User-Agent": "AcciRisk/1.0"},
        timeout=10,
    )
    if r.status_code != 200 or not r.json():
        raise HTTPException(status_code=404, detail='No US location found for "' + q + '".')
    top = r.json()[0]
    lat, lng = float(top["lat"]), float(top["lon"])
    if not in_us(lat, lng):
        raise HTTPException(status_code=400, detail="United States routes only.")
    return {"lat": lat, "lng": lng, "label": top["display_name"]}


def seg_dist_km(plat: float, plng: float, alat: float, alng: float, blat: float, blng: float) -> float:
    cos_lat = math.cos(((alat + blat) * 0.5 * math.pi) / 180.0)
    px, py = (plng - alng) * 111.32 * cos_lat, (plat - alat) * 111.32
    bx, by = (blng - alng) * 111.32 * cos_lat, (blat - alat) * 111.32
    ls = bx * bx + by * by
    t = 0.0
    if ls > 0:
        t = max(0.0, min(1.0, (px * bx + py * by) / ls))
    return math.hypot(px - t * bx, py - t * by)


def route_exposure(coords: List[List[float]]) -> Dict[str, Any]:
    step = max(1, math.ceil(len(coords) / 80))
    pts = coords[::step]
    if pts[-1] != coords[-1]:
        pts.append(coords[-1])

    lats, lngs = [], []
    for p in pts:
        lngs.append(p[0])
        lats.append(p[1])

    rows = db_query(
        "SELECT start_lat, start_lng, severity FROM accidents WHERE start_lat BETWEEN %s AND %s AND start_lng BETWEEN %s AND %s",
        (min(lats) - 0.015, max(lats) + 0.015, min(lngs) - 0.015, max(lngs) + 0.015),
    )

    tot, sev = 0, 0
    for r in rows:
        alat, alng = float(r["start_lat"]), float(r["start_lng"])
        for i in range(len(pts) - 1):
            if seg_dist_km(alat, alng, pts[i][1], pts[i][0], pts[i + 1][1], pts[i + 1][0]) <= 0.5:
                tot += 1
                if int(r["severity"]) >= 3:
                    sev += 1
                break
    return {"total_accidents_near_route": tot, "severe_accidents_near_route": sev, "corridor_km": 0.5}


def find_safer_route(route_list: list, orig_exp: Dict[str, Any]):
    best_route, best_exp = None, None
    for cand in route_list:
        ce = route_exposure(cand["geometry"]["coordinates"])
        if ce["severe_accidents_near_route"] < orig_exp["severe_accidents_near_route"] and ce["total_accidents_near_route"] <= orig_exp["total_accidents_near_route"]:
            if best_exp is None or ce["severe_accidents_near_route"] < best_exp["severe_accidents_near_route"]:
                best_route, best_exp = cand, ce
    return best_route, best_exp


def format_route_summary(route_obj: Dict[str, Any], exp: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "distance_km": round(route_obj["distance"] / 1000, 2),
        "duration_min": round(route_obj["duration"] / 60, 1),
        "geometry": route_obj["geometry"],
        "total_accidents_near_route": exp["total_accidents_near_route"],
        "severe_accidents_near_route": exp["severe_accidents_near_route"],
        "corridor_km": exp["corridor_km"],
    }


# --- Static & Health Endpoints ---
@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def serve_css():
    return FileResponse(BASE_DIR / "style.css")


@app.get("/script.js")
def serve_js():
    return FileResponse(BASE_DIR / "script.js")


@app.get("/health")
@app.get("/api/health")
def health_check():
    model_loaded = model is not None and hasattr(model, "predict") and bool(feature_names)
    if not model_loaded:
        raise HTTPException(status_code=503, detail="ML model is not loaded.")
    try:
        counts = db_query(
            "SELECT "
            "(SELECT COUNT(*) FROM accidents) AS accidents, "
            "(SELECT COUNT(*) FROM users) AS users, "
            "(SELECT COUNT(*) FROM predictions) AS predictions, "
            "(SELECT COUNT(*) FROM investigations) AS investigations",
            fetch="one",
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database health check failed: {exc}") from exc
    return {
        "status": "ok",
        "backend": "FastAPI + mysql.connector",
        "model": "Linear SVM",
        "model_loaded": True,
        "features": len(feature_names),
        "database_connected": True,
        "tables_accessible": True,
        "historical_accidents_count": int(counts["accidents"]),
    }


@app.get("/api/status")
def api_status():
    counts = db_query(
        "SELECT (SELECT COUNT(*) FROM accidents) AS accidents, (SELECT COUNT(*) FROM users) AS users, "
        "(SELECT COUNT(*) FROM predictions) AS predictions, (SELECT COUNT(*) FROM investigations) AS investigations, "
        "(SELECT COUNT(*) FROM investigations WHERE status='Pending') AS pending_investigations",
        fetch="one",
    )
    return {"api": "AcciRisk", "status": "running", "database": DB_CFG["database"], "table_counts": counts, "ml_model": "Linear SVM", "expected_features": len(feature_names)}


@app.post("/predict")
def predict_full(req: FullPredictReq):
    return run_ml(req.data, "full_46_features")


@app.post("/predict-simple")
def predict_simple(req: SimplePredictReq):
    return run_ml(build_feature_row(req), "simple_8_inputs")


# --- Auth Endpoints ---
@app.post("/api/auth/register", status_code=201)
def register(req: RegisterReq):
    name, email = req.name.strip(), req.email.strip().lower()
    if not name or not email or len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Name, email, and password (min 6 chars) required.")
    if db_query("SELECT id FROM users WHERE email = %s", (email,), fetch="one"):
        raise HTTPException(status_code=409, detail="Email already exists.")

    uid, _ = db_query("INSERT INTO users (name, email, password_hash, role) VALUES (%s, %s, %s, 'road_user')", (name, email, hash_password(req.password)), commit=True)
    user = {"id": uid, "name": name, "email": email, "role": "road_user"}
    tok = create_session(user)
    return {"token": tok, "user": user}


@app.post("/api/auth/login")
def login(req: LoginReq):
    row = db_query("SELECT id, name, email, password_hash, role FROM users WHERE email = %s", (req.email.strip().lower(),), fetch="one")
    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    user = {"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"]}
    tok = create_session(user)
    return {"token": tok, "user": user}


@app.post("/api/auth/logout")
def logout(authorization: Optional[str] = Header(default=None)):
    SESSIONS.pop(get_token(authorization), None)
    return {"message": "Logged out."}


@app.get("/api/auth/me")
def auth_me(authorization: Optional[str] = Header(default=None)):
    return {"user": require_auth(authorization)}


# --- Main Feature Endpoints ---
@app.post("/api/predict")
def app_predict(req: SimplePredictReq, authorization: Optional[str] = Header(default=None)):
    user = require_auth(authorization)
    st = req.state.strip().upper()
    if len(st) < 2 or not (-90 <= req.latitude <= 90) or not (-180 <= req.longitude <= 180) or not (-100 <= req.temperature <= 140) or not (0 <= req.humidity <= 100) or not (0 <= req.visibility <= 100):
        raise HTTPException(status_code=400, detail="Invalid prediction input values.")

    ml = run_ml(build_feature_row(req), "simple_8_inputs")
    dt_str = req.date_time.strip().replace("T", " ")[:19]
    if len(dt_str) == 16:
        dt_str += ":00"

    pid, _ = db_query(
        "INSERT INTO predictions (user_id, accident_datetime, state, latitude, longitude, temperature_f, humidity_pct, visibility_mi, weather_condition, predicted_severity) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (user["id"], dt_str, st, req.latitude, req.longitude, req.temperature, req.humidity, req.visibility, req.weather_condition.strip(), ml["predicted_severity"]),
        commit=True,
    )
    stats = db_query("SELECT COUNT(*) AS tot, SUM(CASE WHEN severity>=3 THEN 1 ELSE 0 END) AS sev FROM accidents WHERE state=%s", (st,), fetch="one")
    top_w = db_query("SELECT weather_condition, COUNT(*) AS severe_count FROM accidents WHERE state=%s AND severity>=3 AND weather_condition IS NOT NULL GROUP BY weather_condition ORDER BY severe_count DESC LIMIT 3", (st,))
    tot, sev = int(stats["tot"] or 0), int(stats["sev"] or 0)
    share_pct = 0
    if tot > 0:
        share_pct = round((sev / tot) * 100, 2)

    return {
        "prediction_id": pid,
        "predicted_severity": ml["predicted_severity"],
        "severity_label": ml["severity_label"],
        "model_name": ml["model_name"],
        "input_mode": ml["input_mode"],
        "decision_scores": ml["decision_scores"],
        "disclaimer": ml["disclaimer"],
        "historical_context": {"state": st, "total_accidents": tot, "severe_accidents": sev, "severe_share_pct": share_pct, "top_severe_weather": top_w},
    }


@app.post("/api/routes/compare")
def compare_routes(req: RouteReq, authorization: Optional[str] = Header(default=None)):
    require_auth(authorization)
    sc, ec = resolve_location(req.start_location), resolve_location(req.end_location)
    r = requests.get(f"https://router.project-osrm.org/route/v1/driving/{sc['lng']},{sc['lat']};{ec['lng']},{ec['lat']}?alternatives=3&overview=full&geometries=geojson", timeout=15)
    routes = []
    if r.status_code == 200:
        routes = r.json().get("routes", [])
    if not routes:
        raise HTTPException(status_code=404, detail="No US road route found.")

    orig = routes[0]
    oe = route_exposure(orig["geometry"]["coordinates"])
    res: Dict[str, Any] = {
        "start": sc, "end": ec, "alternative_available": False, "alternative_route": None, "summary": "",
        "original_route": format_route_summary(orig, oe),
        "disclaimer": "Based on historical US accidents within 0.5 km of route geometry. Lower historical exposure does not guarantee safety.",
    }

    best_alt, best_exp = find_safer_route(routes[1:], oe)
    if best_alt is None:
        dlat, dlng = ec["lat"] - sc["lat"], ec["lng"] - sc["lng"]
        norm = math.hypot(dlat, dlng)
        if norm == 0:
            norm = 1.0
        nx, ny = -dlng / norm, dlat / norm
        mlat, mlng = (sc["lat"] + ec["lat"]) / 2, (sc["lng"] + ec["lng"]) / 2
        extra = []
        for offset in (0.05, -0.05, 0.10, -0.10, 0.20, -0.20):
            vu = f"https://router.project-osrm.org/route/v1/driving/{sc['lng']},{sc['lat']};{mlng + offset * nx:.4f},{mlat + offset * ny:.4f};{ec['lng']},{ec['lat']}?overview=full&geometries=geojson"
            vr = requests.get(vu, timeout=8)
            if vr.status_code == 200:
                vroutes = vr.json().get("routes", [])
                if vroutes and vroutes[0]["distance"] <= orig["distance"] * 1.45:
                    extra.append(vroutes[0])
        best_alt, best_exp = find_safer_route(extra, oe)

    if best_alt is None:
        res["summary"] = "Original (Red) route already has lower severe and total historical accident exposure than checked alternatives; no safer alternative is suggested."
        return res

    res["alternative_available"] = True
    res["alternative_route"] = format_route_summary(best_alt, best_exp)
    res["summary"] = f"Lower-exposure alternative (Green) has {best_exp['severe_accidents_near_route']} severe ({best_exp['total_accidents_near_route']} total) vs {oe['severe_accidents_near_route']} severe ({oe['total_accidents_near_route']} total) on original."
    return res


@app.get("/api/hotspots")
def get_hotspots(state: str = "CA", authorization: Optional[str] = Header(default=None)):
    user = require_auth(authorization)
    st = (state or "CA").strip().upper()
    if len(st) != 2 or not st.isalpha():
        raise HTTPException(status_code=400, detail="Invalid 2-letter US state code.")

    if user["role"] == "safety_analyst":
        rows = db_query(
            "SELECT ROUND(start_lat,3) AS lat, ROUND(start_lng,3) AS lng, COALESCE(MAX(city),'Unknown') AS city, "
            "COALESCE(MAX(street),'Unknown') AS street, COUNT(*) AS tot, SUM(CASE WHEN severity>=3 THEN 1 ELSE 0 END) AS sev, "
            "SUM(CASE WHEN sunrise_sunset='Night' THEN 1 ELSE 0 END) AS night, SUM(CASE WHEN junction=1 OR traffic_signal=1 THEN 1 ELSE 0 END) AS junc "
            "FROM accidents WHERE state=%s GROUP BY ROUND(start_lat,3), ROUND(start_lng,3) ORDER BY sev DESC, tot DESC LIMIT 15",
            (st,),
        )
        spots = []
        for r in rows:
            tot, sev, night = int(r["tot"]), int(r["sev"] or 0), int(r["night"] or 0)
            if sev >= 20 and night >= 10:
                action = "CCTV + Night Patrol"
            elif sev >= 10:
                action = "Patrol + Inspection"
            else:
                action = "Routine Monitoring"
            spots.append({
                "lat": float(r["lat"]), "lng": float(r["lng"]), "city": r["city"], "street": r["street"],
                "total_accidents": tot, "severe_accidents": sev, "severe_rate_pct": round((sev / tot) * 100, 1),
                "night_accidents": night, "junction_signal_count": int(r["junc"] or 0), "priority_action": action,
            })
        hrs = db_query("SELECT HOUR(start_time) AS hr, COUNT(*) AS cnt FROM accidents WHERE state=%s AND severity>=3 AND start_time IS NOT NULL GROUP BY HOUR(start_time) ORDER BY cnt DESC LIMIT 3", (st,))
        wth = db_query("SELECT weather_condition, COUNT(*) AS cnt FROM accidents WHERE state=%s AND severity>=3 AND weather_condition IS NOT NULL GROUP BY weather_condition ORDER BY cnt DESC LIMIT 3", (st,))
        peak_hours, top_weather = [], []
        for h in hrs:
            peak_hours.append(f"{int(h['hr']):02d}:00 ({h['cnt']})")
        for w in wth:
            top_weather.append(f"{w['weather_condition']} ({w['cnt']})")
        return {"state": st, "view_mode": "analyst_detailed", "description": "Toll Officer / Admin Corridor Priority: Top 15 high-severity stretches.", "toll_insights": {"peak_hours": peak_hours, "top_weather": top_weather}, "hotspots": spots}

    rows = db_query("SELECT ROUND(start_lat,2) AS lat, ROUND(start_lng,2) AS lng, COALESCE(MAX(city),'Unknown') AS city, COUNT(*) AS tot FROM accidents WHERE state=%s GROUP BY ROUND(start_lat,2), ROUND(start_lng,2) ORDER BY tot DESC LIMIT 5", (st,))
    spots = []
    for r in rows:
        tot = int(r["tot"])
        zone = "Elevated Density"
        if tot >= 120:
            zone = "High Density"
        spots.append({"lat": float(r["lat"]), "lng": float(r["lng"]), "city": r["city"], "total_accidents": tot, "zone_level": zone})
    return {"state": st, "view_mode": "road_user_summary", "description": "Road User Awareness: Top 5 ~1km caution zones.", "hotspots": spots}


@app.get("/api/investigations")
def list_investigations(authorization: Optional[str] = Header(default=None)):
    user = require_auth(authorization)
    if user["role"] == "safety_analyst":
        rows = db_query("SELECT i.*, u.name AS user_name, u.email AS user_email FROM investigations i JOIN users u ON i.user_id = u.id ORDER BY i.created_at DESC")
    else:
        rows = db_query("SELECT id, title, description, location, status, analyst_response, created_at, resolved_at FROM investigations WHERE user_id = %s ORDER BY created_at DESC", (user["id"],))
    return {"investigations": rows}


@app.post("/api/investigations", status_code=201)
def create_investigation(req: InvCreateReq, authorization: Optional[str] = Header(default=None)):
    user = require_auth(authorization)
    title, desc = req.title.strip(), req.description.strip()
    if not title or not desc:
        raise HTTPException(status_code=400, detail="Title and description required.")
    loc = None
    if req.location and req.location.strip():
        loc = req.location.strip()
    nid, _ = db_query("INSERT INTO investigations (user_id, title, description, location, status) VALUES (%s, %s, %s, %s, 'Pending')", (user["id"], title, desc, loc), commit=True)
    return {"id": nid, "message": "Concern logged."}


@app.put("/api/investigations/{inv_id}")
def update_investigation(inv_id: int, req: InvUpdateReq, authorization: Optional[str] = Header(default=None)):
    analyst = require_analyst(authorization)
    st = "Pending"
    if req.status == "Resolved":
        st = "Resolved"
    _, aff = db_query("UPDATE investigations SET status=%s, analyst_response=%s, responder_id=%s, resolved_at=CASE WHEN %s='Resolved' THEN CURRENT_TIMESTAMP ELSE NULL END WHERE id=%s", (st, req.analyst_response.strip(), analyst["id"], st, inv_id), commit=True)
    if aff == 0:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    return {"message": "Investigation updated."}


@app.get("/api/predictions")
def list_predictions(authorization: Optional[str] = Header(default=None)):
    require_analyst(authorization)
    return {"predictions": db_query("SELECT p.*, u.name AS user_name, u.email AS user_email FROM predictions p JOIN users u ON p.user_id = u.id ORDER BY p.created_at DESC LIMIT 100")}


@app.put("/api/predictions/{pred_id}")
def update_prediction_note(pred_id: int, req: NoteReq, authorization: Optional[str] = Header(default=None)):
    require_analyst(authorization)
    _, aff = db_query("UPDATE predictions SET analyst_notes=%s WHERE id=%s", (req.analyst_notes.strip(), pred_id), commit=True)
    if aff == 0:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return {"message": "Note updated."}


@app.delete("/api/predictions/{pred_id}")
def delete_prediction(pred_id: int, authorization: Optional[str] = Header(default=None)):
    require_analyst(authorization)
    _, aff = db_query("DELETE FROM predictions WHERE id=%s", (pred_id,), commit=True)
    if aff == 0:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return {"message": "Prediction deleted."}


@app.get("/api/model-info")
def model_info():
    p = BASE_DIR / "models" / "model_metrics.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="model_metrics.json not found.")
    return json.loads(p.read_text(encoding="utf-8"))
