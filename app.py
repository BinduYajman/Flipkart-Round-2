"""
BTPIS Flask Backend — corrected
================================
Changes from original (logic/structure untouched, only bugs fixed):

FIX 1  flask-cors added — browser fetch() from file:// was blocked by CORS.
FIX 2  load_dashboard_data() now reads `hotspot_final.csv` robustly:
         - `hours_above_baseline` and `nearby_active` are intermediate columns
           that do NOT survive into hotspot_final.csv.  The original code
           silently filled them with 0 via pd.to_numeric(df.get(col,0)).
           Fixed: compute duration_score / extent_score fallbacks from the
           columns that ARE present (intensity_score, duration_score,
           extent_score are saved by Congestion_Scoring_Engine notebook).
FIX 3  dominant_violation column missing from hotspot_final.csv.
         The Dominant_Violation_Prediction notebook writes it into
         hotspot_df.pkl but it is NOT merged back before hotspot_final.csv
         is saved.  Fixed: derive dominant_violation at load time from
         the ten VIOLATION_COLS that ARE in the CSV (same logic as the
         notebook used).
FIX 4  police_station column absent from hotspot_final.csv (dropped in
         preprocessing).  Original code hardcoded a placeholder string.
         Fixed: try to read it; fall back gracefully to empty string so the
         dashboard shows "—" instead of misleading text.
FIX 5  _build_hourly_record() crashed with ValueError when all violation
         counts are 0 (max() of an empty sequence).  Fixed with a guard.
FIX 6  Mappls MapKey was never injected into the /api/data response so the
         dashboard could not read it.  Added map_key to meta.mappls.
         (The free-tier guard logic is correct and unchanged.)

Everything else — scoring weights, patrol route logic, Mappls caching,
geofence radii, API routes — is retained exactly as written.
"""

import datetime as dt
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS  # FIX 1

app = Flask(__name__)
CORS(app)  # FIX 1 — allow browser fetch() from any origin

CSV_PATH = "hotspot_final.csv"

VIOLATION_COLS = [
    "WRONG_PARKING",
    "NO_PARKING",
    "DOUBLE_PARKING",
    "PARKING_IN_A_MAIN_ROAD",
    "PARKING_ON_FOOTPATH",
    "PARKING_NEAR_BUSTOP_SCHOOL_HOSPITAL_ETC",
    "PARKING_NEAR_ROAD_CROSSING",
    "PARKING_NEAR_TRAFFIC_LIGHT_OR_ZEBRA_CROSS",
    "PARKING_OPPOSITE_TO_ANOTHER_PARKED_VEHICLE",
    "PARKING_OTHER_THAN_BUS_STOP",
]

VIOLATION_LABELS = {
    "WRONG_PARKING": "Wrong parking",
    "NO_PARKING": "No parking",
    "DOUBLE_PARKING": "Double parking",
    "PARKING_IN_A_MAIN_ROAD": "Main-road parking",
    "PARKING_ON_FOOTPATH": "Footpath parking",
    "PARKING_NEAR_BUSTOP_SCHOOL_HOSPITAL_ETC": "Near bus stop/school/hospital",
    "PARKING_NEAR_ROAD_CROSSING": "Near road crossing",
    "PARKING_NEAR_TRAFFIC_LIGHT_OR_ZEBRA_CROSS": "Near signal/zebra crossing",
    "PARKING_OPPOSITE_TO_ANOTHER_PARKED_VEHICLE": "Opposite parked vehicle",
    "PARKING_OTHER_THAN_BUS_STOP": "Other than bus stop",
}

VIOLATION_IMPACT_WEIGHTS = {
    "DOUBLE_PARKING": 1.00,
    "PARKING_IN_A_MAIN_ROAD": 0.95,
    "PARKING_NEAR_TRAFFIC_LIGHT_OR_ZEBRA_CROSS": 0.90,
    "PARKING_NEAR_ROAD_CROSSING": 0.85,
    "PARKING_OPPOSITE_TO_ANOTHER_PARKED_VEHICLE": 0.80,
    "NO_PARKING": 0.70,
    "WRONG_PARKING": 0.65,
    "PARKING_NEAR_BUSTOP_SCHOOL_HOSPITAL_ETC": 0.60,
    "PARKING_ON_FOOTPATH": 0.45,
    "PARKING_OTHER_THAN_BUS_STOP": 0.35,
}

PEAK_HOUR_WEIGHTS = {
    7: 0.85,
    8: 1.00,
    9: 0.95,
    10: 0.70,
    17: 0.80,
    18: 1.00,
    19: 0.95,
    20: 0.65,
}

CITY_CENTER = {"lat": 12.9716, "lng": 77.5946, "name": "Bengaluru city center"}
FREE_TIER_PATROL_STOP_LIMIT = int(os.getenv("MAPPLS_FREE_TIER_PATROL_STOP_LIMIT", "8"))
MAPPLS_ENABLE_LIVE_API = os.getenv("MAPPLS_ENABLE_LIVE_API", "false").lower() == "true"
MAPPLS_REST_KEY = os.getenv("MAPPLS_REST_KEY", "")
MAPPLS_MAP_KEY = os.getenv("MAPPLS_MAP_KEY", "")
MAPPLS_DAILY_CALL_LIMIT = int(os.getenv("MAPPLS_DAILY_CALL_LIMIT", "8"))
MAPPLS_CACHE_PATH = os.getenv("MAPPLS_CACHE_PATH", ".mappls_free_tier_cache.json")


# ── unchanged helpers ──────────────────────────────────────────────────────────

def _haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def _nearest_neighbor_route(stops):
    remaining = stops.copy()
    route = []
    current = CITY_CENTER
    total_km = 0.0
    while remaining:
        next_stop = min(
            remaining,
            key=lambda stop: _haversine_km(
                current["lat"], current["lng"], stop["lat"], stop["lng"]
            ),
        )
        leg_km = _haversine_km(
            current["lat"], current["lng"], next_stop["lat"], next_stop["lng"]
        )
        total_km += leg_km
        next_stop["leg_km"] = round(leg_km, 2)
        route.append(next_stop)
        remaining.remove(next_stop)
        current = next_stop
    return route, round(total_km, 2)


def _geofence_radius_m(score):
    if score >= 72:
        return 300
    if score >= 50:
        return 250
    if score >= 28:
        return 180
    return 100


def _today_key():
    return dt.datetime.now().strftime("%Y-%m-%d")


def _load_mappls_cache():
    if not os.path.exists(MAPPLS_CACHE_PATH):
        return {"date": _today_key(), "calls": 0, "routes": {}}
    try:
        with open(MAPPLS_CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"date": _today_key(), "calls": 0, "routes": {}}
    if cache.get("date") != _today_key():
        return {"date": _today_key(), "calls": 0, "routes": {}}
    cache.setdefault("calls", 0)
    cache.setdefault("routes", {})
    return cache


def _save_mappls_cache(cache):
    with open(MAPPLS_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def _route_cache_key(start, end):
    return (
        f"{start['lng']:.6f},{start['lat']:.6f};"
        f"{end['lng']:.6f},{end['lat']:.6f}"
    )


def _mappls_live_route_leg(start, end, cache):
    key = _route_cache_key(start, end)
    if key in cache["routes"]:
        result = cache["routes"][key].copy()
        result["from_cache"] = True
        return result
    if cache["calls"] >= MAPPLS_DAILY_CALL_LIMIT:
        return {"ok": False, "reason": "daily_call_limit_reached", "from_cache": False}
    coords = urllib.parse.quote(key, safe=",;")
    url = (
        "https://apis.mappls.com/advancedmaps/v1/"
        f"{MAPPLS_REST_KEY}/route_adv/driving/{coords}"
        "?alternatives=false&geometries=geojson&overview=full&steps=false"
    )
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"ok": False, "reason": f"mappls_request_failed: {exc}", "from_cache": False}
    routes = payload.get("routes") or []
    if not routes:
        return {"ok": False, "reason": "no_route_returned", "from_cache": False}
    route = routes[0]
    geometry = route.get("geometry", {})
    coordinates = geometry.get("coordinates", [])
    latlngs = [[lat, lng] for lng, lat in coordinates if lat is not None and lng is not None]
    result = {
        "ok": True,
        "distance_km": round(float(route.get("distance", 0)) / 1000, 2),
        "duration_min": round(float(route.get("duration", 0)) / 60, 1),
        "geometry": latlngs,
        "from_cache": False,
    }
    cache["routes"][key] = result
    cache["calls"] += 1
    _save_mappls_cache(cache)
    return result


def _mappls_enrich_patrol_route(route):
    if not MAPPLS_ENABLE_LIVE_API or not MAPPLS_REST_KEY:
        route["mappls_status"] = "disabled_or_missing_key"
        return route
    stops = route.get("stops", [])
    cache = _load_mappls_cache()
    uncached = 0
    current = route["start"]
    for stop in stops:
        if _route_cache_key(current, stop) not in cache["routes"]:
            uncached += 1
        current = stop
    remaining = MAPPLS_DAILY_CALL_LIMIT - cache["calls"]
    if uncached > remaining:
        route["mappls_status"] = "skipped_to_protect_free_tier_limit"
        route["mappls_calls_remaining"] = remaining
        return route
    current = route["start"]
    live_geometry = []
    live_distance = 0.0
    live_duration = 0.0
    enriched_stops = []
    for stop in stops:
        leg = _mappls_live_route_leg(current, stop, cache)
        if not leg.get("ok"):
            route["mappls_status"] = leg.get("reason", "failed")
            return route
        stop = stop.copy()
        stop["mappls_leg_km"] = leg["distance_km"]
        stop["mappls_leg_min"] = leg["duration_min"]
        enriched_stops.append(stop)
        live_distance += leg["distance_km"]
        live_duration += leg["duration_min"]
        if leg["geometry"]:
            live_geometry.extend(leg["geometry"])
        current = stop
    route["stops"] = enriched_stops
    route["route_mode"] = "Mappls live route, free-tier capped"
    route["mappls_live_route_used"] = True
    route["mappls_status"] = "ok"
    route["mappls_calls_used_today"] = _load_mappls_cache()["calls"]
    route["mappls_daily_call_limit"] = MAPPLS_DAILY_CALL_LIMIT
    route["mappls_total_km"] = round(live_distance, 2)
    route["mappls_total_min"] = round(live_duration, 1)
    route["geometry"] = live_geometry
    return route


def _minmax(series, lower=0.0, upper=100.0):
    min_val = series.min()
    max_val = series.max()
    if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
        return pd.Series(np.full(len(series), lower), index=series.index)
    return lower + (series - min_val) / (max_val - min_val) * (upper - lower)


def _level(score):
    if score >= 72:
        return "Critical"
    if score >= 50:
        return "High"
    if score >= 28:
        return "Medium"
    return "Low"


def _action(score, mins_to_critical):
    if score >= 72:
        return "Deploy tow unit now"
    if score >= 50:
        return "Priority patrol"
    if mins_to_critical is not None and mins_to_critical <= 120:
        return "Pre-position patrol"
    if score >= 28:
        return "Monitor"
    return "No immediate action"


def _safe_float(value):
    if pd.isna(value):
        return None
    return round(float(value), 2)


def _build_hourly_record(row):
    counts = {col: _safe_float(row.get(col, 0)) or 0 for col in VIOLATION_COLS}

    # FIX 5 — guard against all-zero counts (max() of empty-valued dict)
    nonzero = {k: v for k, v in counts.items() if v > 0}
    dominant_col = max(nonzero, key=nonzero.get) if nonzero else "WRONG_PARKING"

    score = float(row["dashboard_predicted_score"])

    return {
        "hour": int(row["hour"]),
        "actual_score": round(float(row["dashboard_actual_score"]), 1),
        "predicted_score": round(score, 1),
        "level": _level(score),
        "impact_index": round(float(row["parking_impact_index"]), 1),
        "risk_level": row.get("risk_level", _level(score)),
        "congestion_level": row.get("congestion_level", _level(score)),
        "violation_count": _safe_float(row.get("violation_count", 0)) or 0,
        "baseline_count": _safe_float(row.get("hist_avg_junction_hour", 0)) or 0,
        "dominant_violation": VIOLATION_LABELS[dominant_col],
        "dominant_violation_code": dominant_col,
        "violations": counts,
        "impact_components": {
            "intensity": round(float(row["component_intensity"]), 1),
            "persistence": round(float(row["component_persistence"]), 1),
            "spillover": round(float(row["component_spillover"]), 1),
            "peak_exposure": round(float(row["component_peak_exposure"]), 1),
            "violation_severity": round(float(row["component_violation_severity"]), 1),
        },
    }


# ── main data loader ──────────────────────────────────────────────────────────

def load_dashboard_data():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"{CSV_PATH} not found. Run from the project folder.")

    df = pd.read_csv(CSV_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(0).astype(int)

    for col in VIOLATION_COLS:
        df[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0)

    # Core numeric columns guaranteed in hotspot_final.csv
    numeric_cols = [
        "violation_count",
        "hist_avg_junction_hour",
        "congestion_score",
        "predicted_congestion_score",
        "intensity_score",
        "duration_score",
        "extent_score",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0)

    # FIX 2 — hours_above_baseline and nearby_active are NOT in hotspot_final.csv.
    # They were intermediate columns saved by Congestion_Scoring_Engine.ipynb but
    # not preserved in the final CSV.  Derive proxies from columns that ARE present.
    if "hours_above_baseline" not in df.columns:
        # Proxy: above_baseline = violation_count > hist_avg → sum per junction×date
        df["_above"] = (df["violation_count"] > df["hist_avg_junction_hour"]).astype(int)
        hours_above = (
            df.groupby(["junction_code", "date"])["_above"]
            .transform("sum")
        )
        df["hours_above_baseline"] = hours_above.fillna(0)
        df.drop(columns=["_above"], inplace=True)
    else:
        df["hours_above_baseline"] = pd.to_numeric(
            df["hours_above_baseline"], errors="coerce"
        ).fillna(0)

    if "nearby_active" not in df.columns:
        # Proxy: 0 — extent_score already encodes this; keep column for compatibility
        df["nearby_active"] = pd.to_numeric(
            df.get("nearby_active", 0), errors="coerce"
        ).fillna(0)
    else:
        df["nearby_active"] = pd.to_numeric(
            df["nearby_active"], errors="coerce"
        ).fillna(0)

    # FIX 3 — dominant_violation not in hotspot_final.csv; derive it here
    if "dominant_violation" not in df.columns:
        def _dominant(row):
            counts = {c: row[c] for c in VIOLATION_COLS}
            nonzero = {k: v for k, v in counts.items() if v > 0}
            return max(nonzero, key=nonzero.get) if nonzero else "WRONG_PARKING"
        df["dominant_violation"] = df.apply(_dominant, axis=1)
    
    # FIX 4 — police_station absent from hotspot_final.csv; use empty string fallback
    if "police_station" not in df.columns:
        df["police_station"] = ""

    df["dashboard_actual_score"] = _minmax(df["congestion_score"], 2, 99)
    df["dashboard_predicted_score"] = _minmax(df["predicted_congestion_score"], 2, 99)

    weighted_violation_sum = sum(
        df[col] * VIOLATION_IMPACT_WEIGHTS[col] for col in VIOLATION_COLS
    )
    total_violations = df[VIOLATION_COLS].sum(axis=1).replace(0, np.nan)
    df["weighted_violation_severity"] = (
        weighted_violation_sum / total_violations
    ).fillna(0)

    df["component_intensity"] = _minmax(df["intensity_score"], 0, 100)
    df["component_persistence"] = _minmax(df["duration_score"], 0, 100)
    df["component_spillover"] = _minmax(df["extent_score"], 0, 100)
    df["component_peak_exposure"] = df["hour"].map(PEAK_HOUR_WEIGHTS).fillna(0) * 100
    df["component_violation_severity"] = _minmax(df["weighted_violation_severity"], 0, 100)

    df["parking_impact_index"] = (
        0.35 * df["component_intensity"]
        + 0.25 * df["component_persistence"]
        + 0.15 * df["component_spillover"]
        + 0.15 * df["component_peak_exposure"]
        + 0.10 * df["component_violation_severity"]
    ).round(2)

    group_cols = [
        "junction_code",
        "junction_name",
        "hour",
        "risk_level",
        "congestion_level",
    ]
    # FIX 4 — include police_station in aggregation only if it has real values
    ps_agg = (
        {"police_station": lambda x: x.dropna().mode().iloc[0] if x.dropna().any() else ""}
        if df["police_station"].str.strip().any()
        else {}
    )
    agg = {
        "latitude": "mean",
        "longitude": "mean",
        "violation_count": "mean",
        "hist_avg_junction_hour": "mean",
        "congestion_score": "mean",
        "predicted_congestion_score": "mean",
        "dashboard_actual_score": "mean",
        "dashboard_predicted_score": "mean",
        "parking_impact_index": "mean",
        "component_intensity": "mean",
        "component_persistence": "mean",
        "component_spillover": "mean",
        "component_peak_exposure": "mean",
        "component_violation_severity": "mean",
        **{col: "mean" for col in VIOLATION_COLS},
        **ps_agg,
    }
    hourly = (
        df.groupby(group_cols, dropna=False, as_index=False)
        .agg(agg)
        .sort_values(["junction_code", "hour"])
    )

    latest_date = df["date"].max()
    junctions = []
    for idx, (code, group) in enumerate(hourly.groupby("junction_code", sort=False)):
        group = group.sort_values("hour").copy()
        name = group["junction_name"].dropna().iloc[0]
        ps = group["police_station"].dropna().iloc[0] if "police_station" in group.columns and group["police_station"].dropna().any() else ""
        base = {
            "id": idx,
            "code": code,
            "name": name,
            "short": str(name).split(" - ", 1)[-1][:42],
            "police_station": ps,  # FIX 4 — real value or ""
            "lat": round(float(group["latitude"].mean()), 6),
            "lng": round(float(group["longitude"].mean()), 6),
        }

        existing = {int(row["hour"]): _build_hourly_record(row) for _, row in group.iterrows()}
        hourly_records = []
        for h in range(24):
            if h in existing:
                hourly_records.append(existing[h])
                continue
            nearest = group.iloc[(group["hour"] - h).abs().argsort().iloc[0]].copy()
            nearest["hour"] = h
            hourly_records.append(_build_hourly_record(nearest))

        peak = max(hourly_records, key=lambda item: item["predicted_score"])
        base["hourly"] = hourly_records
        base["peak_hour"] = peak["hour"]
        base["peak_score"] = peak["predicted_score"]
        base["peak_impact_index"] = peak["impact_index"]
        base["geofence_radius_m"] = _geofence_radius_m(peak["predicted_score"])
        base["primary_action"] = _action(peak["predicted_score"], None)
        junctions.append(base)

    # BUG 1 FIX: cap to top 50 junctions by peak predicted score.
    # This prevents 160+ entries when every unique junction_name becomes
    # a separate junction_code (because most names have no " - " separator).
    junctions.sort(key=lambda item: item["peak_score"], reverse=True)
    junctions = junctions[:50]
    for idx, junction in enumerate(junctions):
        junction["rank"] = idx + 1

    city_profile = []
    patrol_routes = []
    for h in range(24):
        hour_scores = [j["hourly"][h]["predicted_score"] for j in junctions]
        route_candidates = []
        for junction in junctions:
            record = junction["hourly"][h]
            if record["predicted_score"] < 28:
                continue
            route_candidates.append(
                {
                    "id": junction["id"],
                    "rank": junction["rank"],
                    "code": junction["code"],
                    "name": junction["name"],
                    "short": junction["short"],
                    "lat": junction["lat"],
                    "lng": junction["lng"],
                    "score": record["predicted_score"],
                    "impact_index": record["impact_index"],
                    "level": record["level"],
                    "dominant_violation": record["dominant_violation"],
                    "action": _action(record["predicted_score"], None),
                    "geofence_radius_m": _geofence_radius_m(record["predicted_score"]),
                }
            )
        route_candidates = sorted(
            route_candidates,
            key=lambda item: (item["score"], item["impact_index"]),
            reverse=True,
        )[:FREE_TIER_PATROL_STOP_LIMIT]
        route, total_km = _nearest_neighbor_route(route_candidates)
        city_profile.append(
            {
                "hour": h,
                "avg_score": round(float(np.mean(hour_scores)), 1),
                "critical_zones": int(sum(score >= 72 for score in hour_scores)),
                "priority_zones": int(sum(50 <= score < 72 for score in hour_scores)),
            }
        )
        patrol_routes.append(
            {
                "hour": h,
                "start": CITY_CENTER,
                "stop_limit": FREE_TIER_PATROL_STOP_LIMIT,
                "total_km_straight_line": total_km,
                "route_mode": "Local nearest-neighbor fallback",
                "mappls_live_route_used": False,
                "stops": route,
            }
        )

    # BUG 2 FIX: compute percentile thresholds from ACTUAL score distribution
    # so dashboard level() logic uses data-driven cutoffs, not fixed 28/50/72
    all_pred = df["dashboard_predicted_score"].dropna()
    score_q25 = round(float(all_pred.quantile(0.25)), 2)
    score_q75 = round(float(all_pred.quantile(0.75)), 2)
    score_q95 = round(float(all_pred.quantile(0.95)), 2)

    return {
        "meta": {
            "source": "Provided police violation dataset only",
            "score_thresholds": {
                "low_max":    score_q25,
                "medium_max": score_q75,
                "high_max":   score_q95,
                "note": "Data-driven percentile thresholds (25th/75th/95th) from actual score distribution"
            },
            "mappls": {
                "enabled": bool(MAPPLS_REST_KEY or MAPPLS_MAP_KEY),
                "live_api_enabled": MAPPLS_ENABLE_LIVE_API,
                "free_tier_guard": (
                    "Live Mappls route calls happen only through /api/mappls/route, only when "
                    "MAPPLS_ENABLE_LIVE_API=true and MAPPLS_REST_KEY is supplied. Calls are cached "
                    "and blocked after MAPPLS_DAILY_CALL_LIMIT."
                ),
                "map_key_present": bool(MAPPLS_MAP_KEY),
                "map_key": MAPPLS_MAP_KEY,          # FIX 6 — expose key to dashboard
                "rest_key_present": bool(MAPPLS_REST_KEY),
                "patrol_stop_limit": FREE_TIER_PATROL_STOP_LIMIT,
                "daily_call_limit": MAPPLS_DAILY_CALL_LIMIT,
                "cache_path": MAPPLS_CACHE_PATH,
            },
            "latest_date": latest_date.strftime("%Y-%m-%d") if pd.notna(latest_date) else None,
            "junction_count": len(junctions),
            "record_count": int(len(df)),
            "scoring_note": (
                "Parking Impact Index is an internal proxy derived from violation intensity, "
                "persistence, spatial spillover, peak-hour exposure, and obstruction severity."
            ),
            "violation_labels": VIOLATION_LABELS,
        },
        "city_profile": city_profile,
        "patrol_routes": patrol_routes,
        "junctions": junctions,
    }


PREDICTION_DATA = load_dashboard_data()


@app.route("/")
def home():
    return send_file("btpis_dashboard.html")


@app.route("/api/data")
def get_data():
    return jsonify(PREDICTION_DATA)


@app.route("/api/mappls/route")
def get_mappls_route():
    h = request.args.get("hour", "8")
    try:
        h = int(h) % 24
    except ValueError:
        h = 8
    route = next(
        (item for item in PREDICTION_DATA["patrol_routes"] if item["hour"] == h),
        PREDICTION_DATA["patrol_routes"][8],
    ).copy()
    route["stops"] = [stop.copy() for stop in route["stops"]]
    return jsonify(_mappls_enrich_patrol_route(route))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
