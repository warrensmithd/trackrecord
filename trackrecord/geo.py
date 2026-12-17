"""Geography helpers: the study box, distances, grid squares and time."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

try:
    import numpy as np
except ImportError:      # the browser demo runs the time helpers only, without numpy
    np = None

# Houston Ship Channel, Galveston Bay and the offshore anchorages and lightering zones.
BOX = {"lat0": 28.0, "lat1": 30.0, "lon0": -95.6, "lon1": -93.5}
EDGE_KM = 15.0          # a gap that starts or ends this close to the edge may be a vessel leaving
CELL_DEG = 0.05         # about 5 km grid squares
SLOT_MIN = 10           # one position per vessel every 10 minutes
EPOCH = datetime(2024, 1, 1, tzinfo=timezone.utc)
KM_PER_NM = 1.852


def minute(dt: datetime) -> int:
    """Minutes since 2024-01-01 00:00 UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int((dt - EPOCH).total_seconds() // 60)


def at(minutes: int) -> datetime:
    return EPOCH + timedelta(minutes=int(minutes))


def fmt(minutes: int) -> str:
    """'Dec 9 14:20 UTC' without platform-specific strftime flags."""
    d = at(minutes)
    return f"{d.strftime('%b')} {d.day} {d.strftime('%H:%M')} UTC"


def day_of(minutes):
    return np.asarray(minutes) // 1440


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def cell(lat, lon):
    """Integer id of the ~5 km grid square containing each position."""
    r = np.floor((np.asarray(lat) - BOX["lat0"]) / CELL_DEG).astype(np.int64)
    c = np.floor((np.asarray(lon) - BOX["lon0"]) / CELL_DEG).astype(np.int64)
    return r * 1000 + c


def edge_km(lat, lon):
    """Distance in km from each position to the nearest edge of the box."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    dlat = np.minimum(lat - BOX["lat0"], BOX["lat1"] - lat) * 111.0
    dlon = np.minimum(lon - BOX["lon0"], BOX["lon1"] - lon) * 111.0 * np.cos(np.radians(lat))
    return np.minimum(dlat, dlon)


def in_box(lat, lon):
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    return (lat >= BOX["lat0"]) & (lat <= BOX["lat1"]) & (lon >= BOX["lon0"]) & (lon <= BOX["lon1"])


def offset(lat, lon, km, bearing_deg):
    """Move a position km along a compass bearing (flat-earth, fine at these distances)."""
    b = np.radians(bearing_deg)
    dlat = km * np.cos(b) / 111.0
    dlon = km * np.sin(b) / (111.0 * np.cos(np.radians(lat)))
    return lat + dlat, lon + dlon
