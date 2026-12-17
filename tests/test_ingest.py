import numpy as np
import pandas as pd

from trackrecord import ingest


def test_slice_keeps_box_types_class_a_and_thins(tmp_path):
    rng = np.random.default_rng(1)
    n = 4000
    raw = pd.DataFrame({
        "MMSI": rng.choice([366000001, 366000002, 367000003], n),
        "BaseDateTime": pd.Timestamp("2024-03-05") + pd.to_timedelta(rng.integers(0, 86400, n), unit="s"),
        "LAT": rng.uniform(27.5, 30.5, n), "LON": rng.uniform(-96, -93, n), "SOG": rng.uniform(0, 20, n),
        "VesselType": rng.choice([70, 80, 52, 30], n), "Length": 200.0, "TransceiverClass": rng.choice(["A", "B"], n),
    })
    raw.to_parquet(tmp_path / "ais-2024-03-05.parquet")
    msg = ingest.fetch_day(pd.Timestamp("2024-03-05").date(), tmp_path / "days", str(tmp_path / "ais-{d}.parquet"))
    assert "positions" in msg
    out = pd.read_parquet(tmp_path / "days" / "2024-03-05.parquet")
    assert out.lat.between(28, 30).all() and out.lon.between(-95.6, -93.5).all()
    assert set(out.vtype) <= {70, 80, 52}
    assert out.groupby(["mmsi", out.t // 10]).size().max() == 1
    ingest.combine(tmp_path / "days", tmp_path / "h.parquet", tmp_path / "private")
    h = pd.read_parquet(tmp_path / "h.parquet")
    assert h.vessel_id.str.match(r"V-\d{4}").all() and "mmsi" not in h.columns


def test_noaa_2024_schema_with_wkb_geometry(tmp_path):
    """The real 2024 files: lowercase names, positions only as WKB points in `geometry`."""
    import struct
    rng = np.random.default_rng(2)
    n = 3000
    lat, lon = rng.uniform(27.5, 30.5, n), rng.uniform(-96, -93, n)
    raw = pd.DataFrame({
        "mmsi": rng.choice([366000001, 366000002], n),
        "base_date_time": pd.Timestamp("2024-12-01") + pd.to_timedelta(rng.integers(0, 86400, n), unit="s"),
        "sog": rng.uniform(0, 20, n), "cog": 0.0, "vessel_name": "X", "vessel_type": rng.choice([70, 80, 30], n),
        "length": 200.0, "transceiver": rng.choice(["A", "B"], n),
        "geometry": [struct.pack("<BIdd", 1, 1, x, y) for x, y in zip(lon, lat)],
    })
    raw.to_parquet(tmp_path / "ais-2024-12-01.parquet")
    msg = ingest.fetch_day(pd.Timestamp("2024-12-01").date(), tmp_path / "days", str(tmp_path / "ais-{d}.parquet"))
    assert "positions" in msg, msg
    out = pd.read_parquet(tmp_path / "days" / "2024-12-01.parquet")
    assert len(out) and out.lat.between(28, 30).all() and out.lon.between(-95.6, -93.5).all()
    assert set(out.vtype) <= {70, 80}
    # positions decoded correctly: each output row matches an input row
    src = raw.assign(lat=lat, lon=lon)
    m = out.merge(src, on=["mmsi", "lat", "lon"])
    assert len(m) == len(out)
