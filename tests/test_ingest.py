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
