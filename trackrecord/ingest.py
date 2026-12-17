"""Cut NOAA's 2024 daily AIS GeoParquet files down to the Houston slice.

Reads each daily file remotely with DuckDB, keeps only positions inside the box
for cargo ships, tankers and tugs, thins them to one per vessel per 10 minutes,
and writes one small file per day. Days already written are skipped, so the
run can be stopped and restarted. A final step combines the days and replaces
every real vessel ID with a code like V-0147.

    python -m trackrecord.ingest fetch --start 2024-01-01 --end 2024-12-31
    python -m trackrecord.ingest combine
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import secrets
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

from . import geo

BASE = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-{d}.parquet"
TYPES = "(vtype BETWEEN 70 AND 89 OR vtype IN (31, 32, 52))"
CANDIDATES = {    # our name -> names NOAA has used, matched case-insensitively
    "mmsi": ["mmsi"],
    "ts": ["base_date_time", "basedatetime", "timestamp", "time"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon"],
    "sog": ["sog"],
    "vtype": ["vessel_type", "vesseltype"],
    "length": ["length"],
    "cls": ["transceiver_class", "transceiverclass", "transceiver"],
    "geom": ["geometry", "geom"],
}


def _connect(remote: bool = True):
    import duckdb
    con = duckdb.connect()
    if remote:
        con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


def columns(con, src: str) -> dict[str, str | None]:
    have = {r[0].lower(): r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src}')").fetchall()}
    out = {k: next((have[c] for c in names if c in have), None) for k, names in CANDIDATES.items()}
    need = ["mmsi", "ts", "sog", "vtype"] + ([] if out["geom"] and not out["lat"] else ["lat", "lon"])
    missing = [k for k in need if out[k] is None]
    if missing:
        raise SystemExit(f"{src}: can't find columns {missing}. Columns are: {sorted(have.values())}")
    return out


def decode_points(blobs) -> tuple:
    """Longitude and latitude from WKB points (21 bytes each), without the spatial extension."""
    import numpy as np
    raw = [bytes(x) if x is not None else bytes(21) for x in blobs]
    if any(len(x) != 21 for x in raw):
        raise ValueError("geometry column holds something other than 2D points")
    buf = np.frombuffer(b"".join(raw), np.uint8).reshape(-1, 21)
    if not (buf[:, 0] == 1).all():
        raise ValueError("expected little-endian WKB")
    xy = buf[:, 5:21].copy().view("<f8")
    return xy[:, 0], xy[:, 1]


def stage_points(con, src: str, c: dict) -> dict:
    """NOAA's 2024 files carry positions only as WKB geometry. Decode them into a table with lat and lon."""
    keep = [c[k] for k in ("mmsi", "ts", "sog", "vtype", "length", "cls") if c[k]]
    cols = ", ".join(f'"{k}"' for k in keep)
    df = con.execute(f"""SELECT {cols}, "{c['geom']}" AS g FROM read_parquet('{src}')
                         WHERE TRY_CAST("{c['vtype']}" AS INTEGER) BETWEEN 70 AND 89
                            OR TRY_CAST("{c['vtype']}" AS INTEGER) IN (31, 32, 52)""").df()
    lon, lat = decode_points(df.pop("g"))
    df["lat"], df["lon"] = lat, lon
    con.register("staged", df)
    return {**c, "lat": "lat", "lon": "lon", "rel": "staged"}


def slice_sql(src: str, c: dict[str, str | None]) -> str:
    b = geo.BOX
    rel = c.get("rel") or f"read_parquet('{src}')"
    length = f'TRY_CAST("{c["length"]}" AS DOUBLE)' if c["length"] else "NULL"
    cls = f"""AND upper(CAST("{c['cls']}" AS VARCHAR)) LIKE '%A%'""" if c["cls"] else ""
    return f"""
    WITH raw AS (
      SELECT CAST("{c['mmsi']}" AS BIGINT) AS mmsi,
             CAST("{c['ts']}" AS TIMESTAMP) AS ts,
             CAST("{c['lat']}" AS DOUBLE) AS lat, CAST("{c['lon']}" AS DOUBLE) AS lon,
             CAST("{c['sog']}" AS DOUBLE) AS sog,
             TRY_CAST("{c['vtype']}" AS INTEGER) AS vtype, {length} AS length
      FROM {rel}
      WHERE CAST("{c['lat']}" AS DOUBLE) BETWEEN {b['lat0']} AND {b['lat1']}
        AND CAST("{c['lon']}" AS DOUBLE) BETWEEN {b['lon0']} AND {b['lon1']} {cls}
    )
    SELECT mmsi,
           CAST(date_diff('minute', TIMESTAMP '2024-01-01 00:00:00', ts) AS BIGINT) AS t,
           lat, lon, sog, vtype, length
    FROM raw
    WHERE {TYPES} AND sog < 102.3
    QUALIFY row_number() OVER (PARTITION BY mmsi, time_bucket(INTERVAL 10 MINUTE, ts) ORDER BY ts) = 1
    ORDER BY mmsi, t
    """


def fetch_day(d: date, out_dir: Path, source: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{d.isoformat()}.parquet"
    if out.exists():
        return f"{d} already done"
    src = source.format(d=d.isoformat())
    for attempt in range(3):
        con = None
        try:
            con = _connect(src.startswith("http"))
            c = columns(con, src)
            if not c["lat"]:
                c = stage_points(con, src, c)
            tmp = out.with_suffix(".part")
            con.execute(f"COPY ({slice_sql(src, c)}) TO '{tmp}' (FORMAT PARQUET)")
            n = con.execute(f"SELECT count(*) FROM read_parquet('{tmp}')").fetchone()[0]
            tmp.rename(out)
            return f"{d} {n:,} positions"
        except SystemExit:
            raise
        except Exception as e:              # network hiccups: wait and retry
            if attempt == 2:
                return f"{d} FAILED: {str(e).splitlines()[0][:160]}"
            time.sleep(10 * (attempt + 1))
        finally:
            if con is not None:             # every connection holds network sockets; close it or they pile up
                con.close()
    return f"{d} FAILED"


def _raise_file_limit(want: int = 8192):
    """macOS allows 256 open files by default; remote Parquet reads need more."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, hard), hard))
    except (ImportError, ValueError, OSError):
        pass


def fetch(start: date, end: date, out_dir: Path, workers: int, source: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    t0 = time.time()
    _raise_file_limit()
    failed = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_day, d, out_dir, source): d for d in days}
        for i, f in enumerate(as_completed(futs), 1):
            mins = (time.time() - t0) / 60
            msg = f.result()
            failed += "FAILED" in msg
            print(f"[{i}/{len(days)}, {mins:.0f} min] {msg}", flush=True)
    done = len(list(out_dir.glob("*.parquet")))
    print(f"\n{done} days saved, {failed} failed this run." + (" Run the same command again to retry the failed days."
                                                               if failed else ""))


def combine(in_dir: Path, out: Path, private: Path):
    import duckdb
    private.mkdir(parents=True, exist_ok=True)
    salt_file = private / "salt.txt"
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16))
    salt = salt_file.read_text().strip()
    con = duckdb.connect()
    files = f"{in_dir.as_posix()}/*.parquet"
    mmsis = [r[0] for r in con.execute(f"SELECT DISTINCT mmsi FROM read_parquet('{files}')").fetchall()]
    ordered = sorted(mmsis, key=lambda m: hashlib.sha256(f"{salt}{m}".encode()).hexdigest())
    codes = {m: f"V-{i:04d}" for i, m in enumerate(ordered, 1)}
    with open(private / "id-map.csv", "w", newline="") as fh:   # stays on your machine, never committed
        w = csv.writer(fh)
        w.writerow(["vessel_id", "mmsi"])
        w.writerows((v, m) for m, v in codes.items())
    con.execute("CREATE TABLE ids (mmsi BIGINT, vessel_id VARCHAR)")
    con.executemany("INSERT INTO ids VALUES (?, ?)", list(codes.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
      COPY (
        SELECT i.vessel_id, p.t, p.lat, p.lon, CAST(p.sog AS FLOAT) AS sog,
               CAST(coalesce(p.vtype, mode(p.vtype) OVER (PARTITION BY p.mmsi)) AS SMALLINT) AS vtype,
               CAST(round(p.length) AS FLOAT) AS length
        FROM read_parquet('{files}') p JOIN ids i USING (mmsi)
        ORDER BY i.vessel_id, p.t
      ) TO '{out}' (FORMAT PARQUET)""")
    n, v = con.execute(f"SELECT count(*), count(DISTINCT vessel_id) FROM read_parquet('{out}')").fetchone()
    print(f"{n:,} positions, {v:,} vessels -> {out}")
    print(f"real IDs are mapped in {private / 'id-map.csv'} (git ignores this folder)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="slice each NOAA daily file")
    f.add_argument("--start", default="2024-01-01")
    f.add_argument("--end", default="2024-12-31")
    f.add_argument("--out", default="data/noaa-days")
    f.add_argument("--workers", type=int, default=3)
    f.add_argument("--source", default=BASE, help="URL or path pattern with {d} for the date")
    c = sub.add_parser("combine", help="combine days and replace vessel IDs with codes")
    c.add_argument("--days", default="data/noaa-days")
    c.add_argument("--out", default="data/houston-2024.parquet")
    c.add_argument("--private", default="data/private")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(date.fromisoformat(a.start), date.fromisoformat(a.end), Path(a.out), a.workers, a.source)
    else:
        combine(Path(a.days), Path(a.out), Path(a.private))


if __name__ == "__main__":
    main()
