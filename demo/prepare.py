"""Optional local extraction. No MMSIs or raw coordinates in the demo CSV."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pcsv

import demo
from demo import P, STEP

AREAS = {
    "SEATTLE": (47.35, 47.75, -122.60, -122.25),
    "WASHINGTON": (48.10, 48.60, -123.50, -122.65),
}
START = np.datetime64("2025-05-20T16:00:00", "s").astype("int64")
SPAN = 7200


def scan(f):
    cols = dict(
        mmsi=pa.string(),
        base_date_time=pa.timestamp("s"),
        longitude=pa.float64(),
        latitude=pa.float64(),
        sog=pa.float64(),
        cog=pa.float64(),
    )
    reader = pcsv.open_csv(
        f,
        read_options=pcsv.ReadOptions(block_size=8 << 20),
        convert_options=pcsv.ConvertOptions(
            column_types=cols, include_columns=list(cols), strings_can_be_null=True
        ),
    )
    total = 0
    parts = []
    for b in reader:
        total += len(b)
        ts = b[1].to_numpy(zero_copy_only=False).astype("int64") - START
        ok = (ts >= 0) & (ts < SPAN)
        if not ok.any():
            continue
        lon = b[2].to_numpy(zero_copy_only=False)
        lat = b[3].to_numpy(zero_copy_only=False)
        for area, (south, north, west, east) in AREAS.items():
            ix = np.flatnonzero(
                ok & (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
            )
            if len(ix):
                sub = b.take(pa.array(ix)).to_pandas()
                sub["waterway"] = area
                sub["t"] = ts[ix]
                parts.append(sub)
    if not parts:
        raise ValueError("No observations in the demo date and waterway windows.")
    raw = pd.concat(parts, ignore_index=True)
    return total, raw


def screening(raw):
    keep = (
        raw.mmsi.str.fullmatch(r"[1-9]\d{8}", na=False)
        & raw.sog.between(1, 50)
        & raw.cog.ge(0)
        & raw.cog.lt(360)
    )
    df = raw[keep].copy()
    df = df.drop_duplicates(["waterway", "mmsi", "t"], keep="first")
    df["vessel"] = df.groupby("waterway", sort=True).mmsi.transform(
        lambda col: pd.factorize(col, sort=True)[0]
    )
    return df.drop(columns=["mmsi", "base_date_time"]).sort_values(["waterway", "vessel", "t"])


# Alignment and gate functions from EAGER/utils.py.
TRACK = "episode_id vessel_id t_s x_m y_m vx_m_s vy_m_s"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group(rows, key):
    result = {}
    for r in rows:
        result.setdefault(key(r), []).append(r)
    return result


def align(rows):
    frames = defaultdict(dict)
    for vessel, reports in group(rows, lambda r: r["vessel_id"]).items():
        data = np.array(
            [
                [float(r[f]) if r[f] != "" else np.nan for f in TRACK.split()[2:]]
                for r in reports
            ]
        )
        data = data[np.argsort(data[:, 0])]
        ts = data[:, 0]
        require(
            np.all(np.isfinite(data[:, :3])) and np.all(np.diff(ts) > 0), "Time or position"
        )
        for t in range(int(np.ceil(ts[0] / STEP)) * STEP, int(ts[-1]) + 1, STEP):
            j = np.searchsorted(ts, t)
            if j == len(ts):
                break
            if ts[j] == t:
                state, anchored = data[j, 1:], True
            elif j > 0 and ts[j] - ts[j - 1] <= P["max_interpolation_s"]:
                ratio = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
                state = data[j - 1, 1:] * (1 - ratio) + data[j, 1:] * ratio
                anchored = min(ts[j] - t, t - ts[j - 1]) <= P["anchor_s"]
            else:
                continue
            frames[t][vessel] = (state, anchored)
    return frames


def geometry(a, b):
    dx, dy, vx, vy = np.array(b) - np.array(a)
    r, u = np.array([dx, dy]), np.array([vx, vy])
    norm, v2 = np.linalg.norm(r), u @ u
    tcpa = -(r @ u) / v2 if v2 > 1e-12 else np.nan
    dcpa = np.linalg.norm(r + u * tcpa)
    closing = -(r @ u) / max(norm, 1e-6)
    return norm, dcpa, tcpa, closing


def gate(g, params):
    d, dcpa, tcpa, _ = g
    return d <= 1852 * params["range_nmi"] or (
        0 <= tcpa <= params["tcpa_s"] and dcpa <= 1852 * params["dcpa_nmi"]
    )


def tracks(region, z):
    south, north, west, east = AREAS[region]
    midlat = np.deg2rad((south + north) / 2)
    scale = 6371008.8 * np.pi / 180
    v = z["sog"].to_numpy() * 1852 / 3600
    h = np.deg2rad(z["cog"].to_numpy())
    x = (z["longitude"].to_numpy() - (west + east) / 2) * scale * np.cos(midlat)
    y = (z["latitude"].to_numpy() - (south + north) / 2) * scale
    return [
        dict(
            episode_id=region,
            vessel_id=f"V{n+1:03d}",
            t_s=t,
            x_m=x1,
            y_m=y1,
            vx_m_s=e,
            vy_m_s=north_v,
        )
        for n, t, x1, y1, e, north_v in zip(z.vessel, z.t, x, y, v * np.sin(h), v * np.cos(h))
    ]


def gates(area, grid):
    """Keep all observed steps for pairs that ever satisfy the entry condition."""
    observed, eligible = [], set()
    for t, frame in sorted(grid.items()):
        for left, right in combinations(sorted(frame), 2):
            (a, raw_a), (b, raw_b) = frame[left], frame[right]
            g = geometry(a, b)
            enter, stay = gate(g, P["on"]), gate(g, P["keep"])
            if enter:
                eligible.add((left, right))
            observed.append(
                (area, t, left, right, int(raw_a), int(raw_b), int(enter), int(stay))
            )
    for record in observed:
        if record[2:4] in eligible:
            yield dict(zip(demo.GATE_FIELDS.split(), record))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, help="Local ais-2025-05-20.csv")
    p.add_argument("--out", type=Path, default=Path("local_rebuild"))
    a = p.parse_args()
    total, raw = scan(a.csv)
    selected = screening(raw)
    meta = dict(
        source_day="2025-05-20",
        start_utc="16:00:00",
        duration_s=SPAN,
        source_rows=total,
        windows={},
    )
    steps = []
    for area in AREAS:
        z = selected[selected.waterway == area]
        if z.empty:
            raise ValueError("Missing area " + area)
        grid = align(tracks(area, z))
        steps.extend(gates(area, grid))
        meta["windows"][area] = dict(
            raw_reports=int((raw.waterway == area).sum()),
            retained_reports=len(z),
            vessels=int(z.vessel.nunique()),
        )
    data = a.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "windows.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    demo.write(data / "gates.csv", demo.GATE_FIELDS, steps)
    demo.run(data, a.out / "results")


if __name__ == "__main__":
    main()
