"""Optional local extraction of Seattle and Washington reports from USA daily CSV files."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv
import pandas as pd

# Same two non-overlapping boxes as demo/prepare.py.
AREAS = {"SEATTLE": (47.35, 47.75, -122.60, -122.25),
         "WASHINGTON": (48.10, 48.60, -123.50, -122.65)}
SPLITS = {"2025-05-20": "train", "2025-05-21": "train", "2025-05-22": "train",
          "2025-05-23": "validation", "2025-05-24": "test"}
COLUMNS = dict(mmsi=pa.string(), base_date_time=pa.timestamp("s"), longitude=pa.float64(),
               latitude=pa.float64(), sog=pa.float64(), cog=pa.float64())


def extract(date, source, cache):
    f = source / ("ais-" + date + ".csv")
    start = np.datetime64(date, "s").astype("int64")
    counts = dict(rows=0, day=date, split=SPLITS[date])
    parts = []
    reader = pcsv.open_csv(f, read_options=pcsv.ReadOptions(block_size=8 << 20),
             convert_options=pcsv.ConvertOptions(column_types=COLUMNS,
                    include_columns=list(COLUMNS), strings_can_be_null=True))
    for b in reader:
        counts["rows"] += len(b)
        lon, lat = (b[i].to_numpy(zero_copy_only=False) for i in (2, 3))
        for area, (s, n, w, e) in AREAS.items():
            take = np.flatnonzero((s <= lat) & (lat <= n) & (w <= lon) & (lon <= e))
            if take.size:
                tmp = b.take(pa.array(take)).to_pandas()
                tmp["area"] = area
                parts.append(tmp)
    if not parts:
        raise ValueError(f"No observations in {date}")
    df = pd.concat(parts, ignore_index=True)
    df["t"] = (df.base_date_time.to_numpy().astype("datetime64[s]").astype("int64") - start)
    df = df.loc[df.mmsi.str.fullmatch(r"[1-9][0-9]{8}", na=False) &
                df.sog.between(0, 40) & df.t.between(0, 86399)].copy()
    df = df.sort_values(["area","mmsi","t"], kind="stable").drop_duplicates(
        ["area","mmsi","t"], keep="first")
    for area, (s, n, w, e) in AREAS.items():
        z = df[df.area == area]
        v = pd.factorize(z.mmsi, sort=True)[0]
        x = (z.longitude.to_numpy() - (e+w)/2) * np.cos(np.deg2rad((n+s)/2)) * np.pi/180 * 6371008.8/1852
        y = (z.latitude.to_numpy() - (n+s)/2) * np.pi/180 * 6371008.8/1852
        a = np.stack((v, z.t, x, y, z.sog, z.cog), axis=-1)
        np.save(cache / f"{date}_{area}.npy", a, allow_pickle=False)
        counts[area] = dict(reports=len(z), vessels=int(z.mmsi.nunique()))
    (cache / f"{date}.json").write_text(json.dumps(counts, indent=2)+"\n", encoding="utf8")
    print(counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--cache", type=Path, required=True, help="Local intermediate files; do not distribute.")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        list(workers.map(lambda d: extract(d, args.source, args.cache), SPLITS))
