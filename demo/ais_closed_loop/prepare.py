"""Build independent distance forecasts from the intermediate daily AIS arrays."""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
from argparse import ArgumentParser
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
STEP, H = 360, 300
GRID = np.arange(0, H + 1, 10)
SPLITS = {"2025-05-20": "train", "2025-05-21": "train", "2025-05-22": "train",
          "2025-05-23": "validation", "2025-05-24": "test"}
AREAS = ("SEATTLE", "WASHINGTON")


def windows(raw):
    """Causal t=0 state. Subsequent fixes are used only for labels or replay."""
    frames = defaultdict(list)
    anchors = np.arange(STEP, 86400 - H, STEP)
    for track in np.split(raw, np.flatnonzero(np.diff(raw[:, 0])) + 1):
        ts = track[:, 1]
        if len(ts) < 4:
            continue
        viable = anchors[(anchors >= ts[0]) & (anchors + H <= ts[-1])]
        before = np.searchsorted(ts, viable, side="right") - 1
        after = np.searchsorted(ts, viable + H)
        good = ((viable - ts[before] <= 60) & (track[before, 4] >= 2) &
                (track[before, 4] <= 28) & (track[before, 5] < 360) &
                (track[before, 5] >= 0))
        for k in np.flatnonzero(good):
            t, i, j = viable[k], before[k], after[k]
            if np.max(np.diff(ts[i:j+1])) > 120:
                continue
            a = np.radians(track[i, 5])
            vel = track[i, 4] * np.array([np.sin(a), np.cos(a)])
            age = t - ts[i]
            pos = track[i, 2:4] + vel * age / 3600
            offsets = np.r_[0., ts[i+1:j+1] - t]
            xy = np.vstack([pos, track[i+1:j+1, 2:4]])
            speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 3600 / np.diff(offsets)
            if speed.max() > 40 or speed.max() > 2.5 * np.linalg.norm(vel) + 5:
                continue
            path = np.stack([np.interp(GRID, offsets, v) for v in xy.T], axis=1)
            frames[int(t)].append((path, vel, int(age), offsets, xy))
    return frames


def rotation(v):
    s, c = v / np.linalg.norm(v)
    return np.array([[c, s], [-s, c]])


def state(a, b):
    dr, dv = b[0][0] - a[0][0], b[1] - a[1]
    r = np.linalg.norm(dr)
    tcpa = -3600 * (dr @ dv) / max(dv @ dv, 1e-9)
    dcpa = np.linalg.norm(dr + dv * np.clip(tcpa, 0, H) / 3600)
    closing = -(dr @ dv) / max(r, 1e-9)
    return r, closing, tcpa, dcpa


def pairs(ships):
    if len(ships) < 2:
        return
    xy = np.stack([a[0][0] for a in ships])
    for i,j in zip(*np.nonzero(np.triu(
            np.sum((xy[:, None] - xy[None, :])**2, axis=-1) <= 4, k=1))):
        a, b = ships[i], ships[j]
        r, closing, _, _ = state(a, b)
        if r < 0.35 or closing <= 0:
            continue
        R = rotation(a[1])
        distance = np.linalg.norm(a[0] - b[0], axis=1).min()
        # Features describe only the instant of issue. The last column is the label source.
        yield [np.linalg.norm(a[1]), *((b[0][0] - a[0][0]) @ R), *(b[1] @ R), distance]


def candidates(ships):
    """Eligibility and order depend on starting kinematics, never on controller results."""
    for i, os in enumerate(ships):
        if os[2] > 45 or not 6 <= np.linalg.norm(os[1]) <= 22:
            continue
        near = []
        for j, target in enumerate(ships):
            if i == j or target[2] > 45:
                continue
            r, closing, tcpa, dcpa = state(os, target)
            if 0.5 <= r <= 2 and closing > 0 and 60 <= tcpa <= 360 and dcpa < 0.90:
                near.append((dcpa, j, tcpa))
        for (d1, j, t1), (d2, k, t2) in combinations(sorted(near), 2):
            if d1 <= 0.22 and 90 <= t1 <= 270 and state(ships[j], ships[k])[0] > 0.35:
                yield os, ships[j], ships[k]


def scenario(group, area, date):
    os = group[0]
    R, origin = rotation(os[1]), os[0][0]
    scene = dict(area=area, date=date, duration_s=H, step_s=1, update_s=10,
                 threshold_nmi=0.30, own_speed_kn=round(float(np.linalg.norm(os[1])), 8),
                 last_report_age_s=[a[2] for a in group], targets=[])
    for tgt in group[1:]:
        offsets, xy = tgt[3:]
        local = (xy - origin) @ R
        keep = offsets < H
        end = [np.interp(H, offsets, v) for v in local.T]
        fixes = np.vstack([np.c_[offsets[keep],local[keep]], [H, *end]])
        scene["targets"].append(dict(initial_velocity_kn=(tgt[1] @ R).round(8).tolist(),
                                     relative_fixes=fixes.round(9).tolist()))
    return scene


def build(cache, dest):
    dest.mkdir(exist_ok=True, parents=True)
    audit, selected, rows = [], None, []
    for date, split in SPLITS.items():
        meta = json.loads((cache / f"{date}.json").read_text(encoding="utf8"))
        for area in AREAS:
            frames = windows(np.load(cache / f"{date}_{area}.npy", allow_pickle=False))
            grades, eligible, groups = Counter(), 0, 0
            for n, (t, ships) in enumerate(sorted(frames.items())):
                pairs_here = list(pairs(ships))
                groups += bool(pairs_here)
                for rec in pairs_here:
                    fmt = [f"{x:.9f}" for x in rec]
                    distance = float(fmt[-1])
                    grade = 2 if distance < 0.30 else int(distance < 0.60)
                    grades[grade] += 1
                    rows.append([split, date, area, n, *fmt, grade])
                if split == "test" and len(ships) >= 3:
                    for triplet in candidates(ships):
                        eligible += 1
                        if selected is None:
                            selected = scenario(triplet, area, date)
            info = dict(day=date, split=split, area=area, reports=meta[area]["reports"],
                        windows=groups, pairs=sum(grades.values()), far=grades[0],
                        middle=grades[1], near=grades[2], eligible_scenes=eligible)
            audit.append(info)
            print(info, flush=True)
    if selected is None:
        raise ValueError("No eligible held-out case")
    with (dest / "pairs.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("split day area block own_kn dx_nmi dy_nmi target_e_kn target_n_kn future_min_nmi grade".split())
        w.writerows(rows)
    with (dest / "extraction.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(audit)
    (dest / "scenario.json").write_text(json.dumps(selected, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "data")
    arg = p.parse_args()
    build(arg.cache, arg.out)
