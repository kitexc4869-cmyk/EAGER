"""Reconstruct C-HEM pair candidates and multi-vessel scenes from derived AIS flags."""

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P = {
    "step_s": 30,
    "max_interpolation_s": 120,
    "anchor_s": 15,
    "anchor_count": 2,
    "on_count": 3,
    "off_count": 3,
    "max_gap_s": 120,
    "min_duration_s": 180,
    "min_support": 6,
    "scene_jaccard": 0.5,
    "on": {"range_nmi": 2.0, "dcpa_nmi": 0.5, "tcpa_s": 1200},
    "keep": {"range_nmi": 3.0, "dcpa_nmi": 1.0, "tcpa_s": 1800},
}
STEP = P["step_s"]


def pairs(frames):
    """Build encounter candidates from observed entry, retention and anchor flags."""
    buffers = defaultdict(lambda: deque(maxlen=P["on_count"]))
    active, failures, last_seen = {}, {}, {}
    results = []

    def close(key):
        times = active.pop(key)
        del failures[key], last_seen[key]
        if len(times) >= P["min_support"] and times[-1] - times[0] >= P["min_duration_s"]:
            results.append((key, times))

    if not frames:
        return results
    for t in range(min(frames), max(frames) + 1, STEP):
        frame = frames.get(t, {})
        for key in sorted(set(frame) | set(buffers) | set(active)):
            # A missing observation breaks entry continuity, but does not count as an exit.
            if key not in frame:
                buffers.pop(key, None)
                if key in active:
                    failures[key] = 0
                    if t - last_seen[key] > P["max_gap_s"]:
                        close(key)
                continue
            near_a, near_b, enter, stay = frame[key]
            if key not in active:
                if not enter:
                    buffers.pop(key, None)
                    continue
                window = buffers[key]
                window.append((t, near_a, near_b))
                if len(window) == P["on_count"] and all(
                    sum(row[k] for row in window) >= P["anchor_count"] for k in (1, 2)
                ):
                    active[key] = [row[0] for row in window]
                    failures[key], last_seen[key] = 0, t
                    del buffers[key]
                continue
            last_seen[key] = t
            if stay:
                active[key].append(t)
                failures[key] = 0
            else:
                failures[key] += 1
                if failures[key] >= P["off_count"]:
                    close(key)
    for key in list(active):
        close(key)
    return results


# C-HEM scene builder from EAGER, using support times only.
def components(edges):
    groups = []
    for a, b in edges:
        joined, others = {a, b}, []
        for s in groups:
            if a in s or b in s:
                joined.update(s)
            else:
                others.append(s)
        groups = others + [joined]
    return [s for s in groups if len(s) >= 3]


def scenes(items):
    edges, history, previous = defaultdict(list), [], []
    for pair, support in items:
        for t in support:
            edges[t].append(pair)
    for t, links in sorted(edges.items()):
        nodes = components(links)
        matches = [
            (i, j)
            for i, (s, h) in enumerate(previous)
            for j, u in enumerate(nodes)
            if t - h[-1][0] == STEP and len(s & u) / len(s | u) >= P["scene_jaccard"]
        ]
        current = []
        for j, s in enumerate(nodes):
            ids = [i for i, k in matches if j == k]
            if len(ids) == 1 and sum(i == ids[0] for i, _ in matches) == 1:
                h = previous[ids[0]][1]
            else:
                h = []
                history.append(h)
            h.append((t, s))
            current.append((s, h))
        previous = current
    return [
        (sorted(set.union(*(s for t, s in h))), h)
        for h in history
        if h[-1][0] - h[0][0] >= P["min_duration_s"]
    ]


def write(path, header, items):
    with path.open("w", encoding="utf-8", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=header.split(), lineterminator="\n")
        out.writeheader()
        out.writerows(items)


GATE_FIELDS = "area t_s vessel_a vessel_b anchor_a anchor_b enter stay"


def load_gates(data, meta):
    grids = {area: defaultdict(dict) for area in meta["windows"]}
    with (data / "gates.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = csv.reader(fp)
        if next(rows, []) != GATE_FIELDS.split():
            raise ValueError("Unexpected gate columns")
        for line, (area, ts, a, b, *bits) in enumerate(rows, 2):
            t = int(ts)
            if area not in grids or not (0 <= t < meta["duration_s"]) or t % STEP:
                raise ValueError(f"Unknown area or time at line {line}")
            frame = grids[area][t]
            if a >= b or (a, b) in frame:
                raise ValueError(f"Reversed or duplicate pair at line {line}")
            if len(bits) != 4 or not set(bits) <= {"0", "1"} or bits[2] > bits[3]:
                raise ValueError(f"Inconsistent gate flags at line {line}")
            frame[a, b] = tuple(map(int, bits))
    return grids


def run(data, out):
    meta = json.loads((data / "windows.json").read_text(encoding="utf-8"))
    grids = load_gates(data, meta)
    summaries, events, supports = [], [], []
    for area, grid in grids.items():
        rows = pairs(grid)
        for i, ((left, right), times) in enumerate(rows, 1):
            supports.append(
                dict(
                    area=area,
                    pair_event=f"P{i:04d}",
                    vessel_a=left,
                    vessel_b=right,
                    support_s="|".join(map(str, times)),
                )
            )
        found = scenes(rows)
        for j, (members, history) in enumerate(found, 1):
            events.append(
                dict(
                    area=area,
                    scene_id=f"S{j:03}",
                    start_s=history[0][0],
                    end_s=history[-1][0],
                    participants="|".join(members),
                    supported_steps=len(history),
                )
            )
        info = meta["windows"][area]
        summaries.append(
            dict(
                area=area,
                retained_reports=info["retained_reports"],
                vessels=info["vessels"],
                pair_events=len(rows),
                scenes=len(found),
            )
        )
        print(area, "pair events:", len(rows), "multi-vessel scenes:", len(found))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "pair_support.csv", "area pair_event vessel_a vessel_b support_s", supports)
    write(
        out / "scenes.csv", "area scene_id start_s end_s participants supported_steps", events
    )
    write(out / "summary.csv", "area retained_reports vessels pair_events scenes", summaries)
    print("Unlabelled C-HEM candidates. Results saved to", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    a = p.parse_args()
    run(a.data, a.out)
