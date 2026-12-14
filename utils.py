import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

CFG = {
    "version": "1.0.0",
    "splits": ["train", "validation", "test"],
    "classes": ["low", "moderate", "high"],
    "mining_methods": ["CPA", "ST-DBSCAN", "C-HEM"],
    "risk_methods": ["CPA", "TAN-BN", "XGBoost", "GAT", "KR-GAT"],
    "guidance": ["CPA", "Symmetric", "EAGER"],
    "bootstrap": {"replicates": 10000, "seed": 42, "percentiles": [2.5, 97.5]},
    "mining": {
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
        "tag_steps": 2,
        "head_deg": 6,
        "parallel_deg": 10,
        "merge_deg": 30,
        "abaft_deg": 22.5,
        "on": {"range_nmi": 2.0, "dcpa_nmi": 0.5, "tcpa_s": 1200},
        "keep": {"range_nmi": 3.0, "dcpa_nmi": 1.0, "tcpa_s": 1800},
    },
    "graph": {"width": 64, "heads": 4, "layers": 2, "edge_dim": 49},
    "fit": {
        "epochs": 100,
        "patience": 15,
        "lr": 0.001,
        "batch_size": 16,
        "lambda_rule": 0.1,
        "ramp": 0.1,
        "l2": 1e-05,
        "clip": 1.0,
    },
    "ege": {
        "version": "1.0.0",
        "k1": 1.2,
        "b": 0.75,
        "top_k": 4,
        "threshold": 0.8,
        "epsilon": 1e-06,
        "max_input": 1536,
        "max_output": 512,
        "rank": 32,
        "alpha": 64,
        "dropout": 0.05,
        "lr": 0.0002,
        "epochs": 3,
        "warmup": 0.03,
        "accumulate": 8,
        "weight_decay": 0.01,
    },
    "simulation": {"per_group": 60, "horizon_s": 300, "safe_nmi": 0.3},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, fields=None, empty=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        cols = reader.fieldnames or []
        require(cols and len(cols) == len(set(cols)), f"Header: {path}")
        if fields:
            require(set(fields.split()) == set(cols), f"{path}: expected {fields}")
        rows = list(reader)
    require(rows or empty, f"Empty file: {path}")
    require(all(None not in r and None not in r.values() for r in rows), f"Columns: {path}")
    return rows


def write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = list(rows)
    fields = fields.split() if fields else list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: "" if isinstance(v, float) and not math.isfinite(v) else v
                        for k, v in row.items()})


def num(v, low=-math.inf, high=math.inf):
    x = float(v)
    require(math.isfinite(x) and low <= x <= high, f"Out of range: {v}")
    return x


def unique(rows, key):
    items = {}
    for r in rows:
        k = key(r)
        require(k not in items, f"Duplicate key: {k}")
        items[k] = r
    return items


def group(rows, key):
    result = {}
    for r in rows:
        result.setdefault(key(r), []).append(r)
    return result


def records(file):
    with file.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# C-HEM
P = CFG["mining"]
STEP = P["step_s"]
TRACK = "episode_id vessel_id t_s x_m y_m vx_m_s vy_m_s"
OUTPUT = "episode_id method prediction_id kind start_s end_s participants tags"


def align(rows):
    frames = defaultdict(dict)
    for vessel, reports in group(rows, lambda r: r["vessel_id"]).items():
        data = np.array([[float(r[f]) if r[f] != "" else np.nan for f in TRACK.split()[2:]] for r in reports])
        data = data[np.argsort(data[:, 0])]
        ts = data[:, 0]
        require(np.all(np.isfinite(data[:, :3])) and np.all(np.diff(ts) > 0), "Time or position")
        for t in range(int(np.ceil(ts[0]/STEP))*STEP, int(ts[-1])+1, STEP):
            j = np.searchsorted(ts, t)
            if j == len(ts):
                break
            if ts[j] == t:
                state, anchored = data[j, 1:], True
            elif j > 0 and ts[j]-ts[j-1] <= P["max_interpolation_s"]:
                ratio = (t - ts[j-1])/(ts[j] - ts[j-1])
                state = data[j-1, 1:]*(1-ratio) + data[j, 1:]*ratio
                anchored = min(ts[j]-t, t-ts[j-1]) <= P["anchor_s"]
            else:
                continue
            frames[t][vessel] = (state, anchored)
    return frames


def geometry(a, b):
    dx, dy, vx, vy = np.array(b) - np.array(a)
    r, u = np.array([dx, dy]), np.array([vx, vy])
    norm, v2 = np.linalg.norm(r), u @ u
    tcpa = -(r @ u)/v2 if v2 > 1e-12 else np.nan
    dcpa = np.linalg.norm(r + u*tcpa)
    closing = -(r @ u)/max(norm, 1e-6)
    return norm, dcpa, tcpa, closing


def gate(g, params):
    d, dcpa, tcpa, _ = g
    return d <= 1852*params["range_nmi"] or (0 <= tcpa <= params["tcpa_s"]
                                            and dcpa <= 1852*params["dcpa_nmi"])


def candidates(frame):
    from scipy.spatial import cKDTree
    names = sorted(frame)
    if len(names) < 2:
        return set()
    states = np.stack([frame[v][0] for v in names])
    speed = np.linalg.norm(np.nan_to_num(states[:, 2:]), axis=1)
    limit = 1852*P["keep"]["range_nmi"] + 2*speed.max()*P["keep"]["tcpa_s"]
    return {(names[i], names[j]) for i, j in cKDTree(states[:, :2]).query_pairs(limit)}


def pairs(frames, method="C-HEM"):
    active, buffers = {}, defaultdict(lambda: deque(maxlen=P["on_count"]))
    results = []
    def close(pair):
        support, _, _ = active.pop(pair)
        if method == "CPA" or (support[-1][0]-support[0][0] >= P["min_duration_s"] and
                               len(support) >= P["min_support"]):
            results.append((pair, support))

    if not frames:
        return []
    for t in range(min(frames), max(frames)+1, STEP):
        frame = frames.get(t, {})
        for key in sorted(candidates(frame) | set(active) | set(buffers)):
            i, j = key
            if i not in frame or j not in frame:
                buffers.pop(key, None)
                if key in active:
                    active[key][1] = 0
                    if method == "CPA" or t-active[key][2] > P["max_gap_s"]:
                        close(key)
                continue
            (a, raw_a), (b, raw_b) = frame[i], frame[j]
            g = geometry(a, b)
            if key not in active:
                if not gate(g, P["on"]):
                    buffers.pop(key, None)
                    continue
                buf = buffers[key]
                buf.append((t, g, raw_a, raw_b))
                if method == "CPA" or (len(buf) == P["on_count"] and
                                       min(sum(p[q] for p in buf) for q in (2, 3)) >= P["anchor_count"]):
                    active[key] = [[z[:2] for z in buf], 0, t]
                    del buffers[key]
                continue
            state = active[key]
            state[2] = t
            if gate(g, P["on" if method == "CPA" else "keep"]):
                state[0].append((t, g))
                state[1] = 0
            else:
                state[1] += 1
                if method == "CPA" or state[1] >= P["off_count"]:
                    close(key)
    for key in list(active):
        close(key)
    return [(v, s) for v, s in results if len(s) > 1]


def components(edges):
    groups = []
    for a, b in edges:
        joined, others = {a, b}, []
        for s in groups:
            if a in s or b in s:
                joined.update(s)
            else:
                others.append(s)
        groups = others+[joined]
    return [s for s in groups if len(s) >= 3]


def scenes(items):
    edges, history, previous = defaultdict(list), [], []
    for pair, support in items:
        for t, g in support:
            edges[t].append(pair)
    for t, links in sorted(edges.items()):
        nodes = components(links)
        matches = [(i, j) for i, (s, h) in enumerate(previous) for j, u in enumerate(nodes)
                   if t-h[-1][0] == STEP and len(s & u)/len(s | u) >= P["scene_jaccard"]]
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
    return [(sorted(set.union(*(s for t, s in h))), h) for h in history
            if h[-1][0]-h[0][0] >= P["min_duration_s"]]


def tag_pair(grid, members, support):
    i, j = members
    lengths, found = {}, set()
    previous = None
    for t, (d, dcpa, tcpa, closing) in support:
        a, b = grid[t][i][0], grid[t][j][0]
        va, vb = a[2:], b[2:]
        speed_a, speed_b = np.linalg.norm(va), np.linalg.norm(vb)
        if not np.isfinite(speed_a+speed_b) or min(speed_a, speed_b, d) <= 1e-6:
            lengths.clear()
            continue
        if previous is None or t-previous != STEP:
            lengths.clear()
        previous = t
        ray, u, v = (b[:2]-a[:2])/d, va/speed_a, vb/speed_b
        def angle(x, y):
            return np.rad2deg(np.arccos(np.clip(x @ y, -1, 1)))
        diff, ahead_a, ahead_b = angle(u, v), angle(u, ray), angle(v, -ray)
        head = (diff >= 180-P["head_deg"] and max(ahead_a, ahead_b) <= P["head_deg"])
        tail = 90+P["abaft_deg"]
        over = closing > 0 and ((ahead_a > tail and vb @ u > speed_a) or
                                (ahead_b > tail and va @ v > speed_b))
        tests = dict(head_on=head, overtaking=over, parallel=diff <= P["parallel_deg"],
                     merging=P["parallel_deg"] < diff <= P["merge_deg"] and closing > 0,
                     crossing=closing > 0 and not (head or over) and diff > P["merge_deg"])
        for label, passed in tests.items():
            lengths[label] = lengths.get(label, 0)+1 if passed else 0
            if lengths[label] >= P["tag_steps"]:
                found.add(label)
    return "|".join(sorted(found))


def mine(data, methods=("C-HEM",)):
    for episode, rows in group(data, lambda r: r["episode_id"]).items():
        grid = align(rows)
        for method in methods:
            require(method in ("CPA", "C-HEM"), method)
            events = pairs(grid, method)
            for kind, items in (("pair", events), ("scene", scenes(events))):
                for i, (members, support) in enumerate(items):
                    yield dict(episode_id=episode, method=method, prediction_id=f"{kind}_{i+1}",
                               kind=kind, start_s=support[0][0], end_s=support[-1][0],
                               participants="|".join(members),
                               tags=tag_pair(grid, members, support) if kind == "pair" else "")


# Graph windows
COLUMNS = "episode_id event_id split kind window grade duty verified weight"


def load_index(root):
    rows = read(root/"index.csv", COLUMNS)
    unique(rows, lambda r: r["event_id"])
    split = {}
    for d in rows:
        require(d["kind"] in ("pair", "scene") and d["split"] in CFG["splits"], d)
        e = d["episode_id"]
        require(e and split.setdefault(e, d["split"]) == d["split"], "Episode leakage")
        path = (root/d["window"]).resolve()
        require(root.resolve() in path.parents and path.suffix == ".npz", "Window path")
        d["path"] = path
    return rows


def features(path):
    with np.load(path, allow_pickle=False) as f:
        x = f["x"].astype(float)
        require(not np.isinf(x).any(), "Infinite node feature")
        xy, vel, psi = f["xy"].astype(float), f["velocity"].astype(float), np.deg2rad(f["course_deg"])
        pred = f["predicates"]
        allowed = f["compatible"].astype(float)
        links, support = f["links"].astype(bool), f["support"].astype(bool)
    t, n, _ = x.shape
    shape = (t, n, n)
    require(pred.shape == shape+(8,) and allowed.shape == shape+(5,), "Rule channels")
    require(np.isin(pred, [-1, 0, 1]).all() and np.isin(allowed, [0, 1]).all(), "Rule states")
    require(links.shape == support.shape == shape and np.array_equal(links, links.swapaxes(1, 2)), "Links")
    r = xy[:, None] - xy[:, :, None]
    v = vel[:, None] - vel[:, :, None]
    dist = np.linalg.norm(r, axis=-1)
    dot = (r*v).sum(-1)
    closing = -dot / np.maximum(dist, 1e-6)
    v2 = (v*v).sum(-1)
    tcpa = np.divide(-dot, v2, out=np.full_like(v2, np.nan), where=v2 > 1e-12)
    dcpa = np.linalg.norm(r + tcpa[..., None]*v, axis=-1)
    angle = np.arctan2(r[..., 0], r[..., 1])-psi[:, :, None]
    k = np.concatenate([r, v, np.stack([dist, closing, dcpa, tcpa, np.sin(angle), np.cos(angle)], -1)], -1)
    z = np.concatenate([np.eye(3)[pred.astype(int)+1].reshape(*shape, 24), allowed], -1)
    links &= np.isfinite(dist) & ~np.eye(n, dtype=bool)[None]
    return x, k, z, links, support & links


def statistics(rows):
    sums = {}
    for row in rows:
        require(row["split"] == "train", "Normalisation split")
        x, k, _, links, _ = features(row["path"])
        for name, values in (("x", x.reshape(-1, x.shape[-1])), ("k", k[links])):
            ok = np.isfinite(values)
            v = np.where(ok, values, 0.)
            sums[name] = sums.get(name, 0) + np.stack([v.sum(0), (v*v).sum(0), ok.sum(0)])
    result = {}
    for name, (s, ss, n) in sums.items():
        mu = s / np.maximum(n, 1)
        var = ss / np.maximum(n, 1) - mu**2
        result[name] = [mu.tolist(), np.sqrt(np.where(var > 1e-12, var, 1)).tolist()]
    return result


def window(row, stats, device):
    import torch
    x, k, z, links, support = features(row["path"])
    x = (x - stats["x"][0])/stats["x"][1]
    continuous = (k - stats["k"][0])/stats["k"][1]
    valid = np.isfinite(continuous)
    edge = np.concatenate([np.where(valid, continuous, 0), valid, z], -1)
    inputs = tuple(torch.as_tensor(a, device=device, dtype=torch.bool if a.dtype == bool else torch.float32)
                   for a in (x, edge, links, support))
    mask = None
    if row["kind"] == "pair":
        ok = support[:, 0, 1] & support[:, 1, 0]
        require(ok.any(), "Empty pair support")
        idx = np.argmin(np.where(ok, k[:, 0, 1, 4], np.inf))
        mask = inputs[1][idx, 0, 1, -5:]
    return (*inputs, row["kind"]), mask
