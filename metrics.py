from collections import defaultdict
from statistics import mean

import numpy as np

from utils import CFG, group, num, require, unique, write

LABELS = CFG["classes"]
KINDS = ("pair", "scene")
TYPE_TAGS = set("head_on crossing overtaking merging parallel".split())
FIELDS = {
    "episodes": "waterway episode_id split",
    "events": "episode_id event_id kind grade tags",
    "coverage": "episode_id method",
    "matches": "episode_id method kind event_id prediction_id start_error_s end_error_s predicted_tags",
    "risk": "event_id method prediction high_score expected_grade",
    "scenarios": "group scenario_id method start_s step_s targets compliant assessable secondary eligible min_dcpa_nmi course_deg",
    "distances": "scenario_id method target_id t_s separation_nmi",
    "outcomes": "group scenario_id method start_s end_s targets success compliant assessable secondary eligible min_dcpa_nmi course_deg",
}


def tags(value):
    result = set(value.split("|")) if value else set()
    require(result <= TYPE_TAGS, value)
    return result


def validate_events(episodes, rows, regions, strict=True):
    ep = unique(episodes, lambda r: r["episode_id"])
    ev = unique(rows, lambda r: r["event_id"])
    require("" not in ep and "" not in ev, "Blank identifier")
    for d in episodes:
        require(d["waterway"] in regions and d["split"] in CFG["splits"], "Region/split")
    for r in rows:
        require(r["episode_id"] in ep and r["grade"] in LABELS and r["kind"] in KINDS, r)
        require(not tags(r["tags"]) or r["kind"] == "pair", "Scene tags")
    counts = []
    for region, limits in regions.items():
        for split in CFG["splits"]:
            ids = {i for i, e in ep.items() if e["split"] == split and e["waterway"] == region}
            if strict:
                require(len(ids) == int(limits[split]), f"Episode total: {region} {split}")
            require(ids or split != "test", f"No test episodes: {region}")
            for kind in KINDS:
                block = [r for r in rows if r["episode_id"] in ids and r["kind"] == kind]
                freqs = {c: sum(r["grade"] == c for r in block) for c in LABELS}
                counts.append(dict(waterway=region, split=split, episodes=len(ids),
                                   kind=kind, total=len(block), **freqs))
        if strict:
            for kind in KINDS:
                for c in LABELS:
                    total = sum(r[c] for r in counts if r["waterway"] == region and r["kind"] == kind)
                    require(total == int(limits[kind + "_" + c]), f"{region} {kind} {c}")
    test = {i: r["waterway"] for i, r in ep.items() if r["split"] == "test"}
    return test, {k: v for k, v in ev.items() if v["episode_id"] in test}, counts


def mining(test, events, rows, coverage):
    methods = CFG["mining_methods"]
    complete = unique(coverage, lambda r: (r["episode_id"], r["method"]))
    require(set(complete) == {(e, m) for e in test for m in methods}, "Mining coverage")
    values = {(e, m): np.zeros(10) for e, m in complete}
    used, predictions = set(), set()
    for r in rows:
        e, m, k = r["episode_id"], r["method"], r["kind"]
        a, b = r["event_id"], r["prediction_id"]
        require((e, m) in values and k in KINDS and (a or b), "Invalid outcome")
        observed = set()
        if a:
            ev = events[a]
            require(ev["episode_id"] == e and ev["kind"] == k and (m, a) not in used, a)
            observed = tags(ev["tags"])
            used.add((m, a))
        if b:
            token = (e, m, k, b)
            require(token not in predictions, f"Prediction reused: {b}")
            predictions.add(token)
        x = values[e, m]
        x[(0 if k == "pair" else 3) + (0 if a and b else 1 if b else 2)] += 1
        predicted = tags(r["predicted_tags"])
        require(not predicted or (k == "pair" and b), "Prediction tags")
        if k == "pair":
            x[6:9] += [len(observed & predicted), len(predicted - observed), len(observed - predicted)]
        if a and b and k == "pair":
            x[9] += (abs(num(r["start_error_s"])) + abs(num(r["end_error_s"]))) / 2
        else:
            require(not r["start_error_s"] and not r["end_error_s"], "Boundary error on non-TP")
    require(used == {(m, i) for m in methods for i in events}, "Incomplete reference matches")
    return values


def classification(test, events, data):
    methods = CFG["risk_methods"]
    pred = unique(data, lambda r: (r["event_id"], r["method"]))
    require(set(pred) == {(i, m) for i in events for m in methods}, "Risk coverage")
    values = {(e, m): np.zeros(19) for e in test for m in methods}
    rankings = defaultdict(list)
    for (i, m), r in pred.items():
        event = events[i]
        e = event["episode_id"]
        a, b = LABELS.index(event["grade"]), LABELS.index(r["prediction"])
        x = values[e, m]
        x[(0 if event["kind"] == "pair" else 9) + 3*a + b] += 1
        if event["kind"] == "pair":
            x[18] += abs(num(r["expected_grade"], 0, 2) - a)
            rankings[e, m].append((num(r["high_score"]), int(a == 2)))
    return values, rankings


def average_precision(items):
    # Threshold groups keep equal scores together.
    groups = group(items, lambda x: x[0])
    positives = sum(y for _, y in items)
    if positives == 0:
        return np.nan
    tp = n = ap = 0
    for score in sorted(groups, reverse=True):
        batch = groups[score]
        hits = sum(y for _, y in batch)
        tp += hits
        n += len(batch)
        ap += hits * tp / n
    return 100 * ap / positives


def ratio(x, y):
    return np.divide(x, y, out=np.full(np.shape(x), np.nan), where=np.asarray(y) != 0)


def f1(tp, fp, fn):
    return 100 * ratio(2*tp, 2*tp + fp + fn)


def scores(table, values):
    x = values.T
    if table == 5:
        return dict(pair_precision=100*ratio(x[0], x[0]+x[1]),
                    pair_recall=100*ratio(x[0], x[0]+x[2]), pair_f1=f1(*x[:3]),
                    boundary_mae_s=ratio(x[9], x[0]), scene_f1=f1(*x[3:6]), type_f1=f1(*x[6:9]))
    result = {}
    for i, name in enumerate(KINDS):
        cm = values[:, i*9:(i+1)*9].reshape(-1, 3, 3)
        totals = cm.sum(2)
        diagonal = np.diagonal(cm, axis1=1, axis2=2)
        den = totals + cm.sum(1)
        per_class = np.divide(2*diagonal, den, out=np.zeros_like(den, dtype=float), where=den > 0)
        result[name+"_macro_f1"] = np.where(totals.sum(1) > 0, 100*per_class.mean(1), np.nan)
        if name == "pair":
            result["high_recall"] = 100*ratio(diagonal[:, 2], totals[:, 2])
            result["ordinal_mae"] = ratio(x[18], totals.sum(1))
    return result


def counts(table, v):
    if table == 5:
        for i, k in enumerate(["pair", "scene", "tag"]):
            yield dict(kind=k, grade="all", tp=int(v[3*i]), fp=int(v[3*i+1]), fn=int(v[3*i+2]))
    if table == 8:
        for i, k in enumerate(KINDS):
            cm = v[9*i:9*i+9].reshape(3, 3).astype(int)
            for j, label in enumerate(LABELS):
                tp = cm[j, j]
                yield dict(kind=k, grade=label, tp=tp, fp=cm[:, j].sum()-tp, fn=cm[j].sum()-tp)


CONTRASTS = {5: [("C-HEM", "ST-DBSCAN")], 8: [("KR-GAT", "GAT")]}


def aggregate(out, table, test, values, ranking=None):
    methods = sorted({k[1] for k in values})
    areas = group(test, test.get)
    point, ledger, per_episode = [], [], []
    for (episode, method), data in sorted(values.items()):
        for row in counts(table, data):
            per_episode.append(dict(waterway=test[episode], episode_id=episode, method=method, **row))
    for area, ids in [*areas.items(), ("pooled", list(test))]:
        for m in methods:
            total = np.sum([values[e, m] for e in ids], axis=0)
            metrics = scores(table, total[None])
            row = dict(waterway=area, method=m, **{k: v[0] for k, v in metrics.items()})
            if ranking is not None:
                row["high_ap"] = average_precision([item for e in ids for item in ranking.get((e, m), [])])
            point.append(row)
            for record in counts(table, total):
                ledger.append(dict(waterway=area, method=m, **record))
    for method in methods:
        block = [r for r in point if r["method"] == method and r["waterway"] in areas]
        means = {k: np.mean([r[k] for r in block]) for k in block[0] if k not in ("waterway", "method")}
        point.append(dict(waterway="equal", method=method, **means))
    write(out / f"table{table}.csv", point)
    write(out / f"table{table}_counts.csv", ledger)
    write(out / f"table{table}_episodes.csv", per_episode)
    write(out / f"table{table}_paired.csv", paired(table, areas, values))


def paired(table, areas, values, settings=None):
    par = settings or CFG["bootstrap"]
    b = par["replicates"]
    rng = np.random.default_rng(par["seed"])
    draws = {}
    for w in sorted(areas):
        n = len(areas[w])
        # Row 0 is the original episode census.
        draws[w] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=b)])
    for a, c in CONTRASTS[table]:
        regional = []
        for w, weights in draws.items():
            ids = areas[w]
            both = []
            for method in (a, c):
                matrix = np.stack([values[e, method] for e in ids])
                both.append(scores(table, np.einsum("be,ek->bk", weights, matrix)))
            regional.append({k: both[0][k] - both[1][k] for k in both[0]})
        for metric in regional[0]:
            delta = np.mean([r[metric] for r in regional], axis=0)
            estimate = delta[0]
            sample = delta[1:][np.isfinite(delta[1:])]
            low = high = p = np.nan
            if sample.size and np.isfinite(estimate):
                low, high = np.percentile(sample, par["percentiles"], method="linear")
                p = (1 + np.count_nonzero(abs(sample-estimate) >= abs(estimate))) / (len(sample) + 1)
            yield dict(method=a, comparator=c, metric=metric, equal_difference=estimate,
                       low95=low, high95=high, p_two_sided=p, valid=len(sample), draws=b, seed=par["seed"])


PARAM = CFG["simulation"]


def evaluate(out, runs, data, strict=True):
    records = unique(runs, lambda r: (r["scenario_id"], r["method"]))
    series = group(data, lambda d: (d["scenario_id"], d["method"]))
    require(set(series) == set(records), "Scenario-series mismatch")
    summaries, minima = [], []
    for sid, block in group(runs, lambda r: r["scenario_id"]).items():
        require(sid and {r["method"] for r in block} == set(CFG["guidance"]), "Guidance coverage")
        require(len({(r["group"], r["start_s"], r["step_s"], r["targets"]) for r in block}) == 1,
                f"Scenario alignment: {sid}")
        snapshot = {}
        for r in block:
            mode, kind = r["method"], r["group"]
            require(kind in ("single", "multi"), kind)
            start, dt = num(r["start_s"]), num(r["step_s"], 0.001, PARAM["horizon_s"])
            steps = round(PARAM["horizon_s"]/dt)
            require(abs(steps*dt-PARAM["horizon_s"]) < 1e-7, "Grid endpoints")
            tracks = group(series[sid, mode], lambda p: p["target_id"])
            n = len(tracks)
            require(n == int(r["targets"]) and (n == 1 if kind == "single" else 2 <= n <= 4), "Targets")
            start_state = {}
            dmin = np.inf
            for target, track in sorted(tracks.items()):
                require(target and len(track) == steps + 1, f"Series length: {sid} {target}")
                seq = sorted((num(q["t_s"]), num(q["separation_nmi"], 0)) for q in track)
                require(all(abs(t - start - k*dt) < 1e-6 for k, (t, _) in enumerate(seq)),
                        f"Time grid: {sid} {target}")
                start_state[target] = seq[0][1]
                t_min, d = min(seq, key=lambda p: p[1])
                dmin = min(d, dmin)
                minima.append(dict(scenario_id=sid, method=mode, target_id=target, start_s=start,
                                   end_s=start+PARAM["horizon_s"], initial_nmi=seq[0][1],
                                   sampled_min_nmi=d, t_min_s=t_min))
            if snapshot:
                require(snapshot.keys() == start_state.keys() and
                        all(abs(snapshot[k]-start_state[k]) < 1e-7 for k in snapshot), "Initial ranges differ")
            snapshot = start_state
            correct, assess, conflicts, eligible = (int(r[k]) for k in
                                                   ("compliant", "assessable", "secondary", "eligible"))
            require(0 <= correct <= assess and 0 <= conflicts <= eligible, "Manoeuvre counts")
            require(kind == "multi" or eligible == 0, "Secondary conflict on single target")
            summaries.append(dict(group=kind, scenario_id=sid, method=mode, start_s=start,
                                  end_s=start+PARAM["horizon_s"], sampled_min_nmi=dmin,
                                  success=int(dmin >= PARAM["safe_nmi"]),
                                  compliant=correct, assessable=assess, secondary=conflicts, eligible=eligible,
                                  min_dcpa_nmi=num(r["min_dcpa_nmi"], 0), course_deg=abs(num(r["course_deg"]))))
    write(out / "target_minima.csv", minima)
    tabulate(out, summaries, strict)


def outcomes(out, data, strict=True):
    unique(data, lambda r: (r["scenario_id"], r["method"]))
    for sid, block in group(data, lambda r: r["scenario_id"]).items():
        require(sid and {r["method"] for r in block} == set(CFG["guidance"]), "Guidance coverage")
        require(len({(r["group"], r["start_s"], r["end_s"], r["targets"]) for r in block}) == 1,
                f"Scenario alignment: {sid}")
        for r in block:
            n = int(r["targets"])
            require((r["group"] == "single" and n == 1) or (r["group"] == "multi" and 2 <= n <= 4), "Targets")
            require(abs(num(r["end_s"])-num(r["start_s"])-PARAM["horizon_s"]) < 1e-6, "Horizon")
            for key in ("success", "compliant", "assessable", "secondary", "eligible"):
                r[key] = int(r[key])
            require(r["success"] in (0, 1) and 0 <= r["compliant"] <= r["assessable"] and
                    0 <= r["secondary"] <= r["eligible"] and (n > 1 or not r["eligible"]), "Outcomes")
            r["min_dcpa_nmi"] = num(r["min_dcpa_nmi"], 0)
            r["course_deg"] = abs(num(r["course_deg"]))
    tabulate(out, data, strict)


def tabulate(out, summaries, strict):
    table = []
    if strict:
        require({r["group"] for r in summaries} == {"single", "multi"}, "Scenario sets")
    for (kind, method), rows in group(summaries, lambda r: (r["group"], r["method"])).items():
        n = len(rows)
        require(not strict or n == PARAM["per_group"], "Scenario count")
        k, c, a, s, e = (sum(r[f] for r in rows) for f in ("success", "compliant", "assessable",
                                                          "secondary", "eligible"))
        table.append(dict(group=kind, method=method, n=n, success=k, clearance=100*k/n,
                          compliant=c, assessable=a, compliance=100*c/a if a else None,
                          conflicts=s, eligible=e, secondary=100*s/e if e else None,
                          mean_min_dcpa_nmi=mean(r["min_dcpa_nmi"] for r in rows),
                          mean_course_deg=mean(r["course_deg"] for r in rows)))
    write(out / "table14.csv", table)
    write(out / "scenario_scores.csv", summaries)
