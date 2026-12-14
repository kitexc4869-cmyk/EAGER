"""Offline audit of the included pair data, model predictions and three-vessel replay.
Uses only the Python standard library. It never executes the model or modifies its files.
"""
from pathlib import Path
import argparse
import bisect
import csv
import hashlib
import json
import math
from collections import Counter

HERE = Path(__file__).resolve().parent
MODES = ("one_turn", "robust_gat", "buffered")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(f):
    with f.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(a, b, label, tol=2e-8):
    check(abs(float(a)-float(b)) < tol, f"{label}: {a} != {b}")


def audit_model(data, out):
    meta = json.loads((out/"training.json").read_text(encoding="utf8"))
    for f, key in [(data/"pairs.csv","data_sha256"), (out/"gat_weights.npz","checkpoint_sha256")]:
        check(hashlib.sha256(f.read_bytes()).hexdigest()==meta[key], f"Unexpected file: {f.name}")
    rows = read(data/"pairs.csv")
    dates, counts = {}, Counter()
    errors = []
    for row in rows:
        split = row["split"]
        day = row["day"]
        check(dates.setdefault(day, split)==split, "Day overlaps splits")
        counts[split] += 1
        z = float(row["future_min_nmi"])
        check(int(row["grade"])==(2 if z < .30 else int(z < .60)), "Proxy label")
        if split=="validation":
            x,y = float(row["dx_nmi"]),float(row["dy_nmi"])
            u,v = float(row["target_e_kn"]),float(row["target_n_kn"])-float(row["own_kn"])
            eta = max(0, min(300/3600, -(x*u+y*v)/max(u*u+v*v,1e-9)))
            cv = math.hypot(x+eta*u,y+eta*v)
            if .30 <= cv < .60:
                errors.append(cv-z)
    train, valid, test = [[day for day,s in dates.items() if s==k] for k in ("train","validation","test")]
    check(max(train)<min(valid) and max(valid)<min(test), "Split order")
    for k in counts:
        check(counts[k]==meta["metrics"][k]["n"], f"{k} count")
    errors.sort()
    check(len(errors)==meta["margin"]["n"], "Calibration count")
    rank = .9*(len(errors)-1)
    j = int(rank)
    q = errors[j]+(rank-j)*(errors[math.ceil(rank)]-errors[j])
    equal(max(0,q),meta["margin"]["extra_nmi"],"Validation margin")
    curve = read(out/"loss.csv")
    check(int(min(curve,key=lambda r:float(r["validation_nll"]))["epoch"])==meta["best_epoch"],"Validation selection")
    truth = [int(r["grade"]) for r in rows if r["split"]=="test"]
    pred = read(out/"test_predictions.csv")
    check(len(truth)==len(pred), "One prediction per test point")
    cm = [[0]*3 for _ in range(3)]
    binary = Counter()
    for idx, (y,r) in enumerate(zip(truth,pred),1):
        check(int(r["test_index"])==idx and y==int(r["grade"]), "Test order")
        prob = [float(r[k]) for k in ("p_far","p_middle","p_near")]
        equal(sum(prob),1., "Class probabilities",1e-5)
        check(min(prob)>=0, "Negative probability")
        best = prob.index(max(prob))
        flag = prob[2] >= meta["threshold"]
        check(best==int(r["predicted_grade"]) and flag==int(r["near_flag"]), "Classification")
        cm[y][best] += 1
        binary[("tp" if y==2 else "fp") if flag else ("fn" if y==2 else "tn")] += 1
    ref = meta["metrics"]["test"]
    check(cm==ref["confusion"],"Test confusion matrix")
    for k in ("tp","fp","fn","tn"):
        check(binary[k]==ref["near"][k], f"Binary count {k}")
    equal(sum(cm[i][i] for i in range(3))/len(pred), ref["accuracy"],"Accuracy")
    equal(sum(2*cm[i][i]/max(1,sum(cm[i])+sum(r[i] for r in cm)) for i in range(3))/3,
          ref["macro_f1"],"Macro F1")
    print("Day splits, labels, model hash, validation margin and test counts OK:",dict(counts))
    return meta


def position(row, key):
    return complex(float(row[key+"_x_nmi"]),float(row[key+"_y_nmi"]))


def interpolate(points,t):
    k = max(0,bisect.bisect_left([a[0] for a in points],t)-1)
    t0,x0,y0 = points[k]
    t1,x1,y1 = points[k+1]
    return complex(x0,y0)+(t-t0)/(t1-t0)*complex(x1-x0,y1-y0)


def minimum(series):
    # Analytic minimum between adjacent points, assuming linear motion inside each step.
    options = []
    for t,(a,b) in enumerate(zip(series,series[1:])):
        diff = b-a
        tau = max(0.,min(1.,-(a.conjugate()*diff).real/max(1e-24,abs(diff)**2)))
        options.append((abs(a+diff*tau),t+tau))
    return min(options)


def check_forecast(scene, geo, mode, decision, limit):
    """Independently roll out the logged command using only observations through its issue time."""
    t = int(decision["time_s"])
    start = position(geo[t], mode)
    psi = float(geo[t][mode + "_heading_deg"])
    speed = float(geo[t][mode + "_speed_kn"])
    course, knots = float(decision["command_deg"]), float(decision["command_kn"])
    history = []
    for j, target in enumerate(scene["targets"], 1):
        key = "t" + str(j)
        origin = position(geo[t], key)
        velocities = {complex(*target["initial_velocity_kn"])}
        for end in range(10, t+1, 10):
            velocities.add((position(geo[end], key)-position(geo[end-10], key))*360)
        history.append((origin, velocities))

    def forecast(angle, velocity):
        p = [start]
        h, s = psi, speed
        for _ in range(t, 300):
            h1 = h + max(-1., min(1., angle-h))
            s1 = s + max(-.08, min(.08, velocity-s))
            mid = math.radians((h+h1)/2)
            p.append(p[-1] + (s+s1)/7200 * complex(math.sin(mid), math.cos(mid)))
            h, s = h1, s1
        return [min(minimum([origin + v*i/3600 - z for i,z in enumerate(p)])[0]
                    for v in velocities) for origin, velocities in history]

    expected = forecast(course, knots)
    for j, val in enumerate(expected, 1):
        equal(val, decision[f"t{j}_predicted_min_nmi"], "Forecast separation", 1e-7)
    check(decision["forecast_feasible"] == str(min(expected) >= limit), "Forecast feasibility")
    if mode == "one_turn":
        # Check the t=0 choice independently, including the maximin fallback.
        equal(knots, scene["own_speed_kn"], "One-turn speed")
        choices = [(a, min(forecast(a, knots))) for a in range(-45, 46, 5)]
        feasible = [(a, z) for a, z in choices if z >= limit]
        selected = (min(feasible, key=lambda pair: (abs(pair[0]), -pair[1])) if feasible
                    else min(choices, key=lambda pair: (-pair[1], abs(pair[0]))))
        equal(course, selected[0], "One-turn choice")


def audit_scene(data, out, meta):
    scene = json.loads((data/"scenario.json").read_text(encoding="utf8"))
    check(scene["date"]=="2025-05-24", "Case must be on the test day")
    limit = scene["threshold_nmi"]
    check(limit==.30 and scene["duration_s"]==300 and scene["step_s"]==1 and scene["update_s"]==10, "Case settings")
    geo = read(out/"trajectories.csv")
    dist = read(out/"separations.csv")
    decisions = read(out/"decisions.csv")
    for series in (geo,dist):
        check([int(r["time_s"]) for r in series]==list(range(301)), "Incomplete time grid")
    check(len(decisions)==61, "Expected one initial command and two series of 30 updates")
    check({row["run"] for row in decisions} == set(MODES), "Unexpected decision policy")
    positions = {"time_s"} | {f"t{j}_{axis}_nmi" for j in (1, 2) for axis in ("x", "y")}
    positions.update(f"{m}_{key}" for m in MODES for key in ("x_nmi", "y_nmi", "heading_deg", "speed_kn"))
    distances = {"time_s"} | {f"{m}_os_t{j}_nmi" for m in MODES for j in (1, 2)}
    check(set(geo[0]) == positions and set(dist[0]) == distances, "Unexpected trajectory or distance columns")
    for j,tgt in enumerate(scene["targets"],1):
        for t,r in enumerate(geo):
            equal(abs(position(r,f"t{j}")-interpolate(tgt["relative_fixes"],t)),0,"Target replay")
    result = []
    for m in MODES:
        equal(abs(position(geo[0],m)),0,"Initial position")
        equal(geo[0][m+"_heading_deg"],0,"Initial course")
        equal(geo[0][m+"_speed_kn"],scene["own_speed_kn"],"Initial speed")
        updates = [r for r in decisions if r["run"]==m]
        grid = [0] if m=="one_turn" else list(range(0, 300, 10))
        check([int(r["time_s"]) for r in updates]==grid, "Decision times")
        active = False
        for u in updates:
            when = int(u["time_s"])
            equal(u["speed_kn"], geo[when][m+"_speed_kn"], "Decision speed", 1e-6)
            equal(u["heading_deg"], geo[when][m+"_heading_deg"], "Decision course", 1e-6)
            check(float(u["command_deg"]) in range(-45, 46, 5), "Course catalogue")
            check(any(abs(float(u["command_kn"]) - scene["own_speed_kn"]*k/10) < 1e-6
                      for k in range(5, 11)), "Speed catalogue")
            if m=="one_turn":
                active = True
                check(all(u[f"t{j}_{suffix}"]==""
                          for j in (1,2) for suffix in ("gat_near","control_weight_input")),
                      "One-turn baseline must not use GAT")
            else:
                scores = [float(u[f"t{j}_control_weight_input"]) for j in [1,2]]
                check(all(0. <= s <= 1. for s in scores), "Invalid controller weight")
                active = active or max(scores)>=meta["threshold"]
            check(active==int(u["active"]),"Activation")
            equal(u["planning_target_nmi"],limit+(meta["margin"]["extra_nmi"] if m=="buffered" else 0.),"Planning target")
            check(int(u["velocity_observations"]) == (when//10+1 if m=="robust_gat" else 1),
                  "Available velocity observations")
            if m in ("one_turn", "robust_gat") and active:
                check_forecast(scene, geo, m, u, limit)
        for t in range(300):
            h,k = (float(geo[t][m+"_"+key]) for key in ("heading_deg","speed_kn"))
            h1,k1 = (float(geo[t+1][m+"_"+key]) for key in ("heading_deg","speed_kn"))
            action = updates[0 if m=="one_turn" else t//10]
            turn,speed = (float(action[v]) for v in ("command_deg","command_kn"))
            equal(h1,h+max(-1,min(1,turn-h)),"Heading evolution")
            equal(k1,k+max(-.08,min(.08,speed-k)),"Speed evolution")
            angle = math.radians((h1+h)/2)
            dxy = (k+k1)/7200 * complex(math.sin(angle),math.cos(angle))
            equal(abs(position(geo[t+1],m)-position(geo[t],m)-dxy),0.,"Motion model")
        for j in (1,2):
            series = [position(g,f"t{j}")-position(g,m) for g in geo]
            for t,r in enumerate(dist):
                equal(abs(series[t]),r[f"{m}_os_t{j}_nmi"],"Recorded separation")
            ds = [abs(z) for z in series]
            mn,at = minimum(series)
            result.append(dict(run=m,target=f"T{j}",initial_nmi=round(ds[0],9),
                sampled_min_nmi=round(min(ds),9),sampled_min_s=ds.index(min(ds)),
                linear_min_nmi=round(mn,9),linear_min_s=round(at,6),
                end_nmi=round(ds[-1],9),first_below_s=next((t for t,v in enumerate(ds) if v<limit),""),
                pass_target=mn>=limit))
        for line in result[-2:]:
            line["pass_run"] = all(r["pass_target"] for r in result[-2:])
        print(m, "minima:", [v["linear_min_nmi"] for v in result[-2:]], "pass:",result[-1]["pass_run"])
    return result


def verify(data, out, save=False):
    meta = audit_model(data,out)
    results = audit_scene(data,out,meta)
    path = out/"summary.csv"
    if save:
        with path.open("w",encoding="utf8",newline="") as stream:
            w = csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(results)
    else:
        saved = read(path)
        check(len(saved)==len(results), "Summary coverage")
        for a,b in zip(saved,results):
            for k,v in b.items():
                if isinstance(v,float):
                    equal(a[k],v,k,2e-6 if k=="linear_min_s" else 1e-8)
                else:
                    check(a[k]==str(v),k)
    print("Verified 301 times, 1,806 distance values and all intermediate line segments.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE/"results")
    cli.add_argument("--data",type=Path,default=HERE/"data")
    cli.add_argument("--save",action="store_true",help="Write summary instead of checking the provided one")
    a = cli.parse_args()
    verify(a.data,a.out,a.save)
