"""Offline three-vessel counterfactual. Two fixed target tracks, one controlled point mass."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from pathlib import Path
from argparse import ArgumentParser
import json
import csv
import numpy as np
import torch

from fit import HERE, read_model, geometry, predict

YAW_RATE = 1.0       # degree/s
SPEED_RATE = 0.08    # kn/s
HEADINGS = np.arange(-45., 46., 5.)
RATIOS = np.arange(5, 11) / 10


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def unit(heading):
    a = np.radians(heading)
    return np.stack([np.sin(a), np.cos(a)], axis=-1)


def advance(pos, heading, speed, desired, steps):
    """Vectorised, rate-limited headings and speeds, one midpoint velocity per one-second segment."""
    t = np.arange(steps+1)
    angles = heading + np.clip(desired[:,0:1]-heading, -YAW_RATE*t, YAW_RATE*t)
    knots = speed + np.clip(desired[:,1:2]-speed, -SPEED_RATE*t, SPEED_RATE*t)
    theta = (angles[:,1:]+angles[:,:-1])/2
    vel = (knots[:,1:]+knots[:,:-1])/2
    path = pos + np.cumsum(unit(theta)*vel[...,None]/3600, axis=1)
    return path, angles[:,1:], knots[:,1:]


@torch.no_grad()
def likelihood(model, pos, psi, speed, target_pos, target_vel):
    # Same coordinate convention as prepare.py. Use only present positions and past motion.
    dv = target_vel - unit(psi)*speed
    dr = target_pos - pos
    dist = np.linalg.norm(dr, axis=1)
    valid = ((dist >= .35) & (dist <= 2) & ((dr*dv).sum(-1) < 0)
             & (np.linalg.norm(target_vel,axis=1) >= 2)
             & (np.linalg.norm(target_vel,axis=1) <= 28))
    rot = np.column_stack([unit(psi+90), unit(psi)])
    inputs = np.c_[np.full(len(dr),speed), dr @ rot, target_vel @ rot]
    x, e = geometry(inputs)
    p = predict(model, x, e)[:,2].numpy().astype(float)
    # Do not extrapolate learned scores outside the data gate. A currently
    # close target is treated conservatively by the hand-coded controller.
    score = np.where(valid, p, np.where(dist < .35, 1., 0.))
    return score, valid


def buffered_command(pos, psi, speed, last, target_pos, target_vel, score, base_kn, left, limit):
    """Finite catalogue of controls. No future target coordinates are passed to this function."""
    plans = np.array([(a, ratio*base_kn) for a in HEADINGS for ratio in RATIOS])
    future = target_pos + np.arange(1,left+1)[:,None,None]*target_vel/3600
    paths = advance(pos,psi,speed,plans,left)[0]
    ds = np.linalg.norm(paths[:,:,None,:]-future[None,:,:,:], axis=-1).min(axis=1)
    weights = 1.0 + 2.0*score
    violation = (np.maximum(0.,limit-ds)**2*weights).sum(axis=1)
    proximity = (np.exp(-ds/.10)*weights).sum(axis=1)
    course = (plans[:,0]/45)**2
    change = ((plans[:,0]-last[0])/45)**2 + ((plans[:,1]-last[1])/base_kn)**2
    effort = .035*course + .06*(1-plans[:,1]/base_kn)**2 + .018*change
    price = 500*violation + .35*proximity + effort
    i = int(np.argmin(price))
    return plans[i], ds[i]


def segment_minima(paths, pos, targets, velocities):
    """Closest relative distances over every predicted segment, including both ends.

    Each velocity row gives one observed pair of target velocities. Re-anchor
    all hypotheses at the current target positions. Only their worst predicted
    separations enter the constraint, independently for T1 and T2.
    """
    count, left = paths.shape[:2]
    xyz = np.empty((count, left+1, 2))
    xyz[:, 0] = pos
    xyz[:, 1:] = paths
    seconds = np.arange(left+1)[:, None] / 3600.
    ds = np.full((count, len(targets)), np.inf)
    for j, origin in enumerate(targets):
        # Replayed piecewise-linear segments often yield the same velocity.
        options = np.unique(np.round(np.asarray(velocities)[:, j], 8), axis=0)
        for v in options:
            r = (origin + seconds*v)[None, :, :] - xyz
            delta = np.diff(r, axis=1)
            start = r[:, :-1]
            product = np.einsum("ijk,ijk->ij", start, delta)
            norm2 = np.einsum("ijk,ijk->ij", delta, delta)
            tau = np.clip(-product / np.maximum(norm2, 1e-24), 0., 1.)
            close = start + tau[..., None] * delta
            distances = np.sqrt(np.einsum("ijk,ijk->ij", close, close).min(axis=1))
            ds[:, j] = np.minimum(ds[:, j], distances)
    return ds


def constrained_command(pos, psi, speed, last, targets, velocities, score, base_kn, left, limit):
    """One initial constant-speed course choice, or GAT-weighted feedback.

    Clearance is a feasibility test. An infeasible forecast triggers a
    maximin fallback and is logged. Final scoring uses replayed positions.
    """
    once = score is None
    speeds = [base_kn] if once else RATIOS * base_kn
    plans = np.array([(h, k) for h in HEADINGS for k in speeds])
    paths = advance(pos, psi, speed, plans, left)[0]
    ds = segment_minima(paths, pos, targets, velocities)
    worst = ds.min(axis=1)
    feasible = worst >= limit
    if once:
        # Preserve the initial course when feasible, otherwise minimise the turn.
        cost = np.abs(plans[:, 0] - psi)
    else:
        # Apply the GAT-weighted cost among admissible plans.
        proximity = (np.exp(-ds/.10) * (1.0 + 2.0*score)).sum(axis=1)
        course = (plans[:, 0]/45)**2
        change = ((plans[:, 0]-last[0])/45)**2 + ((plans[:, 1]-last[1])/base_kn)**2
        effort = .035*course + .06*(1-plans[:, 1]/base_kn)**2 + .018*change
        cost = .35*proximity + effort
    if feasible.any():
        # Break ties in cost by preferring more clearance.
        i = np.lexsort((-worst, np.where(feasible, cost, np.inf)))[0]
    else:
        i = np.lexsort((cost, -worst))[0]
    return plans[i], ds[i], bool(feasible[i])


def run(scene, out, model, meta):
    H = scene["duration_s"]
    step = scene["update_s"]
    assert H == 300 and scene["step_s"] == 1 and H%step==0
    initial_speed = scene["own_speed_kn"]
    cutoff = meta["threshold"]
    limit = scene["threshold_nmi"]
    times = np.arange(H+1)
    # The environment interpolates sparse fixes; the controller only sees
    # the emitted position at t and a velocity based on observations through t.
    replay = []
    for target in scene["targets"]:
        t,x,y = np.array(target["relative_fixes"]).T
        assert t[0]==0 and t[-1]==H and np.all(np.diff(t)>0)
        replay.append(np.stack((np.interp(times,t,x),np.interp(times,t,y)),1))
    target = np.stack(replay,axis=1)
    paths, decisions = {}, []
    for mode in ("one_turn", "robust_gat", "buffered"):
        planning_limit = limit + (meta["margin"]["extra_nmi"] if mode=="buffered" else 0.)
        track = np.zeros((H+1,4))
        track[0,3] = initial_speed
        desired = np.array([0.,initial_speed])
        active = False
        history = []
        for t in range(0,H,step):
            pos = track[t,:2]
            psi, kn = track[t,2:]
            if mode != "one_turn" or t == 0:
                vel = (np.array([tgt["initial_velocity_kn"] for tgt in scene["targets"]])
                       if t == 0 else (target[t] - target[t-step]) * 3600 / step)
                history.append(vel.copy())
                feasible = ""
                pred = None
                score, valid = None, None
                if mode == "one_turn":
                    active = True
                else:
                    score, valid = likelihood(model, pos, psi, kn, target[t], vel)
                    active = active or bool(np.max(score) >= cutoff)
                if active:
                    if mode in ("one_turn", "robust_gat"):
                        desired, pred, feasible = constrained_command(
                            pos, psi, kn, desired, target[t], history, score,
                            initial_speed, H-t, planning_limit)
                    else:
                        desired, pred = buffered_command(
                            pos, psi, kn, desired, target[t], vel, score,
                            initial_speed, H-t, planning_limit)
                row = dict(run=mode, time_s=t, planning_target_nmi=round(planning_limit,9),
                           active=int(active), heading_deg=round(float(psi),6),
                           speed_kn=round(float(kn),6), command_deg=round(float(desired[0]),6),
                           command_kn=round(float(desired[1]),6))
                for j in range(2):
                    row[f"t{j+1}_gat_near"] = (f"{score[j]:.8f}"
                        if score is not None and valid[j] else "")
                    row[f"t{j+1}_control_weight_input"] = (f"{score[j]:.8f}"
                        if score is not None else "")
                    row[f"t{j+1}_predicted_min_nmi"] = (f"{pred[j]:.12f}"
                        if pred is not None and mode in ("one_turn", "robust_gat")
                        else f"{pred[j]:.9f}" if pred is not None else "")
                row["forecast_feasible"] = feasible
                row["velocity_observations"] = len(history) if mode == "robust_gat" else 1
                decisions.append(row)
            xy, angles, speeds = advance(pos,psi,kn,desired[None,:],step)
            track[t+1:t+step+1] = np.column_stack([xy[0],angles[0],speeds[0]])
        paths[mode] = track
    points, distances = [], []
    for i in times:
        geo, sep = {"time_s":int(i)}, {"time_s":int(i)}
        for j in range(2):
            geo[f"t{j+1}_x_nmi"], geo[f"t{j+1}_y_nmi"] = (f"{x:.10f}" for x in target[i,j])
        for mode,p in paths.items():
            for col, v in zip(("x_nmi","y_nmi","heading_deg","speed_kn"),p[i]):
                geo[mode+"_"+col] = f"{v:.10f}"
            for j in range(2):
                sep[f"{mode}_os_t{j+1}_nmi"] = f"{np.linalg.norm(p[i,:2]-target[i,j]):.10f}"
        points.append(geo)
        distances.append(sep)
    out.mkdir(exist_ok=True,parents=True)
    write(out/"trajectories.csv",points)
    write(out/"separations.csv",distances)
    write(out/"decisions.csv",decisions)
    print("Simulated", len(times),"states and",len(decisions),"decisions.")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE/"results")
    cli.add_argument("--scene",type=Path,default=HERE/"data"/"scenario.json")
    a = cli.parse_args()
    run(json.loads(a.scene.read_text(encoding="utf8")),a.out,*read_model(a.out))
