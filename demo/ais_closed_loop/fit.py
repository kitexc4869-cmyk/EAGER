"""Train a small two-node GAT for a distance-based proxy task, not expert risk grades."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from pathlib import Path
import sys
import argparse
import hashlib
import json
import math
import csv
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from model import KRGAT

CONFIG = {"width": 32, "layers": 2, "heads": 4, "edge_dim": 10}
SEED = 42
EPOCHS = 45
BATCH = 128
FEATURES = ("own_kn", "dx_nmi", "dy_nmi", "target_e_kn", "target_n_kn")


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)


def network():
    return KRGAT(1, cfg=CONFIG, rules=False)


def geometry(inputs):
    """Only a current snapshot. Axes are local right and forward, units nmi and kn."""
    a = np.asarray(inputs, dtype=float).reshape(-1, 5)
    x = a[:, 1:3]
    own = np.c_[np.zeros(len(a)), a[:, 0]]
    other = a[:, 3:5]
    r = np.stack((x, -x), axis=1)
    v = np.stack((own, other), axis=1)
    dv = v[:, ::-1] - v
    norm = np.linalg.norm
    speed = norm(v, axis=-1)
    d = np.maximum(norm(r, axis=-1), 1e-7)
    rel = norm(dv, axis=-1)
    dot = (r * dv).sum(-1)
    closing = -dot/d
    sec = np.clip(-3600 * dot / np.maximum(rel**2, 1e-8), 0, 300)
    dmin = norm(r + dv * (sec / 3600)[..., None], axis=-1)
    front = v/np.maximum(speed[..., None], 1e-7)
    right = np.stack([front[..., 1], -front[..., 0]], -1)
    unit = r/d[..., None]
    # Simple fixed scales avoid information transfer across partitions.
    k = np.stack([d/2, closing/20, dmin, sec/300, rel/25, (front*unit).sum(-1),
                  (right*unit).sum(-1), (front*front[:, ::-1]).sum(-1),
                  (dv*front).sum(-1)/25, (dv*right).sum(-1)/25], -1)
    z = np.zeros((len(a), 2, 2, CONFIG["edge_dim"]), dtype=np.float32)
    z[:, 0, 1] = k[:, 0]
    z[:, 1, 0] = k[:, 1]
    if not np.isfinite(z).all():
        raise ValueError("Invalid initial state")
    return torch.tensor(speed[..., None]/20, dtype=torch.float32), torch.from_numpy(z)


def predict(m, x, edge):
    """Batched form of KRGAT.forward on single-time two-node graphs (no time pooling)."""
    n = x.shape[0]
    tau = x.new_zeros(n, 2, 2)
    h = F.elu(m.node(torch.cat((x, torch.ones_like(x), tau), -1)))
    eye = torch.eye(2, dtype=torch.bool, device=x.device)[None]
    z = F.elu(m.edge(edge)).masked_fill(eye[..., None], 0)
    for layer in m.layers:
        h = layer(h, z, torch.ones((n, 2, 2), dtype=torch.bool, device=x.device))
    both = torch.cat((h, h.flip(1), torch.stack((z[:,0,1], z[:,1,0]), 1)), -1)
    return m.pair_head(F.elu(m.ordered(both)).mean(1))


@torch.no_grad()
def compare_forward(m, x, e):
    links = ~torch.eye(2, dtype=torch.bool)[None]
    for i in range(min(len(x), 8)):
        a, duty = m(x[i:i+1], e[i:i+1], links, links, "pair")
        torch.testing.assert_close(a, predict(m, x[i:i+1], e[i:i+1])[0], rtol=1e-4, atol=1e-6)
        assert duty is None


def dataset(path):
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    used = set()
    for key in ("train", "validation", "test"):
        part = [r for r in rows if r["split"] == key]
        dates = {r["day"] for r in part}
        if not dates or dates & used or (used and min(dates) <= max(used)):
            raise ValueError("Time-split leakage")
        used |= dates
        k = np.array([[float(r[v]) for v in FEATURES] for r in part])
        dist = np.array([float(r["future_min_nmi"]) for r in part])
        grade = np.where(dist < .30, 2, np.where(dist < .60, 1, 0))
        if not np.array_equal(grade, [int(r["grade"]) for r in part]):
            raise ValueError("Proxy label mismatch")
        groups[key] = (*geometry(k), torch.tensor(grade, dtype=torch.long))
    if len(rows) != sum(len(g[0]) for g in groups.values()):
        raise ValueError("Unknown split")
    return groups


def nll(prob, y):
    return F.nll_loss(prob.clamp_min(1e-7).log(), y)


def near_score(prob, labels, threshold):
    alarm, ref = prob[:,2] >= threshold, labels == 2
    tp, fp, fn, tn = [int(v.sum()) for v in (alarm & ref, alarm & ~ref, ~alarm & ref, ~alarm & ~ref)]
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn))


def scores(prob, y, threshold):
    actual, top = y.numpy(), prob.argmax(1)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (actual, top), 1)
    f1 = 2*np.diag(cm)/np.maximum(1, cm.sum(0)+cm.sum(1))
    return dict(n=len(y), labels=cm.sum(1).tolist(), confusion=cm.tolist(),
                accuracy=float((top==actual).mean()), macro_f1=float(f1.mean()),
                near=near_score(prob, actual, threshold))


def read_model(folder):
    setup()
    m = network()
    with np.load(folder/"gat_weights.npz", allow_pickle=False) as w:
        m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    m.eval()
    meta = json.loads((folder/"training.json").read_text(encoding="utf8"))
    if hashlib.sha256((folder/"gat_weights.npz").read_bytes()).hexdigest()!=meta["checkpoint_sha256"]:
        raise ValueError("Checkpoint and training manifest do not match")
    return m, meta


def validation_margin(data):
    """Exploratory buffer: 90th percentile of constant-velocity overestimation."""
    with data.open(encoding="utf8") as f:
        a = np.array([[float(row[k]) for k in (*FEATURES, "future_min_nmi")]
                      for row in csv.DictReader(f) if row["split"] == "validation"])
    dr = a[:,1:3]
    dv = np.c_[a[:,3], a[:,4]-a[:,0]]
    tau = np.clip(-(dr*dv).sum(1)/np.maximum((dv*dv).sum(1),1e-9), 0., 300/3600)
    pred = np.linalg.norm(dr + dv*tau[:,None], axis=1)
    use = (pred >= .30) & (pred < .60)
    if not use.any():
        raise ValueError("No eligible calibration windows")
    delta = float(np.quantile(pred[use] - a[use,5], .90))
    return dict(n=int(use.sum()), quantile=.90, extra_nmi=max(0., delta))


def train(data, out):
    setup()
    out.mkdir(exist_ok=True, parents=True)
    xy = dataset(data)
    xt, et, yt = xy["train"]
    xv, ev, yv = xy["validation"]
    model = network()
    compare_forward(model, xt, et)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=1e-4)
    best, best_epoch, state = float("inf"), 0, None
    curve = []
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = 0.
        for idx in torch.randperm(len(yt)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = nll(predict(model, xt[idx], et[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            val = float(nll(predict(model, xv, ev), yv))
        if not math.isfinite(val):
            raise ValueError("Non-finite loss")
        curve.append((epoch, total/len(yt), val))
        if val < best:
            best, best_epoch = val, epoch
            state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch == 1 or not epoch % 5:
            print(f"epoch {epoch:02d} train={total/len(yt):.5f} validation={val:.5f}", flush=True)
        if epoch-best_epoch >= 9:
            break
    model.load_state_dict(state)
    model.eval()
    compare_forward(model, xv, ev)
    with torch.no_grad():
        pv = predict(model, xv, ev).numpy()
        cutoff = max([i/100 for i in range(10,91,2)],
                     key=lambda s:near_score(pv, yv.numpy(), s)["f1"])
        prob = {k:predict(model,x,e).numpy() for k,(x,e,y) in xy.items()}
    metrics = {k:scores(prob[k],y,cutoff) for k,(_,_,y) in xy.items()}
    path = out/"gat_weights.npz"
    np.savez_compressed(path, **{k:v.numpy() for k,v in state.items()})
    info = dict(name="Pair GAT | distance proxy", graph=CONFIG, rules=False,
                seed=SEED, best_epoch=best_epoch, epochs=len(curve), validation_nll=best,
                threshold=cutoff, margin=validation_margin(data), metrics=metrics, python=sys.version.split()[0],
                torch=str(torch.__version__), numpy=np.__version__,
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/"training.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8",newline="\n")
    with (out/"loss.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch","train_nll","validation_nll"])
        w.writerows(curve)
    with (out/"test_predictions.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test_index","grade","p_far","p_middle","p_near","predicted_grade","near_flag"])
        for i,(p,y) in enumerate(zip(prob["test"],xy["test"][2]),1):
            w.writerow([i,int(y),*(float(q) for q in p),int(p.argmax()),int(p[2]>=cutoff)])
    print("Best epoch:",best_epoch,"threshold:",cutoff,"test:",metrics["test"])
    return model, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=HERE/"data"/"pairs.csv")
    cli.add_argument("--out",type=Path,default=HERE/"results")
    arg = cli.parse_args()
    train(arg.data, arg.out)
