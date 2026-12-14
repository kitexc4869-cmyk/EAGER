import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import KRGAT, C, load_model, pack, prepare
from utils import CFG, load_index, num, records, require, statistics, window

FIT = CFG["fit"]


def labels(row):
    kind = int(row["kind"] == "scene")
    yield kind, CFG["classes"].index(row["grade"]), num(row["weight"], 1e-9) if not kind else 1.
    if not kind and row["duty"]:
        duty = int(row["duty"])-1
        require(0 <= duty < 5, "Duty class")
        yield 2, duty, 1.


def weights(data):
    counts = [np.zeros(k) for k in (3, 3, 5)]
    for r in data:
        for task, c, w in labels(r):
            counts[task][c] += w
    result = []
    for count in counts:
        value = np.minimum(5., count.sum() / (len(count)*np.maximum(1e-7, count)))
        result.append(value / value[count > 0].mean() if count.any() else np.ones_like(count))
    return result


def objective(model, rows, stats, weight, device, fraction=None):
    terms, mass, penalties, risk_weights = defaultdict(list), defaultdict(float), [], []
    for r in rows:
        args, mask = window(r, stats, device)
        risk, duty = model(*args)
        for task, c, w in labels(r):
            if task == 2:
                if duty is None:
                    continue
                loss = -duty[c].clamp_min(1e-7).log()
            else:
                observed = risk.new_tensor([float(c >= 1), float(c >= 2)])
                pred = torch.stack([risk[1]+risk[2], risk[2]]).clamp(1e-7, 1-1e-7)
                loss = F.binary_cross_entropy(pred, observed)
            wt = float(weight[task][c] * w)
            terms[task].append(wt*loss)
            mass[task] += wt
        if model.rules and duty is not None and r["verified"] == "1":
            require(mask.sum().item() > 0, "Empty duty mask")
            chi = 0.1 + 0.9*risk[2].detach()
            penalties.append(-chi*(duty @ mask).clamp_min(1e-7).log())
            risk_weights.append(chi)
    losses = {k: sum(v)/mass[k] for k, v in terms.items()}
    if fraction is None:
        return sum(losses.values())
    scales = 3*torch.tanh(model.scale)
    loss = sum(torch.exp(-scales[k])*v+scales[k] for k, v in losses.items())/len(losses)
    if penalties:
        factor = FIT["lambda_rule"] * min(1., fraction/FIT["ramp"])
        loss = loss + factor*sum(penalties)/sum(risk_weights)
    return loss + FIT["l2"]*sum(p.square().sum() for p in model.parameters() if p.ndim >= 2)


def fit(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rows = load_index(args.data)
    train, valid = ([r for r in rows if r["split"] == s] for s in ("train", "validation"))
    require(train and valid, "Training and validation partitions")
    stats, w = statistics(train), weights(train)
    f = len(stats["x"][0])
    model = KRGAT(f, rules=not args.gat).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=FIT["lr"])
    batch = FIT["batch_size"]
    steps = math.ceil(len(train)/batch)*FIT["epochs"]
    best, stale, step = math.inf, 0, 0
    for epoch in range(FIT["epochs"]):
        model.train()
        rng.shuffle(train)
        for i in range(0, len(train), batch):
            step += 1
            opt.zero_grad(set_to_none=True)
            loss = objective(model, train[i:i+batch], stats, w, args.device, step/steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), FIT["clip"], error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = objective(model, valid, stats, w, args.device).item()
        require(math.isfinite(score), "Validation loss")
        if score < best:
            best, stale = score, 0
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state=model.state_dict(), features=f, stats=stats, rules=model.rules,
                            graph=CFG["graph"], seed=args.seed, epoch=epoch+1), args.out)
        else:
            stale += 1
            if stale >= FIT["patience"]:
                break


def encode(tokenizer, row, weighted):
    inputs, packet, _ = pack(tokenizer, prepare(row["packet"]))
    target = row["target"]
    require(target["event_id"] == packet["event_id"], "Target identity")
    sources = {"context", "risk"} | {i["id"] for i in packet["motion"]+packet["passages"]}
    if any(not c["sources"] or not set(c["sources"]) <= sources for c in target["claims"]):
        return None
    text = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]+[tokenizer.eos_token_id]
    if len(ids) > C["max_output"]:
        return None
    spans = [m.span(1) for m in re.finditer(r'"sources":(\[[^\]]*\])', text)]
    spans += [m.span(1) for m in re.finditer(r'"(?:value|t_s)":(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', text)]
    weights = [2. if weighted and any(l < b and r > a for l, r in spans) else 1.
               for a, b in encoding["offset_mapping"]] + [1.]
    return inputs, ids, weights


def target_loss(model, encoded):
    x, y, w = encoded
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([x+y], device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(x)-1:-1].float()
    values = F.cross_entropy(logits, ids[0, len(x):], reduction="none")
    weights = values.new_tensor(w)
    return (values*weights).sum()/weights.sum()


def fit_adapter(args):
    from bitsandbytes.optim import PagedAdamW8bit
    from transformers import get_cosine_schedule_with_warmup
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tokenizer, model = load_model(args, True)
    data, episodes, folds = {"train": [], "validation": []}, {}, {}
    for row in records(args.data):
        split, ep = row["split"], row["episode_id"]
        require(split in data and episodes.setdefault(ep, split) == split, "Adapter split")
        if split == "train":
            require(row["fold"] in (0, 1, 2) and row["fold"] == row["excluded_fold"] and
                    folds.setdefault(ep, row["fold"]) == row["fold"], "Cross-fit fold")
        encoded = encode(tokenizer, row, split == "train")
        if encoded:
            data[split].append(encoded)
    require(all(data.values()), "Adapter data")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = PagedAdamW8bit(params, lr=C["lr"], weight_decay=C["weight_decay"])
    train, valid = data["train"], data["validation"]
    size = C["accumulate"]
    steps = math.ceil(len(train)/size)*C["epochs"]
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps*C["warmup"]), steps)
    best = math.inf
    for epoch in range(C["epochs"]):
        model.train()
        rng.shuffle(train)
        for j in range(0, len(train), size):
            batch = train[j:j+size]
            optimizer.zero_grad(set_to_none=True)
            for item in batch:
                (target_loss(model, item)/len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        model.eval()
        with torch.inference_mode():
            loss = sum(float(target_loss(model, item)) for item in valid)/len(valid)
        if loss < best:
            best = loss
            model.save_pretrained(args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True, help="Graph windows or adapter JSONL")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--seed", type=int, default=42)
    branch = cli.add_mutually_exclusive_group()
    branch.add_argument("--gat", action="store_true")
    branch.add_argument("--base", type=Path, help="Local model directory for QLoRA")
    args = cli.parse_args()
    if args.base:
        fit_adapter(args)
    else:
        fit(args)
