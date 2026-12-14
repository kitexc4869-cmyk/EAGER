import json
import math
import re
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from utils import CFG, geometry, num, require, unique


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.node = nn.Linear(width, width, bias=False)
        self.edge = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.offset = nn.Linear(width, width, bias=False)
        self.attn = nn.Parameter(torch.empty(3, heads, width//heads))
        nn.init.xavier_uniform_(self.attn)
        self.norm = nn.LayerNorm(width)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1))

    def forward(self, h, z, links):
        v = self.split(self.node(h))
        edge = self.split(self.edge(z))
        score = ((v[:, :, None]*self.attn[0]).sum(-1) +
                 (v[:, None, :]*self.attn[1]).sum(-1) + (edge*self.attn[2]).sum(-1))
        score = F.leaky_relu(score, 0.2).masked_fill(~links[..., None], -torch.inf)
        weight = score.softmax(2)
        message = self.split(self.value(h))[:, None] + self.split(self.offset(z))
        value = (weight[..., None]*message).sum(2).flatten(-2)
        return self.norm(h + F.elu(value))


class Ordinal(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1, bias=False)
        self.beta = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        a, b = self.beta
        cuts = torch.stack([a, a + F.softplus(b)])
        ge1, ge2 = torch.sigmoid(self.score(x)-cuts).unbind(-1)
        return torch.stack([1-ge1, ge1-ge2, ge2], -1)


class KRGAT(nn.Module):
    def __init__(self, features, cfg=None, rules=True):
        super().__init__()
        c = cfg or CFG["graph"]
        d = c["width"]
        self.rules = rules
        self.node = nn.Linear(2*features+2, d)
        self.edge = nn.Linear(c["edge_dim"], d)
        self.layers = nn.ModuleList([Attention(d, c["heads"]) for _ in range(c["layers"])])
        self.ordered = nn.Linear(3*d, d)
        self.scene = nn.Linear(2*d+1, d)
        self.qp = nn.Parameter(torch.zeros(d))
        self.qs = nn.Parameter(torch.zeros(d))
        self.pair_head = Ordinal(d)
        self.scene_head = Ordinal(d)
        self.duty = nn.Linear(d, 5) if rules else None
        self.scale = nn.Parameter(torch.zeros(3))

    def forward(self, x, edge, links, support, kind):
        t, n, f = x.shape
        require(n >= 2 and t > 0 and kind in ("pair", "scene"), "Window")
        eye = torch.eye(n, device=x.device, dtype=torch.bool)[None]
        links = links.bool()
        valid = torch.isfinite(x).any(-1)
        links = links & valid[:, :, None] & valid[:, None, :]
        support = support.bool() & links & ~eye
        tau = torch.linspace(0, 1, t, device=x.device)[:, None, None].expand(t, n, 1)
        h = F.elu(self.node(torch.cat([x.nan_to_num(), torch.isfinite(x).float(), tau, tau**2], -1)))
        if not self.rules:
            edge = torch.cat([edge[..., :20], torch.zeros_like(edge[..., 20:])], -1)
        z = F.elu(self.edge(edge)).masked_fill(eye[..., None], 0)
        for layer in self.layers:
            h = layer(h, z, links | eye)
        src = h[:, :, None].expand(-1, -1, n, -1)
        ordered = F.elu(self.ordered(torch.cat([src, src.transpose(1, 2), z], -1)))
        sym = (ordered + ordered.transpose(1, 2))/2
        if kind == "pair":
            active = support[:, 0, 1] & support[:, 1, 0]
            require(active.any().item(), "Empty pair support")
            pool = sym[active, 0, 1]
            w = (torch.tanh(pool) @ self.qp).softmax(0)
            if not self.rules:
                return self.pair_head(w @ pool), None
            a = self.duty(w @ ordered[active, 0, 1])
            b = self.duty(w @ ordered[active, 1, 0])
            duty = ((a+b[[1, 0, 2, 3, 4]])/2).softmax(-1)
            return self.pair_head(w @ pool), duty
        pooled = []
        for v, mask in zip(sym, support):
            mask = mask | mask.T
            p = v[mask.triu(1)]
            if len(p):
                count = mask.any(0).sum().to(x.dtype).log1p().view(1)
                pooled.append(torch.cat([p.mean(0), p.amax(0), count]))
        require(pooled, "Empty scene support")
        u = F.elu(self.scene(torch.stack(pooled)))
        w = (torch.tanh(u) @ self.qs).softmax(0)
        return self.scene_head(w @ u), None


# Evidence-grounded explanation
C = CFG["ege"]
RULE_VERSION = "1.0.0"
SCOPE = {'WUHU': 'CN', 'FUJIANGSHA': 'CN', 'SEATTLE': 'INT', 'WASHINGTON': 'INT'}
COMMON = ["own_unrestricted", "target_unrestricted", "no_priority_override", "collision_risk"]
PASSAGES = [
    ('CN-12.1-A', 'crossing own crossing vessel target follows channel', 'give_way', 'crossing own_crosses target_follows local_scope'),
    ('CN-12.1-B', 'crossing own follows channel target crosses assistance', 'stand_on', 'crossing target_crosses own_follows local_scope'),
    ('CN-11.3', 'overtaking own overtakes target', 'give_way', 'overtaking own_overtakes local_scope'),
    ('CN-11.3-4', 'overtaking target overtakes own cooperation', 'stand_on', 'overtaking target_overtakes local_scope'),
    ('INT-13-A', 'overtaking own overtakes target', 'give_way', 'overtaking own_overtakes in_sight'),
    ('INT-13-B', 'overtaking target overtakes own', 'stand_on', 'overtaking target_overtakes in_sight'),
    ('INT-14', 'head on reciprocal courses joint', 'joint', 'head_on in_sight'),
    ('INT-15-A', 'crossing target starboard', 'give_way', 'crossing target_starboard in_sight'),
    ('INT-15-B', 'crossing target port', 'stand_on', 'crossing target_port in_sight'),
]
RULES = [dict(id=key, scope=key.split("-")[0], terms=terms, duty=duty,
              when=COMMON + predicates.split()) for key, terms, duty, predicates in PASSAGES]
PROMPT = {'version': '1.0.0',
 'system': 'Select evidence for retrospective encounter review. Return one JSON object. Keep the '
           'event, ordered vessels, time, units and source IDs unchanged. Quote the risk estimate '
           'exactly. Include at least one motion quantity. State an ordered duty supported by a '
           'retrieved passage with every pending condition, or use unresolved. Do not infer '
           'weather, visual contact, fairway clearance or a legal breach. Output no manoeuvre '
           'instructions.',
 'schema': {'event_id': 'string',
            'claims': [{'predicate': 'risk | separation | dcpa | tcpa | closing | duty',
                        'vessels': ['own', 'target'],
                        't_s': 'number',
                        'value': 'number or duty class',
                        'unit': 'probability | nmi | m | s | min | m/s | class',
                        'sources': ['id'],
                        'conditions': ['predicate']}],
            'uncertainty': ['predicate'],
            'status': 'candidate | review'}}


MOTION = {"separation", "dcpa", "tcpa", "closing"}
UNITS = {"nmi": ("length", 1852), "m": ("length", 1), "s": ("time", 1), "min": ("time", 60),
         "m/s": ("speed", 1), "probability": ("risk", 1)}


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve(packet):
    regime, facts = SCOPE[packet["waterway"]], packet["facts"]
    require(all(v is True or v is False or v is None for v in facts.values()), "Fact state")
    corpus = RULES
    docs = [Counter(tokens(d["terms"])) for d in corpus]
    avg = sum(sum(d.values()) for d in docs)/len(docs)
    terms = sorted(set(tokens(packet["query"])))
    results = []
    for p, tf in zip(corpus, docs):
        if p["scope"] != regime or any(facts.get(k) is False for k in p["when"]):
            continue
        score = 0.
        k = C["k1"]*(1-C["b"]+C["b"]*sum(tf.values())/avg)
        for term in terms:
            df = sum(term in d for d in docs)
            idf = math.log1p((len(docs)-df+0.5)/(df+0.5))
            score += idf*tf[term]*(C["k1"]+1)/(tf[term]+k)
        if facts.get("in_sight") is False:
            continue
        pending = sorted(x for x in set(p["when"]) | {"in_sight"} if facts.get(x) is None)
        results.append(dict(**p, pending=pending, score=score))
    return sorted(results, key=lambda x: (-x["score"], x["id"]))[:C["top_k"]]


def prepare(packet):
    require(PROMPT["version"] == C["version"] == RULE_VERSION, "Rule/prompt version")
    require(packet["event_id"] and len(set(packet["vessels"])) == 2, "Event identity")
    require(packet["version"] == C["version"], "Packet version")
    num(packet["risk"], 0, 1)
    num(packet["t_s"])
    ids = unique(packet["motion"], lambda r: r["id"])
    require(all(ids) and not set(ids).intersection({"risk", "context"} | {p["id"] for p in RULES}),
            "Source identifier")
    return dict(packet, passages=retrieve(packet))


def messages(packet):
    data = {k: packet[k] for k in ("version", "event_id", "vessels", "t_s", "waterway",
                                    "facts", "risk", "motion", "passages")}
    return [dict(role="system", content=PROMPT["system"]),
            dict(role="user", content=json.dumps(dict(packet=data, schema=PROMPT["schema"]),
                                                ensure_ascii=False, separators=(",", ":")))]


def pack(tokenizer, packet):
    partial = dict(packet, motion=[], passages=[])
    def encode():
        return tokenizer.apply_chat_template(messages(partial), tokenize=True, add_generation_prompt=True)
    require(len(encode()) <= C["max_input"], "Input budget")
    omitted = []
    for field in ("motion", "passages"):
        for row in packet[field]:
            partial[field].append(row)
            if len(encode()) > C["max_input"]:
                partial[field].pop()
                omitted.append(row["id"])
    return encode(), partial, omitted


def consistent(claim, value, unit):
    kind, scale = UNITS[claim["unit"]]
    original, base = UNITS[unit]
    if kind != original:
        return False
    # Compare in the reported unit at the declared precision.
    from decimal import Decimal
    if type(claim["value"]) not in (int, float):
        return False
    num(claim["value"])
    precision = max(0, -Decimal(str(claim["value"])).as_tuple().exponent)
    return abs(num(claim["value"]) - num(value)*base/scale) <= 0.5*10**(-precision)+C["epsilon"]


def valid(claim, packet):
    if claim["vessels"] != packet["vessels"]:
        return False
    kind, time = claim["predicate"], num(claim["t_s"])
    sources = claim["sources"]
    if len(sources) != 1 or not isinstance(sources[0], str):
        return False
    item = sources[0]
    conditions = sorted(set(claim["conditions"]))
    if kind == "duty":
        if claim["unit"] != "class" or time != num(packet["t_s"]):
            return False
        if claim["value"] == "unresolved":
            return item == "context"
        rules = {r["id"]: r for r in packet["passages"]}
        rule = rules.get(item)
        return bool(rule and rule["duty"] == claim["value"] and conditions == rule["pending"])
    if conditions:
        return False
    if kind == "risk":
        return (type(claim["value"]) in (int, float) and time == num(packet["t_s"]) and item == "risk" and claim["unit"] == "probability"
                and abs(num(claim["value"], 0, 1)-num(packet["risk"])) <= C["epsilon"])
    if kind not in MOTION:
        return False
    record = next((s for s in packet["motion"] if s["id"] == item), None)
    if not record or record["vessels"] != packet["vessels"] or time != num(record["t_s"]):
        return False
    if record.get("valid", True) is not True:
        return False
    values = dict(zip(["separation", "dcpa", "tcpa", "closing"], geometry(record["own"], record["target"])))
    unit = {"separation": "m", "dcpa": "m", "tcpa": "s", "closing": "m/s"}[kind]
    if not math.isfinite(values[kind]):
        return False
    return consistent(claim, values[kind], unit)


def validate(packet, raw, isolated=False, threshold=None):
    tau = C["threshold"] if threshold is None else num(threshold, 0, 1)
    result = dict(event_id=packet.get("event_id"), version=C["version"], raw=raw, candidates=[],
                  validated=[], released=[], automatic=False, support=0., reasons=[])
    try:
        response = json.loads(raw) if isinstance(raw, str) else raw
        require(set(response) == set(PROMPT["schema"]), "schema")
        require(response["event_id"] == packet["event_id"] and response["status"] == "candidate", "status")
        require(isinstance(response["claims"], list) and isinstance(response["uncertainty"], list), "schema")
        seen = set()
        for c in response["claims"]:
            require(set(c) == set(PROMPT["schema"]["claims"][0]), "claim")
            require(all(isinstance(c[k], list) for k in ("sources", "conditions", "vessels")), "claim")
            c = dict(c, conditions=sorted(set(c["conditions"])), sources=sorted(set(c["sources"])))
            key = json.dumps(c, sort_keys=True, allow_nan=False)
            if key not in seen:
                seen.add(key)
                result["candidates"].append(c)
                if valid(c, packet):
                    result["validated"].append(c)
        passed = result["validated"]
        result["support"] = len(passed)/max(1, len(seen))
        types = {c["predicate"] for c in passed}
        if not ({"risk", "duty"} <= types and types & MOTION):
            result["reasons"].append("completeness")
        if result["support"] < tau:
            result["reasons"].append("support")
        duties = [c for c in passed if c["predicate"] == "duty"]
        if packet.get("consistent") is not True or len({c["value"] for c in duties}) > 1:
            result["reasons"].append("conflict")
        if not isolated:
            prediction = packet.get("graph_duty") or {}
            if (prediction.get("version") != C["version"] or
                    prediction.get("vessels") != packet["vessels"] or
                    prediction.get("t_s") != packet["t_s"] or
                    any(c["value"] != prediction.get("value") or
                        c["conditions"] != sorted(prediction.get("conditions", [])) for c in duties)):
                result["reasons"].append("duty")
        if not result["reasons"] and passed:
            result.update(automatic=True, released=passed)
    except (KeyError, ValueError, TypeError, IndexError, OverflowError):
        result["reasons"].append("schema")
    return result


def load_model(args, train=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, use_fast=True)
    options = dict(local_files_only=True)
    if args.device == "cpu":
        require(not train, "QLoRA needs CUDA")
        options.update(dtype=torch.float32)
    else:
        options.update(device_map={"": 0}, dtype=torch.bfloat16,
                       quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_use_double_quant=True,
                                                            bnb_4bit_compute_dtype=torch.bfloat16))
    model = AutoModelForCausalLM.from_pretrained(args.base, **options)
    if train:
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        config = LoraConfig(r=C["rank"], lora_alpha=C["alpha"], lora_dropout=C["dropout"],
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                            task_type="CAUSAL_LM", bias="none")
        model = get_peft_model(model, config)
    elif args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    return tokenizer, model
