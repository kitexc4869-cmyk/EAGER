"""Check and replay the independent AIS sample, with optional CPU retraining."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from verify import verify

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


def value(s):
    if s in ("True", "False"):
        return s == "True"
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return s


def build(out):
    def rows(name):
        with (out / name).open(encoding="utf8", newline="") as inp:
            return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(inp)]

    payload = {
        "info": json.loads((out / "training.json").read_text(encoding="utf8")),
        "geo": rows("trajectories.csv"),
        "sep": rows("separations.csv"),
        "summary": rows("summary.csv"),
        "loss": rows("loss.csv"),
        "csv": (out / "separations.csv").read_text(encoding="utf8"),
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    template = (HERE / "replay_template.html").read_text(encoding="utf8")
    html = out / "replay.html"
    html.write_text(template.replace("__PAYLOAD__", encoded), encoding="utf8", newline="\n")
    print("Offline replay:", html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--retrain", action="store_true", help="Train from pairs.csv, simulate and check")
    modes.add_argument("--simulate", action="store_true", help="Simulate with the distributed weights and check")
    parser.add_argument("--out", type=Path, default=RESULTS, help="Results folder to read or write")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.retrain or args.simulate:
        os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
        from fit import train, read_model
        from simulate import run
        if args.retrain:
            model, meta = train(DATA / "pairs.csv", out)
        else:
            if out != RESULTS:
                out.mkdir(parents=True, exist_ok=True)
                for name in ("gat_weights.npz", "training.json", "test_predictions.csv", "loss.csv"):
                    shutil.copyfile(RESULTS / name, out / name)
            model, meta = read_model(out)
        run(json.loads((DATA / "scenario.json").read_text(encoding="utf8")), out, model, meta)
        verify(DATA, out, save=True)
    else:
        verify(DATA, out)
    build(out)


if __name__ == "__main__":
    main()
