# AIS distance prediction and three-vessel replay

This independent demonstration uses five daily AIS files from two US waterways. It trains a small graph attention model, replays two target vessels and simulates one controlled vessel for 300 seconds. The derived input data, trained weights, predictions and trajectory logs are included.

**Scope.** The distance labels here are computed from AIS. The model has no expert risk or duty labels.

## Start here

Open [results/replay.html](results/replay.html) locally after downloading the repository. Switch between English and Chinese, select a policy, scrub the timeline or download the six distance traces. All data are embedded for offline use.

Run the following commands from the EAGER repository root. Python 3.10 or newer is required for the scripts. The first command checks the supplied results using only the standard library and rebuilds the viewer. The second checks the files without writing anything.

```bash
python demo/ais_closed_loop/run.py
python demo/ais_closed_loop/verify.py
```

For a fresh run, use a separate Python 3.12 environment with NumPy and CPU PyTorch. The two output folders below keep the original results intact.

```bash
python -m pip install -r demo/ais_closed_loop/requirements.txt
python demo/ais_closed_loop/run.py --simulate --out replay_run
python demo/ais_closed_loop/run.py --retrain --out training_run
python demo/ais_closed_loop/verify.py --out training_run
```


### How the checks work

The verifier scores both realised distances over **[0, 300] s**, including both endpoints and every intervening segment. It computes the pass flag before rounding. Both minima must reach **0.30 nmi**. The three policies produce the same own-ship path through 35 s because the turn rate is limited. Their identical OS–T2 minima occur at 29 s. Each OS–T1 minimum occurs at 300 s. The constrained GAT minimum exceeds the threshold by about 2.9 m.

The checks cover this interval only. They do not address subsequent clearance, depth, fairway limits, vessel dimensions or compliance with navigation rules.

## Inspect the files

- [Extraction counts](data/extraction.csv), [training manifest](results/training.json), [epoch losses](results/loss.csv) and [test predictions](results/test_predictions.csv) support numerical checks. The test index starts at one in the test subset of `pairs.csv`.
- [Model weights](results/gat_weights.npz) are numerical arrays saved without Python objects.
- [Decision log](results/decisions.csv) contains 61 entries, with one initial decision for the single-turn policy and 30 updates per GAT policy. [Coordinates](results/trajectories.csv) and [separations](results/separations.csv) contain 301 one-second states, including both endpoints. These are simulation samples. The AIS fixes are sparser.
- [Summary](results/summary.csv) reports sampled and between-sample minima, end distances and threshold checks. The verifier recomputes all 1,806 separations from positions. For each one-second segment, it minimises the norm of the linearly interpolated relative position over that segment. `first_below_s` is the first integer-second sample below the limit.

## Optional rebuild from the original daily files

Only this step needs local daily files named `ais-2025-05-20.csv` through `ais-2025-05-24.csv`, with columns `mmsi`, `base_date_time`, `longitude`, `latitude`, `sog` and `cog`. Use a separate working copy to replace its derived inputs. Keep intermediate arrays outside the public repository.

```bash
python -m pip install pandas==2.2.2 pyarrow==14.0.2
python demo/ais_closed_loop/extract.py "/path/to/USA" --cache "../local_ais_cache" --workers 2
python demo/ais_closed_loop/prepare.py "../local_ais_cache"
python demo/ais_closed_loop/run.py --retrain --out rebuilt_run
```

