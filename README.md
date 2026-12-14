# EAGER

This repository accompanies *Continuity-Constrained Maritime Encounter Modeling with Large Language Models for Rule-Grounded Collision Risk and Responsibility Reasoning*.

This release includes two offline demonstrations and selected EAGER source files.

## Train a distance model and replay a three-vessel encounter

The [AIS training and simulation demo](demo/ais_closed_loop/README.md) includes 10,024 derived pair windows, trained weights and a three-vessel example from Seattle. Download the repository and open [the interactive replay](demo/ais_closed_loop/results/replay.html) locally, or check the supplied predictions and distances using only Python 3.10 or newer.

```bash
python demo/ais_closed_loop/run.py
```

The replay includes three configurations selected because they met the 0.30 nmi clearance criterion in this encounter. The [single-turn, constrained GAT and buffered GAT runs](demo/ais_closed_loop/results/summary.csv) illustrate how to check both target distances over 300 s. 

The [guide](demo/ais_closed_loop/README.md) explains CPU retraining, simulation and the selection of these examples.

## Reconstruct encounters with C-HEM

The Continuity-constrained Hierarchical Encounter Mining demo reconstructs pair events and multi-vessel scenes from two hours of AIS-derived flags for SEATTLE and WASHINGTON.

From the repository root, run the following command with Python 3.10 or later. This reconstruction uses only the Python standard library.

```bash
python demo/demo.py
```



The script writes pair-event support times, scene membership and regional totals to `demo/results/`. The [demo guide](demo/README.md) traces one encounter and explains how to regenerate the inputs if you have the original daily AIS file.

## Selected source files

The C-HEM demo runs independently of these modules. The distance training demo uses the graph model and utilities.

- [model.py](model.py) defines KR-GAT, the versioned rules and prompt template, and the claim validator.
- [utils.py](utils.py) contains the configuration settings, encounter mining and graph data preparation.
- [train.py](train.py) contains training routines for the graph model and language model adapter.
- [metrics.py](metrics.py) contains scoring functions and the paired episode bootstrap procedure in `paired()`. The resampling settings are in `CFG["bootstrap"]` in [utils.py](utils.py).

## Scope

The research project is ongoing. The release includes sample data and outputs for the demonstrations. 
