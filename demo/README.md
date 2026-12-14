# EAGER | C-HEM encounter demo

Run C-HEM on two hours of derived AIS observations from SEATTLE and WASHINGTON on 20 May 2025, from 16:00 to 18:00 UTC (end excluded). This C-HEM example covers encounter extraction and multi-vessel scene construction. It omits raw tracks, MMSIs, vessel names and the mapping to local vessel IDs. For the separate training and three-vessel replay example, see the [closed-loop demo](ais_closed_loop/README.md).

## Run

From the directory containing this README, run the following command with Python 3.10 or later. The demo runs offline using the standard library.

```bash
python demo.py
```

Expected output

```text
SEATTLE pair events: 149 multi-vessel scenes: 13
WASHINGTON pair events: 132 multi-vessel scenes: 19
```

Open `results/pair_support.csv` to inspect each candidate and its supporting times, `results/scenes.csv` for scene durations and participants, and `results/summary.csv` for the totals. IDs are local to each waterway. Times are seconds from the beginning of the window.

## Trace one encounter

Each row in `data/gates.csv` describes a vessel pair at one 30-second step. The two anchor flags indicate whether each vessel has an AIS report within 15 seconds. The flags `enter` and `stay` record the initial and continued encounter conditions. The file includes observed steps for pairs that meet the entry condition at least once. A missing step is handled separately from a failed condition.

For SEATTLE pair **V005 and V050**, inspect seconds 30 through 330. At 30, 60 and 90 seconds, each vessel has only one anchored step. The next three-step window, 60, 90 and 120 seconds, has two anchors per vessel and satisfies the entry condition throughout. The pair stays active through 240 seconds. Three consecutive failures at 270, 300 and 330 seconds close the event. The resulting record **P0001** has seven supporting steps spanning 180 seconds.

The scene builder connects simultaneous pairs into groups of at least three vessels. It links groups across adjacent steps when the match is one-to-one and the Jaccard similarity of their vessel sets is at least 0.5. It retains scenes lasting at least 180 seconds.

## Optional local rebuild

If you have the original daily CSV, you can also regenerate the input flags and outputs in `local_rebuild/`. These optional commands were tested with Python 3.10.

```bash
python -m pip install numpy==1.26.4 pandas==2.3.2 pyarrow==21.0.0
python prepare.py "/path/to/ais-2025-05-20.csv"
```

`prepare.py` reads `mmsi`, `base_date_time` (UTC), `longitude`, `latitude`, `sog` (knots) and `cog` (degrees). It applies the time and waterway filters, screens reports, replaces identifiers, aligns tracks and computes the gate flags. The report and vessel counts in the summary come from `data/windows.json`. The replay recomputes the pair and scene counts from the flags.
