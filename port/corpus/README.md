# Agent modeling corpus

100 standalone Python scripts, each leaving its finished part in `result`.
The set covers 20 brackets and mounts, 20 enclosures and shells, 15 edge
treatments, 15 turned parts, 12 lofts, 10 sweeps and 8 lettering jobs.
It mixes algebra and builder mode. This is a hand-written compatibility
sample, not an estimate for all build123d programs.

## Results on 2026-12-15

Python 3.12.12 on macOS. Stock build123d 0.14.0 used cadquery-ocp-novtk
8.0.1.1.0. Both fork runs used the existing local solidcore_py 0.1.0 extension
and imported Python from the checkout. Baseline source was 2f6f5356 and
fixed source was c9826a6e. The stock rerun reproduced identical JSON.

| Cumulative checks | Stock | Before | After |
|---|---:|---:|---:|
| Valid single solid | 100 | 99 | 100 |
| Also matches volume and area | 100 | 98 | 99 |
| Also matches face count | 100 | 96 | 98 |

The relative tolerance for both measurements is 0.0001, with an absolute
floor of 0.0000001, as in the port scoreboard. Counts are exact. No waived
cases. These aggregate checks cannot detect every difference in placement,
shape or connectivity. Font selection can vary across machines.

| Model | Baseline finding | After |
|---|---|---|
| sweep_trim | KernelGapError at a right-angle corner | Matches 2112 mm³, 1648 mm² and 8 faces |
| loft_adapter | Two wide arc walls split at internal knots, 9 faces vs 7 | Single-span rational arcs give 7 faces |
| loft_vase | Smooth interpolation differs between circular sections | Valid, 3 faces. Volume 71203.942 vs 71219.164 mm³ (−0.0214%). Area 8537.073 vs 8538.126 mm² (−0.0123%). |
| text_stencil | Face partition differs on a two-sided extrusion of X | Valid, 46 vs 50 faces with matching area and volume |

The miter implementation covers a single polygonal loop square to the start
of an open polyline, in the default frame with Transition.RIGHT. Closed
paths, holes, curved sections and overlapping miters remain outside that
implementation. The loft change preserves the circle exactly and avoids
large control points near a half turn. Neither fix changes public signatures.

The vase wall differs between stations. At the midpoint of the longitudinal
parameter, (radius, height) is (23.93651, 26.21192) on the fork and
(23.93787, 26.24086) on stock. The stencil discrepancy can be isolated by
extruding just X with both=True. Both start with 16 outline edges, then
produce 18 vs 22 faces. No count adjustments or case-specific tolerances
are applied.

## Reproduce from the repository root

Use the two environments described in [the port guide](../README.md).
Keep stock isolated from the checkout. The fork needs its matching native
extension installed. In the commands below the environments are named
`.stock` and `.venv`.

```sh
.stock/bin/python port/corpus/run.py stock.json > stock.log 2>&1
PYTHONPATH=src .venv/bin/python port/corpus/run.py fork.json > fork.log 2>&1
.venv/bin/python port/corpus/compare.py stock.json fork.json
.venv/bin/python port/corpus/compare.py port/corpus/results/stock.json port/corpus/results/before.json port/corpus/results/after.json
```

Pass model stems after the output filename to run a subset in both
environments. The driver uses a fresh namespace per model in a shared
interpreter and restarts the worker after a crash or a 60-second timeout.
A caught exception is recorded in JSON and the traceback goes to the log.
Only run trusted scripts. The comparison prints mismatches followed by
counts in input order. It rejects an invalid reference or differing sets
of model names.
