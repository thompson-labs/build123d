# Performance

How long the model scripts take on solidcore compared with stock build123d on
OpenCASCADE, what was made faster in the port, and what stays slow because
of the kernel.

## How it is measured

`port/scoreboard/run.py` runs every example and docs script in its own
process and records `exec_time`, the time the script itself takes after
build123d is imported. Both sides ran with `-j 6`. The ratio is fork time
over stock time for the 116 scripts that run to the end on both sides.

The machine was shared with other work while these were measured, so single
timings move by 20% or so from run to run; a script that takes a few
hundredths of a second on stock can show a large ratio from that alone. The
medians are steadier than any one row.

## Before and after

| | Before | After |
|---|---:|---:|
| Median ratio | 3.70 | 2.65 |
| Geometric mean ratio | 3.86 | 2.86 |
| 90th percentile ratio | 10.7 | 8.4 |
| Worst ratio | 94.7 (`examples/spring.py`) | 101.9 (`examples/spring_algebra.py`) |
| Total time, 116 scripts | 1316 s | 1013 s |
| Median ratio, the 39 scripts over 1 s on stock | 3.98 | 3.11 |

Stock takes 284 s for the same 116 scripts.

The ten scripts that were slowest relative to stock:

| Script | Stock (s) | Before (s) | After (s) | Before | After |
|---|---:|---:|---:|---:|---:|
| `examples/spring.py` | 0.05 | 4.28 | 2.94 | 94.7× | 64.9× |
| `examples/spring_algebra.py` | 0.03 | 3.00 | 3.33 | 91.7× | 101.9× |
| `examples/circuit_board_algebra.py` | 0.25 | 11.00 | 8.61 | 44.7× | 35.0× |
| `docs/challenges/ttt/ttt-ppp0102_algebra.py` | 0.34 | 5.90 | 4.44 | 17.6× | 13.2× |
| `docs/reference/objects_2d.py` | 5.79 | 93.47 | 85.84 | 16.2× | 14.8× |
| `examples/fast_grid_holes_algebra.py` | 1.21 | 19.42 | 23.42 | 16.1× | 19.4× |
| `examples/circuit_board.py` | 0.65 | 10.30 | 8.77 | 15.8× | 13.5× |
| `docs/how_to/topology_selection/filter_shape_properties.py` | 0.15 | 1.89 | 1.20 | 12.6× | 8.0× |
| `docs/how_to/topology_selection/group_properties_with_keys.py` | 0.54 | 6.37 | 4.52 | 11.8× | 8.4× |
| `docs/challenges/ttt/ttt-ppp0102.py` | 0.52 | 5.96 | 4.46 | 11.6× | 8.7× |

The spring scripts are one sweep and one clean; the two `spring` rows and
`fast_grid_holes_algebra.py` are within the run-to-run spread of each other.

The largest savings in seconds: `examples/heat_exchanger.py` 161 → 97 s,
`docs/tutorials/lego_block.py` 174 → 136 s,
`docs/tutorials/selecting_and_finishing.py` 49 → 29 s,
`docs/tutorials/placing_features.py` 33 → 20 s,
`examples/fast_grid_holes.py` 29 → 16 s,
`examples/build123d_customizable_logo.py` 19 → 8 s.

Every script gives the same shapes after as before: the scoreboard's
summary of each shape (counts, types, volume, area, centre, bounding box,
edge length) is identical for all 172 scripts, and the test suite has no
test that passed before and fails after.

Import is faster than stock: build123d imports in 0.8 s against 2.6 s
(medians), so for small scripts the whole run takes less time than on stock
(median wall-time ratio 0.68).

## What changed

- **Face merging.** `Shape.clean` called the kernel's `merge_faces` on every
  body, and the kernel proves its result, which costs far more than finding
  the merge. Merging can only join two faces across an edge between them
  when both lie on one surface, or two edges at a vertex shared by just those
  two edges between the same faces. `history._may_merge` looks for these with
  the surface types of the faces and answers "nothing to merge" only when
  every pair of faces across an edge is analytic and of different kinds,
  axes or radii; anything it cannot judge goes to the kernel. A body the
  kernel left unchanged is remembered by its kernel id, so cleaning it again,
  or a moved copy of it, is free. Over the test suite the shortcut answered
  "nothing to merge" 1106 times, and the kernel agreed every time.
- **Edge lengths.** A position along an edge asked the kernel for the
  edge's length two or three times. Lengths are remembered per edge value.
- **Conic fits.** Merging edges in hidden-line drawings fitted a circle or
  ellipse to each edge once per edge it was compared with. The fit is
  remembered as the function that built the curve, which runs again for
  each asker, so the curves are built exactly as before.

Tried and left out: cutting the faces of a sheet into one-face sheets from
the body's record instead of copying the body per face (`Face.to_sheet`).
It is several times faster, but reading a record back is not exact (a vertex
tolerance of `2.0000005605750617e-05` reads back as `2e-05`, and curves can
move by a rounding error), and six scripts gave areas and volumes differing
in the twelfth digit.

## What stays slow, and why

Nearly all the remaining time is inside kernel calls:

- **Proofs.** Kernel operations prove their results. One sweep of the spring
  takes 1.6 s and the `merge_faces` that cleans it 1.4 s, against 0.05 s
  for the whole script on stock. `fast_grid_holes_algebra.py` spends 15.6 s
  in the single extrude of a plate with 625 holes and 1.8 s making its
  faces. In `objects_2d.py`, 101 booleans of faces take 27 s.
- **Circular chamfers** were 25 to 40 times slower than fillets of the same
  edges while the kernel traced and proved each section of the chamfer. With
  its fix `fillet_chamfer_cone_on_arc`, on by default, it builds the cone a
  chamfer round an arc is, as quick as the fillet (a cylinder's rim 530 ms
  to 30 ms, 100 hole rims 45 s to 3 s, a rounded outline 3-5x faster;
  `selecting_and_finishing.py` 30 s to 19 s). Fillets (`blend`) take 2 to
  10 s on the larger examples.
- **Taking a face out of its body.** `Face.to_sheet` copies the whole body
  and removes the other faces, so splitting a sheet result of many faces
  costs time in the square of their number: 31 s over 1742 faces in
  `objects_2d.py`.
- **Measurements on large bodies.** `Face.normal_at_point` takes about 3 ms
  a call on the hull of `benchy.py` (0.9 s for 266 calls).
- **Hidden lines.** `selecting_and_finishing.py` makes 540 000 closest-point
  queries (11 s) while merging the edges of its drawings, and 24 000
  `point_at_length` calls (3 s). `point_at_length` on B-splines of a few
  hundred poles takes about 60 ms a call; no scoreboard script has such
  splines.

## Benchmarks

Medians from `tests/test_benchmarks.py` (`pytest-benchmark`, at least three
rounds), seconds:

| Benchmark | Stock | solidcore |
|---|---:|---:|
| `test_ppp_0101` | 0.155 | 0.419 |
| `test_ppp_0102` | 0.148 | 3.792 |
| `test_ppp_0103` | 0.101 | 0.312 |
| `test_ppp_0104` | 0.166 | 0.780 |
| `test_ppp_0105` | 0.094 | 0.308 |
| `test_ppp_0106` | 0.097 | 0.637 |
| `test_ppp_0107` | 0.256 | 0.399 |
| `test_ppp_0108` | 0.103 | 0.463 |
| `test_ppp_0109` | 0.598 | 0.736 |
| `test_ppp_0110` | 0.124 | 2.860 |
| `test_ttt_23_T_24` | 0.221 | 1.892 |
| `test_ttt_24_SPO_06` | 0.390 | 0.506 |
| `test_mesher_benchmark[100]` | 0.002 | 0.002 |
| `test_mesher_benchmark[1000]` | 0.005 | 0.006 |
| `test_mesher_benchmark[10000]` | 0.031 | 0.107 |
| `test_mesher_benchmark[100000]` | 0.600 | 0.664 |

`test_ttt_23_02_02` is marked as a kernel gap on solidcore. Most of
`ppp_0102` and `ppp_0110` is one fillet each, with sweeps in `ppp_0102` and
the mass properties of the result in `ppp_0110`.

## Strict mode

Strict mode (`build123d.set_strict(True)`) checks each operation's result
with the kernel's geometry check. The check takes about 20 ms on a filleted
box of 26 faces (21 ms basic, 22 ms geometry, 26 ms all), where the fillet
itself takes 146 ms; it runs on the outermost operation only, and a body
already found valid (or a moved copy of it) is not checked again. The
`ppp_0101`, `0104`, `0107` to `0110` models check 29 to 49 results each, and
their times with and without strict mode differ by less than the run-to-run
spread (between -13% and +17%). The full test
suite takes 603 s with strict mode on and 597 s with it off.
