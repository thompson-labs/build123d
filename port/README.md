# Measuring the solidcore port

This directory holds the tools that measure how far build123d on the solidcore
kernel has come, against stock build123d on OpenCASCADE. Progress is what
these tools report, collected in [`STATUS.md`](STATUS.md).

There are three measurements:

1. **The test suite**, run on the port. Every test that does not pass carries
   one triage marker (see below).
2. **The scoreboard**: build123d's example and doc scripts, run on the port
   and on stock build123d 0.14.0. The shapes each script makes are measured
   and compared.
3. **OpenCASCADE imports left in `src/build123d`**: the port is done when there
   are none.

## Environments

The answer key is stock build123d from PyPI in an environment of its own. The
port is this checkout installed in another. With [uv](https://docs.astral.sh/uv/):

```sh
uv venv ../venv-stock --python 3.12
uv pip install --python ../venv-stock/bin/python "build123d==0.14.0" \
    "pytest>=9.1.1,<9.2" pytest-xdist pytest-benchmark

uv venv ../venv-fork --python 3.12
# the binding needs a Rust toolchain; OpenCASCADE is not installed
uv pip install --python ../venv-fork/bin/python ./solidcore_py
uv pip install --python ../venv-fork/bin/python -e ".[development]" pytest-subtests
```

build123d and the binding are two distributions: build123d is pure Python
(one `py3-none-any` wheel) and depends on `solidcore_py`, which is built
with maturin from `solidcore_py/` into one abi3 wheel per platform
(`maturin build --release -m solidcore_py/Cargo.toml`). `pip install
./solidcore_py .` installs both from a checkout.

The scoreboard tools need only the standard library and run under any
Python 3.11+; the environment being measured is given with `--python`.

## The scoreboard

```sh
# run every script in each environment; -j is how many run at once
python port/scoreboard/run.py --python ../venv-stock/bin/python --label stock --out ../port-results/stock.json -j 8
python port/scoreboard/run.py --python ../venv-fork/bin/python  --label fork  --out ../port-results/fork.json  -j 8

# compare them
python port/scoreboard/compare.py ../port-results/stock.json ../port-results/fork.json \
    --out ../port-results/scoreboard.json --md ../port-results/scoreboard.md
```

Useful options:

- A side takes about ten minutes with `-j 8`, most of it
  `docs/tutorials/bicycle_tire.py` (five to seven minutes on its own); the
  other scripts take seconds each. Peak memory per script is in the run's
  JSON (`max_rss_mb`).
- `run.py --list` shows the scripts, which are skipped and why, and which
  reach into OCP directly.
- `run.py -k 'examples/tea_cup*'` runs only the matching scripts (repeatable),
  so a change can be checked against a few scripts in seconds. Compare such a
  partial run against a full stock run: scripts left out of the fork run
  count as `skipped`.
- `compare.py --fail-on differs,error` exits 1 when any script has one of
  those outcomes.
- `run.py --timeout 600` raises the per-script limit (default 300 s).
- `compare.py --ignore topology,types` compares only the measurements, not the
  sub-shape counts and geometry types, while the representation still differs.

### What is run

Every `*.py` under `examples/` and `docs/` except Sphinx's own files. Scripts
that cannot be scored headless are listed in `scoreboard/inputs.py` (`SKIP`)
with the reason: at present the `*_shots.py` screenshot drivers, which only
define a `main()` for `tcv_screenshots` and make nothing when run.

Each script runs in its own subprocess, with `__name__ == "__main__"`, in a
fresh copy of the tree it comes from (`examples/` or `docs/`), so its own
files are where it expects them and nothing it writes reaches the checkout.
`ocp_vscode`, `ocp_viewer` and `tcv_screenshots` are replaced by stand-ins, so
no viewer is needed. `datetime.date.today()` gives the same day (2026-01-01) on every run, so
what a script makes from the date (a `TechnicalDrawing`'s title block) is the
same in an answer key made on another day.

### What is measured

`scoreboard/harness.py` runs inside the environment under test and uses only
build123d's public API, so it measures any kernel the same way. It collects:

- every module-level global that is a `Shape`, a builder (`BuildPart`,
  `BuildSketch`, `BuildLine`, `BuildSheet`: its result) or a list of shapes,
  keyed `global:<name>`
- every argument of a `show(...)`/`show_object(...)` call, keyed
  `show[<call>]:<name>`

and for each records the class, `is_empty`, volume, area, total edge length,
centre of mass, bounding box, counts of solids, shells, faces, wires, edges
and vertices, face and edge `geom_type`s, `is_valid`, and the time taken. A
measurement that raises is recorded with the exception instead of a value, so
a missing function shows against that field while the rest are still
measured. The script's own wall time, exception (class, ancestry, cause chain,
message, traceback), output and peak memory are recorded too.

Files a script writes (STEP, STL, SVG, ...) are not compared, and a shape
made only inside a function call and never kept or shown is not seen. A
script that keeps no shape at all (`docs/how_to/line_types.py`, which only
writes an SVG) is scored on running without error.

### Outcomes

| Outcome | Meaning |
|---|---|
| `match` | the same shapes, every measurement within tolerance |
| `differs_valid` | as `match`, except for differences in representation, or of a different valid construction within a stated bound, listed for the script in `scoreboard/accepted.toml` |
| `stock_defect` | as `match`, except where `scoreboard/accepted.toml` shows, with evidence, that stock's measurement is wrong; the port agrees with the true value |
| `differs` | a shape missing or extra, or a measurement out of tolerance |
| `refused` | the port raised `KernelGapError` (by class name, anywhere in the exception's ancestry or cause chain) and nothing else went wrong |
| `error` | any other exception, a crash or a timeout on the port |
| `no_reference` | stock build123d failed the script itself |
| `skipped` | listed in `SKIP`, or left out of a partial fork run |

The order is `error`, `differs`, `refused`, `stock_defect`, `differs_valid`,
`match`: when several apply the first wins. A wrong answer outranks a refusal: a script with
both is `differs`.
Tolerances: volume, area and edge length relative 1e-4; bounding box corners
absolute 1e-3; centre of mass absolute 1e-3 plus 1e-6 of the box diagonal.
All can be changed on the command line.

### Accepted differences

Two kernels can describe the same solid differently: OpenCASCADE closes a
periodic face with a seam edge, another kernel may not; a circle may be one
edge or two. Such a script would score `differs` forever without being wrong.
`scoreboard/accepted.toml` is the reviewed list of these differences, one
table per script:

```toml
["docs/how_to/faq.py"]
fields = ["counts", "edge_types"]
reason = "the kernel stores no seam edge on a periodic face, so a cylinder has 2 fewer edges"
```

- `fields` names the measurements that may differ, for every shape the
  script makes. Only `counts` (faces, wires, edges and vertices; the solid
  and shell counts must still agree), `face_types`, `edge_types` and
  `edge_length` (only for a difference caused by seam edges) are allowed.
  Volume, area, bounding box, centre of mass, validity, emptiness, a missing
  or extra shape and any error never are.
- `reason` says why the difference is one of representation only, in a form
  a reviewer can check. A types difference is accepted only when the
  geometry is the same and the kernel cannot recognise the type; the reason
  names the gap.

#### Stock defects

Stock build123d is the answer key, but it is not always right: OpenCASCADE
integrates lengths, areas and volumes to a fixed, fairly coarse precision
by default (a full ellipse 5 by 2 measures 23.078 where its perimeter is
23.013), and a few stock functions measure the wrong thing. Where the port
is right and stock is wrong, the script gets an entry of the second kind:

```toml
["examples/key_cap.py"]
kind = "stock-defect"
fields = ["area"]
evidence = "the ring's area, integrated in numpy from the drafted walls and their fillet cylinders, is 46.32836; OCCT's own integration with eps 1e-9 gives 46.32836"
reason = "OCCT's default surface integration measures the section 49.968"

["examples/key_cap.py".expected]
"global:key_cap_section" = { area = 46.32836 }
```

- `kind = "stock-defect"` (the default kind is `"representation"`, the
  entries above).
- `fields` may name any measurement.
- `evidence` is required: the true value, how it was computed without
  either kernel (analytically, or by numerical integration of the exact
  geometry), and stock's own value when measured tightly.
- `expected` gives the true values, per shape key (as the scoreboard names
  shapes), for `volume`, `area`, `edge_length` (numbers) and
  `center_of_mass` (three numbers). The port must agree with each within
  the scoreboard's tolerances, whatever stock says; a port that agrees with
  neither is `differs`.

#### Valid alternatives

Sometimes the port builds a shape another way that is just as valid, and
the measurements differ because the construction does: a surface
interpolated through a grid of points where OpenCASCADE approximates them,
a loft cubic between its sections where OpenCASCADE's is of higher degree.
Neither is wrong, so it is not a stock defect, and the geometry differs,
so it is not representation. Such a script gets an entry of a third kind:

```toml
["examples/loft_algebra.py"]
kind = "alternative"
fields = ["area", "center_of_mass", "edge_length", "edge_types", "face_types", "volume"]
within = 3e-3
reason = "the kernel lofts the sections with a cubic interpolating B-spline, OCCT with one of degree 6; ..."
evidence = "points on each section circle lie on both walls within 2.2e-8; the radius at z = 1.5 is 6.5600 here, 6.5061 in stock; ..."
```

- `fields` may name volume, area, edge length, centre of mass, bounding
  box, counts and types; never validity or emptiness, and the solid and
  shell counts must still agree.
- `within` (at most 0.01) bounds every named measurement: relatively for
  volume, area and edge length, and as a fraction of stock's box diagonal
  for box corners and the centre of mass. A change that moves the port's
  shape further from stock's than that scores `differs` again.
- `evidence` is required: how both constructions were checked to be valid
  (that both pass through the points or sections they are built from, say)
  and by how much and where they differ.

A script that has several kinds of difference has an array of tables
(`[["examples/x.py"]]`), one entry of each kind. A script whose only
differences are covered, at least one by a stock defect, scores
`stock_defect`, and the Markdown table shows the reason and the evidence;
one with a valid alternative scores `differs_valid`, and the table shows
its reason and evidence.

`compare.py` reads the file strictly: an unknown key, a field not on the list,
an empty reason or a script neither run knows is an error. A script whose
only differences are accepted scores `differs_valid`, and the Markdown table
shows the whole reason. An entry that accepted nothing in a script that was
compared (the difference has gone) is listed in the report as
`accepted_unused` and noted on stderr, so it can be narrowed or removed.
`--accepted PATH` reads another file; `--accepted none` reads none.

## The test suite

The triage markers are registered in `pyproject.toml` and handled by
`tests/port_triage.py`:

| Marker | Use |
|---|---|
| `@pytest.mark.kernel_gap("gap-id", reason="...")` | the kernel cannot do this yet; `gap-id` names the missing capability (required) |
| `@pytest.mark.occt_only(reason="...")` | the test checks an OpenCASCADE object or file (OCP types, BREP) |
| `@pytest.mark.differs_valid(reason="...")` | a correct result in a different form; the test was changed to accept it and must pass |

On a kernel other than OpenCASCADE, `kernel_gap` and `occt_only` tests are
turned into non-strict `xfail`: one that starts passing is reported as
`xpassed`, and its marker should go. `BUILD123D_PORT_RAW=1` switches that off.
The kernel is taken from what `import build123d` loads: `solidcore_py` means
solidcore, even while modules not yet ported still import OCP; otherwise OCP
means OpenCASCADE. `BUILD123D_PORT_KERNEL=occt` or `=solidcore` overrides it.
Test modules that import OCP at the top fail to collect on the port; such a
module needs its OCP use moved into the tests that need it (and marked) before
markers can help.

To write the outcome of every test, with its markers, to a JSON file:

```sh
BUILD123D_PORT_REPORT=../port-results/fork-tests.json \
    ../venv-fork/bin/python -m pytest -n 16 --benchmark-disable
```

The same suite run against stock build123d is the reference for the status
file. Run it from the checkout with the stock interpreter; the tests import
the installed build123d, not `src/`:

```sh
BUILD123D_PORT_REPORT=../port-results/stock-tests.json \
    ../venv-stock/bin/python -m pytest -n 16 --benchmark-disable
```

One module, or one test, works the same way, and is the quick check while
porting a module:

```sh
BUILD123D_PORT_REPORT=../port-results/edge.json \
    ../venv-fork/bin/python -m pytest tests/test_direct_api/test_edge.py --benchmark-disable
```

`tests/test_docs_examples.py` and `tests/test_examples.py` run every doc and
example script as a test as well; they are the slowest modules (the bicycle
tire tutorial alone takes minutes and a few GB of memory), and with many
workers on a small machine they can be killed for lack of memory.

## The status file

```sh
python port/scoreboard/status.py --tests ../port-results/fork-tests.json \
    --stock-tests ../port-results/stock-tests.json --scoreboard ../port-results/scoreboard.json
```

writes `port/STATUS.md`. Inputs left out are shown as not run. The
`port` GitHub Actions workflow (`.github/workflows/port.yml`) does all of the
above on Linux, except the stock test run, and publishes the status file in
the job summary and as an artifact.
