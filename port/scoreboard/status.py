"""Write port/STATUS.md from a pytest outcome report and a scoreboard report.

Usage::

    python port/scoreboard/status.py \\
        --tests fork-tests.json --stock-tests stock-tests.json \\
        --scoreboard report.json --out port/STATUS.md

``--tests`` and ``--stock-tests`` are files written by the test suite with
``BUILD123D_PORT_REPORT`` set (see tests/port_triage.py); ``--scoreboard`` is
the JSON written by compare.py. Any of them may be left out; the section is
then marked as not run. The count of OpenCASCADE imports left in
``src/build123d`` is always measured from the checkout.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from compare import OUTCOMES, table_reason  # noqa: E402

#: Packages that tie build123d to OpenCASCADE.
OCCT_PACKAGES = ("OCP", "ocpsvg", "ocp_gordon")

TEST_OUTCOMES = (
    "passed",
    "failed",
    "error",
    "collection_error",
    "skipped",
    "xfailed",
    "xpassed",
)


def occt_imports(src: Path) -> dict[str, Counter]:
    """Import statements of OCCT-bound packages, per package and per file."""
    per_package: Counter = Counter()
    per_file: Counter = Counter()
    for path in sorted(src.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top in OCCT_PACKAGES:
                    per_package[top] += 1
                    per_file[path.relative_to(REPO).as_posix()] += 1
    return {"package": per_package, "file": per_file}


def _load(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _triage_label(entry: dict) -> str | None:
    markers = {t["marker"] for t in entry.get("triage", [])}
    if len(markers) > 1:
        return "conflict"
    return next(iter(markers), None)


def _module_name(module: str) -> str:
    return module.removeprefix("tests/")


def test_tables(fork: dict | None, stock: dict | None) -> list[str]:
    lines = ["## Tests", ""]
    if fork is None and stock is None:
        return lines + ["Not run.", ""]

    def counts(rep):
        return Counter(t["outcome"] for t in rep["tests"].values()) if rep else None

    fc, sc = counts(fork), counts(stock)
    head = "| Outcome |"
    rule = "|---|"
    for label, rep in (("Stock", stock), ("Fork", fork)):
        kernel = rep["meta"].get("kernel", "?") if rep else "not run"
        head += f" {label} ({kernel}) |"
        rule += "---:|"
    lines += [head, rule]
    for outcome in TEST_OUTCOMES:
        if (sc and sc.get(outcome)) or (fc and fc.get(outcome)):
            row = f"| {outcome} |"
            for c in (sc, fc):
                row += f" {c.get(outcome, 0) if c is not None else ''} |"
            lines.append(row)
    row = "| **total** |"
    for c in (sc, fc):
        row += f" {sum(c.values()) if c is not None else ''} |"
    lines += [row, ""]

    if fork is not None:
        triage = Counter()
        conflicts = []
        for nodeid, t in fork["tests"].items():
            label = _triage_label(t)
            if label:
                triage[label] += 1
            if label == "conflict":
                conflicts.append(nodeid)
        untriaged = sorted(
            n
            for n, t in fork["tests"].items()
            if t["outcome"] in ("failed", "error", "collection_error") and not _triage_label(t)
        )
        lines += [
            "### Fork triage",
            "",
            "| Marker | Tests |",
            "|---|---:|",
            f"| kernel_gap | {triage.get('kernel_gap', 0)} |",
            f"| occt_only | {triage.get('occt_only', 0)} |",
            f"| differs_valid | {triage.get('differs_valid', 0)} |",
            f"| more than one marker | {triage.get('conflict', 0)} |",
            f"| failing with no marker | {len(untriaged)} |",
            "",
        ]
        gaps = Counter(
            tri.get("id")
            for t in fork["tests"].values()
            for tri in t.get("triage", [])
            if tri["marker"] == "kernel_gap"
        )
        if gaps:
            lines += ["| Kernel gap | Tests |", "|---|---:|"]
            lines += [f"| `{gap}` | {n} |" for gap, n in gaps.most_common()]
            lines.append("")

    # By module
    modules: dict[str, dict[str, Counter]] = defaultdict(lambda: {"fork": Counter(), "stock": Counter()})
    for side, rep in (("fork", fork), ("stock", stock)):
        if rep is None:
            continue
        for t in rep["tests"].values():
            m = modules[_module_name(t["module"])][side]
            m["tests"] += 1
            m[t["outcome"]] += 1
            label = _triage_label(t)
            if label:
                m[label] += 1
    lines += [
        "### By test module",
        "",
        "Fork columns, then stock passed for reference. Failed includes errors; "
        "XFailed counts every expected failure, triaged or marked xfail upstream.",
        "",
        "| Module | Tests | Passed | Failed | Skipped | XFailed | Gap | OCCT only | Differs (valid) | XPassed | Stock passed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(modules):
        f, s = modules[name]["fork"], modules[name]["stock"]
        failed = f["failed"] + f["error"] + f["collection_error"]
        if fork is None:
            cells = [""] * 9
        else:
            cells = [
                f["tests"],
                f["passed"],
                failed,
                f["skipped"],
                f["xfailed"],
                f["kernel_gap"],
                f["occt_only"],
                f["differs_valid"],
                f["xpassed"],
            ]
        stock_cell = s["passed"] if stock is not None else ""
        lines.append(f"| `{name}` | " + " | ".join(str(c) for c in cells) + f" | {stock_cell} |")
    lines.append("")
    return lines


def script_tables(report: dict | None) -> list[str]:
    lines = ["## Model scripts", ""]
    if report is None:
        return lines + ["Not run.", ""]
    stock_k = ",".join(report["stock"]["env"].get("kernel_modules", [])) or "?"
    fork_k = ",".join(report["fork"]["env"].get("kernel_modules", [])) or "?"
    lines.append(
        f"Fork run `{report['fork']['label']}` (kernel modules: {fork_k}) against "
        f"stock run `{report['stock']['label']}` (kernel modules: {stock_k})."
    )
    if report["fork"]["env"].get("kernel_modules") == report["stock"]["env"].get("kernel_modules"):
        lines.append(
            "Both sides ran on the same kernel, so this is a check of the "
            "scoreboard itself, not a measure of the port."
        )
    lines += ["", "| Outcome | Scripts |", "|---|---:|"]
    for outcome in OUTCOMES:
        lines.append(f"| {outcome} | {report['summary'].get(outcome, 0)} |")
    lines.append("")
    not_matching = {
        p: r
        for p, r in report["scripts"].items()
        if r["outcome"] not in ("match", "skipped")
    }
    if not_matching:
        lines += ["| Script | Outcome | Reason |", "|---|---|---|"]
        for p, r in not_matching.items():
            lines.append(f"| `{p}` | {r['outcome']} | {table_reason(r)} |")
        lines.append("")
    if report.get("slow_over_10x"):
        lines += ["More than 10x slower than stock:", ""]
        lines += [f"- `{p}`" for p in report["slow_over_10x"]]
        lines.append("")
    return lines


def ocp_section(imports: dict[str, Counter]) -> list[str]:
    total = sum(imports["package"].values())
    lines = [
        "## OpenCASCADE imports left in `src/build123d`",
        "",
        f"{total} import statements in {len(imports['file'])} files "
        + "("
        + ", ".join(f"{pkg}: {imports['package'].get(pkg, 0)}" for pkg in OCCT_PACKAGES)
        + "). The port is done when this is 0.",
        "",
    ]
    if imports["file"]:
        lines += ["| File | Imports |", "|---|---:|"]
        for path, n in sorted(imports["file"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{path}` | {n} |")
        lines.append("")
    return lines


def render(fork_tests, stock_tests, scoreboard) -> str:
    imports = occt_imports(REPO / "src" / "build123d")
    lines = [
        "# Port status",
        "",
        "Generated by `port/scoreboard/status.py`; do not edit by hand. "
        "See `port/README.md` for how to regenerate it.",
        "",
        f"- Commit: `{_git('rev-parse', '--short', 'HEAD')}`",
        f"- OpenCASCADE imports left in `src/build123d`: "
        f"{sum(imports['package'].values())}",
    ]
    if fork_tests:
        c = Counter(t["outcome"] for t in fork_tests["tests"].values())
        lines.append(
            f"- Fork tests on `{fork_tests['meta'].get('kernel')}`: "
            f"{c.get('passed', 0)} passed of {sum(c.values())}"
        )
    else:
        lines.append("- Fork tests: not run")
    if scoreboard:
        s = scoreboard["summary"]
        scored = sum(v for k, v in s.items() if k not in ("skipped", "no_reference"))
        lines.append(
            f"- Model scripts matching stock: {s.get('match', 0)} of {scored}; "
            f"{s.get('differs_valid', 0)} more that differ only in "
            f"accepted ways and {s.get('stock_defect', 0)} where stock is shown "
            "to be wrong (`port/scoreboard/accepted.toml`)"
        )
    else:
        lines.append("- Model scripts: not run")
    lines.append("")
    lines += test_tables(fork_tests, stock_tests)
    lines += script_tables(scoreboard)
    lines += ocp_section(imports)
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tests", help="pytest outcome report for the fork")
    parser.add_argument("--stock-tests", help="pytest outcome report for stock build123d")
    parser.add_argument("--scoreboard", help="compare.py JSON report")
    parser.add_argument("--out", default=str(REPO / "port" / "STATUS.md"))
    args = parser.parse_args(argv)
    text = render(_load(args.tests), _load(args.stock_tests), _load(args.scoreboard))
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
