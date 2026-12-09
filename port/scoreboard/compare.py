"""Compare two scoreboard runs: the port against the stock (reference) build.

Usage::

    python port/scoreboard/compare.py stock.json fork.json --out report.json --md report.md

Each script gets one outcome:

``match``
    every shape the reference made, the port made too, and every measurement
    agrees within tolerance
``differs``
    the port ran but a shape is missing or extra, or a measurement disagrees
``refused``
    the port raised ``KernelGapError`` (matched by class name, anywhere in the
    exception's class ancestry or cause chain), for the script or for one of
    the measurements, and nothing else went wrong
``error``
    the port raised any other exception, crashed or timed out
``no_reference``
    the reference run itself failed, so there is nothing to compare against
``skipped``
    not run on either side (see ``inputs.SKIP``), or left out of the fork
    run (``run.py -k``), so a partial fork run compares against a full
    stock run

When several apply, the first in the order error, differs, refused, match
wins: a wrong answer outranks an honest refusal.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

GAP_ERROR = "KernelGapError"
OUTCOMES = ("match", "differs", "refused", "error", "no_reference", "skipped")
_RANK = {"match": 0, "refused": 1, "differs": 2, "error": 3}

#: Field groups that ``--ignore`` can switch off.
GROUPS = {
    "mass": ("volume", "area", "edge_length", "center_of_mass"),
    "box": ("bbox",),
    "topology": ("type", "kind", "items", "counts", "empty"),
    "types": ("face_types", "edge_types"),
    "validity": ("valid",),
}


class Tolerances:
    """How closely the port must agree with the reference."""

    def __init__(self, rel: float, abs_: float, box_abs: float, com_rel: float):
        self.rel = rel  # volume, area, edge length: relative
        self.abs = abs_  # ... with this floor, for values near zero
        self.box_abs = box_abs  # bounding box corners: absolute
        self.com_rel = com_rel  # centre of mass: box_abs + com_rel * box diagonal

    def to_json(self) -> dict:
        return {
            "rel": self.rel,
            "abs": self.abs,
            "box_abs": self.box_abs,
            "com_rel": self.com_rel,
        }


def is_gap(exc: dict | None) -> bool:
    if not exc:
        return False
    names = set(exc.get("mro", [])) | set(exc.get("chain", [])) | {exc.get("type")}
    return GAP_ERROR in names


def _diag(shape: dict) -> float:
    box = shape.get("bbox")
    if not box:
        return 0.0
    return math.dist(box["min"], box["max"])


def _close(a: float | None, b: float | None, rel: float, abs_: float) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def compare_field(name: str, ref, port, ref_shape: dict, tol: Tolerances) -> bool:
    """True when the port's value for ``name`` agrees with the reference's."""
    if name in ("volume", "area", "edge_length"):
        return _close(ref, port, tol.rel, tol.abs)
    if name == "bbox":
        return all(
            _close(a, b, 0.0, tol.box_abs)
            for corner in ("min", "max")
            for a, b in zip(ref[corner], port[corner])
        )
    if name == "center_of_mass":
        limit = tol.box_abs + tol.com_rel * _diag(ref_shape)
        return all(_close(a, b, 0.0, limit) for a, b in zip(ref, port))
    return ref == port


def compare_shape(key: str, ref: dict, port: dict, tol: Tolerances, ignored: set):
    """Return (outcome, findings) for one shape."""
    findings = []
    outcome = "match"
    ref_err, port_err = ref.get("errors", {}), port.get("errors", {})
    fields = (set(ref) | set(port) | set(ref_err) | set(port_err)) - {
        "errors",
        "time",
    }
    for name in sorted(fields - ignored):
        if name in ref_err or name in port_err:
            r, p = ref_err.get(name), port_err.get(name)
            if r and p and r["type"] == p["type"]:
                continue  # both raise the same error, e.g. asking an empty shape
            if p and is_gap(p):
                kind = "refused"
            elif p:
                kind = "error"
            else:
                kind = "differs"  # the port answers where the reference raised
            findings.append(
                {
                    "shape": key,
                    "field": name,
                    "kind": kind,
                    "stock": _brief(r) if r else ref.get(name),
                    "fork": _brief(p) if p else port.get(name),
                }
            )
        elif name not in ref or name not in port:
            findings.append(
                {
                    "shape": key,
                    "field": name,
                    "kind": "differs",
                    "stock": ref.get(name),
                    "fork": port.get(name),
                }
            )
        elif not compare_field(name, ref[name], port[name], ref, tol):
            findings.append(
                {
                    "shape": key,
                    "field": name,
                    "kind": "differs",
                    "stock": ref[name],
                    "fork": port[name],
                }
            )
    for f in findings:
        if _RANK[f["kind"]] > _RANK[outcome]:
            outcome = f["kind"]
    return outcome, findings


def _brief(exc: dict) -> str:
    return f"{exc['type']}: {exc['message'][:200]}"


def compare_script(ref: dict | None, port: dict | None, tol: Tolerances, ignored: set) -> dict:
    """Return the comparison record for one script."""
    out: dict = {
        "stock_status": ref.get("status") if ref else None,
        "fork_status": port.get("status") if port else None,
        "stock_time": ref.get("exec_time") if ref else None,
        "fork_time": port.get("exec_time") if port else None,
        "uses_ocp": bool((ref or port or {}).get("uses_ocp")),
        "findings": [],
    }
    if port is None:  # the fork run was limited with run.py -k
        out["outcome"] = "skipped"
        out["reason"] = "not in the fork run"
        return out
    if ref is None:
        out["outcome"] = "no_reference"
        out["reason"] = "not in the stock run"
        return out
    if ref["status"] == "skipped" or port["status"] == "skipped":
        out["outcome"] = "skipped"
        out["reason"] = ref.get("reason") or port.get("reason")
        return out
    if ref["status"] != "ok":
        out["outcome"] = "no_reference"
        out["reason"] = f"stock {ref['status']}: " + _why(ref)
        return out
    if port["status"] != "ok":
        exc = port.get("exception")
        out["outcome"] = "refused" if is_gap(exc) else "error"
        out["reason"] = f"fork {port['status']}: " + _why(port)
        return out
    if out["stock_time"] and out["fork_time"] is not None and out["stock_time"] > 0:
        out["slowdown"] = round(out["fork_time"] / out["stock_time"], 2)

    ref_shapes, port_shapes = ref.get("shapes", {}), port.get("shapes", {})
    outcome = "match"
    for key in sorted(set(ref_shapes) | set(port_shapes)):
        if key not in port_shapes or key not in ref_shapes:
            out["findings"].append(
                {
                    "shape": key,
                    "field": "*",
                    "kind": "differs",
                    "stock": "present" if key in ref_shapes else "absent",
                    "fork": "present" if key in port_shapes else "absent",
                }
            )
            outcome = max(outcome, "differs", key=_RANK.get)
            continue
        shape_outcome, findings = compare_shape(
            key, ref_shapes[key], port_shapes[key], tol, ignored
        )
        out["findings"].extend(findings)
        outcome = max(outcome, shape_outcome, key=_RANK.get)
    out["outcome"] = outcome
    out["shapes"] = len(ref_shapes)
    if outcome != "match":
        first = out["findings"][0]
        out["reason"] = (
            f"{len(out['findings'])} finding(s); first: {first['shape']} "
            f"{first['field']} ({first['kind']})"
        )
    return out


def _why(rec: dict) -> str:
    if rec.get("exception"):
        return _brief(rec["exception"])
    if rec["status"] == "timeout":
        return f"after {rec.get('timeout')}s"
    if rec["status"] == "crash":
        return f"exit code {rec.get('returncode')}: {rec.get('stderr_tail', '')[-200:]}"
    return ""


def markdown_table(report: dict) -> str:
    lines = [
        "| Outcome | Scripts |",
        "|---|---:|",
    ]
    for outcome in OUTCOMES:
        lines.append(f"| {outcome} | {report['summary'].get(outcome, 0)} |")
    lines += [
        "",
        "| Script | Outcome | Stock s | Fork s | Reason |",
        "|---|---|---:|---:|---|",
    ]
    for path, rec in report["scripts"].items():
        st = "" if rec.get("stock_time") is None else f"{rec['stock_time']:.1f}"
        ft = "" if rec.get("fork_time") is None else f"{rec['fork_time']:.1f}"
        reason = (rec.get("reason") or "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{path}` | {rec['outcome']} | {st} | {ft} | {reason[:160]} |")
    return "\n".join(lines) + "\n"


def compare(stock: dict, fork: dict, tol: Tolerances, ignored: set) -> dict:
    scripts = {}
    for path in sorted(set(stock["scripts"]) | set(fork["scripts"])):
        scripts[path] = compare_script(
            stock["scripts"].get(path), fork["scripts"].get(path), tol, ignored
        )
    summary = {o: 0 for o in OUTCOMES}
    for rec in scripts.values():
        summary[rec["outcome"]] += 1
    slow = sorted(p for p, r in scripts.items() if r.get("slowdown", 0) > 10)
    return {
        "stock": stock["meta"],
        "fork": fork["meta"],
        "tolerances": tol.to_json(),
        "ignored_fields": sorted(ignored),
        "summary": summary,
        "slow_over_10x": slow,
        "scripts": scripts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("stock", help="run.py output for the reference build")
    parser.add_argument("fork", help="run.py output for the port")
    parser.add_argument("--out", help="write the JSON report here")
    parser.add_argument("--md", help="write the Markdown table here (default: print it)")
    parser.add_argument("--rel", type=float, default=1e-4, help="relative tolerance for volume, area, edge length")
    parser.add_argument("--abs", type=float, default=1e-7, help="absolute floor for those near zero")
    parser.add_argument("--box-abs", type=float, default=1e-3, help="absolute tolerance on box corners")
    parser.add_argument("--com-rel", type=float, default=1e-6, help="centre of mass: extra tolerance per unit of box diagonal")
    parser.add_argument(
        "--ignore",
        default="",
        help=f"comma-separated field groups to leave out: {', '.join(GROUPS)}",
    )
    parser.add_argument(
        "--fail-on",
        default="",
        help="comma-separated outcomes that make the exit status 1, e.g. differs,error",
    )
    args = parser.parse_args(argv)

    ignored: set[str] = set()
    for group in filter(None, args.ignore.split(",")):
        if group not in GROUPS:
            parser.error(f"unknown field group {group!r}")
        ignored.update(GROUPS[group])
    tol = Tolerances(args.rel, args.abs, args.box_abs, args.com_rel)

    stock = json.loads(Path(args.stock).read_text(encoding="utf-8"))
    fork = json.loads(Path(args.fork).read_text(encoding="utf-8"))
    report = compare(stock, fork, tol, ignored)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    table = markdown_table(report)
    if args.md:
        Path(args.md).write_text(table, encoding="utf-8")
    else:
        print(table)
    print(
        "summary: " + ", ".join(f"{k}={v}" for k, v in report["summary"].items()),
        file=sys.stderr,
    )
    fail_on = set(filter(None, args.fail_on.split(",")))
    return 1 if any(report["summary"].get(o) for o in fail_on) else 0


if __name__ == "__main__":
    sys.exit(main())
