"""Compare two scoreboard runs: the port against the stock (reference) build.

Usage::

    python port/scoreboard/compare.py stock.json fork.json --out report.json --md report.md

Each script gets one outcome:

``match``
    every shape the reference made, the port made too, and every measurement
    agrees within tolerance
``differs_valid``
    as ``match``, except for differences that ``accepted.toml`` lists for the
    script as reviewed differences of representation (see ``load_accepted``)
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

When several apply, the first in the order error, differs, refused,
differs_valid, match wins: a wrong answer outranks an honest refusal.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

GAP_ERROR = "KernelGapError"
OUTCOMES = (
    "match",
    "differs_valid",
    "differs",
    "refused",
    "error",
    "no_reference",
    "skipped",
)
_RANK = {"match": 0, "differs_valid": 1, "refused": 2, "differs": 3, "error": 4}

#: The reviewed list of accepted differences, read by default.
ACCEPTED = Path(__file__).resolve().parent / "accepted.toml"

#: Fields an ``accepted.toml`` entry may name. Everything else (volume, area,
#: box, centre of mass, validity, emptiness, solid and shell counts, missing
#: shapes, errors) must always agree.
ACCEPTABLE_FIELDS = ("counts", "face_types", "edge_types", "edge_length")

#: Counts that must agree even when ``counts`` is accepted.
STRICT_COUNTS = ("solids", "shells")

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


class AcceptedError(ValueError):
    """``accepted.toml`` is malformed."""


def load_accepted(path: Path | str) -> dict[str, dict]:
    """Read and validate an accepted-differences file.

    The file has one table per script, keyed by the script's path as the
    scoreboard names it::

        ["docs/how_to/faq.py"]
        fields = ["counts", "edge_types"]
        reason = "the kernel stores no seam edge on a periodic face, ..."

    ``fields`` lists the measurements that may differ, for every shape the
    script makes, and is a non-empty subset of :data:`ACCEPTABLE_FIELDS`;
    ``reason`` says why the difference is one of representation only, in a
    form a reviewer can check. No other keys are allowed. Raises
    :class:`AcceptedError` on any deviation.
    """
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise AcceptedError(f"{path}: {exc}") from exc
    entries: dict[str, dict] = {}
    for script, entry in data.items():
        where = f"{path}: [{script!r}]"
        if not script.endswith(".py") or script.startswith("/") or "\\" in script:
            raise AcceptedError(f"{where}: not a script path relative to the checkout")
        if not isinstance(entry, dict):
            raise AcceptedError(f"{where}: must be a table")
        unknown = set(entry) - {"fields", "reason"}
        if unknown:
            raise AcceptedError(f"{where}: unknown key(s) {sorted(unknown)}")
        fields = entry.get("fields")
        if (
            not isinstance(fields, list)
            or not fields
            or not all(isinstance(f, str) for f in fields)
        ):
            raise AcceptedError(f"{where}: 'fields' must be a non-empty list of names")
        bad = [f for f in fields if f not in ACCEPTABLE_FIELDS]
        if bad:
            raise AcceptedError(
                f"{where}: field(s) {bad} may not be accepted; "
                f"only {', '.join(ACCEPTABLE_FIELDS)}"
            )
        if len(set(fields)) != len(fields):
            raise AcceptedError(f"{where}: 'fields' repeats a name")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise AcceptedError(f"{where}: 'reason' must be a non-empty string")
        entries[script] = {"fields": list(fields), "reason": " ".join(reason.split())}
    return entries


def _acceptable(finding: dict, fields: list[str]) -> bool:
    """True when ``finding`` is a plain difference in a field listed in ``fields``."""
    if finding["kind"] != "differs" or finding["field"] not in fields:
        return False
    if finding["field"] == "counts":
        ref, port = finding["stock"], finding["fork"]
        if not isinstance(ref, dict) or not isinstance(port, dict):
            return False  # one side raised
        return all(ref.get(k, 0) == port.get(k, 0) for k in STRICT_COUNTS)
    return True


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


def compare_script(
    ref: dict | None,
    port: dict | None,
    tol: Tolerances,
    ignored: set,
    accepted: dict | None = None,
) -> dict:
    """Return the comparison record for one script.

    ``accepted`` is the script's entry from ``accepted.toml``, if it has one.
    """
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
    if accepted:
        used = set()
        for f in out["findings"]:
            if _acceptable(f, accepted["fields"]):
                f["kind"] = "differs_valid"
                used.add(f["field"])
        outcome = max(
            ["match", *(f["kind"] for f in out["findings"])], key=_RANK.get
        )
        out["accepted"] = {
            "fields": accepted["fields"],
            "reason": accepted["reason"],
            "unused": [f for f in accepted["fields"] if f not in used],
        }
    out["outcome"] = outcome
    out["shapes"] = len(ref_shapes)
    if outcome == "differs_valid":
        out["reason"] = (
            f"accepted ({', '.join(accepted['fields'])}): {accepted['reason']}"
        )
    elif outcome != "match":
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


def table_reason(rec: dict) -> str:
    """A script's reason for a Markdown cell.

    The reason of an accepted difference is shown whole, so the table can be
    reviewed on its own; others are cut to 160 characters.
    """
    reason = (rec.get("reason") or "").replace("|", "\\|").replace("\n", " ")
    return reason if rec.get("outcome") == "differs_valid" else reason[:160]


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
        lines.append(f"| `{path}` | {rec['outcome']} | {st} | {ft} | {table_reason(rec)} |")
    return "\n".join(lines) + "\n"


def compare(
    stock: dict,
    fork: dict,
    tol: Tolerances,
    ignored: set,
    accepted: dict[str, dict] | None = None,
) -> dict:
    """Compare two runs. ``accepted`` comes from :func:`load_accepted`.

    Raises :class:`AcceptedError` when ``accepted`` names a script neither
    run knows, so a misspelt or stale entry cannot go unnoticed.
    """
    accepted = accepted or {}
    paths = set(stock["scripts"]) | set(fork["scripts"])
    unknown = sorted(set(accepted) - paths)
    if unknown:
        raise AcceptedError(f"accepted differences for unknown script(s): {unknown}")
    scripts = {}
    for path in sorted(paths):
        scripts[path] = compare_script(
            stock["scripts"].get(path),
            fork["scripts"].get(path),
            tol,
            ignored,
            accepted.get(path),
        )
    summary = {o: 0 for o in OUTCOMES}
    for rec in scripts.values():
        summary[rec["outcome"]] += 1
    slow = sorted(p for p, r in scripts.items() if r.get("slowdown", 0) > 10)
    # Entries that accepted nothing in a script that was compared: the
    # difference has gone (or turned into an error), so the entry should be
    # narrowed or removed.
    unused = {
        p: r["accepted"]["unused"]
        for p, r in scripts.items()
        if r.get("accepted", {}).get("unused")
    }
    return {
        "stock": stock["meta"],
        "fork": fork["meta"],
        "tolerances": tol.to_json(),
        "ignored_fields": sorted(ignored),
        "summary": summary,
        "slow_over_10x": slow,
        "accepted_unused": unused,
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
        "--accepted",
        default=str(ACCEPTED),
        help="reviewed accepted differences (default: %(default)s); 'none' for none",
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
    accepted = {}
    if args.accepted != "none" and (
        args.accepted != str(ACCEPTED) or ACCEPTED.exists()
    ):
        try:
            accepted = load_accepted(args.accepted)
        except (OSError, AcceptedError) as exc:
            parser.error(str(exc))
    try:
        report = compare(stock, fork, tol, ignored, accepted)
    except AcceptedError as exc:
        parser.error(str(exc))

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
    for path, fields in report["accepted_unused"].items():
        print(
            f"note: accepted.toml entry for {path} accepts nothing in {fields}",
            file=sys.stderr,
        )
    fail_on = set(filter(None, args.fail_on.split(",")))
    return 1 if any(report["summary"].get(o) for o in fail_on) else 0


if __name__ == "__main__":
    sys.exit(main())
