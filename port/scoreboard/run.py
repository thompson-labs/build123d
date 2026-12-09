"""Run build123d's example and doc scripts in one environment and record the shapes.

Usage::

    python port/scoreboard/run.py --python /path/to/env/bin/python --out stock.json

The interpreter given with ``--python`` must have build123d installed; this
script itself needs only the standard library and may run under any Python
3.11+. Each model script runs in its own subprocess, in a fresh copy of the
directory tree it comes from (so files it writes never touch the checkout),
under a timeout. ``harness.py`` does the measuring inside that subprocess.

The output is one JSON file: ``meta`` (the environment) and ``scripts``, one
record per script keyed by its path relative to the repository root.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import IGNORE_DIRS, TIMEOUTS, Script, discover  # noqa: E402

REPO = HERE.parent.parent
HARNESS = HERE / "harness.py"
FORMAT_VERSION = 1


def _git_rev(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _probe(python: str) -> dict:
    """What the target interpreter has installed."""
    code = (
        "import json, platform, sys, importlib.metadata as m\n"
        "import build123d\n"
        "def v(n):\n"
        "    try: return m.version(n)\n"
        "    except m.PackageNotFoundError: return None\n"
        "print(json.dumps({'python': platform.python_version(),"
        " 'build123d': getattr(build123d, '__version__', None),"
        " 'build123d_path': build123d.__file__,"
        " 'kernel_modules': sorted(k for k in ('OCP', 'solidcore_py', 'solidcore')"
        " if k in sys.modules),"
        " 'packages': {n: v(n) for n in ('build123d', 'cadquery-ocp-novtk',"
        " 'cadquery-ocp', 'solidcore_py', 'solidcore-py')}}))\n"
    )
    got = subprocess.run(
        [python, "-c", code], capture_output=True, text=True, check=False
    )
    if got.returncode != 0:
        raise SystemExit(f"{python} cannot import build123d:\n{got.stderr}")
    return json.loads(got.stdout.strip().splitlines()[-1])


def _sandbox(script: Script, base: Path) -> Path:
    """A private copy of the tree the script lives in; returns the script's copy."""
    root = script.path.split("/", 1)[0]
    shutil.copytree(
        REPO / root,
        base / root,
        ignore=shutil.ignore_patterns(*IGNORE_DIRS),
        symlinks=True,
    )
    return base / script.path


def run_one(python: str, script: Script, timeout: float) -> dict:
    """Run one script in a subprocess and return its record."""
    if script.skip:
        return {"status": "skipped", "reason": script.skip, "uses_ocp": script.uses_ocp}
    with tempfile.TemporaryDirectory(prefix="b3d_scoreboard_") as tmp:
        tmp_path = Path(tmp)
        copy = _sandbox(script, tmp_path)
        out = tmp_path / "result.json"
        env = dict(os.environ)
        env.update(
            PYTHONIOENCODING="utf-8",
            PYTHONDONTWRITEBYTECODE="1",
            MPLBACKEND="Agg",
        )
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [python, str(HARNESS), str(copy), str(out)],
                cwd=copy.parent,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "timeout": timeout,
                "wall_time": round(time.perf_counter() - start, 3),
                "stderr_tail": _tail(exc.stderr),
                "uses_ocp": script.uses_ocp,
            }
        wall = round(time.perf_counter() - start, 3)
        if not out.exists():
            # The interpreter died without writing: a crash in native code,
            # an out-of-memory kill, or the harness itself failing.
            return {
                "status": "crash",
                "returncode": proc.returncode,
                "wall_time": wall,
                "stdout_tail": _tail(proc.stdout),
                "stderr_tail": _tail(proc.stderr),
                "uses_ocp": script.uses_ocp,
            }
        record = json.loads(out.read_text(encoding="utf-8"))
    record.pop("script", None)
    record["wall_time"] = wall
    record["uses_ocp"] = script.uses_ocp
    return record


def _tail(text, n: int = 2000) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return text[-n:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--python", required=True, help="interpreter of the env to measure")
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument("--label", default=None, help="name for this side (default: from --out)")
    parser.add_argument("-j", "--jobs", type=int, default=2, help="scripts run at once (default 2)")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per script (default 300)")
    parser.add_argument(
        "-k",
        "--only",
        action="append",
        default=[],
        metavar="GLOB",
        help="run only scripts whose path matches (repeatable), e.g. 'examples/tea_cup*'",
    )
    parser.add_argument("--list", action="store_true", help="list the scripts and exit")
    args = parser.parse_args(argv)

    scripts = discover(REPO)
    if args.only:
        scripts = [s for s in scripts if any(fnmatch.fnmatch(s.path, g) for g in args.only)]
    if args.list:
        for s in scripts:
            flag = f"SKIP  {s.skip}" if s.skip else ("uses OCP" if s.uses_ocp else "")
            print(f"{s.path:60s} {flag}")
        runnable = sum(1 for s in scripts if not s.skip)
        print(f"\n{len(scripts)} scripts, {runnable} runnable, {len(scripts) - runnable} skipped")
        return 0

    meta = {
        "format": FORMAT_VERSION,
        "label": args.label or Path(args.out).stem,
        "python_exe": args.python,
        "env": _probe(args.python),
        "host": platform.platform(),
        "repo_rev": _git_rev(REPO),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "timeout": args.timeout,
    }
    print(
        f"[{meta['label']}] build123d {meta['env']['build123d']} "
        f"kernel={','.join(meta['env']['kernel_modules']) or 'unknown'} "
        f"scripts={len(scripts)} jobs={args.jobs}",
        file=sys.stderr,
    )

    results: dict[str, dict] = {}
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {
            pool.submit(run_one, args.python, s, TIMEOUTS.get(s.path, args.timeout)): s
            for s in scripts
        }
        for n, fut in enumerate(as_completed(futures), 1):
            s = futures[fut]
            rec = fut.result()
            results[s.path] = rec
            detail = ""
            if rec.get("exception"):
                detail = f" {rec['exception']['type']}: {rec['exception']['message'][:80]}"
            print(
                f"[{n:3d}/{len(scripts)}] {rec['status']:9s} "
                f"{rec.get('wall_time', 0):7.1f}s {s.path}{detail}",
                file=sys.stderr,
            )
    meta["wall_time"] = round(time.perf_counter() - start, 3)

    report = {"meta": meta, "scripts": dict(sorted(results.items()))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    counts: dict[str, int] = {}
    for rec in results.values():
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    print(f"[{meta['label']}] {counts} in {meta['wall_time']:.0f}s -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
