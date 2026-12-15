"""Run models in a warm interpreter, restarting on crash or timeout."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parent


def worker(queue, record):
    import build123d as b
    print(b.__file__, b.__version__, flush=True)
    for name in queue:
        path = ROOT / 'models' / (name + '.py')
        record.write_text(json.dumps([name, time.time()]))
        try:
            scope = {'__name__': '__main__'}
            exec(compile(path.read_text(), str(path), 'exec'), scope)
            part = scope['result']
            data = dict(valid=bool(part.is_valid), volume=float(part.volume),
                        area=float(part.area), faces=len(part.faces()), solids=len(part.solids()))
            if not all(math.isfinite(v) for v in data.values()):
                raise ValueError('non-finite measurement')
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            traceback.print_exc()
            data = dict(error=type(exc).__name__ + ': ' + str(exc))
        print(name, data, flush=True)
        with record.with_suffix('.jsonl').open('a') as f:
            print(json.dumps([name, data]), file=f)


def run(out, names):
    todo = names or sorted(p.stem for p in (ROOT / 'models').glob('*.py'))
    results = {}
    while todo:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'active'
            log = marker.with_suffix('.jsonl')
            start = time.time()
            with subprocess.Popen([sys.executable, __file__, '--worker', str(marker), *todo]) as proc:
                timeout = False
                while proc.poll() is None:
                    if time.time() - (marker.stat().st_mtime if marker.exists() else start) > 60:
                        timeout = True
                        proc.kill()
                        break
                    time.sleep(.2)
            if log.exists():
                results.update(map(json.loads, log.read_text().splitlines()))
            if not marker.exists():
                raise RuntimeError('worker failed at startup')
            name, _ = json.loads(marker.read_text())
            if name not in results:
                results[name] = dict(error='timeout' if timeout else f'crash {proc.returncode}')
            todo = [n for n in todo if n not in results]
            Path(out).write_text(json.dumps(results, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    if sys.argv[1] == '--worker':
        worker(sys.argv[3:], Path(sys.argv[2]))
    else:
        run(sys.argv[1], sys.argv[2:])
