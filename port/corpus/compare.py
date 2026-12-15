"""Compare one or more fork runs against a complete stock reference."""
import json
from collections import Counter
from math import isclose
from pathlib import Path
import sys


def classify(ref, got):
    if 'error' in got:
        return got['error'].split(':')[0]
    if not got['valid'] or got['solids'] != ref['solids']:
        return 'invalid' if not got['valid'] else 'solid count'
    differences = [key for key in ('volume', 'area')
                   if not isclose(ref[key], got[key], rel_tol=1e-4, abs_tol=1e-7)]
    if got['faces'] != ref['faces']:
        differences.append('faces')
    return '+'.join(differences) or 'pass'


if __name__ == '__main__':
    ref, *runs = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
    for name, part in ref.items():
        if not (part.get('valid') and part['solids'] and part['volume'] > 0 and part['area'] > 0):
            raise ValueError((name, part))
    if not runs or any(run.keys() != ref.keys() for run in runs):
        raise ValueError('expected identical model names')
    counts = [Counter() for run in runs]
    for name in sorted(ref):
        row = [classify(ref[name], run[name]) for run in runs]
        if set(row) != {'pass'}:
            print(name, *row, sep='\t')
        for count, status in zip(counts, row):
            count[status] += 1
    for count in counts:
        print(count)
