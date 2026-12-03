#!/usr/bin/env python3
"""mk_probe_v5.py --root /projects/aclab-egoexo --items mk_v5.jsonl --out mk_v5_probe.jsonl

VALIDITY PROBES for the mistake benchmark (not benchmark tasks): does the answer become readable once more of the mistake, or the
human reaction itself, is inside the clip? Same 8 s clips, same negatives as mk_detect, ONE question for every probe:
  "Is a mistake, slip or accident happening, or has one just happened?"
  pr_delay   q = o + d, d in 0.5, 1, 2, 4 s, only while q <= c - 0.1 (still before the audited correction starts)
  pr_hind    q = c + 3 s: three seconds INTO the correction (hindsight; onset inside the clip, i.e. c - o <= 4.5 s)
  negatives  the clean and look-alike clips of mk_detect, asked the probe question
If models (and people) stay at chance even in pr_hind, the problem is the labels or the input, not foresight.
"""
import argparse, glob, json
from pathlib import Path
num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
ap = argparse.ArgumentParser(); ap.add_argument('--root', default='/projects/aclab-egoexo'); ap.add_argument('--items', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); base = {i['id']: i for i in map(json.loads, open(a.items))}; out = []; Q = 'Is a mistake, slip or accident happening, or has one just happened?'
det = {i['evidence']: i for i in base.values() if i['task_type'] == 'mk_detect' and not i.get('neg')}
for f in sorted(glob.glob(f'{a.root}/*/sessions/*/labels/labels.json')):
    L = json.load(open(f)); fps = L.get('fps', 30); T = L['n_frames'] / fps
    for m in L['items']:
        if m.get('deleted') or m['layer'] != 'mistake' or m['id'] not in det: continue
        d0 = det[m['id']]; P = m['props']; o = m['t0'] / fps; c = P['correction_start'] / fps if num(P.get('correction_start')) else None
        mk = lambda kind, q, **kw: out.append({**{k: d0[k] for k in ('session', 'task', 'domain', 'group', 'view_actor', 'evidence', 'error_type', 'fixer')},
                                              'id': f'{d0["session"]}:{kind}:{m["id"]}', 'task_type': kind.split(':')[0], 't0': round(q - 8, 2), 't1': round(q, 2),
                                              'question': d0['question'].split('The clip ends NOW.')[0] + 'The clip ends NOW. ' + Q, 'options': ['yes', 'no'], 'answer': 'A', 'elig': True, **kw})
        for d in (0.5, 1.0, 2.0, 4.0):
            q = o + d
            if q - 8 >= 0 and q <= T and (c is None or q <= c - 0.1): mk(f'pr_delay:{d:g}', q, delay=d)
        if c is not None and 0 <= c - o <= 4.5 and c + 3 <= T and c + 3 - 8 >= 0: mk('pr_hind', c + 3, delay=round(c + 3 - o, 2))
for i in base.values():
    if i['task_type'] == 'mk_detect' and i.get('neg') and i['elig']:
        out.append({**i, 'id': i['id'].replace(':mk_detect:', ':pr_neg:'), 'task_type': 'pr_neg', 'question': i['question'].split('The clip ends NOW.')[0] + 'The clip ends NOW. ' + Q})
open(a.out, 'w').write(''.join(json.dumps(i) + '\n' for i in out))
from collections import Counter
print(len(out), Counter((i['task_type'], i.get('delay') if i['task_type'] == 'pr_delay' else i.get('neg')) for i in out))
