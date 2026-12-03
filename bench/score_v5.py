#!/usr/bin/env python3
"""score_v5.py mk_v5.jsonl answers/*.jsonl [--json out.json] [--boot 2000]

Scores the frozen mistake benchmark (mk_items_v5.py). Only elig=true items count. Unparsed answers count as wrong.
  mk_anticipate (per lead, and on the common-event cohort), mk_detect:
      BA = (TPR + TNR) / 2 with TNR = mean of clean and look-alike specificity (each also printed)
  mk_intervene: BA over self / partner; nuisance = share of self-fixed mistakes where the model says the partner steps in
  mk_recovered: BA (yes / not yet);  mk_type, mk_who: accuracy
95% intervals: bootstrap over `group` (recording day x domain), all questions of a group stay together.
No-model rows (always-A, always-B, majority) are printed per task so every score has its floor next to it.
"""
import json, sys, random
from collections import defaultdict

args = sys.argv[1:]; OUT = None; NB = 2000; MINROWS = 100
if '--min-rows' in args: k = args.index('--min-rows'); MINROWS = int(args[k + 1]); del args[k:k + 2]   # hosted 1,000-question samples have about 60 questions in the smallest tasks
if '--json' in args: k = args.index('--json'); OUT = args[k + 1]; del args[k:k + 2]
if '--boot' in args: k = args.index('--boot'); NB = int(args[k + 1]); del args[k:k + 2]
items = {i['id']: i for i in map(json.loads, open(args[0])) if i.get('elig', True)}
ans = defaultdict(dict); sc = defaultdict(dict); rawp = defaultdict(dict)


def rows(f):
    """answer lines; a line cut off by a killed job is skipped and counted"""
    bad = 0
    for l in open(f):
        try: yield json.loads(l)
        except ValueError: bad += 1
    if bad: print(f'{f}: {bad} unreadable line(s) skipped', file=sys.stderr)


for f in args[1:]:
    for a in rows(f):
        if a['id'] in items:
            ans[(a['model'], a['cond'])][a['id']] = a['pred']; rawp[(a['model'], a['cond'])][a['id']] = a
# Which score is trustworthy for threshold-free metrics, per model x input:
#   token  the probability of the option letters at the answer token (local models; hosted models that return logprobs)
#   stated the probability the model wrote, ONLY if it agrees with its own letter in >= 95% of answers (several models
#          write their confidence in the chosen answer instead of P(A): those get no threshold-free score)
src = {}
for key, R in rawp.items():
    R = list(R.values()); tok = [a for a in R if a.get('p_lp') or (a.get('p') and a.get('pv') not in (2, 3))]
    st = [a for a in R if a.get('pv') == 2 and a.get('p') and a.get('pred') in ('A', 'B')]
    cf = [a for a in R if a.get('pv') == 3 and a.get('p')]              # confidence-in-own-answer prompt: P(A) is derived from the letter, valid by construction
    if len(cf) >= 0.9 * len(R):
        src[key] = 'confidence'; sc[key] = {a['id']: a['p'][0] for a in cf}
    elif len(tok) >= 0.9 * len(R):
        src[key] = 'token'; sc[key] = {a['id']: (a.get('p_lp') or a['p'])[0] for a in tok}
    elif st and len(st) >= 0.9 * len(R) and sum((a['pred'] == 'B') == (a['p'][0] > 0.5) and a['p'][0] != 0.5 for a in st) / len(st) < 0.05:
        src[key] = 'stated'; sc[key] = {a['id']: a['p'][0] for a in st}
    else: src[key] = None
mean = lambda x: sum(x) / len(x) if x else float('nan')


def ba_yesno(rows):
    """rows: (item, pred). positives answer A."""
    pos = [p == 'A' for i, p in rows if i['answer'] == 'A']
    cl = [p == 'B' for i, p in rows if i.get('neg') == 'clean']; la = [p == 'B' for i, p in rows if i.get('neg') == 'lookalike']
    tn = [mean(x) for x in (cl, la) if x]
    if not pos or not tn: return None
    return dict(score=(mean(pos) + mean(tn)) / 2, tpr=mean(pos), tnr_clean=mean(cl) if cl else None, tnr_look=mean(la) if la else None)


def ba_two(rows):
    a = [p == 'A' for i, p in rows if i['answer'] == 'A']; b = [p == 'B' for i, p in rows if i['answer'] == 'B']
    if not a or not b: return None
    return dict(score=(mean(a) + mean(b)) / 2, tpr=mean(a), tnr=mean(b), nuisance=1 - mean(a))


def auc(pos, neg):
    if not pos or not neg: return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); r = {}; i = 0       # rank-sum with ties
    R = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]: j += 1
        R += sum(1 for k in range(i, j) if allv[k][1]) * ((i + j + 1) / 2); i = j
    return (R - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auroc(T, S):
    """threshold-free: AUROC of p(A); for yes/no tasks the mean of AUROC against clean and against look-alike negatives"""
    pos = [S[i['id']] for i in T if i['answer'] == 'A' and i['id'] in S]
    strata = [[S[i['id']] for i in T if i['answer'] == 'B' and i.get('neg') == n and i['id'] in S] for n in ('clean', 'lookalike', None)]
    v = [auc(pos, n) for n in strata if n]; v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def ba_xfit(T, S, fn):
    """BA at a threshold chosen on the OTHER groups (leave one group out), so a model that never says yes can still be read"""
    R = [i for i in T if i['id'] in S]; groups = sorted({i['group'] for i in R}); rows = []
    cand = sorted({S[i['id']] for i in R}); cand = [cand[int(k * (len(cand) - 1) / 60)] for k in range(61)] if len(cand) > 61 else cand
    for g in groups:
        tr = [i for i in R if i['group'] != g]; best = max(cand, key=lambda t: (fn([(i, 'A' if S[i['id']] >= t else 'B') for i in tr]) or {'score': 0})['score'])
        rows += [(i, 'A' if S[i['id']] >= best else 'B') for i in R if i['group'] == g]
    return fn(rows)


def acc(rows):
    return dict(score=mean([p == i['answer'] for i, p in rows])) if rows else None


TASKS = [(f'anticipate_{L:g}s', lambda i, L=L: i['task_type'] == 'mk_anticipate' and i['lead'] == L, ba_yesno) for L in (8, 4, 2, 1)]
TASKS += [(f'anticipate_common_{L:g}s', lambda i, L=L: i['task_type'] == 'mk_anticipate' and i['lead'] == L and (i.get('common') or i.get('neg') == 'lookalike'), ba_yesno) for L in (8, 4, 2, 1)]
TASKS += [('detect', lambda i: i['task_type'] == 'mk_detect', ba_yesno),
          ('detect_cuefree', lambda i: i['task_type'] == 'mk_detect' and (i.get('cue_free') or i.get('neg')), ba_yesno),
          ('intervene', lambda i: i['task_type'] == 'mk_intervene', ba_two),
          ('recovered', lambda i: i['task_type'] == 'mk_recovered', ba_two),
          ('source', lambda i: i['task_type'] == 'mk_who', ba_two), ('type', lambda i: i['task_type'] == 'mk_type', acc)]


def boot(rows, fn, rng):
    by = defaultdict(list)
    for r in rows: by[r[0]['group']].append(r)
    G = list(by); out = []
    for _ in range(NB):
        s = fn([r for g in (rng.choice(G) for _ in G) for r in by[g]])
        if s: out.append(s['score'])
    out.sort()
    return (out[int(.025 * len(out))], out[int(.975 * len(out)) - 1]) if out else (float('nan'),) * 2


res = {}
for name, sel, fn in TASKS:
    T = [i for i in items.values() if sel(i)]
    if not T: continue
    n_pos = sum(1 for i in T if i['answer'] == 'A' and not i.get('neg')); print(f'\n== {name}  n={len(T)}  events={len({i["evidence"] for i in T if not i.get("neg")})}  groups={len({i["group"] for i in T})}')
    floors = {'always A': lambda i: 'A', 'always B': lambda i: 'B'}
    for nm, f in floors.items():
        s = fn([(i, f(i)) for i in T]); print(f'  {nm:34s} {s["score"]:6.1%}')
    for (model, cond), A in sorted(ans.items()):
        rows = [(i, A[i['id']]) for i in T if i['id'] in A]
        sub = len(rows) < 0.98 * len(T)                  # a seeded stratified subset (expensive hosted models) is scored and marked
        if len(rows) < MINROWS:
            if rows: print(f'  {model + " / " + cond:34s} incomplete {len(rows)}/{len(T)}')
            continue
        s = fn(rows)
        if not s: continue
        lo, hi = boot(rows, fn, random.Random(0)); bad = sum(1 for i, p in rows if not p)
        extra = '  '.join(f'{k}={v:.1%}' for k, v in s.items() if k != 'score' and v is not None)
        print(f'  {model + " / " + cond:34s} {s["score"]:6.1%}  [{lo:5.1%}, {hi:5.1%}]  {extra}  unparsed={bad}{f"  SUBSET {len(rows)}/{len(T)}" if sub else ""}')
        S = sc.get((model, cond), {}); au = bx = aulo = auhi = None
        if fn is not acc and sum(1 for i in T if i['id'] in S) >= 0.9 * len(rows):
            au = auroc(T, S); b_ = ba_xfit(T, S, fn); bx = b_['score'] if b_ else None
            byg = defaultdict(list)                         # grouped bootstrap of the AUROC (same unit as for BA)
            for i in T:
                if i['id'] in S: byg[i['group']].append(i)
            G = list(byg); rb = random.Random(1); bs = sorted(v for v in (auroc([i for g in (rb.choice(G) for _ in G) for i in byg[g]], S) for _ in range(min(NB, 1000))) if v is not None)
            aulo, auhi = (bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]) if bs else (None, None)
            print(f'  {"":34s}        AUROC={au:.3f}  BA at cross-fitted threshold={bx:.1%}' if au is not None and bx is not None else '')
        res.setdefault(f'{model}|{cond}', {})[name] = dict(**s, lo=lo, hi=hi, n=len(rows), n_all=len(T), unparsed=bad, auroc=au, auroc_lo=aulo, auroc_hi=auhi, ba_xfit=bx, score_source=src.get((model, cond)))
if OUT: json.dump(res, open(OUT, 'w'), indent=1)
