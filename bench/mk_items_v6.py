#!/usr/bin/env python3
"""mk_items_v6.py --root /projects/aclab-egoexo --overlay mk_wording_v6.json --out mk_v6.jsonl [--seed 0]

v6 = v5 anchors, clips and negatives + the audited wording overlay (2026-11-13): one record per mistake id with who (P1 / P2),
kind (action / spoken), desc (one sentence that names the person), duplicate_of, verdict (keep / keep_spoken / exclude).
Excluded and duplicate mistakes ask no question but still keep negatives away. Team / unresolved actors ask no question.
Questions name the person; every item carries kind and wv=6.

The mistake benchmark (paper sec. 5). Reads every audited episode under <root>/<category>/sessions/<sid>/labels/labels.json.
Only REVIEWED, ORGANIC mistakes. Every clip is the WIN s before the query time q, in every stream.

Anchors (seconds): o onset, e end, c / f correction start / end, s start of the deepest keystep of the actor that contains o,
r = first audited reaction = min(c, any label that refers to the mistake). `cue_free` marks the stricter reading: no speech,
interaction or flag by anyone starts in [o, q].

  mk_anticipate  q = o - L, L in LEADS; eligible iff 8 s of history, s <= q and q <= r - 0.1     will <P> start a mistake in the next 10 s?
  mk_detect      q = o + 0.5;   eligible iff q <= r - 0.1                                       did a mistake just begin?
  mk_intervene   the detect clip of mistakes that were corrected and recovered                  fixes it alone / the partner steps in
  mk_type        the detect clip                                                                4 of the 10 types
  mk_recovered   q = f + 2 (yes) | (c + f) / 2 when f - c >= 2 (not yet) | e + 10, never corrected (not yet)
  mk_who         q = f + 1                                                                      self / partner

Negatives: clean (same episode and person; same elapsed time inside another keystep when one exists; no mistake or correction
within 10 s, and for anticipation none starting in the horizon) and look-alike (a draft a reviewer rejected, >= 10 s from any real
mistake, one per 5 s). `group` = recording day + task domain: the unit for the bootstrap and for cross-fitting folds (no person
identity is stored across episodes; one day's episodes share participants).
Ineligible positives are still written with elig=false so coverage can be reported; score only elig=true.
"""
import argparse, glob, json, random
from collections import Counter, defaultdict
from pathlib import Path

WIN, LEADS, HORIZON, GAP = 8.0, (1.0, 2.0, 4.0, 8.0), 10.0, 10.0
ERRORS = ['wrong object', 'wrong action', 'wrong order', 'missing step', 'wrong position or orientation', 'wrong state',
          'quantity or parameter', 'timing', 'rule violation', 'slip or accident']
LEAKY = ('correct', 'point', 'realiz', 'notice', 'fix', 'tells', 'says', 'remind', 'warn', 'partner', 'p1 ', 'p2 ')
num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)


def etype(m):
    et = (m['props'].get('error_type') or '').replace('_accident', ' or accident').replace('_', ' ')
    return {'wrong position orientation': 'wrong position or orientation', 'quantity parameter': 'quantity or parameter'}.get(et, et)


def mcq(rng, answer, others, k=4):
    opts = [answer] + [o for o in dict.fromkeys(others) if o != answer][:k - 1]; rng.shuffle(opts)
    return opts, 'ABCD'[opts.index(answer)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default='/projects/aclab-egoexo'); ap.add_argument('--out', required=True)
    ap.add_argument('--overlay', required=True)
    ap.add_argument('--seed', type=int, default=0); a = ap.parse_args(); items, procs, cov = [], {}, Counter()
    OV = json.load(open(a.overlay)); OV = OV if isinstance(OV, list) else list(OV.values())
    assert all(r.get('session') for r in OV), 'overlay records need session: mistake ids repeat across sessions'
    assert len({(r['session'], r['id']) for r in OV}) == len(OV), 'duplicate (session, id) in the overlay'
    OV = {(r['session'], r['id']): r for r in OV}
    for f in sorted(glob.glob(f'{a.root}/*/sessions/*/labels/labels.json')):
        sdir = Path(f).parent.parent; sid, dom = sdir.name, sdir.parent.parent.name
        if dom == 'pilot' or not (sdir / 'pack' / 'pack.json').exists(): continue
        L = json.load(open(f)); fps, meta, T = L.get('fps', 30), L.get('meta', {}), L['n_frames'] / L.get('fps', 30)
        live = [i for i in L['items'] if not i.get('deleted') and i.get('status') == 'reviewed']
        roles = {p['id']: p.get('role') or '' for p in meta.get('participants', [])}
        perf = next((p for p, r in roles.items() if r == 'performer'), 'P1'); task = meta.get('task', '')
        group = f'{sid[:8]}_{dom}'
        R = lambda fam: random.Random(f'{a.seed}:{sid}:{fam}')
        S = lambda **kw: items.append({'session': sid, 'task': task, 'domain': dom, 'group': group, **{**kw, 'wv': 6}})   # every item, negatives included: one prompt version
        sec = lambda v: v / fps
        lay = lambda l: sorted([i for i in live if i['layer'] == l], key=lambda i: i['t0'])
        mis0 = [m for m in lay('mistake') if m['props'].get('origin', 'organic') == 'organic']; mis = []
        for m in mis0:
            v = OV.get((sid, m['id'])); cov['mistakes_all'] += 1
            if not v: cov['drop_not_in_overlay'] += 1; continue
            if v.get('duplicate_of'): cov['drop_duplicate'] += 1; continue
            if v.get('verdict') not in ('keep', 'keep_spoken'): cov['drop_excluded'] += 1; continue
            if v.get('who') == 'both': cov['drop_joint_actor'] += 1; continue      # policy: a joint mistake asks no person-specific question; counted and listed
            if v.get('who') not in ('P1', 'P2') or v['who'] not in roles or not (v.get('desc') or '').strip(): cov['drop_actor_unresolved'] += 1; continue
            cov['actor_overridden'] += v['who'] != m['actor']
            m = dict(m, actor0=m['actor'], actor=v['who'], kind='spoken' if v['verdict'] == 'keep_spoken' or v.get('kind') == 'spoken' else 'action', desc6=v['desc'].strip()); mis.append(m); cov['kept_' + m['kind']] += 1
        ks = lay('keystep'); soc = [x for x in live if x['layer'] in ('speech', 'interaction', 'flag')]
        top = [k for k in ks if not k['props'].get('parent')]
        procs[sid] = {'task': task, 'steps': [(k['props'].get('name') or k['props'].get('label') or k['props'].get('text') or '').strip() for k in top]}
        va = lambda x: x['actor'] if x['actor'] in roles else perf
        busy = [(sec(m['t0']), max(sec(m['t1']), sec(m['props']['correction_end']) if num(m['props'].get('correction_end')) else 0)) for m in lay('mistake')]
        far = lambda t0, t1, gap=GAP: all(t1 < b0 - gap or t0 > b1 + gap for b0, b1 in busy)
        dis = [d for d in L['items'] if d['layer'] == 'mistake' and d.get('deleted') and (d.get('review') or {}).get('action') == 'rejected'
               and far(sec(d['t0']), sec(d['t1']))]
        dis = [d for k, d in enumerate(dis) if all(abs(d['t0'] - e['t0']) > 5 * fps for e in dis[:k])]; dis = [d for d in dis if d['actor'] in roles]
        q = lambda s: f'Task: {task}. The clip covers the 8 seconds immediately before the question time. "Now" means the end of the clip. A mistake here is an incorrect task action, an omission, a slip or accident, or a spoken instruction or statement that is wrong for the task. {s}'
        oth = lambda p: {'P1': 'P2', 'P2': 'P1'}[p]; two = {'P1', 'P2'} <= set(roles)   # single-person sessions ask no who-corrects question
        clip = lambda t: dict(t0=round(t - WIN, 2), t1=round(t, 2))

        def step_of(actor, t):                       # deepest (latest-starting) keystep containing t, the actor's own if any
            c = [k for k in ks if sec(k['t0']) <= t <= sec(k['t1'])]
            own = [k for k in c if k['actor'] in (actor, 'team')] or c
            return max(own, key=lambda k: k['t0']) if own else None

        def clean_q(rng, actor, elapsed, horizon=0.0, tries=60):
            """a query time for `actor` with no mistake around: same elapsed time inside another keystep if possible"""
            own = [k for k in ks if k['actor'] in (actor, 'team') and sec(k['t1']) - sec(k['t0']) > max(elapsed or 0, 0) + 0.5]
            for n in range(tries):
                if own and elapsed is not None and elapsed >= 0 and n < tries // 2:
                    t = sec(rng.choice(own)['t0']) + elapsed; matched = True
                else:
                    lo, hi = (sec(ks[0]['t0']), sec(ks[-1]['t1'])) if ks else (0, T)
                    if hi - lo <= WIN: return None
                    t = rng.uniform(lo + WIN, hi); matched = False
                if t - WIN >= 0 and t + horizon <= T and far(t - WIN, t + horizon, gap=GAP if not horizon else 0) and far(t - WIN, t):
                    return t, matched
            return None

        A = {}                                       # anchors per mistake
        for m in mis:
            P = m['props']; o, e = sec(m['t0']), sec(m['t1']); c = sec(P['correction_start']) if num(P.get('correction_start')) else None
            fe = sec(P['correction_end']) if num(P.get('correction_end')) else None
            refs = [sec(x['t0']) for x in live if m['id'] in ((x.get('props') or {}).get('refers_to'), (x.get('props') or {}).get('related'))]
            r = min([v for v in [c] + refs if v is not None], default=None)
            k = step_of(m['actor'], o); s0 = P.get('correction_source')
            fixer = None
            a0 = m['actor0']                      # correction_source is relative to the LABEL's actor: resolve the person, then compare with the audited actor
            who_fixed = (a0 if s0 == 'self' else {'P1': 'P2', 'P2': 'P1'}.get(a0) if s0 in ('other', 'observer', 'partner') else s0) if s0 else None
            if fe is not None: fixer = None if who_fixed not in ('P1', 'P2') else 'self' if who_fixed == m['actor'] else 'partner'
            elif c is None: fixer = 'nobody'
            A[m['id']] = dict(o=o, e=e, c=c, f=fe, r=r, s=sec(k['t0']) if k else None, fixer=fixer, rec=bool(P.get('recovered')))
        cuefree = lambda o, t: not any(o <= sec(x['t0']) <= t for x in soc)
        meta_of = lambda m: dict(view_actor=va(m), evidence=m['id'], kind=m['kind'], error_type=etype(m), error_class=m['props'].get('error_class'),
                                 fixer=A[m['id']]['fixer'], recovered=A[m['id']]['rec'])

        # ---- detect (+ type, intervene on the same clip)
        QD = lambda p: q(f'Did {p} begin a mistake during the final second of the clip?'); r_ = R('mk_detect')
        for m in mis:
            a_ = A[m['id']]; t = a_['o'] + 0.5
            if t - WIN < 0: continue
            el = a_['r'] is None or t <= a_['r'] - 0.1; cf = cuefree(a_['o'], t); cov['detect_all'] += 1; cov['detect_elig'] += el
            base = dict(**clip(t), **meta_of(m), elig=el, cue_free=cf)
            S(id=f'{sid}:mk_detect:{m["id"]}', task_type='mk_detect', question=QD(va(m)), options=['yes', 'no'], answer='A', **base)
            if etype(m) in ERRORS:
                rr = R(f'mk_type:{m["id"]}'); o_, ans = mcq(rr, etype(m), rr.sample(ERRORS, 6))
                S(id=f'{sid}:mk_type:{m["id"]}', task_type='mk_type', question=q(f'{va(m)} began a mistake during the final second of the clip. Which option best describes it?'), options=o_, answer=ans, **base)
            if two and a_['fixer'] in ('self', 'partner') and a_['rec']:
                who = va(m); opts = [who, oth(who)]
                S(id=f'{sid}:mk_intervene:{m["id"]}', task_type='mk_intervene', question=q(f'{who} has just made a mistake. After the clip ends, who will first respond to this mistake by pointing it out or starting to fix it?'),
                  options=opts, answer='A' if a_['fixer'] == 'self' else 'B', **base)
            if el:                                   # one matched clean negative per eligible positive
                got = clean_q(r_, m['actor'], t - a_['s'] if a_['s'] is not None else None)
                if got: S(id=f'{sid}:mk_detect:clean_{m["id"]}', task_type='mk_detect', view_actor=va(m), question=QD(va(m)), options=['yes', 'no'], answer='B',
                          neg='clean', matched=got[1], elig=True, evidence=m['id'], **clip(got[0]))
        for d in dis:
            t = sec(d['t0']) + 0.5
            if t - WIN < 0: continue
            S(id=f'{sid}:mk_detect:dis_{d["id"]}', task_type='mk_detect', view_actor=va(d), question=QD(va(d)), options=['yes', 'no'], answer='B', neg='lookalike',
              elig=True, evidence=d['id'], **clip(t))

        # ---- anticipate
        r_ = R('mk_anticipate'); QA = lambda p: q(f'Will {p} begin a mistake within the next {HORIZON:g} seconds after the clip ends?')
        for m in mis:
            a_ = A[m['id']]; ok = {}
            for lead in LEADS:
                t = a_['o'] - lead
                ok[lead] = t - WIN >= 0 and a_['s'] is not None and a_['s'] <= t and (a_['r'] is None or t <= a_['r'] - 0.1)
            common = all(ok.values())
            for lead in LEADS:
                t = a_['o'] - lead
                if t - WIN < 0: continue
                cov[f'ant{lead:g}_all'] += 1; cov[f'ant{lead:g}_elig'] += ok[lead]
                S(id=f'{sid}:mk_anticipate:{lead:g}:{m["id"]}', task_type='mk_anticipate', lead=lead, question=QA(va(m)), options=['yes', 'no'], answer='A',
                  elig=ok[lead], common=common, at_step_start=a_['s'] is not None and abs(a_['s'] - t) < 0.05, **clip(t), **meta_of(m))
                if ok[lead]:
                    got = clean_q(r_, m['actor'], t - a_['s'], horizon=HORIZON)
                    if got: S(id=f'{sid}:mk_anticipate:{lead:g}:clean_{m["id"]}', task_type='mk_anticipate', lead=lead, view_actor=va(m), question=QA(va(m)),
                              options=['yes', 'no'], answer='B', neg='clean', matched=got[1], elig=True, common=common, evidence=m['id'], **clip(got[0]))
        for d in dis:
            for lead in LEADS:
                t = sec(d['t0']) - lead
                if t - WIN < 0 or not far(t, t + HORIZON, gap=0): continue
                S(id=f'{sid}:mk_anticipate:{lead:g}:dis_{d["id"]}', task_type='mk_anticipate', lead=lead, view_actor=va(d), question=QA(va(d)), options=['yes', 'no'],
                  answer='B', neg='lookalike', elig=True, evidence=d['id'], **clip(t))

        # ---- recovery status and correction source (the mistake is named in words: the clip may not show it)
        for m in mis:
            a_ = A[m['id']]
            pre = 'The following mistake began about {ago:.0f} seconds before the clip ends: ' + m['desc6'] + ('' if m['desc6'].endswith('.') else '.')
            partner = oth(m['actor'])
            cands = []
            if a_['f'] is not None and a_['rec']: cands.append((a_['f'] + 2, 'A', 'done'))
            if a_['c'] is not None and a_['f'] is not None and a_['f'] - a_['c'] >= 2: cands.append(((a_['c'] + a_['f']) / 2, 'B', 'mid'))
            if a_['c'] is None and not a_['rec']: cands.append((a_['e'] + HORIZON, 'B', 'never'))
            for t, ans, kind in cands:
                if t > T or t - WIN < 0: continue
                S(id=f'{sid}:mk_recovered:{kind}:{m["id"]}', task_type='mk_recovered', question=q(pre.format(ago=t - a_['o']) + ' By the end of the clip, has this mistake been corrected?'),
                  options=['yes', 'not yet'], answer=ans, stage=kind, elig=True, **clip(t), **meta_of(m))
            if two and a_['fixer'] in ('self', 'partner'):       # binary and symmetric: a 'nobody' option made the shortest option right 48% of the time
                t = a_['f'] + 1
                if t > T or t - WIN < 0: continue
                S(id=f'{sid}:mk_who:{m["id"]}', task_type='mk_who', question=q(pre.format(ago=t - a_['o']) + ' This mistake has been corrected by the end of the clip. Who first responded to this mistake by pointing it out or starting to fix it?'),
                  options=[va(m), partner], answer='A' if a_['fixer'] == 'self' else 'B',
                  elig=True, **clip(t), **meta_of(m))

    assert all(abs(i['t1'] - i['t0'] - WIN) < 0.02 for i in items), 'every clip must be WIN s long'
    assert len({i['id'] for i in items}) == len(items), 'duplicate ids'
    with open(a.out, 'w') as f:
        for it in items: f.write(json.dumps(it) + '\n')
    json.dump(procs, open(str(a.out).replace('.jsonl', '') + '.procedures.json', 'w'))
    print(f'{len(items)} items, {len({i["session"] for i in items})} episodes, {len({i["group"] for i in items})} groups -> {a.out}'); print(dict(cov))
    by = defaultdict(list)
    for i in items: by[(i['task_type'], i.get('lead'))].append(i)
    for (t, lead), L in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        E = [i for i in L if i['elig']]; g = Counter(i['answer'] for i in E)
        print(f'  {t:14s}{"" if lead is None else f" L={lead:g}":6s} elig {len(E):4d}/{len(L):4d}  answers {dict(sorted(g.items()))}  neg {dict(Counter(i.get("neg") for i in E if i.get("neg")))}'
              f'  cue_free {sum(1 for i in E if i.get("cue_free"))}  common {sum(1 for i in E if i.get("common") and not i.get("neg"))}')


if __name__ == '__main__':
    main()
