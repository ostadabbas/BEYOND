#!/usr/bin/env python3
"""sensor_baseline.py mk_v5.jsonl --data <root with packs/> --out answers/ [--cache sensor_v5.npz] [--folds 5]

The sensor-only control of the mistake benchmark: no video, no audio waveform, no text. For every eligible yes/no item, the 8 s of
100 Hz pack signals before the query time, for the person asked about ("self") and the other person ("partner"):
  emg    wrist band muscle envelope (max over the person's bands)        imu_w  band motion (accelerometer, gravity removed)
  head   head rotation speed (glasses gyro)                               gaze   yaw, pitch, speed, valid
  hands  left/right hand tracked, wrist speed, wrist distance             voice  microphone level, voice activity
Causal scaling: each channel is centred and scaled with the median / MAD of the SAME episode from its start up to the query time.
Features per channel: mean, std, mean of the last 1 s, last 1 s minus first 1 s, max. Missing channels are zeros plus a flag.
Model: L2 logistic regression, class-balanced, trained by grouped cross-fitting (item['group'] = recording day x domain), one model
per task (anticipation pools the four leads, with the lead as a feature). Every item is scored by a model that never saw its group.
Writes one answers file per channel set (cond = 'sensors', and 'sensors:<set>' / 'sensors-<set>' for only / leave-one-out).
"""
import argparse, json, re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

R, WIN = 100, 8.0
SETS = {'emg': ['semg'], 'imu_w': ['acc_dev'], 'head': ['gyro'], 'gaze': ['gazeyaw', 'gazepitch', 'gazespeed', 'gaze'],
        'hands': ['handL', 'handR', 'wristspeedL', 'wristspeedR', 'wristdistL', 'wristdistR'], 'voice': ['mic_db', 'speaker']}
CH = [c for s in SETS.values() for c in s]


@lru_cache(maxsize=8)
def load(pack):
    sj = json.load(open(Path(pack) / 'signals.json')); raw = np.fromfile(Path(pack) / 'signals.f32', '<f4'); out = defaultdict(list)
    owner = {}                                           # wristband id -> the participant who wore it (label file meta; packs do not store it)
    try:
        lab = json.load(open(Path(pack).parent.parent / 'labels' / Path(pack).name / 'labels.json'))
        for p in lab.get('meta', {}).get('participants', []):
            for k in ('band_left', 'band_right'):
                if p.get(k): owner[str(p[k])] = p['id']
    except Exception: pass
    for s in sj['signals']:
        who = s.get('actor') or s.get('participant') or owner.get(str(s.get('band')))
        base = next((c for c in sorted(CH, key=len, reverse=True) if s['name'] == c or s['name'].startswith(c + '_')), None)
        if base and who: out[(who, base)].append(np.nan_to_num(raw[s['offset']:s['offset'] + s['n']].astype(np.float32)))
    return {k: np.max(np.stack([x[:min(map(len, v))] for x in v]), 0) for k, v in out.items()}


def feats(pack, it, other):
    S = load(str(pack)); i1 = int(it['t1'] * R); i0 = max(0, i1 - int(WIN * R)); f = []
    for who in (it['view_actor'], other):
        for c in CH:
            x = S.get((who, c))
            if x is None or i1 > len(x) or i1 - i0 < 2 * R: f += [0.0] * 5 + [1.0]; continue
            h = x[:i1]; med = np.median(h); mad = np.median(np.abs(h - med)) * 1.4826 + 1e-6; w = np.clip((x[i0:i1] - med) / mad, -10, 10)
            f += [w.mean(), w.std(), w[-R:].mean(), w[-R:].mean() - w[:R].mean(), w.max(), 0.0]
    return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items'); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default='sensor_v5.npz'); ap.add_argument('--folds', type=int, default=5); a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    I = [i for i in map(json.loads, open(a.items)) if i.get('elig', True) and i['task_type'] in ('mk_anticipate', 'mk_detect', 'mk_intervene', 'mk_recovered')]
    if Path(a.cache).exists(): X = np.load(a.cache)['X']
    else:
        X = []
        for k, it in enumerate(sorted(I, key=lambda i: i['session'])):
            pass
        order = sorted(range(len(I)), key=lambda k: I[k]['session']); X = np.zeros((len(I), 2 * len(CH) * 6), np.float32)
        for n, k in enumerate(order):
            it = I[k]; pack = Path(a.data) / 'packs' / it['session']; pk = json.load(open(pack / 'pack.json'))
            ppl = [p['id'] if isinstance(p, dict) else p for p in pk.get('participants', [])] or ['P1', 'P2']
            other = next((p for p in ppl if p != it['view_actor']), 'P2' if it['view_actor'] == 'P1' else 'P1')
            X[k] = feats(pack, it, other)
            if n % 500 == 0: print(n, len(I), flush=True)
        np.savez_compressed(a.cache, X=X, ids=np.array([i['id'] for i in I]))
    col = {}                                             # column indices per channel set
    for s, cs in SETS.items(): col[s] = [w * len(CH) * 6 + CH.index(c) * 6 + j for w in (0, 1) for c in cs for j in range(6)]
    conds = {'sensors': sum(col.values(), [])}
    for s in SETS: conds[f'sensors:{s}'] = col[s]; conds[f'sensors-{s}'] = [c for t, v in col.items() if t != s for c in v]
    y = np.array([i['answer'] == 'A' for i in I]); g = np.array([i['group'] for i in I]); task = np.array([i['task_type'] for i in I])
    lead = np.array([[i.get('lead', 0) or 0] for i in I], np.float32); Path(a.out).mkdir(parents=True, exist_ok=True)
    for cond, cols in conds.items():
        pred = {}
        for t in sorted(set(task)):
            m = np.where(task == t)[0]; Xt = np.hstack([X[m][:, cols], lead[m]])
            for tr, te in GroupKFold(a.folds).split(Xt, y[m], g[m]):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000)).fit(Xt[tr], y[m][tr])
                p = clf.predict_proba(Xt[te])[:, 1]
                for k, pk_ in zip(m[te], p): pred[I[k]['id']] = float(pk_)
        with open(Path(a.out) / f'sensorLR_{re.sub("[^a-z_]", "_", cond)}_{"only" if ":" in cond else "loo" if "-" in cond else "all"}.jsonl', 'w') as f:
            for i in I: f.write(json.dumps({'id': i['id'], 'model': 'sensor-LR', 'cond': cond, 'pred': 'A' if pred[i['id']] >= 0.5 else 'B', 'p': [round(pred[i['id']], 4)]}) + '\n')
        print(cond, 'done', flush=True)


if __name__ == '__main__':
    main()
