#!/usr/bin/env python3
"""omnisense_head.py mk_v5.jsonl --data <root with packs/> --feats feats/qwen3omni_all+audio --out answers_head/ [--tag omni]

OmniSense, light variant: a small fusion transformer over
  (1) the FROZEN backbone's answer-position state for the clip (run.py --feats: the model has seen the frames, and the audio if
      the condition has it, and the question), and
  (2) raw sensor windows, one small 1D-conv encoder per sensor group, for the person asked about and the partner:
      emg (band muscle envelope), imu_w (band motion), head (glasses gyro), gaze (yaw, pitch, speed, valid),
      hands (tracked, wrist speed, wrist distance), voice (mic level, voice activity).
Sensor windows are the 8 s before the query time at 25 Hz, scaled causally (median / MAD of the same episode up to the query).
Training drops whole inputs at random (modality dropout), so ONE model is evaluated with any subset: that is the ablation.
Grouped cross-fitting (item['group']), `--seeds` models per fold averaged. One model for the four yes/no tasks (task and lead are
inputs). Fixed recipe, no tuning on test folds. Writes answers per input mask: cond = 'video+sensors', 'video', 'sensors',
'video+sensors-<group>' (leave one out), 'video+<group>' (add one).
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import sensor_baseline as SB

GROUPS = list(SB.SETS); TASKS = ['mk_anticipate', 'mk_detect', 'mk_intervene', 'mk_recovered', 'mk_who']; T_OUT = 200


def sensor_windows(I, data, cache):
    if Path(cache).exists(): return np.load(cache)['X']
    C = len(SB.CH); X = np.zeros((len(I), 2 * C, T_OUT), np.float32)
    for k in sorted(range(len(I)), key=lambda k: I[k]['session']):
        it = I[k]; pack = Path(data) / 'packs' / it['session']; pk = json.load(open(pack / 'pack.json')); S = SB.load(str(pack))
        ppl = [p['id'] if isinstance(p, dict) else p for p in pk.get('participants', [])] or ['P1', 'P2']
        other = next((p for p in ppl if p != it['view_actor']), 'P2' if it['view_actor'] == 'P1' else 'P1')
        i1 = int(it['t1'] * SB.R); i0 = i1 - int(SB.WIN * SB.R)
        for w, who in enumerate((it['view_actor'], other)):
            for c, ch in enumerate(SB.CH):
                x = S.get((who, ch))
                if x is None or i1 > len(x) or i0 < 0: continue
                h = x[:i1]; med = np.median(h); mad = np.median(np.abs(h - med)) * 1.4826 + 1e-6
                X[k, w * C + c] = np.clip((x[i0:i1] - med) / mad, -10, 10).reshape(T_OUT, -1).mean(1) / 3
    np.savez_compressed(cache, X=X); return X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items'); ap.add_argument('--data', required=True); ap.add_argument('--feats', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--tag', default='omni'); ap.add_argument('--cache', default='sensor_win_v5.npz')
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--d', type=int, default=192); ap.add_argument('--pdrop', type=float, default=0.3); a = ap.parse_args()
    import torch, torch.nn as nn
    from sklearn.model_selection import GroupKFold
    I = [i for i in map(json.loads, open(a.items)) if i.get('elig', True) and i['task_type'] in TASKS]
    fp = lambda i: Path(a.feats) / (hashlib.md5(i['id'].encode()).hexdigest() + '.npy')
    miss = [i for i in I if not fp(i).exists()]
    if miss: print(f'{len(miss)} of {len(I)} items have no backbone feature: dropped (e.g. {miss[0]["id"]})'); I = [i for i in I if fp(i).exists()]
    Xs_all = sensor_windows([i for i in map(json.loads, open(a.items)) if i.get('elig', True) and i['task_type'] in TASKS], a.data, a.cache)
    ids_all = [i['id'] for i in map(json.loads, open(a.items)) if i.get('elig', True) and i['task_type'] in TASKS]; pos = {x: k for k, x in enumerate(ids_all)}
    Xs = torch.tensor(Xs_all[[pos[i['id']] for i in I]]); H = torch.tensor(np.stack([np.load(fp(i)).astype(np.float32) for i in I]))
    y = torch.tensor([float(i['answer'] == 'A') for i in I]); task = torch.tensor([TASKS.index(i['task_type']) for i in I])
    lead = torch.tensor([float(i.get('lead') or 0) / 8 for i in I]); g = np.array([i['group'] for i in I]); C = len(SB.CH)
    gi = {s: [w * C + SB.CH.index(c) for w in (0, 1) for c in cs] for s, cs in SB.SETS.items()}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; M = ['video'] + GROUPS

    class Net(nn.Module):
        def __init__(s, dh, d=a.d):
            super().__init__()
            s.v = nn.Sequential(nn.LayerNorm(dh), nn.Dropout(0.5), nn.Linear(dh, d))
            s.enc = nn.ModuleDict({k: nn.Sequential(nn.Conv1d(len(v), 64, 5, 2, 2), nn.GELU(), nn.Conv1d(64, d, 5, 2, 2), nn.GELU(), nn.AdaptiveAvgPool1d(4)) for k, v in gi.items()})
            s.mod = nn.Parameter(torch.zeros(len(M), d)); s.absent = nn.Parameter(torch.zeros(len(M), d)); s.task = nn.Embedding(len(TASKS), d)
            s.lead = nn.Linear(1, d); nn.init.normal_(s.mod, std=.02); nn.init.normal_(s.absent, std=.02)
            s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.2, batch_first=True, norm_first=True), 2); s.out = nn.Linear(d, 1)

        def forward(s, h, x, t, ld, keep):               # keep: [B, len(M)] bool
            toks = [s.task(t)[:, None] + s.lead(ld[:, None])[:, None]]
            for m, name in enumerate(M):
                z = s.v(h)[:, None] if name == 'video' else s.enc[name](x[:, gi[name]]).transpose(1, 2)
                z = torch.where(keep[:, m, None, None], z + s.mod[m], s.absent[m].expand_as(z)); toks.append(z)
            return s.out(s.tr(torch.cat(toks, 1))[:, 0]).squeeze(-1)

    def mask(n, on):
        k = torch.zeros(n, len(M), dtype=torch.bool); k[:, [M.index(m) for m in on]] = True; return k
    EVAL = {'video+sensors': M, 'video': ['video'], 'sensors': GROUPS}
    for s_ in GROUPS: EVAL[f'video+sensors-{s_}'] = [m for m in M if m != s_]; EVAL[f'video+{s_}'] = ['video', s_]
    P = {c: np.zeros(len(I)) for c in EVAL}
    for f, (tr, te) in enumerate(GroupKFold(a.folds).split(np.zeros(len(I)), y.numpy(), g)):
        tr, te = torch.tensor(tr), torch.tensor(te)
        w = torch.ones(len(I))                               # balance classes inside each task
        for t in range(len(TASKS)):
            for c in (0., 1.):
                m = (task[tr] == t) & (y[tr] == c)
                if m.any(): w[tr[m]] = 0.5 * (task[tr] == t).sum() / m.sum()
        for seed in range(a.seeds):
            torch.manual_seed(1000 * f + seed); net = Net(H.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
            steps = a.epochs * (len(tr) // 64 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps); net.train()
            for ep in range(a.epochs):
                for b in tr[torch.randperm(len(tr))].split(64):
                    keep = torch.rand(len(b), len(M)) > a.pdrop; keep[keep.sum(1) == 0, 0] = True
                    lo = net(H[b].to(dev), Xs[b].to(dev), task[b].to(dev), lead[b].to(dev), keep.to(dev))
                    loss = (nn.functional.binary_cross_entropy_with_logits(lo, y[b].to(dev), reduction='none') * w[b].to(dev)).mean()
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            net.eval()
            with torch.no_grad():
                for c, on in EVAL.items():
                    p = torch.cat([torch.sigmoid(net(H[b].to(dev), Xs[b].to(dev), task[b].to(dev), lead[b].to(dev), mask(len(b), on).to(dev))).cpu() for b in te.split(256)])
                    P[c][te.numpy()] += p.numpy() / a.seeds
        print(f'fold {f}: train {len(tr)} test {len(te)} groups {len(set(g[te.numpy()]))}  last loss {loss.item():.3f}', flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for c, p in P.items():
        with open(Path(a.out) / f'head_{a.tag}_{c.replace("+", "_").replace("-", "_minus_")}.jsonl', 'w') as fo:
            for i, pi in zip(I, p): fo.write(json.dumps({'id': i['id'], 'model': f'Omni-Beyond-head[{a.tag}]', 'cond': c, 'pred': 'A' if pi >= 0.5 else 'B', 'p': [round(float(pi), 4)]}) + '\n')
    print('wrote', len(P), 'conditions for', len(I), 'items')


if __name__ == '__main__':
    main()
