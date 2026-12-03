"""semg_tokens.py: wrist sEMG as native tokens for a VLM (variant C).

A small 1D-conv encoder reads the wristband rows of the clip (the asked person's band: SNC envelope + band motion; the other band:
the same, zeros if absent), 256 samples resampled from the 100 Hz pack rows, robust-normalized per session, and emits NTOK tokens in
the language model's embedding space. The prompt carries NTOK placeholder tokens (PH); a forward hook on the input-embedding layer
replaces their embeddings with the encoder output. Trained jointly with LoRA (lora_train.py); saved as <adapter>/semg_encoder.pt.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

NTOK, T_IN, C_IN = 16, 256, 4
PH = '<|box_start|>'                       # an existing special token the benchmark prompts never use


@lru_cache(maxsize=64)
def _rows(pack):
    sj = json.load(open(Path(pack) / 'signals.json')); raw = np.fromfile(Path(pack) / 'signals.f32', '<f4')
    out = {}
    for s in sj['signals']:
        if s['name'].startswith(('semg_', 'acc_dev_')):
            v = raw[s['offset']:s['offset'] + s['n']].astype(np.float32); q = v[v > 0] if (v > 0).any() else v
            med = np.median(q); mad = np.median(np.abs(q - med)) + 1e-6; out[s['name']] = np.clip((v - med) / mad, -5, 20) / 5
    return out


def band_of(pack, sid, actor):
    """which band the asked person wears (labels meta), else None"""
    lab = Path(pack).parent.parent / 'labels' / sid / 'labels.json'
    try: meta = json.load(open(lab)).get('meta', {})
    except (OSError, ValueError): return None
    for p in meta.get('participants', []):
        if p['id'] == actor: return p.get('band_right') or p.get('band_left') or None
    return None


def semg_input(pack, it):
    R = _rows(str(pack)); bands = sorted({k.split('_', 1)[1] if k.startswith('semg_') else k.split('_', 2)[2] for k in R})
    mine = band_of(pack, it['session'], it['view_actor']); other = [b for b in bands if b != mine]
    order = [mine] + other[:1] if mine in bands else (bands + [None])[:2]
    t = np.linspace(it['t0'], it['t1'], T_IN); idx = np.clip((t * 100).astype(int), 0, None)
    X = np.zeros((C_IN, T_IN), np.float32)
    for k, b in enumerate(order[:2]):
        if b is None: continue
        for j, pre in enumerate(('semg_', 'acc_dev_')):
            v = R.get(pre + b)
            if v is not None: X[2 * k + j] = v[np.clip(idx, 0, len(v) - 1)]
    return X


def make_encoder(hidden):
    import torch.nn as nn
    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(C_IN, 64, 7, padding=3), nn.GELU(), nn.Conv1d(64, 128, 5, stride=2, padding=2), nn.GELU(),
                                      nn.Conv1d(128, 256, 5, stride=2, padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(NTOK))
            self.proj = nn.Sequential(nn.Linear(256, hidden), nn.LayerNorm(hidden))
        def forward(self, x):                      # x [B, C, T] -> [B, NTOK, hidden]
            return self.proj(self.conv(x).transpose(1, 2))
    return Enc()


class Injector:
    """forward hook on the input-embedding layer: rows at placeholder positions <- encoder tokens of the current item"""
    def __init__(self, model, tok, encoder):
        self.enc, self.feat = encoder, None; self.pid = tok.convert_tokens_to_ids(PH)
        self.h = model.get_input_embeddings().register_forward_hook(self._hook)
    def set(self, x):                              # x: np/tensor [C, T] for the current item (batch 1)
        import torch
        p = next(self.enc.parameters()); self.feat = self.enc(torch.as_tensor(x, device=p.device, dtype=p.dtype)[None])[0]
    def _hook(self, mod, inp, out):
        ids = inp[0]
        if self.feat is None or ids.shape[-1] == 1: return out
        m = ids == self.pid
        if not m.any(): return out
        out = out.clone(); out[m] = self.feat[:int(m.sum())].to(out.dtype)
        return out


# ------------------------------------------------------------------ all-sensor tokens (OmniSense): condition '...+sensetok[-group[-group]]'
SENSE, TRAIN_DROP, MASK = False, 0.0, ()


def configure(cond, train_drop=0.0):
    """Switch this module to the all-sensor encoder when the condition carries 'sensetok'. '...+sensetok-emg-gaze' zeroes those sensor
    groups at evaluation (the ablation); train_drop zeroes each group at random during training (modality dropout)."""
    global SENSE, NTOK, C_IN, T_IN, TRAIN_DROP, MASK
    part = next((x for x in cond.split('+') if x.startswith('sensetok')), None)
    if part is None: return
    import sensor_baseline as SB
    SENSE, NTOK, C_IN, T_IN, TRAIN_DROP, MASK = True, 24, 2 * len(SB.CH), 256, train_drop, tuple(part.split('-')[1:])
    assert all(m in SB.SETS for m in MASK), f'unknown sensor group in {part}'


def prefix(it):
    if SENSE: return (f"Body sensors of {it['view_actor']} and of the other person over the clip (wrist muscle activity and wrist motion, "
                      f"head rotation, gaze, hand tracking, voice activity): {PH * NTOK}\n")
    return f"Wrist muscle signal (sEMG) of {it['view_actor']}: {PH * NTOK}\n"


CACHE = None


def load_cache(path):
    """bundle mode: sense_input() arrays precomputed from the packs (no mask, no dropout), keyed by item id"""
    global CACHE
    z = np.load(path); CACHE = (z['X'], {str(i): k for k, i in enumerate(z['ids'])})


def sense_input(pack, it):
    if CACHE is not None:                                 # same array as below, then the same per-group zeroing
        import random
        import sensor_baseline as SB
        X = CACHE[0][CACHE[1][it['id']]].astype(np.float32).copy(); C = len(SB.CH)
        off = set(MASK) | ({g for g in SB.SETS if random.random() < TRAIN_DROP} if TRAIN_DROP else set())
        for g in off:
            for w in (0, 1):
                for ch in SB.SETS[g]: X[w * C + SB.CH.index(ch)] = 0
        return X
    return _sense_input_pack(pack, it)


def _sense_input_pack(pack, it):
    """[2 x channels, T_IN]: the WIN s before the query for the person asked about, then the other person; causal scaling."""
    import random
    import sensor_baseline as SB
    S = SB.load(str(pack)); C = len(SB.CH); X = np.zeros((2 * C, T_IN), np.float32)
    ppl = sorted({k[0] for k in S}); other = next((p for p in ppl if p != it['view_actor']), None)
    i1 = int(it['t1'] * SB.R); i0 = max(0, int(it['t0'] * SB.R)); idx = np.linspace(i0, max(i0, i1 - 1), T_IN).astype(int)
    off = set(MASK) | ({g for g in SB.SETS if random.random() < TRAIN_DROP} if TRAIN_DROP else set())
    for w, who in enumerate((it['view_actor'], other)):
        for g, chs in SB.SETS.items():
            if g in off: continue
            for ch in chs:
                x = S.get((who, ch))
                if x is None or i1 > len(x) or i1 - i0 < SB.R: continue
                h = x[:i1]; med = np.median(h); mad = np.median(np.abs(h - med)) * 1.4826 + 1e-6
                X[w * C + SB.CH.index(ch)] = np.clip((x[idx] - med) / mad, -10, 10) / 3
    return X
