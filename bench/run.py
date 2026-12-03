#!/usr/bin/env python3
"""run.py items.jsonl --model qwen3vl|qwen3omni --cond ego|exo|all|none|all+audio|all+audio+sig --out answers.jsonl

Inputs per condition (all cut from the session's mosaic on the common clock, FPS frames/s, at most MAXF frames):
  none          question only (text baseline: catches questions answerable without watching)
  sig           the sensor-trace plot only, no video (does the model read sEMG / motion?)
  ego           the actor's own head camera
  exo           exo camera A (skipped for glasses-only sessions)
  all           the whole mosaic (both head cameras + 3 exo cameras, or the 2 head cameras), downscaled
  +audio        both headset microphones mixed, 16 kHz            (omni only)
  +sig          the sensor traces of the clip drawn UNDER every frame with a moving cursor (voice activity, wrist sEMG and
                band motion, and for the person asked about: head motion, wrist speed, eye movement speed); no model takes these natively
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np

FPS, MAXF, SIDE = 2, 16, 640
OMNI_MAXF, OMNI_SIDE = 8, 448      # only for 32 GB GPUs: the omni model's encoders need far more memory per frame.
                                   # On an 80+ GB GPU run it with --maxf 16 --side 640 so every model sees the same input.
SETTINGS = (MAXF, SIDE)
INJ = None                                 # semg_tokens.Injector when the condition carries sEMG tokens
tokc = lambda c: 'semgtok' in c or 'sensetok' in c          # the condition carries sensor tokens
FEATS = None                               # --feats DIR: forward-pass mode (constrained answer + option probabilities + frozen feature per item)
MODELS = {'qwen3vl': 'Qwen/Qwen3-VL-8B-Instruct', 'qwen3vl32': 'Qwen/Qwen3-VL-32B-Instruct',
          'qwen3omni': 'Qwen/Qwen3-Omni-30B-A3B-Instruct',
          'internvl35': 'OpenGVLab/InternVL3_5-8B-HF', 'llavaov': 'llava-hf/llava-onevision-qwen2-7b-ov-hf'}
BUNDLE = None                               # --bundle DIR: read frames / audio from the clip bundle (build_bundle.py) instead of the packs
GENERIC = False                             # non-Qwen families: frames go in as a plain video (list of frames), no Qwen video metadata


# ------------------------------------------------------------------ inputs
def pack_meta(data, sid):
    """(pack path, layout dict with 'tiles'): the pack itself, or in bundle mode the bundle's tile layout of that session"""
    pack = Path(data) / 'packs' / sid
    if BUNDLE: return pack, json.load(open(Path(BUNDLE) / 'tiles' / f'{sid}.json'))
    return pack, json.load(open(pack / 'pack.json'))


def frames_bundle(pack, pk, tile_id, t0, t1, MAXF=MAXF, SIDE=SIDE):
    """Same frame times, crop and resize rule as frames(), read from the 8 s clip file (clip time = t - t0). The clip is the mosaic
    re-encoded at 1280 px and 15 fps, so a frame can be up to 1/15 s later than the 30 fps original and tiles are scaled."""
    import av
    from PIL import Image
    n = int(min(MAXF, max(2, round((t1 - t0) * FPS)))); n += n % 2
    want = list(np.linspace(0, t1 - t0, n, endpoint=False) + (t1 - t0) / (2 * n))
    T = None if tile_id == 'all' else next(t for t in pk['tiles'] if t['id'] == tile_id)
    c = av.open(str(Path(BUNDLE) / 'clips' / Path(pack).name / f'{t0:.2f}_{t1:.2f}.mp4')); st = c.streams.video[0]; out, k, last = [], 0, None

    def keep(fr):
        im = fr.to_ndarray(format='rgb24')
        if T:
            sc = im.shape[1] / pk['width']; im = im[int(T['y'] * sc):int((T['y'] + T['h']) * sc), int(T['x'] * sc):int((T['x'] + T['w']) * sc)]
        h, w = im.shape[:2]; s = (SIDE * (1.4 if T is None else 1)) / max(h, w)
        out.append(np.asarray(Image.fromarray(im).resize((int(w * s) // 32 * 32, int(h * s) // 32 * 32))))
    for fr in c.decode(st):
        ts = float(fr.pts * st.time_base); last = fr
        while k < len(want) and ts >= want[k] - 1e-3:
            keep(fr); k += 1
        if k >= len(want): break
    while k < len(want) and last is not None: keep(last); k += 1
    c.close()
    return np.stack(out)


def audio_bundle(pack, t0, t1):
    """the clip's mixed headset audio (already each mic at peak 0.5, averaged): mp3 -> 16 kHz mono float32, exactly (t1 - t0) s"""
    import av
    f = Path(BUNDLE) / 'clips' / Path(pack).name / f'{t0:.2f}_{t1:.2f}.mp3'; n = int(round((t1 - t0) * 16000))
    if not f.exists(): return np.zeros(n, np.float32)
    c = av.open(str(f)); rs = av.AudioResampler(format='flt', layout='mono', rate=16000); xs = []
    for fr in c.decode(audio=0):
        for o in rs.resample(fr): xs.append(o.to_ndarray().reshape(-1))
    for o in rs.resample(None): xs.append(o.to_ndarray().reshape(-1))
    c.close(); x = np.concatenate(xs).astype(np.float32) if xs else np.zeros(n, np.float32)
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros(n - len(x), np.float32)])


def frames(pack, pk, tile_id, t0, t1, MAXF=MAXF, SIDE=SIDE):
    if BUNDLE: return frames_bundle(pack, pk, tile_id, t0, t1, MAXF, SIDE)
    import av
    from PIL import Image
    n = int(min(MAXF, max(2, round((t1 - t0) * FPS))))
    n += n % 2                                            # Qwen video needs an even number of frames
    want = list(np.linspace(t0, t1, n, endpoint=False) + (t1 - t0) / (2 * n))
    T = None if tile_id == 'all' else next(t for t in pk['tiles'] if t['id'] == tile_id)
    c = av.open(str(pack / pk['mosaic'])); st = c.streams.video[0]
    out, k = [], 0

    def keep(fr):
        im = fr.to_ndarray(format='rgb24')
        if T: im = im[T['y']:T['y'] + T['h'], T['x']:T['x'] + T['w']]
        h, w = im.shape[:2]; s = (SIDE * (1.4 if T is None else 1)) / max(h, w)
        out.append(np.asarray(Image.fromarray(im).resize((int(w * s) // 32 * 32, int(h * s) // 32 * 32))))
    if t1 - t0 > 30:                                      # long sparse clip: one seek per frame
        for w0 in want:
            c.seek(int(max(0, w0 - 0.6) / st.time_base), stream=st)
            for fr in c.decode(st):
                if float(fr.pts * st.time_base) >= w0: keep(fr); break
        c.close()
        while len(out) < n: out.append(out[-1])
        return np.stack(out)
    c.seek(int(max(0, t0 - 1) / st.time_base), stream=st)
    for fr in c.decode(st):
        ts = float(fr.pts * st.time_base)
        while k < len(want) and ts >= want[k]:
            keep(fr); k += 1
        if k >= len(want): break
    c.close()
    while len(out) < n: out.append(out[-1])
    return np.stack(out)


def video_frames(path, MAXF=MAXF, SIDE=SIDE):
    """general-QA replay items (general_qa.py): MAXF frames spread uniformly over a whole video file"""
    import av
    from PIL import Image
    c = av.open(path); st = c.streams.video[0]; dur = float(st.duration * st.time_base) if st.duration else float(c.duration / 1e6)
    n = MAXF - MAXF % 2; want = list((np.arange(n) + 0.5) * dur / n); out = []
    for w0 in want:
        c.seek(int(max(0, w0 - 0.6) / st.time_base), stream=st)
        for fr in c.decode(st):
            if float(fr.pts * st.time_base) >= w0 - 1e-3:
                im = fr.to_ndarray(format='rgb24'); h, w = im.shape[:2]; s = SIDE / max(h, w)
                out.append(np.asarray(Image.fromarray(im).resize((max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32))))); break
    c.close()
    if not out: raise ValueError(f'no frames decoded from {path}')
    while len(out) < n: out.append(out[-1])
    return np.stack(out[:n])


def audio(pack, t0, t1):
    if BUNDLE: return audio_bundle(pack, t0, t1)
    xs = []
    for p in sorted((pack / 'work').glob('audio_P*.npy')):
        x = np.load(p, mmap_mode='r')[int(t0 * 16000):int(t1 * 16000)].astype(np.float32)
        xs.append(x / (np.abs(x).max() + 1e-6) * 0.5)
    n = min(len(x) for x in xs)
    return np.mean([x[:n] for x in xs], 0)


def with_signal_strip(v, pack, t0, t1, actor=None):
    """Draw the sensor traces under every video frame, with a red cursor at that frame's time, so the omni model gets
    ONE time-aligned stream (passing an image next to a video breaks Qwen3-Omni in transformers 4.57)."""
    from PIL import Image
    plot = signal_plot(pack, t0, t1, width_in=6.4, return_axes=True, actor=actor)
    im, (x0, x1) = plot
    n, H, W = v.shape[:3]
    out = []
    for k in range(n):
        t = t0 + (k + 0.5) * (t1 - t0) / n
        s = im.copy(); x = int(x0 + (t - t0) / (t1 - t0) * (x1 - x0)); s[:, max(0, x - 1):x + 2] = (230, 0, 0)
        hs = int(s.shape[0] * W / s.shape[1])
        strip = np.asarray(Image.fromarray(s).resize((W, hs)))
        f = np.concatenate([v[k], strip], 0)
        out.append(np.asarray(Image.fromarray(f).resize((W, f.shape[0] // 32 * 32))))
    return np.stack(out)


def signal_plot(pack, t0, t1, width_in=6, return_axes=False, actor=None):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sj = json.load(open(pack / 'signals.json')); raw = np.fromfile(pack / 'signals.f32', '<f4'); r = sj['rate']
    sig = {s['name']: raw[s['offset']:s['offset'] + s['n']] for s in sj['signals']}
    rows = [k for k in sig if k.startswith(('speaker_', 'semg_', 'acc_dev_'))]           # both people's voices, both wristbands
    rows += [k for k in sig if k.startswith(('gyro_', 'wristspeed', 'gazespeed')) and (actor is None or k.endswith('_' + actor))]
    # head motion, wrist speed and eye movement of the person asked about (hand/gaze presence flags are flat: dropped)
    fig, axs = plt.subplots(len(rows), 1, figsize=(width_in, 0.42 * len(rows) + 0.4), dpi=110, sharex=True)
    i0, i1 = int(t0 * r), int(t1 * r); tt = np.arange(i0, i1) / r - t0
    for ax, k in zip(np.atleast_1d(axs), rows):
        ax.plot(tt, sig[k][i0:i1], lw=0.8); ax.set_yticks([]); ax.set_ylabel(k, rotation=0, ha='right', fontsize=6)
    np.atleast_1d(axs)[-1].set_xlabel('seconds from clip start', fontsize=7)
    fig.tight_layout(pad=0.3); fig.canvas.draw()
    im = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    bb = np.atleast_1d(axs)[0].get_window_extent(); x0, x1 = bb.x0, bb.x1          # data area, in pixels
    plt.close(fig)
    return (im, (x0, x1)) if return_axes else im


def emg_audio(pack, t0, t1, band):
    """the wristband's raw SNC (835 Hz, mean of 3 channels) resampled to 16 kHz on the pack clock (prepare/semg_audio.py)"""
    f = Path(pack).resolve().parent / 'derived' / f'semg16k_{band}.npy'
    x = np.load(f, mmap_mode='r')[int(t0 * 16000):int(t1 * 16000)].astype(np.float32)
    return x / (np.abs(x).max() + 1e-6) * 0.5


def prompt(it, cond):
    opts = '\n'.join(f'{l}. {o}' for l, o in zip('ABCD', it['options']))
    if tokc(cond):
        import semg_tokens as ST
        return f"{ST.prefix(it)}{it['question']}\n{opts}\nAnswer with the letter only."
    extra = {'none': 'You cannot see the video; answer with your best guess.\n',
             'sig': 'You cannot see the video. The image shows the sensor traces over the clip (who is speaking, wristband sEMG = '
                    'muscle activity, band motion, head motion, wrist speed, eye movement speed: low = fixating).\n',
             'all+audio+emg': 'The second audio track is the wrist muscle signal (sEMG) of the person asked about, played as sound.\n',
             'all+audio+sig': 'Under every frame: the sensor traces of the clip, with a red line at that frame\'s time (who is speaking, '
                              'wristband sEMG = muscle activity, band motion, head motion, wrist speed, eye movement speed).\n'}.get(cond, '')
    import wording_v6 as W6; extra += W6.views(it, cond) or ''
    nf = it.get('_nf') or (0, 0); extra += W6.context(it, nf[0], nf[1], video=cond not in ('none', 'sig'))
    return f"{extra}{it['question']}\n{opts}\nAnswer with the letter only."


# ------------------------------------------------------------------ models
def load(name):
    import torch
    dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    mid = MODELS[name]
    if name.startswith('qwen3omni'):
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        m = Qwen3OmniMoeForConditionalGeneration.from_pretrained(mid, dtype=dt, device_map='auto', attn_implementation='sdpa')
        m.disable_talker()
        return Qwen3OmniMoeProcessor.from_pretrained(mid), m
    from transformers import AutoProcessor, AutoModelForImageTextToText
    return AutoProcessor.from_pretrained(mid), AutoModelForImageTextToText.from_pretrained(mid, dtype=dt, device_map='auto')


def encode(proc, it, cond, pack, pk, maxf, side, target=None):
    """The model input for one question in one condition (shared by run.py and lora_train.py). With target (answer letter) the
    assistant turn is appended and labels mark only its tokens."""
    from transformers.video_utils import VideoMetadata
    content, kw = [], {}
    if 'video' in it:                                     # general-QA replay item: plain video + question, whatever the condition
        v = video_frames(it['video'], maxf, side); cond = 'general'
        content.append({'type': 'video'})
        kw.update(videos=[v], video_metadata=[VideoMetadata(total_num_frames=len(v), fps=FPS, frames_indices=list(range(len(v))))],
                  do_sample_frames=False)
    elif cond not in ('none', 'sig'):
        tile = 'all' if cond.startswith('all') else ('exo_A' if cond == 'exo' else f'ego_{it["view_actor"]}')     # 'ego+semgtok' -> ego
        v = frames(pack, pk, tile, it['t0'], it['t1'], maxf, side); nh = 0
        h = (it.get('ctx') or {}).get('hist')
        if h and h[1] - h[0] >= 1:                        # context items: history frames first, then the clip's frames
            import wording_v6 as W6
            vh = frames(pack, pk, tile, h[0], h[1], W6.HIST_F, side); nh = len(vh); v = np.concatenate([vh, v])
        it['_nf'] = (nh, len(v) - nh)
        if 'sig' in cond: v = with_signal_strip(v, pack, it['t0'], it['t1'], it['view_actor'])
        content.append({'type': 'video'})
        if GENERIC == 'images':                           # InternVL: frames as a sequence of single-tile images
            from PIL import Image
            def sq(f, S=448):
                im = Image.fromarray(f); im.thumbnail((S, S)); bg = Image.new('RGB', (S, S)); bg.paste(im, ((S - im.width) // 2, (S - im.height) // 2)); return bg
            content.pop(); content += [{'type': 'image'}] * len(v); kw.update(images=[sq(f) for f in v], crop_to_patches=False)
        elif GENERIC:                                     # other families: square letterboxed frames (their video path expects one fixed size)
            from PIL import Image
            def sq(f, S=448):
                im = Image.fromarray(f); im.thumbnail((S, S)); bg = Image.new('RGB', (S, S)); bg.paste(im, ((S - im.width) // 2, (S - im.height) // 2)); return np.asarray(bg)
            kw.update(videos=[[sq(f) for f in v]])
        else: kw.update(videos=[v], video_metadata=[VideoMetadata(total_num_frames=len(v), fps=FPS, frames_indices=list(range(len(v))))],
                        do_sample_frames=False)
    if 'audio' in cond:
        content.append({'type': 'audio'}); kw['audio'] = [audio(pack, ((it.get('ctx') or {}).get('hist') or [it['t0']])[0], it['t1'])]
    if 'emg' in cond.split('+'):                           # variant B: sEMG as a second audio stream
        import semg_tokens as ST
        b = ST.band_of(pack, it['session'], it['view_actor'])
        content.append({'type': 'audio'}); kw['audio'].append(emg_audio(pack, it['t0'], it['t1'], b) if b else np.zeros(int((it['t1'] - it['t0']) * 16000), np.float32))
    if cond == 'sig':                                     # sensor plot alone, no video
        content.append({'type': 'image'}); kw['images'] = [signal_plot(pack, it['t0'], it['t1'], actor=it['view_actor'])]
    content.append({'type': 'text', 'text': prompt(it, cond)})
    user = [{'role': 'user', 'content': content}]
    tp = proc.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
    semg = None
    if tokc(cond):                                         # variant C: raw sensor rows for the encoder (consumed by the Injector)
        import semg_tokens as ST
        semg = ST.sense_input(pack, it) if ST.SENSE else ST.semg_input(pack, it)
    if target is None:
        x = proc(text=[tp], return_tensors='pt', padding=True, **kw)
        if semg is not None: x['semg_raw'] = __import__('torch').as_tensor(semg)
        return x
    tf = proc.apply_chat_template(user + [{'role': 'assistant', 'content': [{'type': 'text', 'text': target}]}], tokenize=False)
    n_ans = len(proc.tokenizer(tf[len(tp):], add_special_tokens=False)['input_ids'])
    x = proc(text=[tf], return_tensors='pt', padding=True, **kw)
    import torch
    lab = torch.full_like(x['input_ids'], -100); lab[:, -n_ans:] = x['input_ids'][:, -n_ans:]; x['labels'] = lab
    if semg is not None: x['semg_raw'] = torch.as_tensor(semg)
    return x


def answer(mdl, name, it, cond, pack, pk):
    import torch
    proc, m = mdl
    inp = encode(proc, it, cond, pack, pk, *SETTINGS)
    sr = inp.pop('semg_raw', None)
    if sr is not None:
        with torch.no_grad(): INJ.set(sr)
    inp = inp.to(m.device)
    for k, v in inp.items():                              # audio / pixel features come as float32; the model may be fp16
        if hasattr(v, 'is_floating_point') and v.is_floating_point(): inp[k] = v.to(m.dtype)
    om = name.startswith('qwen3omni'); probs = None
    if FEATS:                                             # one forward pass: constrained answer (argmax over the option letters), their
        with torch.no_grad():                             # probabilities, and the last-layer state at the answer position (frozen feature)
            out = (m.thinker if om else m)(**inp, output_hidden_states=True)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1); tk = proc.tokenizer; L = 'ABCD'[:len(it['options'])]
        ids = [[tk.encode(x, add_special_tokens=False)[0] for x in (l, ' ' + l)] for l in L]
        z = torch.stack([torch.logsumexp(lp[i], 0) for i in ids]); pr = torch.softmax(z, 0)
        import hashlib
        d = Path(FEATS); d.mkdir(parents=True, exist_ok=True)
        np.save(d / (hashlib.md5(it['id'].encode()).hexdigest() + '.npy'), out.hidden_states[-1][0, -1].float().cpu().numpy().astype(np.float16))
        return L[int(pr.argmax())], 'logits', [round(float(v), 4) for v in pr]
    with torch.no_grad():
        g = m.generate(**inp, max_new_tokens=8, do_sample=False, **({'return_audio': False} if om else {'output_scores': True, 'return_dict_in_generate': True}))
    if not om:                                            # probability of each option letter at the first answer token (for AUROC / thresholds)
        try:
            lp = torch.log_softmax(g.scores[0][0].float(), -1); tk = proc.tokenizer
            ids = [[tk.encode(x, add_special_tokens=False)[0] for x in (l, ' ' + l)] for l in 'ABCD'[:len(it['options'])]]
            z = torch.stack([torch.logsumexp(lp[i], 0) for i in ids]); probs = [round(float(v), 4) for v in torch.softmax(z, 0)]
        except Exception: probs = None
        g = g.sequences
    g = g[0] if isinstance(g, tuple) else g
    r = proc.batch_decode(g[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
    mm = re.search(r'\b([A-D])\b', r)
    return (mm.group(1) if mm else ''), r, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('items'); ap.add_argument('--model', required=True, choices=list(MODELS)); ap.add_argument('--cond', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--data', default='/mnt/data/egoexo360'); ap.add_argument('--limit', type=int)
    ap.add_argument('--maxf', type=int, help=f'max frames per clip (default {MAXF}; omni {OMNI_MAXF})')
    ap.add_argument('--side', type=int, help=f'longest image side in px (default {SIDE}; omni {OMNI_SIDE})')
    ap.add_argument('--bundle', help='clip bundle dir (build_bundle.py): frames and audio come from it, packs are not needed')
    ap.add_argument('--sense-cache', help='npz of precomputed sensor-token inputs (bundle mode)')
    ap.add_argument('--feats', help='DIR: forward-pass mode; saves the last-layer answer-position state of every item there')
    ap.add_argument('--shard', help='k/n: only items k::n'); ap.add_argument('--elig', action='store_true', help='skip items with elig=false')
    ap.add_argument('--adapter', help='LoRA adapter dir (lora_train.py); answers are tagged <model>+<adapter name>')
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)][:a.limit]
    if a.shard: k_, n_ = map(int, a.shard.split('/')); items = items[k_::n_]
    if a.elig: items = [i for i in items if i.get('elig', True)]
    global SETTINGS, FEATS, GENERIC, BUNDLE
    BUNDLE = a.bundle
    if a.sense_cache:
        import semg_tokens as ST
        ST.load_cache(a.sense_cache)
    FEATS = a.feats; GENERIC = False if a.model.startswith('qwen') else 'images' if a.model.startswith('internvl') else True
    om = a.model.startswith('qwen3omni')
    SETTINGS = (a.maxf or (OMNI_MAXF if om else MAXF), a.side or (OMNI_SIDE if om else SIDE))
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()   # resumable
    mdl = load(a.model); t = time.time()
    tag = a.model
    if a.adapter:
        from peft import PeftModel
        base = mdl[1].thinker if a.model.startswith('qwen3omni') else mdl[1]
        pm = PeftModel.from_pretrained(base, a.adapter).eval()
        if a.model.startswith('qwen3omni'): mdl[1].thinker = pm
        else: mdl = (mdl[0], pm)
        tag = f'{a.model}+{Path(a.adapter).name}'
        if tokc(a.cond):
            import torch, semg_tokens as ST
            ST.configure(a.cond)
            core_ = mdl[1].thinker if a.model.startswith('qwen3omni') else mdl[1]
            enc = ST.make_encoder(core_.get_input_embeddings().weight.shape[1])
            enc.load_state_dict(torch.load(Path(a.adapter) / 'semg_encoder.pt', map_location='cpu')); enc = enc.to(next(core_.parameters()).device, torch.bfloat16).eval()
            global INJ; INJ = ST.Injector(core_, mdl[0].tokenizer, enc)
    with open(a.out, 'a') as f:
        for k, it in enumerate(items):
            if it['id'] in done: continue
            pack, pk = pack_meta(a.data, it['session'])
            if a.cond == 'exo' and not any(t['id'] == 'exo_A' for t in pk['tiles']): continue     # glasses-only session
            try:
                pred, raw, probs = answer(mdl, a.model, it, a.cond, pack, pk)
            except Exception as e:
                pred, raw, probs = '', f'ERROR {type(e).__name__}: {e}', None
            f.write(json.dumps({'id': it['id'], 'model': tag, 'cond': a.cond, 'maxf': SETTINGS[0], 'side': SETTINGS[1],
                                'pred': pred, 'raw': raw[:80], 'p': probs}) + '\n'); f.flush()
            if k % 10 == 0: print(f'{k}/{len(items)} {time.time() - t:.0f}s  {it["id"]} -> {pred} ({raw[:30]!r})', flush=True)


if __name__ == '__main__':
    main()
