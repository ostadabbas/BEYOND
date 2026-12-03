#!/usr/bin/env python3
"""onellm_run.py items.jsonl --cond ego|all|audio|imu --out answers.jsonl --bundle DIR [--imu DIR] [--limit N] [--shard k/n]

OneLLM-7B (Han et al., CVPR 2024; github.com/csuhan/OneLLM, HF csuhan/OneLLM-7B) zero-shot on the frozen mistake benchmark.
Only elig items of the five main task types. Same question text as run.py (prompt()), wrapped in OneLLM's own 'v1' chat template
exactly as its eval scripts do. One forward pass per item: the answer is the option letter with the highest next-token probability
(constrained to the letters; each letter = logsumexp over its tokenizer variants), `p` = those probabilities (token rows, valid
for AUROC). OneLLM takes ONE modality per forward pass, so the conditions are single-modality:
  ego    the asked person's head camera: run.py's 16 frames (2/s, bin mid-points) from the bundle clip, each letterboxed to a square
         and resized to 224 (CLIP normalisation); OneLLM mean-pools the frame features over time (its own video path)
  all    the mosaic, same frames and preprocessing (letterboxing keeps every camera in view)
  audio  the clip's mixed headset audio (bundle mp3 -> 16 kHz), OneLLM's own 128-bin kaldi fbank (8 s, zero-padded to its 1024 frames)
  imu    raw 6-axis head IMU of the asked person, last 2 s of the clip, 200 Hz, 400 samples (imu_clips.py on Explorer); items with
         no valid window are skipped and counted
CONTEXT items (mk_v6c.jsonl, it['ctx'], the main condition from 11-13): ego/all = wording_v6.HIST_F (12) frames of the 30 s history clip
first, then the clip's 16 frames, and the prompt carries wording_v6.context() with those frame counts (run.py's exact text: R.prompt
reads it['_nf']); audio = the history + clip audio, of which OneLLM's encoder takes the LAST 10.24 s (its fixed 1024 fbank frames);
audio and imu prompts carry context(video=False) since no video is shown; imu stays the last 2 s of the clip.
Model code is OneLLM's, unmodified except: flash_attn_func is replaced by torch SDPA (same maths; flash-attn has no Blackwell build),
open_clip weights are cached under the run dir, and the point-cloud CUDA extension (pointnet2) is stubbed: it is only
called for point-cloud inputs, which we never pass.
"""
import argparse, json, os, sys, time, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ONELLM = os.environ.get('ONELLM', 'OneLLM')
CKPT = os.environ.get('ONELLM_CKPT')
TYPES = {'mk_anticipate', 'mk_detect', 'mk_intervene', 'mk_recovered', 'mk_who'}
MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def _flash_attn_func(q, k, v, dropout_p=0.0, causal=False, **kw):
    """flash_attn layout (B, L, H, D); causal aligned bottom-right like flash-attn when Lq != Lk."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    Lq, Lk = q.shape[2], k.shape[2]
    if causal and Lq == Lk:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    elif causal:
        m = torch.ones(Lq, Lk, dtype=torch.bool, device=q.device).tril(Lk - Lq)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    else:
        o = F.scaled_dot_product_attention(q, k, v)
    return o.transpose(1, 2)


sys.modules['flash_attn'] = types.SimpleNamespace(flash_attn_func=_flash_attn_func)
sys.modules['pointnet2_cuda'] = types.ModuleType('pointnet2_cuda')   # point-cloud CUDA ops: only called on point inputs, never here
sys.path.insert(0, ONELLM)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import open_clip  # noqa: E402
_cm = open_clip.create_model_and_transforms
open_clip.create_model_and_transforms = lambda *a, **k: _cm(*a, cache_dir=os.environ.get('OPENCLIP_CACHE'), **k)
import run as R  # noqa: E402  (p2's runner: prompt(), frames_bundle(), audio_bundle())
import wording_v6 as W6  # noqa: E402


def load_model():
    import torch.distributed as dist
    from fairscale.nn.model_parallel import initialize as fs_init
    from util.misc import default_tensor_type
    from model.meta import MetaModel
    dist.init_process_group(backend='nccl', rank=0, world_size=1, init_method=f'tcp://127.0.0.1:{23500 + os.getpid() % 400}')
    fs_init.initialize_model_parallel(1); torch.cuda.set_device(0); torch.manual_seed(1)
    with default_tensor_type(dtype=torch.float16, device='cuda'):
        m = MetaModel('onellm', f'{ONELLM}/config/llama2/7B.json', None, f'{ONELLM}/config/llama2/tokenizer.model')
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    msg = m.load_state_dict(ck, strict=False)
    print('missing', len(msg.missing_keys), [k for k in msg.missing_keys][:8], 'unexpected', len(msg.unexpected_keys), flush=True)
    return m.half().cuda().eval()


def letter_ids(tok, L):
    out = []
    for l in L:
        ids = {tok.encode(l, bos=False, eos=False)[-1], tok.encode(' ' + l, bos=False, eos=False)[-1]}
        sp = tok.sp_model
        for piece in (l, '▁' + l):
            i = sp.piece_to_id(piece)
            if i != sp.unk_id(): ids.add(i)
        out.append(sorted(ids))
    return out


def noviz_prompt(it):
    """run.py's prompt layout for a condition with no video: wording v6 context without the video sentence"""
    opts = '\n'.join(f'{l}. {o}' for l, o in zip('ABCD', it['options']))
    return f"{W6.context(it, video=False)}{it['question']}\n{opts}\nAnswer with the letter only."


def chat(text):
    from data.conversation_lib import conv_templates
    conv = conv_templates['v1'].copy(); conv.append_message(conv.roles[0], text); conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def video_tensor(fr):
    """[T, H, W, 3] uint8 -> [T, 3, 224, 224]: letterbox to square (black), resize, CLIP-normalise"""
    x = torch.from_numpy(fr).permute(0, 3, 1, 2).float() / 255
    T, _, h, w = x.shape; s = max(h, w)
    x = F.pad(x, ((s - w) // 2, s - w - (s - w) // 2, (s - h) // 2, s - h - (s - h) // 2))
    x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False).clamp(0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def audio_tensor(wav):
    import torchaudio
    w = torch.from_numpy(wav)[None]; w = w - w.mean()
    fb = torchaudio.compliance.kaldi.fbank(w, htk_compat=True, sample_frequency=16000, use_energy=False, window_type='hanning',
                                           num_mel_bins=128, dither=0.0, frame_shift=10)
    fb = F.pad(fb, (0, 0, 0, max(0, 1024 - fb.shape[0])))[:1024]
    fb = (fb - (-4.2677393)) / (4.5689974 * 2)
    return fb.transpose(0, 1)[None]                     # [1, 128, 1024], as OneLLM's load_audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('items'); ap.add_argument('--cond', required=True, choices=['ego', 'all', 'audio', 'imu'])
    ap.add_argument('--out', required=True); ap.add_argument('--bundle', required=True); ap.add_argument('--imu')
    ap.add_argument('--limit', type=int); ap.add_argument('--shard'); ap.add_argument('--ids', help='file of item ids to run (smoke)')
    a = ap.parse_args()
    R.BUNDLE = a.bundle
    items = [json.loads(l) for l in open(a.items)]
    items = [i for i in items if i.get('elig', True) and i['task_type'] in TYPES]
    if a.ids: keep = set(open(a.ids).read().split()); items = [i for i in items if i['id'] in keep]
    if a.shard: k_, n_ = map(int, a.shard.split('/')); items = items[k_::n_]
    items = items[:a.limit]
    imu = {}
    if a.cond == 'imu':
        for f in Path(a.imu).glob('*.npz'):
            z = np.load(f)
            for i, x, ok in zip(z['ids'], z['x'], z['ok']):
                if ok: imu[str(i)] = x
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
    m = load_model(); tok = m.tokenizer; t = time.time(); skipped = 0
    with open(a.out, 'a') as f:
        for k, it in enumerate(items):
            if it['id'] in done: continue
            try:
                pk_ = Path('/nonexistent/packs') / it['session']
                h = (it.get('ctx') or {}).get('hist'); hist = bool(h and h[1] - h[0] >= 1)
                if a.cond in ('ego', 'all'):
                    _, pk = R.pack_meta('/nonexistent', it['session'])
                    tile = 'all' if a.cond == 'all' else f"ego_{it['view_actor']}"
                    v = R.frames_bundle(pk_, pk, tile, it['t0'], it['t1']); nh = 0
                    if hist:
                        vh = R.frames_bundle(pk_, pk, tile, h[0], h[1], MAXF=W6.HIST_F)
                        if vh.shape[1:] != v.shape[1:]:                      # same mosaic size; guard anyway
                            vh = np.stack([np.asarray(__import__('PIL.Image', fromlist=['Image']).fromarray(f).resize((v.shape[2], v.shape[1]))) for f in vh])
                        nh = len(vh); v = np.concatenate([vh, v])
                    it['_nf'] = (nh, len(v) - nh)
                    x = video_tensor(v)[None]; modal = 'video'
                    text = R.prompt(it, a.cond)
                elif a.cond == 'audio':
                    w = R.audio_bundle(pk_, it['t0'], it['t1'])
                    if hist: w = np.concatenate([R.audio_bundle(pk_, h[0], h[1]), w])
                    x = audio_tensor(w[-int(10.24 * 16000):])[None]; modal = 'audio'
                    text = noviz_prompt(it)
                else:
                    if it['id'] not in imu: skipped += 1; continue
                    x = torch.from_numpy(imu[it['id']]).float()[None]; modal = 'imu'
                    text = noviz_prompt(it)
                toks = torch.tensor([tok.encode(chat(text), bos=True, eos=False)], device='cuda')
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    logits = m.llma.forward_inference(toks, 0, x.cuda().half(), modal=[modal])
                lp = torch.log_softmax(logits[0].float() if logits.dim() == 2 else logits[0, -1].float(), -1)
                L = 'ABCD'[:len(it['options'])]
                z = torch.stack([torch.logsumexp(lp[ids], 0) for ids in letter_ids(tok, L)]); pr = torch.softmax(z, 0)
                top = tok.decode([int(lp.argmax())])
                row = dict(id=it['id'], model='onellm-7b', cond=a.cond, pred=L[int(pr.argmax())], raw=f'top1={top!r}',
                           p=[round(float(v), 4) for v in pr], p_letters=round(float(torch.exp(z).sum()), 4))
            except Exception as e:
                row = dict(id=it['id'], model='onellm-7b', cond=a.cond, pred='', raw=f'ERROR {type(e).__name__}: {e}'[:200], p=None)
            f.write(json.dumps(row) + '\n'); f.flush()
            if k % 20 == 0: print(f"{k}/{len(items)} {time.time() - t:.0f}s {it['id']} -> {row['pred']} {row.get('p')} {row['raw']}", flush=True)
    print('done; imu-skipped', skipped, flush=True)


if __name__ == '__main__':
    main()
