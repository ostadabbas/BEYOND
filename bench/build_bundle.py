#!/usr/bin/env python3
"""build_bundle.py mk_v5.jsonl --data <root with packs/> --out <bundle> [-j 16]

One self-contained 8 s clip per unique (episode, t0, t1) of the eligible items, for hosted models and the human study:
  <bundle>/clips/<sid>/<t0>_<t1>.mp4   the mosaic (both head cameras + room cameras), re-encoded so it STARTS at t0 and ENDS at t1
                                        (frame-accurate: nothing after the query time is inside the file), 1280 px wide, with the two
                                        headset microphones mixed exactly as run.py mixes them (16 kHz mono AAC)
  <bundle>/tiles/<sid>.json            the tile layout of the mosaic (to crop one person's head camera)
Needs ffmpeg on PATH (module load FFmpeg) and numpy. Resumable."""
import argparse, json, subprocess, sys, wave, os, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np


def audio(pack, t0, t1):
    xs = []
    for p in sorted((pack / 'work').glob('audio_P*.npy')):
        x = np.load(p, mmap_mode='r')[int(t0 * 16000):int(t1 * 16000)].astype(np.float32)
        if len(x): xs.append(x / (np.abs(x).max() + 1e-6) * 0.5)
    if not xs: return None
    n = min(len(x) for x in xs); return np.mean([x[:n] for x in xs], 0)


def one(job):
    data, out, sid, t0, t1 = job; pack = Path(data) / 'packs' / sid; dst = Path(out) / 'clips' / sid / f'{t0:.2f}_{t1:.2f}.mp4'
    if dst.exists() and dst.stat().st_size > 1000:
        mp3 = str(dst)[:-4] + '.mp3'
        if os.path.exists(mp3): return 'have'
        a = audio(pack := Path(data) / 'packs' / sid, t0, t1)
        if a is None or len(a) <= 1600: return 'have-noaudio'
        wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
        with wave.open(wav, 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((np.clip(a, -1, 1) * 32767).astype('<i2').tobytes())
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-c:a', 'libmp3lame', '-b:a', '48k', mp3], capture_output=True); os.unlink(wav)
        return 'mp3'
    dst.parent.mkdir(parents=True, exist_ok=True); pk = json.load(open(pack / 'pack.json')); tmp = str(dst) + '.tmp.mp4'
    a = audio(pack, t0, t1); cmd = ['ffmpeg', '-v', 'error', '-y', '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', str(pack / pk['mosaic'])]
    wav = None
    if a is not None and len(a) > 1600:
        wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
        with wave.open(wav, 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((np.clip(a, -1, 1) * 32767).astype('<i2').tobytes())
        cmd += ['-i', wav, '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '48k']
    else: cmd += ['-map', '0:v:0', '-an']
    cmd += ['-vf', 'scale=1280:-2', '-r', '15', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '27', '-pix_fmt', 'yuv420p', '-t', f'{t1 - t0:.3f}', '-movflags', '+faststart', tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if wav and r.returncode == 0:                         # the same audio as its own small file, for models that take audio apart from frames
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-c:a', 'libmp3lame', '-b:a', '48k', str(dst)[:-4] + '.mp3'], capture_output=True)
    if wav: os.unlink(wav)
    if r.returncode or not os.path.exists(tmp): return f'FAIL {sid} {t0} {r.stderr[-200:]}'
    os.replace(tmp, dst); return 'ok' if a is not None else 'ok-noaudio'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items'); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('-j', type=int, default=16); a = ap.parse_args()
    I = [json.loads(l) for l in open(a.items)]; I = [i for i in I if i.get('elig', True)]
    clips = sorted({(i['session'], i['t0'], i['t1']) for i in I}); (Path(a.out) / 'tiles').mkdir(parents=True, exist_ok=True)
    for sid in {c[0] for c in clips}:
        pk = json.load(open(Path(a.data) / 'packs' / sid / 'pack.json'))
        json.dump({'width': pk['width'], 'height': pk['height'], 'tiles': pk['tiles']}, open(Path(a.out) / 'tiles' / f'{sid}.json', 'w'))
    from collections import Counter
    with ThreadPoolExecutor(a.j) as ex: res = list(ex.map(one, [(a.data, a.out, *c) for c in clips]))
    c = Counter(r.split()[0] for r in res); print(len(clips), 'clips', dict(c))
    for r in res:
        if r.startswith('FAIL'): print(r)


if __name__ == '__main__':
    main()
