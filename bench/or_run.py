#!/usr/bin/env python3
"""or_run.py items.jsonl --bundle <bundle> --model <openrouter id> --cond none|ego|all|ego+audio|all+audio[+proc] --out answers.jsonl
            [--tag NAME] [--limit N] [--sample K] [-j 8] [--effort low] [--maxf 16] [--cap 450] [--ledger or_spend.json] [--procs mk_v5.procedures.json]

Hosted models through OpenRouter on the SAME items, clips, frame times and prompt as run.py. Input comes from the clip bundle
(build_bundle.py), whose files end exactly at the query time, so nothing later can reach the model.
  frames: MAXF frames at the run.py timestamps; 'ego' crops the asked person's head camera out of the mosaic, 'all' sends the mosaic
  +audio: the clip's mixed headset audio as mp3 (models without audio input reject it: do not use the condition for them)
  +proc : the intended procedure of the task (audited keystep names, in order) is added to the prompt
The key is read from the environment (OPENROUTER_API_KEY) or from --env FILE; it is never printed or written.
Spend: every call's reported cost is added to the ledger; the run stops when the ledger total reaches --cap (USD).
Resumable: ids already in --out are skipped. --sample K takes a seeded, task-stratified subset of K items (same subset for every model).
"""
import argparse, base64, json, os, random, re, sys, threading, time, urllib.request, urllib.error
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

URL = 'https://openrouter.ai/api/v1/chat/completions'; FPS = 2; LOCK = threading.Lock(); NOLP = threading.Event(); CONF = False; PV = 2


def key(envfile):
    k = os.environ.get('OPENROUTER_API_KEY')
    if not k and envfile:
        for l in open(envfile):
            if l.startswith('OPENROUTER_API_KEY='): k = l.split('=', 1)[1].strip().strip('"')
    if not k: sys.exit('no OPENROUTER_API_KEY')
    return k


def frames(bundle, it, cond, maxf, side):
    import cv2
    f = Path(bundle) / 'clips' / it['session'] / f'{it["t0"]:.2f}_{it["t1"]:.2f}.mp4'; cap = cv2.VideoCapture(str(f))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 15; dur = it['t1'] - it['t0']
    k = int(min(maxf, max(2, round(dur * FPS)))); want = np.linspace(0, dur, k, endpoint=False) + dur / (2 * k)
    idx = [min(n - 1, int(round(w * fps))) for w in want]; out = []; T = None
    if cond.startswith('ego'):
        lay = json.load(open(Path(bundle) / 'tiles' / f'{it["session"]}.json'))
        T = next((t for t in lay['tiles'] if t['id'] == f'ego_{it["view_actor"]}'), None)
        if T is None: raise RuntimeError('no ego tile')
        W = lay['width']
    j = 0; ok, fr = cap.read(); cur = 0
    while ok and j < len(idx):
        while j < len(idx) and idx[j] == cur:
            im = fr
            if T is not None:
                s = im.shape[1] / W; im = im[int(T['y'] * s):int((T['y'] + T['h']) * s), int(T['x'] * s):int((T['x'] + T['w']) * s)]
            h, w = im.shape[:2]; sc = (side * (1.4 if T is None else 1)) / max(h, w)
            if sc < 1: im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            out.append(base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()).decode()); j += 1
        ok, fr = cap.read(); cur += 1
    cap.release()
    if not out: raise RuntimeError(f'no frames in {f}')
    while len(out) < len(idx): out.append(out[-1])
    return out


def prompt(it, cond, procs):
    opts = '\n'.join(f'{l}. {o}' for l, o in zip('ABCD', it['options']))
    extra = 'You cannot see the video; answer with your best guess.\n' if cond.startswith('none') else ''
    import wording_v6 as W6; v6 = W6.views(it, cond)
    if v6 is not None: extra += v6; nf = it.get('_nf') or (0, 0); extra += W6.context(it, nf[0], nf[1], video=not cond.startswith('none'))
    elif cond.startswith('all'): extra += 'The frames are a mosaic: the head cameras of P1 and P2 on top, the room cameras below.\n'
    if 'proc' in cond.split('+'):
        st = [s for s in (procs.get(it['session']) or {}).get('steps', []) if s]
        if st: extra += 'The intended procedure for this task, in order: ' + '; '.join(f'({k + 1}) {s}' for k, s in enumerate(st)) + '.\n'
    if CONF:                                              # confidence in the CHOSEN answer (models that do not report P(A) reliably)
        return (f"{extra}{it['question']}\n{opts}\nAnswer with the letter of your choice, then a space, then a whole number from 50 to 100: "
                f"how confident you are, in percent, that the letter you chose is correct (for example 'A 85' or 'B 60'). Nothing else.")
    return (f"{extra}{it['question']}\n{opts}\nAnswer with the letter of your choice, then a space, then a whole number from 0 to 100: the "
            f"probability that A is the correct answer (for example 'A 85' or 'B 15'). Nothing else.")


def ask(a, K, it, procs):
    content = []
    if not a.cond.startswith('none'):
        fr = frames(a.bundle, it, a.cond, a.maxf, a.side); h = (it.get('ctx') or {}).get('hist'); nh = 0
        if h and h[1] - h[0] >= 1:
            import wording_v6 as W6
            fh = frames(a.bundle, dict(it, t0=h[0], t1=h[1]), a.cond, W6.HIST_F, a.side); nh = len(fh); fr = fh + fr
        it['_nf'] = (nh, len(fr) - nh)
        content += [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b}} for b in fr]
    if 'audio' in a.cond.split('+'):
        h = (it.get('ctx') or {}).get('hist')
        if h and h[1] - h[0] >= 1:
            mh = Path(a.bundle) / 'clips' / it['session'] / f'{h[0]:.2f}_{h[1]:.2f}.mp3'
            if mh.exists(): content.append({'type': 'input_audio', 'input_audio': {'data': base64.b64encode(mh.read_bytes()).decode(), 'format': 'mp3'}})
        mp3 = Path(a.bundle) / 'clips' / it['session'] / f'{it["t0"]:.2f}_{it["t1"]:.2f}.mp3'
        if mp3.exists(): content.append({'type': 'input_audio', 'input_audio': {'data': base64.b64encode(mp3.read_bytes()).decode(), 'format': 'mp3'}})
    content.append({'type': 'text', 'text': prompt(it, a.cond, procs)})
    body = dict(model=a.model, messages=[{'role': 'user', 'content': content}], max_tokens=a.max_tokens, temperature=0, usage={'include': True})
    if a.effort != 'none': body['reasoning'] = {'effort': a.effort}
    if not NOLP.is_set(): body.update(logprobs=True, top_logprobs=20)   # option-letter probabilities where the provider returns them
    err = ''
    for attempt in range(5):
        try:
            if NOLP.is_set(): body.pop('logprobs', None); body.pop('top_logprobs', None)
            rq = urllib.request.Request(URL, json.dumps(body).encode(), {'Authorization': 'Bearer ' + K, 'Content-Type': 'application/json'})
            d = json.load(urllib.request.urlopen(rq, timeout=180))
            if 'error' in d: raise RuntimeError(str(d['error'])[:200])
            txt = (d['choices'][0]['message'].get('content') or '').strip(); u = d.get('usage') or {}
            mm = re.search(r'\b([A-D])\b', txt); probs = None; src = None
            nm = re.search(r'\b[A-D]\b\D{0,4}(\d{1,3})\b', txt)       # the stated probability of A (a score for threshold-free metrics)
            stated = min(100, int(nm.group(1))) / 100 if nm else None
            if CONF and stated is not None and mm and len(it['options']) == 2:   # confidence in the chosen letter -> probability of A
                c = max(0.5, stated); stated = c if mm.group(1) == 'A' else round(1 - c, 4)
            try:                                           # first answer token whose top alternatives include an option letter
                import math
                L = 'ABCD'[:len(it['options'])]
                for tokinfo in (d['choices'][0].get('logprobs') or {}).get('content') or []:
                    acc = {l: 0.0 for l in L}
                    for alt in tokinfo.get('top_logprobs', []):
                        t = alt['token'].strip()
                        if t in acc: acc[t] += math.exp(alt['logprob'])
                    if sum(acc.values()) > 0.2: z = sum(acc.values()); probs = [round(acc[l] / z, 4) for l in L]; src = 'logprob'; break
            except Exception: probs = None
            return (mm.group(1) if mm else ''), txt, float(u.get('cost') or 0), u.get('prompt_tokens', 0), u.get('completion_tokens', 0), dict(lp=probs, stated=stated)
        except urllib.error.HTTPError as e:
            err = f'HTTP {e.code}: {e.read()[:300].decode("utf8", "replace")}'
            if e.code in (400, 404, 422) and 'logprobs' in body and not NOLP.is_set() and ('logprob' in err.lower() or attempt == 0):
                NOLP.set(); continue                       # this model/provider takes no logprobs: retry without, for the whole run
            if e.code in (400, 401, 402, 403, 404): break
        except Exception as e:
            err = f'{type(e).__name__}: {e}'[:200]
        time.sleep(3 * 2 ** attempt)
    return '', 'ERROR ' + err, 0.0, 0, 0, None


def spend(ledger, add=0.0, who=''):
    with LOCK:
        L = json.load(open(ledger)) if os.path.exists(ledger) else {}
        if add: L[who] = round(L.get(who, 0) + add, 6); json.dump(L, open(ledger + '.tmp', 'w'), indent=1); os.replace(ledger + '.tmp', ledger)
        return sum(L.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items'); ap.add_argument('--bundle', required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--cond', required=True); ap.add_argument('--out', required=True); ap.add_argument('--tag'); ap.add_argument('--limit', type=int)
    ap.add_argument('--sample', type=int); ap.add_argument('-j', type=int, default=8); ap.add_argument('--effort', default='low')
    ap.add_argument('--maxf', type=int, default=16); ap.add_argument('--side', type=int, default=640); ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--cap', type=float, default=450.0); ap.add_argument('--ledger', default='or_spend.json'); ap.add_argument('--env')
    ap.add_argument('--procs'); ap.add_argument('--tasks', help='comma list of task_type to keep')
    ap.add_argument('--conf', action='store_true', help='ask for confidence in the chosen answer (prompt version 3) instead of P(A)')
    a = ap.parse_args(); K = key(a.env); tag = a.tag or a.model.split('/')[-1]
    global CONF, PV
    CONF = a.conf; PV = 3 if a.conf else 2
    items = [i for i in map(json.loads, open(a.items)) if i.get('elig', True)]
    if a.tasks: items = [i for i in items if i['task_type'] in a.tasks.split(',')]
    if a.sample:
        by = defaultdict(list)
        for i in items: by[(i['task_type'], i.get('lead'), i.get('neg'), i['answer'])].append(i)
        frac = a.sample / len(items); items = [i for k in sorted(by, key=str) for i in random.Random(f'0:{k}').sample(by[k], max(2, round(frac * len(by[k]))) if len(by[k]) > 2 else len(by[k]))]
    items = items[:a.limit]; procs = json.load(open(a.procs)) if a.procs else {}
    done = {r['id'] for r in map(json.loads, open(a.out)) if r.get('pv') == PV} if os.path.exists(a.out) else set()   # pv 2 = the letter + probability prompt
    todo = [i for i in items if i['id'] not in done]
    print(f'{tag} / {a.cond}: {len(todo)} to do of {len(items)}; ledger total ${spend(a.ledger):.2f} of cap ${a.cap:.0f}', flush=True)
    f = open(a.out, 'a'); t = time.time(); n = [0, 0.0, 0]; stop = threading.Event()

    def work(it):
        if stop.is_set(): return
        try: pred, raw, cost, pt, ct, probs = ask(a, K, it, procs)
        except Exception as e: pred, raw, cost, pt, ct, probs = '', f'ERROR {type(e).__name__}: {e}'[:200], 0.0, 0, 0, None
        tot = spend(a.ledger, cost, f'{tag}|{a.cond}') if cost else spend(a.ledger)
        if tot >= a.cap: stop.set()
        with LOCK:
            if not raw.startswith('ERROR'):
                f.write(json.dumps({'id': it['id'], 'model': tag, 'cond': a.cond, 'maxf': a.maxf, 'side': a.side, 'pred': pred, 'raw': raw[:80], 'cost': cost, 'tok': [pt, ct], 'p': ([probs['stated'], round(1 - probs['stated'], 4)] if probs and probs.get('stated') is not None else None),
                                    'p_lp': probs.get('lp') if probs else None, 'pv': PV}) + '\n'); f.flush()
            else: n[2] += 1
            n[0] += 1; n[1] += cost
            if n[0] % 25 == 0 or raw.startswith('ERROR'): print(f'{n[0]}/{len(todo)} {time.time() - t:.0f}s  ${n[1]:.2f}  errors {n[2]}  {it["id"]} -> {pred!r} ({raw[:60]!r})', flush=True)
    with ThreadPoolExecutor(a.j) as ex: list(ex.map(work, todo))
    print(f'done: {n[0]} calls, ${n[1]:.2f} this run, {n[2]} errors{"; STOPPED at the spending cap" if stop.is_set() else ""}; ledger total ${spend(a.ledger):.2f}')


if __name__ == '__main__':
    main()
