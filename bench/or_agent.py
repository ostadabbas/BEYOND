#!/usr/bin/env python3
"""or_agent.py items.jsonl --bundle <bundle> --data <root with packs/> --model anthropic/claude-opus-5.5 --out answers.jsonl
              [--max-calls 8] [-j 4] [--cap 80] [--ledger or_spend_agent.json] [--env FILE] [--limit N]

The AGENTIC entry of the mistake benchmark: the same question, but the model decides what to look at. It starts with four small
frames of the mosaic and may call tools, at most --max-calls times, before it must answer:
  look(view, start_s, end_s, frames)   up to 8 frames of ONE camera (P1_head, P2_head, room_A, room_B, room_C) or of the mosaic (all)
  zoom(view, time_s, x0, y0, x1, y1)   one frame of one camera, cropped to a box (fractions of width/height) and enlarged
  sensors(person)                      the person's body signals over the clip as a table, one row per second
  answer(letter, probability_A)        final answer
Everything comes from the same 8 s that every other method sees: clip time 0 is 8 s before the query, 8 is NOW; the clip file itself
ends at the query time, and sensor rows stop there. No audio, no transcript, no event times.
Output rows match run.py / or_run.py (pred, p = [P(A), 1-P(A)]) plus n_calls, the tool trace and cost. cond = 'agent'.
"""
import argparse, base64, json, os, re, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

URL = 'https://openrouter.ai/api/v1/chat/completions'; LOCK = threading.Lock(); WIN = 8.0
VIEWS = {'P1_head': 'ego_P1', 'P2_head': 'ego_P2', 'room_A': 'exo_A', 'room_B': 'exo_B', 'room_C': 'exo_C', 'all': None}
TOOLS = [
    {'type': 'function', 'function': {'name': 'look', 'description': 'Get frames of one camera (or the mosaic of all cameras) between two clip times (0 to 8 is the clip; negative times are the background before it, when available).',
     'parameters': {'type': 'object', 'properties': {'view': {'type': 'string', 'enum': list(VIEWS)}, 'start_s': {'type': 'number'}, 'end_s': {'type': 'number'},
                    'frames': {'type': 'integer', 'minimum': 1, 'maximum': 8}}, 'required': ['view', 'start_s', 'end_s', 'frames']}}},
    {'type': 'function', 'function': {'name': 'zoom', 'description': 'One frame of one camera at a clip time, cropped to a box given as fractions of width and height, enlarged.',
     'parameters': {'type': 'object', 'properties': {'view': {'type': 'string', 'enum': [v for v in VIEWS if v != 'all']}, 'time_s': {'type': 'number'},
                    'x0': {'type': 'number'}, 'y0': {'type': 'number'}, 'x1': {'type': 'number'}, 'y1': {'type': 'number'}}, 'required': ['view', 'time_s', 'x0', 'y0', 'x1', 'y1']}}},
    {'type': 'function', 'function': {'name': 'sensors', 'description': "One person's body signals over the 8 second clip (not the background), one row per second (relative units; 0 = that person's usual level in this recording).",
     'parameters': {'type': 'object', 'properties': {'person': {'type': 'string', 'enum': ['P1', 'P2']}}, 'required': ['person']}}},
    {'type': 'function', 'function': {'name': 'answer', 'description': 'Give the final answer.',
     'parameters': {'type': 'object', 'properties': {'letter': {'type': 'string', 'enum': ['A', 'B', 'C', 'D']}, 'probability_A': {'type': 'integer', 'minimum': 0, 'maximum': 100}},
                    'required': ['letter', 'probability_A']}}}]


HEARD = {'type': 'function', 'function': {'name': 'heard', 'description': 'What was said from the background before the clip up to NOW: one line per utterance that had ENDED by NOW, with its clip time and who spoke to whom.',
         'parameters': {'type': 'object', 'properties': {}, 'required': []}}}


def heard_table(root, it, H):
    """reviewed speech labels of the episode that end by the question time, inside [t0 - H, t1]; clip times as in look()"""
    import glob
    f = glob.glob(f'{root}/*/sessions/{it["session"]}/labels/labels.json')
    if not f: return 'No speech labels for this recording.'
    L = json.load(open(f[0])); fps = L.get('fps', 30); rows = []
    for x in L['items']:
        if x.get('layer') != 'speech' or x.get('deleted') or x.get('status') != 'reviewed': continue
        a0, a1 = x['t0'] / fps, x['t1'] / fps
        if a1 <= it['t1'] and a1 >= it['t0'] - H:
            rows.append((a0, f"{a0 - it['t0']:+.1f} to {a1 - it['t0']:+.1f} s  {x.get('actor', '?')} to {(x.get('props') or {}).get('addressee') or '?'}: {((x.get('props') or {}).get('text') or '').strip()}"))
    return '\n'.join(r for _, r in sorted(rows)) if rows else 'Nothing was said in this window (or no utterance had ended by NOW).'


class Clip:
    def __init__(s, bundle, it):
        import cv2
        s.cv2 = cv2; f = Path(bundle) / 'clips' / it['session'] / f'{it["t0"]:.2f}_{it["t1"]:.2f}.mp4'; cap = cv2.VideoCapture(str(f)); s.fr = []
        ok, x = cap.read()
        while ok: s.fr.append(x); ok, x = cap.read()
        cap.release()
        if not s.fr: raise RuntimeError(f'no frames in {f}')
        s.H = 0.0; s.fh = []                                  # v6 context items: the 30 s before the clip, at clip times -H .. 0
        h = (it.get('ctx') or {}).get('hist')
        if h and h[1] - h[0] >= 1:
            fh = Path(bundle) / 'clips' / it['session'] / f'{h[0]:.2f}_{h[1]:.2f}.mp4'
            if fh.exists():
                cap = cv2.VideoCapture(str(fh)); ok, x = cap.read()
                while ok: s.fh.append(x); ok, x = cap.read()
                cap.release(); s.H = float(h[1] - h[0]) if s.fh else 0.0
        s.fps = len(s.fr) / WIN; s.lay = json.load(open(Path(bundle) / 'tiles' / f'{it["session"]}.json')); s.sc = s.fr[0].shape[1] / s.lay['width']

    def frame(s, view, t):
        im = s.fh[min(len(s.fh) - 1, max(0, int((t + s.H) * len(s.fh) / s.H)))] if (t < 0 and s.fh) else s.fr[min(len(s.fr) - 1, max(0, int(max(t, 0) * s.fps)))]; tid = VIEWS[view]
        if tid:
            T = next((x for x in s.lay['tiles'] if x['id'] == tid), None)
            if T is None: return None
            im = im[int(T['y'] * s.sc):int((T['y'] + T['h']) * s.sc), int(T['x'] * s.sc):int((T['x'] + T['w']) * s.sc)]
        return im

    def jpg(s, im, side):
        h, w = im.shape[:2]; k = side / max(h, w); im = s.cv2.resize(im, (int(w * k), int(h * k)), interpolation=s.cv2.INTER_AREA if k < 1 else s.cv2.INTER_CUBIC)
        return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(s.cv2.imencode('.jpg', im, [s.cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()).decode()}}


def sensor_table(data, it, person):
    import sensor_baseline as SB
    S = SB.load(str(Path(data) / 'packs' / it['session'])); i1 = int(it['t1'] * SB.R); i0 = i1 - int(WIN * SB.R); rows = []
    names = [('semg', 'wrist_muscle'), ('acc_dev', 'wrist_motion'), ('gyro', 'head_rotation'), ('gazespeed', 'gaze_speed'), ('wristspeedL', 'left_hand_speed'),
             ('wristspeedR', 'right_hand_speed'), ('speaker', 'speaking')]
    have = [(c, n) for c, n in names if S.get((person, c)) is not None and i1 <= len(S[(person, c)]) and i0 >= 0]
    if not have: return f'No sensor rows for {person} in this clip.'
    out = ['second | ' + ' | '.join(n for _, n in have)]
    for k in range(int(WIN)):
        vals = []
        for c, _ in have:
            x = S[(person, c)]; h = x[:i1]; med = np.median(h); mad = np.median(np.abs(h - med)) * 1.4826 + 1e-6
            vals.append(f'{float(np.clip((x[i0 + k * SB.R:i0 + (k + 1) * SB.R].mean() - med) / mad, -10, 10)):+.1f}')
        out.append(f'{k}-{k + 1} | ' + ' | '.join(vals))
    return '\n'.join(out)


def call(K, body):
    err = ''
    for attempt in range(5):
        try:
            rq = urllib.request.Request(URL, json.dumps(body).encode(), {'Authorization': 'Bearer ' + K, 'Content-Type': 'application/json'})
            d = json.load(urllib.request.urlopen(rq, timeout=240))
            if 'error' in d: raise RuntimeError(str(d['error'])[:300])
            return d
        except urllib.error.HTTPError as e:
            err = f'HTTP {e.code}: {e.read()[:300].decode("utf8", "replace")}'
            if e.code in (400, 401, 402, 403, 404): break
        except Exception as e: err = f'{type(e).__name__}: {e}'[:300]
        time.sleep(3 * 2 ** attempt)
    raise RuntimeError(err)


def solve(a, K, it):
    C = Clip(a.bundle, it); opts = '\n'.join(f'{l}. {o}' for l, o in zip('ABCD', it['options'])); cost = 0.0; trace = []
    import wording_v6 as W6
    tools = TOOLS[:3] + ([HEARD] if a.plus else []) + TOOLS[3:]; need = 3 if a.plus else 0
    hist = (f' Before the clip you also have {C.H:.0f} seconds of background at clip times -{C.H:.0f} to 0; the question is about the 8 second clip.' if C.H else '')
    sys_ = ('You watch two people (P1 and P2) doing a physical task, recorded by a head camera on each person and by room cameras. You have an 8 second clip: '
            'clip time 0 is 8 seconds ago and clip time 8 is NOW. Nothing after NOW exists.' + hist + ' Decide what you need to look at, use the tools, then call `answer`. '
            f'You may make at most {a.max_calls} tool calls before answering. probability_A is your probability, 0 to 100, that option A is correct.'
            + (' Before you answer you must inspect at least 3 times, and at least one inspection must cover the background before the clip (negative clip times) when it exists. '
               '`heard` returns what was said; use it when the task depends on an instruction or a remark.' if a.plus else ''))
    ot = ([-0.8 * C.H, -0.3 * C.H] if C.H else []) + [1, 3, 5, 7]
    first = [C.jpg(C.frame('all', t), 640) for t in ot]; v6 = (W6.views(it, 'all') or '') + W6.context(it, video=False)
    msgs = [{'role': 'system', 'content': sys_},
            {'role': 'user', 'content': first + [{'type': 'text', 'text': (v6 if it.get('wv') == 6 else 'The mosaic shows the head cameras of P1 and P2 on top, room cameras below.\n') + f'{len(ot)} small overview frames of the mosaic at clip times '
                                                                         + ', '.join(f'{t:.0f}' for t in ot) + f' s.\n\n{it["question"]}\n{opts}'}]}]
    for step in range(a.max_calls + 2):
        force = step >= a.max_calls
        body = dict(model=a.model, messages=msgs, tools=tools, max_tokens=1500, temperature=0, usage={'include': True})
        if force: body['tool_choice'] = {'type': 'function', 'function': {'name': 'answer'}}
        d = call(K, body); cost += float((d.get('usage') or {}).get('cost') or 0); m = d['choices'][0]['message']; tcs = m.get('tool_calls') or []
        msgs.append({k: v for k, v in m.items() if k in ('role', 'content', 'tool_calls') and v is not None})
        if not tcs:                                           # answered in text instead of the tool: parse it, or ask once more
            mm = re.search(r'\b([A-D])\b\D{0,6}(\d{1,3})?', m.get('content') or '')
            if mm and step > 0: return mm.group(1), (int(mm.group(2)) / 100 if mm.group(2) else None), cost, trace
            msgs.append({'role': 'user', 'content': 'Use the tools, then call `answer`.'}); continue
        imgs = []
        for tc in tcs:
            fn = tc['function']['name']
            try: g = json.loads(tc['function'].get('arguments') or '{}')
            except ValueError: g = {}
            if fn == 'answer':
                seen_hist = (not C.H) or any((t[0] == 'look' and float(t[1].get('start_s', 0)) < 0) or (t[0] == 'zoom' and float(t[1].get('time_s', 0)) < 0) or t[0] == 'heard' for t in trace)
                if need and not force and (len(trace) < need or not seen_hist):
                    msgs.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': 'Not yet: inspect at least 3 times, including the background before the clip, then answer.'}); continue
                return str(g.get('letter', '')).strip()[:1], (min(100, max(0, int(g.get('probability_A', 50)))) / 100), cost, trace
            trace.append([fn, g]); res = 'done'
            try:
                if fn == 'look':
                    t0 = min(WIN, max(-C.H, float(g['start_s']))); t1 = min(WIN, max(t0, float(g['end_s']))); n = min(8, max(1, int(g['frames'])))
                    ts = [t0 + (t1 - t0) * (k + 0.5) / n for k in range(n)]; fr = [C.frame(g['view'], min(t, WIN - 0.05)) for t in ts]
                    if fr[0] is None: res = f'This recording has no camera {g["view"]}.'
                    else: imgs += [C.jpg(f, 896 if g['view'] == 'all' else 640) for f in fr]; res = f'{n} frames of {g["view"]} at clip times ' + ', '.join(f'{t:.1f}' for t in ts) + ' s follow in the next message.'
                elif fn == 'zoom':
                    f = C.frame(g['view'], max(-C.H, min(float(g['time_s']), WIN - 0.05)))
                    if f is None: res = f'This recording has no camera {g["view"]}.'
                    else:
                        h, w = f.shape[:2]; x0, x1 = sorted((min(1, max(0, float(g['x0']))), min(1, max(0, float(g['x1']))))); y0, y1 = sorted((min(1, max(0, float(g['y0']))), min(1, max(0, float(g['y1'])))))
                        if x1 - x0 < 0.05 or y1 - y0 < 0.05: res = 'The box is too small.'
                        else: imgs.append(C.jpg(f[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)], 640)); res = 'The enlarged crop follows in the next message.'
                elif fn == 'sensors': res = sensor_table(a.data, it, g.get('person', it['view_actor']))
                elif fn == 'heard' and a.plus: res = heard_table(a.labels_root, it, C.H)
                else: res = 'Unknown tool.'
            except Exception as e: res = f'Bad arguments: {type(e).__name__}'
            msgs.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': res})
        left = a.max_calls - len(trace)
        note = f'You have {max(0, left)} tool calls left before you must call `answer`.' if left > 0 else 'No tool calls left: call `answer` now.'
        msgs.append({'role': 'user', 'content': imgs + [{'type': 'text', 'text': note}]})
    return '', None, cost, trace


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('items'); ap.add_argument('--bundle', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--model', default='anthropic/claude-opus-5.5'); ap.add_argument('--out', required=True); ap.add_argument('--max-calls', type=int, default=8)
    ap.add_argument('-j', type=int, default=4); ap.add_argument('--cap', type=float, default=80.0); ap.add_argument('--ledger', default='or_spend_agent.json')
    ap.add_argument('--env'); ap.add_argument('--limit', type=int)
    ap.add_argument('--plus', action='store_true', help="variant: must inspect >= 3 times incl. the background, and a `heard` tool with what was said (cond 'agent+heard')")
    ap.add_argument('--labels-root', default='/projects/aclab-egoexo'); a = ap.parse_args()
    K = os.environ.get('OPENROUTER_API_KEY')
    if not K and a.env:
        for l in open(a.env):
            if l.startswith('OPENROUTER_API_KEY='): K = l.split('=', 1)[1].strip().strip('"')
    if not K: sys.exit('no OPENROUTER_API_KEY')
    items = [i for i in map(json.loads, open(a.items)) if i.get('elig', True)][:a.limit]; tag = a.model.split('/')[-1]
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set(); todo = [i for i in items if i['id'] not in done]
    f = open(a.out, 'a'); st = dict(n=0, cost=0.0, err=0); stop = threading.Event(); t = time.time()

    def spend(add):
        L = json.load(open(a.ledger)) if os.path.exists(a.ledger) else {}
        k_ = f'{tag}|agent' + ('+heard' if a.plus else ''); L[k_] = round(L.get(k_, 0) + add, 6); json.dump(L, open(a.ledger + '.tmp', 'w'), indent=1); os.replace(a.ledger + '.tmp', a.ledger); return sum(L.values())

    def work(it):
        if stop.is_set(): return
        try: pred, p, cost, trace = solve(a, K, it); raw = 'agent'
        except Exception as e: pred, p, cost, trace, raw = '', None, 0.0, [], f'ERROR {type(e).__name__}: {e}'[:300]
        with LOCK:
            if spend(cost) >= a.cap: stop.set()
            st['n'] += 1; st['cost'] += cost
            if raw.startswith('ERROR'): st['err'] += 1
            else: f.write(json.dumps({'id': it['id'], 'model': tag, 'cond': 'agent+heard' if a.plus else 'agent', 'pred': pred, 'raw': raw, 'p': [p, round(1 - p, 4)] if p is not None else None,
                                      'n_calls': len(trace), 'trace': trace, 'cost': round(cost, 5), 'pv': 2}) + '\n'); f.flush()
            if st['n'] % 10 == 0 or raw.startswith('ERROR'): print(f'{st["n"]}/{len(todo)} {time.time() - t:.0f}s ${st["cost"]:.2f} errors {st["err"]}  {it["id"]} -> {pred!r} calls {len(trace)} {raw[:120] if raw != "agent" else ""}', flush=True)
    print(f'{tag} agent: {len(todo)} to do of {len(items)}', flush=True)
    with ThreadPoolExecutor(a.j) as ex: list(ex.map(work, todo))
    print(f'done: {st["n"]} questions, ${st["cost"]:.2f}, {st["err"]} errors{"; STOPPED at the cap" if stop.is_set() else ""}')


if __name__ == '__main__':
    main()
