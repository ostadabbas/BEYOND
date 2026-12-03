"""Shared view/identity sentences for wording version 6 items (it['wv'] == 6). One source for run.py, or_run.py and the human form."""
ALL = ('The images combine synchronized camera views; each view has its name in its lower-left corner ("P1 ego" and "P2 ego" are the head cameras, '
       '"Exo" views are room cameras). P1 and P2 identify people, not positions in the image. A person\'s head camera shows what that person sees, '
       'not the person wearing it. A person may appear in another person\'s head-camera view or a room-camera view when within that camera\'s field of view.\n')
EGO = "These images come from {p}'s head camera. They show what {p} sees, not {p}.\n"
EXO = 'These images come from the room cameras. P1 and P2 identify people, not positions in the image.\n'


def views(it, cond):
    """extra prompt text for wording v6; '' for older items (their prompts stay byte-identical)"""
    if it.get('wv') != 6: return None
    c = cond.split('+')[0]
    return ALL if c == 'all' else EGO.format(p=it.get('view_actor', 'P1')) if c == 'ego' else EXO if c == 'exo' else ''


HIST_F = 12                                 # frames for the 30 s of history (one every 2.5 s); the clip keeps its own frames


def context(it, n_hist=None, n_clip=None, video=True):
    """Text for items that carry it['ctx'] (mk_v6c.jsonl): the task's steps, the current step, and how history and clip are laid out.
    The same sentences go to people (human form) and models. '' when the item has no context."""
    c = it.get('ctx')
    if not c: return ''
    s = ''
    if c.get('steps'): s += 'Steps of this task, in order: ' + '; '.join(f'({k + 1}) {x}' for k, x in enumerate(c['steps'])) + '.\n'
    if c.get('step'): s += f"Current step of {it.get('view_actor', 'the person asked about')}: {c['step']}.\n"
    d = c['hist'][1] - c['hist'][0]
    if video and d >= 1:
        s += (f'The first {n_hist} frames show the {d:.0f} seconds before the clip, evenly spaced, as background. The last {n_clip} frames are the 8-second clip '
              'the question is about.\n') if n_hist else f'The video first shows the {d:.0f} seconds before the clip as background, then the 8-second clip the question is about.\n'
    return s
