"""Paired evaluation on identical layouts. Truth is only available to the evaluator."""
import json
from pathlib import Path
import numpy as np
from perception import capture, locate, DetectionError
from scene import BALL
from task import baseline

POLICIES = ('fixed', 'rgb', 'oracle')


def evaluate(lab, renderer, seed, policy):
    lab.reset(seed)
    row = dict(seed=seed, policy=policy, score=0, success=False, phases={})

    def select():
        actual = lab.d.body('paper').xpos.copy()
        row['initial_m'] = actual.tolist()
        if policy in ('rgb','rgb-inward'):
            rgb, calibration = capture(lab, renderer)
            xyz, pixel, area = locate(rgb, calibration)
            row.update(pixel=pixel, mask_area=area)
        elif policy == 'fixed':
            xyz = BALL
        elif policy == 'oracle':
            xyz = actual
        else:
            raise ValueError('unknown policy')
        row['target_m'] = xyz.tolist()
        row['xy_error_mm'] = float(np.linalg.norm(xyz[:2]-actual[:2])*1000)
        return xyz

    try:
        for phase, state in baseline(lab, select=select, inward=policy=='rgb-inward'):
            row['phases'][phase] = dict(score=state['score'], contact=state['left_contact'],
                                        tcp_m=state['left_tcp_world'],
                                        paper_m=lab.d.body('paper').xpos.tolist())
    except DetectionError as exc:
        row['error'] = str(exc)
    except RuntimeError as exc:
        if str(exc) != 'Fall or invalid physical state':
            raise
        row['error'] = str(exc)
    row.update(score=lab.score, success=lab.score==100 and 'error' not in row,
               sonic_steps=lab.sonic.steps, min_pelvis_m=float(lab.min_z))
    return row


def batch(seeds):
    import mujoco as mj
    from control import Lab
    lab = Lab()
    rows = []
    with mj.Renderer(lab.m, 360, 640) as renderer:
        for seed in seeds:
            pair = [evaluate(lab, renderer, seed, p) for p in POLICIES]
            if any(r.get('initial_m') != pair[0].get('initial_m') for r in pair):
                raise RuntimeError('unmatched initial conditions')
            print(seed, [r['score'] for r in pair], flush=True)
            rows.extend(pair)
    return rows


def benchmark(first, count, workers):
    import multiprocessing as mp
    if first < 0 or count < 1 or first + count > 2**32 or not 1 <= workers <= 8:
        raise ValueError('invalid seed range or workers')
    seeds = list(range(first, first+count))
    workers = min(workers, count)
    if workers == 1:
        rows = batch(seeds)
    else:
        with mp.get_context('spawn').Pool(workers) as pool:
            parts = pool.map(batch, [seeds[i::workers] for i in range(workers)])
        rows = sorted((r for part in parts for r in part), key=lambda r:r['seed'])
    summary = {}
    for policy in POLICIES:
        items = [r for r in rows if r['policy']==policy]
        errors = [r['xy_error_mm'] for r in items if 'xy_error_mm' in r]
        summary[policy] = dict(
            episodes=len(items), successes=sum(r['success'] for r in items),
            mean_score=float(np.mean([r['score'] for r in items])),
            mean_xy_mm=float(np.mean(errors)) if errors else None,
            max_xy_mm=max(errors, default=None),
            failed_seeds=[r['seed'] for r in items if not r['success']],
            missing_targets=len(items)-len(errors))
    stem = Path('tmp') / f'paired-{first}-{count}'
    stem.with_suffix('.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    text = json.dumps(summary, indent=2, allow_nan=False)
    stem.with_suffix('.json').write_text(text+'\n')
    print(text)
