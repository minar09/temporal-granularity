#!/usr/bin/env python3
"""Recompute the paper's main tables from the per-scene scores in data/ and check them against the
values printed in the paper. Needs only numpy (no GPU, no videos).

    python evaluation/reproduce_tables.py            # print and check everything
    python evaluation/reproduce_tables.py --quiet    # only the check summary

Scenes: the one-minute set has 25 scenes; the near-duplicate scene (flag in data/scenes_60s.csv) is
excluded from every analysis, leaving 24. The two-minute set has 20 scenes.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import holm, paired  # noqa: E402

DATA = HERE.parent / 'data'
SC = DATA / 'scores'
SIZES = (1, 3, 6)
DURS = ('60s', '120s')
MIN_STATIC = 0.05            # hand-drawn masks: scenes whose still area is below 5% are skipped
failures, checked = [], [0]


def check(name, value, printed, digits):
    """value rounded to `digits` must equal the printed number."""
    checked[0] += 1
    if value is None or round(value, digits) != round(printed, digits):
        failures.append(f'{name}: computed {value}, paper {printed}')


def scene_ids(dur):
    rows = list(csv.DictReader(open(DATA / f'scenes_{dur}.csv')))
    return [r['scene_id'] for r in rows if r['excluded_near_duplicate'] != '1']


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def family(per_scene):
    """The paper's family: nine specialist-versus-base contrasts at equal size, Holm-adjusted.
    per_scene: {scene: {config: value}}. Returns {'S{t}@{d}': result}."""
    rows = []
    for d in SIZES:
        for t in SIZES:
            a, b = f'S{t}@{d}', f'base@{d}'
            diffs = [v[a] - v[b] for v in per_scene.values() if v.get(a) is not None and v.get(b) is not None]
            rows.append((a, paired(diffs) if len(diffs) >= 5 else {'n': len(diffs), 'p_perm': 1.0}))
    adj = holm([r.get('p_perm', 1.0) for _, r in rows])
    return {lab: {**r, 'p_holm': p} for (lab, r), p in zip(rows, adj)}


# ------------------------------------------------------------------ Tables 2 and 8: the matrix
MATRIX = {  # printed: drift, background motion, late foreground motion, persistence
    '60s': {'base@1': (10.70, 7.387, 0.837, 1.070), 'S1@1': (9.68, 4.271, 0.577, 1.066),
            'S3@1': (9.34, 7.374, 0.897, 0.873), 'S6@1': (7.97, 6.934, 1.256, 0.666),
            'base@3': (5.58, 4.652, 0.605, 0.960), 'S1@3': (4.25, 3.172, 0.518, 1.127),
            'S3@3': (4.70, 2.404, 0.520, 1.096), 'S6@3': (4.11, 2.165, 0.418, 0.909),
            'base@6': (8.21, 6.014, 0.625, 0.843), 'S1@6': (9.37, 3.465, 0.495, 0.957),
            'S3@6': (7.56, 2.994, 0.615, 0.992), 'S6@6': (3.25, 2.438, 0.446, 0.909)},
    '120s': {'base@1': (11.37, 17.270, 1.545, 1.011), 'S1@1': (9.74, 8.331, 0.597, 0.854),
             'S3@1': (13.72, 12.789, 1.557, 0.742), 'S6@1': (15.07, 11.980, 1.828, 0.557),
             'base@3': (8.40, 11.281, 0.969, 0.878), 'S1@3': (7.01, 4.445, 0.488, 0.929),
             'S3@3': (5.45, 4.971, 0.496, 0.705), 'S6@3': (7.16, 4.111, 0.632, 0.832),
             'base@6': (9.65, 8.815, 0.819, 0.931), 'S1@6': (14.43, 4.432, 0.411, 0.829),
             'S3@6': (9.27, 4.506, 0.764, 0.915), 'S6@6': (6.15, 3.280, 0.464, 0.752)},
}


def load_matrix(dur):
    keep = set(scene_ids(dur))
    out = {}
    for r in csv.DictReader(open(SC / f'matrix_v11_{dur}.csv')):
        if r['scene_id'] in keep:
            out.setdefault(r['config'], {})[r['scene_id']] = {
                k: (float(r[k]) if r[k] not in ('', 'None') else None) for k in ('fBD', 'NBF', 'MCFF_late', 'FP')}
    return out


def table_matrix(dur, quiet):
    m = load_matrix(dur)
    if not quiet:
        print(f'\nMatrix, {dur} ({len(scene_ids(dur))} scenes): drift %, bg motion (1e-3 width/s), late fg px, persistence')
    for cfg, printed in MATRIX[dur].items():
        v = m[cfg].values()
        row = (mean(x['fBD'] for x in v), mean(x['NBF'] for x in v) * 8,   # stored per sampled pair; 8 Hz
               mean(x['MCFF_late'] for x in v), mean(x['FP'] for x in v))
        for name, val, pr, dg in zip(('drift', 'motion', 'late', 'persist'), row, printed, (2, 3, 3, 3)):
            check(f'matrix {dur} {cfg} {name}', val, pr, dg)
        if not quiet:
            print(f'  {cfg:7s} ' + '  '.join(f'{x:7.3f}' for x in row))


# ------------------------------------------------------------------ Table 4: shared-noise matrix
COUPLED = {  # printed: own-region drift, foreground motion, raw PSNR; by inference size 1, 3, 6
    'base': ((9.33, 5.24, 7.68), (1.68, 0.36, 0.45), (13.19, 16.10, 15.17)),
    'S1': ((7.79, 4.50, 10.79), (0.54, 0.37, 0.37), (12.26, 14.59, 14.26)),
    'S3': ((6.41, 4.33, 10.22), (1.35, 0.41, 0.32), (11.19, 14.03, 13.55)),
    'S6': ((12.34, 2.79, 5.45), (1.34, 0.28, 0.30), (9.89, 15.00, 13.98)),
}
COUPLED_CONTRASTS = [  # own size minus other size: mean, CI low, CI high, Holm p
    ('S1', 1, 3, 3.29, -0.31, 7.03, 0.294), ('S1', 1, 6, -3.00, -7.30, 1.14, 0.294),
    ('S3', 3, 1, -2.08, -4.70, 0.02, 0.294), ('S3', 3, 6, -5.89, -10.20, -1.97, 0.052),
    ('S6', 6, 1, -6.89, -12.71, -1.51, 0.143), ('S6', 6, 3, 2.67, 0.55, 4.97, 0.143),
]


def load_json_scenes(folder, dur):
    keep = set(scene_ids(dur))
    out = {}
    for f in sorted((SC / folder / dur).glob('[0-9][0-9].json')):
        sid = f'{dur}/{f.stem}'
        if sid in keep:
            out[sid] = json.loads(f.read_text())['configs']
    return out


def table_coupled(quiet):
    recs = load_json_scenes('shared_noise', '60s')
    keys = ('own_mask_fBD_recomputed', 'fg_flow_comp_late_px_per_pair', 'psnr_late_vs_source')
    if not quiet:
        print(f'\nShared-noise matrix, 60s ({len(recs)} scenes): drift / fg motion / raw PSNR at sizes 1, 3, 6')
    for who, printed in COUPLED.items():
        row = [[mean(r[f'{who}@{d}'][k] for r in recs.values()) for d in SIZES] for k in keys]
        for k, vals, prs in zip(keys, row, printed):
            for d, v, p in zip(SIZES, vals, prs):
                check(f'shared-noise {who}@{d} {k}', v, p, 2)
        if not quiet:
            print(f'  {who:5s} ' + ' | '.join(' '.join(f'{x:6.2f}' for x in vals) for vals in row))
    res = []
    for who, own, other, *_ in COUPLED_CONTRASTS:
        k = 'own_mask_fBD_recomputed'
        diffs = [r[f'{who}@{own}'][k] - r[f'{who}@{other}'][k] for r in recs.values()
                 if r[f'{who}@{own}'][k] is not None and r[f'{who}@{other}'][k] is not None]
        res.append(paired(diffs))
    adj = holm([r['p_perm'] for r in res])
    for (who, own, other, m, lo, hi, p), r, q in zip(COUPLED_CONTRASTS, res, adj):
        check(f'shared-noise contrast {who} {own}-{other} mean', r['mean'], m, 2)
        check(f'shared-noise contrast {who} {own}-{other} ci_lo', r['ci95'][0], lo, 2)
        check(f'shared-noise contrast {who} {own}-{other} ci_hi', r['ci95'][1], hi, 2)
        check(f'shared-noise contrast {who} {own}-{other} holm', q, p, 3)
        if not quiet:
            print(f'  {who} {own}@{own} - {who}@{other}: {r["mean"]:+.2f} [{r["ci95"][0]:+.2f}, {r["ci95"][1]:+.2f}] Holm p={q:.3f}')


# Two-minute repeat (text of Sect. 4.1): Holm-significant own-size contrasts, the largest Holm p among them
COUPLED_120S_SIGNIFICANT = {('S1', 1, 6), ('S3', 3, 1), ('S6', 6, 1)}
COUPLED_120S_MAX_P = 0.038


def text_coupled_120s(quiet):
    recs = load_json_scenes('shared_noise', '120s')
    k = 'own_mask_fBD_recomputed'
    res = []
    for who, own, other, *_ in COUPLED_CONTRASTS:
        res.append(paired([r[f'{who}@{own}'][k] - r[f'{who}@{other}'][k] for r in recs.values()
                           if r[f'{who}@{own}'][k] is not None and r[f'{who}@{other}'][k] is not None]))
    adj = holm([r['p_perm'] for r in res])
    sig = {c[:3] for c, q in zip(COUPLED_CONTRASTS, adj) if q < .05}
    check('two-minute repeat: significant own-size contrasts', float(sig == COUPLED_120S_SIGNIFICANT), 1, 0)
    check('two-minute repeat: largest significant Holm p', max(q for q in adj if q < .05), COUPLED_120S_MAX_P, 3)
    if not quiet:
        print(f'\nShared-noise repeat, 120s ({len(recs)} scenes): own-size drift contrasts')
        for (who, own, other, *_), r, q in zip(COUPLED_CONTRASTS, res, adj):
            print(f'  {who} {own}@{own} - {who}@{other}: {r["mean"]:+.2f} Holm p={q:.3f}')


# ------------------------------------------------------------------ Table 5: size-6 specialist vs base
SIZE6 = {  # (column, dur): {measure: (printed mean, n, bold)}
    ('video', '60s'): {'drift': (-4.97, 24, 1), 'disp': (-4.10, 22, 1), 'motion': (-0.18, 24, 1),
                       'psnr': (-1.14, 24, 0), 'psnr_aff': (0.63, 24, 0), 'lpips': (-0.073, 24, 1)},
    ('video', '120s'): {'drift': (-3.50, 20, 0), 'disp': (-4.63, 16, 1), 'motion': (-0.39, 20, 1),
                        'psnr': (-1.71, 20, 1), 'psnr_aff': (0.39, 20, 0), 'lpips': (-0.028, 20, 0)},
    ('expert', '60s'): {'drift': (-7.27, 8, 0), 'disp': (-7.88, 8, 0), 'motion': (-0.25, 14, 1),
                        'psnr': (0.17, 14, 0), 'psnr_aff': (1.66, 14, 0), 'lpips': (-0.153, 14, 1)},
    ('expert', '120s'): {'drift': (-9.62, 10, 1), 'disp': (-7.86, 12, 1), 'motion': (-0.23, 13, 1),
                         'psnr': (-1.05, 13, 0), 'psnr_aff': (0.34, 13, 0), 'lpips': (-0.013, 13, 0)},
    ('author', '60s'): {'drift': (-0.26, 12, 0), 'disp': (-0.52, 12, 0), 'motion': (-0.19, 15, 1),
                        'psnr': (-0.46, 15, 0), 'psnr_aff': (1.01, 15, 0), 'lpips': (-0.137, 15, 1)},
    ('author', '120s'): {'drift': (-9.90, 11, 1), 'disp': (-9.76, 11, 1), 'motion': (-0.17, 12, 1),
                         'psnr': (-1.56, 12, 0), 'psnr_aff': (0.39, 12, 0), 'lpips': (-0.039, 12, 0)},
}
DIGITS = {'drift': 2, 'disp': 2, 'motion': 2, 'psnr': 2, 'psnr_aff': 2, 'lpips': 3}


def video_region_values(dur):
    """{measure: {scene: {config: value}}} on regions found in the videos."""
    keep = scene_ids(dur)
    m = load_matrix(dur)
    cs = load_json_scenes('common_support', dur)
    out = {k: {} for k in DIGITS}
    for sid in keep:
        cfgs = list(cs[sid])
        out['drift'][sid] = {c: m[c][sid]['fBD'] for c in cfgs}
        out['disp'][sid] = {c: cs[sid][c]['shared_fBD_source_ref'] for c in cfgs}
        out['motion'][sid] = {c: cs[sid][c]['fg_flow_comp_late_px_per_pair'] for c in cfgs}
        out['psnr'][sid] = {c: cs[sid][c]['psnr_late_vs_source'] for c in cfgs}
        for k in ('psnr_aff', 'lpips'):
            out[k][sid] = {c: mean(json.loads((SC / f'common_frames/{dur}/{sid[-2:]}_{c}.json').read_text())
                                   ['frames'][k]) for c in cfgs}
    return out


def hand_mask_values(who, dur):
    man = json.loads((DATA / f'hand_masks/{who}/manifest.json').read_text())
    folder = SC / f'hand_masks_{who}'
    out = {k: {} for k in DIGITS}
    for it in man['items']:
        key = it['key']
        if it['status'] == 'unusable' or not key.startswith(dur + '/'):
            continue
        d = folder / key
        rec = {f.name[:-7]: (json.loads(f.read_text()), json.loads((d / f'{f.name[:-7]}_B.json').read_text()))
               for f in d.glob('*_A.json')}
        if rec['base@6'][0]['static_frac'] < MIN_STATIC:
            continue
        for k, (part, field) in {'drift': ('A', 'orb_first_ref'), 'disp': ('B', 'orb'), 'motion': ('A', 'act'),
                                 'psnr': ('B', 'psnr'), 'psnr_aff': ('B', 'psnr_aff'), 'lpips': ('B', 'lpips')}.items():
            out[k][key] = {c: (a[field] if part == 'A' else mean(b['frames'][field])) for c, (a, b) in rec.items()}
    return out


def table_size6(quiet):
    if not quiet:
        print('\nSize-6 specialist minus base, both at size 6: mean (n), * = Holm p < .05 over nine contrasts')
    for (col, dur), printed in SIZE6.items():
        vals = video_region_values(dur) if col == 'video' else hand_mask_values(col, dur)
        line = []
        for k, (pm, pn, bold) in printed.items():
            r = family(vals[k])['S6@6']
            check(f'size6 {col} {dur} {k} mean', r['mean'], pm, DIGITS[k])
            check(f'size6 {col} {dur} {k} n', r['n'], pn, 0)
            check(f'size6 {col} {dur} {k} significant', float(r['p_holm'] < .05), bold, 0)
            line.append(f'{k} {r["mean"]:+.{DIGITS[k]}f}{"*" if r["p_holm"] < .05 else ""} ({r["n"]})')
        if not quiet:
            print(f'  {col:6s} {dur:4s} ' + '  '.join(line))


# ------------------------------------------------------------------ Table 7: robustness checks
CHECKS = {  # row: {(measure, dur): (printed mean, significant)}
    'Same scenes': {('own', '60s'): (-2.3, 0), ('disp', '60s'): (-3.6, 0), ('motion', '60s'): (-0.40, 1)},
    'New seed': {('own', '60s'): (-5.2, 1), ('own', '120s'): (-3.9, 1), ('disp', '60s'): (-5.6, 1),
                 ('disp', '120s'): (-3.0, 0), ('motion', '60s'): (-0.18, 1), ('motion', '120s'): (-0.34, 1)},
    'Shared noise': {('own', '60s'): (-2.0, 0), ('disp', '60s'): (-3.3, 1), ('motion', '60s'): (-0.15, 1),
                     ('own', '120s'): (-4.7, 1), ('disp', '120s'): (-4.8, 1), ('motion', '120s'): (-0.27, 1)},
    'Point tracker': {('disp', '60s'): (-1.4, 1), ('disp', '120s'): (-2.6, 1)},
    "expert's masks": {('disp', '60s'): (-2.0, 0), ('disp', '120s'): (-1.9, 0)},
    "author's masks": {('disp', '60s'): (-1.7, 1), ('disp', '120s'): (-3.2, 0)},
}


def checks_rows():
    rows = {}
    # Same scenes: first minute of the two-minute videos; the paper's nine-contrast family
    recs = [json.loads(f.read_text()) for f in sorted((SC / 'same_scenes_first_minute').glob('*.json'))]
    r = {}
    for m, k in (('own', 'own_mask_fBD'), ('disp', 'disp_source_ref'), ('motion', 'fg_flow_comp')):
        r[(m, '60s')] = family({x['scene']: {a: c[k] for a, c in x['configs'].items()} for x in recs})['S6@6']
    rows['Same scenes'] = (r, 'p_holm')
    # New seed: one contrast per cell, S6@6 minus base@6 with seed 1000
    r = {}
    for dur in DURS:
        keep = set(scene_ids(dur))
        recs = [json.loads(f.read_text()) for f in sorted((SC / 'new_seed').glob(f'{dur}_*.json'))]
        recs = [x for x in recs if x['scene'] in keep]
        for m, k in (('own', 'own_mask_fBD'), ('disp', 'disp_source_ref'), ('motion', 'fg_flow_comp')):
            a, b = 'S6@6_seed1000', 'base@6_seed1000'
            r[(m, dur)] = paired([x['configs'][a][k] - x['configs'][b][k] for x in recs
                                  if x['configs'][a][k] is not None and x['configs'][b][k] is not None])
    rows['New seed'] = (r, 'p_perm')
    # Shared noise: one contrast per cell
    r = {}
    for dur in DURS:
        recs = load_json_scenes('shared_noise', dur)
        for m, k in (('own', 'own_mask_fBD_recomputed'), ('disp', 'shared_fBD_source_ref'),
                     ('motion', 'fg_flow_comp_late_px_per_pair')):
            r[(m, dur)] = paired([x['S6@6'][k] - x['base@6'][k] for x in recs.values()
                                  if x['S6@6'][k] is not None and x['base@6'][k] is not None])
    rows['Shared noise'] = (r, 'p_perm')
    # Point tracker on three region types; the paper's family
    for lab, reg in (('Point tracker', 'shared'), ("expert's masks", 'expert'), ("author's masks", 'author')):
        r = {}
        for dur in DURS:
            keep = set(scene_ids(dur))
            recs = [json.loads(f.read_text()) for f in sorted((SC / 'point_tracker').glob(f'{dur}_*.json'))]
            per = {x['scene']: {a: (c[reg] or {}).get('disp') for a, c in x['configs'].items()}
                   for x in recs if x['scene'] in keep and x['eligible'][reg]}
            r[('disp', dur)] = family(per)['S6@6']
        rows[lab] = (r, 'p_holm')
    return rows


def table_checks(quiet):
    if not quiet:
        print('\nRobustness checks, S6@6 minus base@6: mean (p, n), * = significant')
    for lab, (r, pk) in checks_rows().items():
        for cell, (pm, bold) in CHECKS[lab].items():
            v = r[cell]
            check(f'checks {lab} {cell} mean', v['mean'], pm, 2 if cell[0] == 'motion' else 1)
            check(f'checks {lab} {cell} significant', float(v[pk] < .05), bold, 0)
        if not quiet:
            print(f'  {lab:15s} ' + '  '.join(f'{m}@{d} {v["mean"]:+.2f}{"*" if v[pk] < .05 else ""} '
                                             f'(p={v[pk]:.3f}, n={v["n"]})' for (m, d), v in r.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quiet', action='store_true')
    q = ap.parse_args().quiet
    for dur in DURS:
        table_matrix(dur, q)
    table_coupled(q)
    text_coupled_120s(q)
    table_size6(q)
    table_checks(q)
    print(f'\n{checked[0] - len(failures)}/{checked[0]} printed values reproduced.')
    for f in failures:
        print('  MISMATCH', f)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
