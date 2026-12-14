import os
import copy
import pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from config import Config
from Scene import Scene
from Results.ResultBuilder import ResultBuilder
from tools.ObjectsMatcher import ObjectsMatcherPerClass

OUT = r'E:/ap_variants'
CACHE = os.path.join(OUT, 'ap_data.pkl')          # usuń, jeśli zmienisz config albo dane
IOU_THR = 0.35                                     # próg TP dla wariantów IoU
DIST_NUSC = (0.5, 1.0, 2.0, 4.0)                   # progi odległości jak w nuScenes
DIST_TP = 2.0                                      # próg, przy którym nuScenes liczy błędy TP

# warianty liczone przez matchery toolchaina (kolejność parowania: score)
IOU_VARIANTS = {'3D IoU 0.35': '3d', 'BEV IoU 0.35': 'bev', 'Thesis config': None}
VEHICLES = ['car', 'truck', 'bus', 'trailer']


def variant_cfg(base, measure):
    c = copy.deepcopy(base)
    if measure is not None:                        # None = konfiguracja z config.py (3d + dist)
        c.matching = measure
        c.class_matching = {k: measure for k in base.class_matching}
    return c


def to_arrays(df, class_map=None, with_prob=True):
    cls = df['Class'].map(class_map).to_numpy() if class_map else df['Class'].to_numpy()
    return {'cls': cls,
            'prob': df['Probability'].to_numpy(float) if with_prob else None,
            'xy': df[['PosX', 'PosY']].to_numpy(float),
            'wlh': df[['Width', 'Length', 'Height']].to_numpy(float),
            'yaw': df['Yaw'].to_numpy(float),
            'vel': df[['VelX', 'VelY']].to_numpy(float)}


# ---------- 1. zbieranie danych (raz, potem cache) ----------
def collect():
    base = Config(detr_score_threshold=0.0, adatrack_score_threshold=0.0,
                  match_order='score', visualize=False)
    matchers = {n: ObjectsMatcherPerClass(variant_cfg(base, m)) for n, m in IOU_VARIANTS.items()}

    scenes = sorted(d for d in os.listdir(base.path)
                    if d.startswith('scene-')
                    and os.path.exists(os.path.join(base.path, d, 'results_nusc_detr3d.json'))
                    and os.path.exists(os.path.join(base.path, d, 'results_nusc.json')))

    data = {'DETR': [], 'ADATRACK': []}
    for d in tqdm(scenes, desc='Scenes'):
        sc = Scene(os.path.join(base.path, d), base, ResultBuilder.CLASS_MAP)
        sc.build_scene()
        ref_all = sc.labeling_data
        for model, dets in (('DETR', sc.detr_data), ('ADATRACK', sc.adatrack_data)):
            tokens = list(dict.fromkeys([*dets['Sample token'].unique(), *ref_all['Sample token'].unique()]))
            sys_s = {t: dets[dets['Sample token'] == t].reset_index(drop=True) for t in tokens}
            ref_s = {t: ref_all[ref_all['Sample token'] == t].reset_index(drop=True) for t in tokens}

            pairs = {}
            for name, m in matchers.items():
                cands = Parallel(n_jobs=base.n_jobs)(
                    delayed(m.candidates)(sys_s[t], ref_s[t]) for t in tokens)
                pairs[name] = [m.greedy(c, sys_s[t]['Probability'].to_numpy(float), nr=len(ref_s[t]))
                               for t, c in zip(tokens, cands)]

            for i, t in enumerate(tokens):
                data[model].append({'sys': to_arrays(sys_s[t]),
                                    'ref': to_arrays(ref_s[t], ResultBuilder.CLASS_MAP, with_prob=False),
                                    **{f'pairs:{n}': pairs[n][i] for n in matchers}})
    return data


# ---------- 2. AP w definicji nuScenes ----------
def ap_nusc(tp, prob, npos):
    if npos == 0:
        return np.nan
    if len(tp) == 0:
        return 0.0
    o = np.argsort(-prob, kind='stable')
    tp = tp[o].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    prec, rec = ctp / (ctp + cfp), ctp / npos
    p = np.interp(np.linspace(0, 1, 101), rec, prec, right=0)
    p = p[11:] - 0.1                               # tylko recall > 0.1 i precyzja > 0.1
    p[p < 0] = 0
    return p.mean() / 0.9


def match_dist(f, cls, thr):
    """Parowanie jak w nuScenes: ta sama klasa, malejący score, najbliższa wolna referencja."""
    s, r = f['sys'], f['ref']
    si = np.where(s['cls'] == cls)[0]
    ri = np.where(r['cls'] == cls)[0]
    tp = np.zeros(len(si), bool)
    pair = -np.ones(len(si), int)
    if len(si) == 0 or len(ri) == 0:
        return si, tp, pair
    d = np.linalg.norm(s['xy'][si][:, None] - r['xy'][ri][None], axis=2)
    taken = np.zeros(len(ri), bool)
    for k in np.argsort(-s['prob'][si], kind='stable'):
        dk = np.where(taken, np.inf, d[k])
        j = int(np.argmin(dk))
        if dk[j] <= thr:
            taken[j], tp[k], pair[k] = True, True, ri[j]
    return si, tp, pair


def tp_from_pairs(f, name, cls):
    s, r = f['sys'], f['ref']
    si = np.where(s['cls'] == cls)[0]
    hit = np.zeros(len(s['cls']), bool)
    for a, b, v in f[f'pairs:{name}']:
        if v >= IOU_THR and s['cls'][a] == r['cls'][b]:
            hit[a] = True
    return si, hit[si]


def tp_errors(s, r, si, pair):
    m = pair >= 0
    a, b = si[m], pair[m]
    if len(a) == 0:
        return dict(ATE=np.nan, ASE=np.nan, AOE=np.nan, AVE=np.nan)
    ate = np.linalg.norm(s['xy'][a] - r['xy'][b], axis=1)
    inter = np.prod(np.minimum(s['wlh'][a], r['wlh'][b]), axis=1)
    union = np.prod(s['wlh'][a], axis=1) + np.prod(r['wlh'][b], axis=1) - inter
    ase = 1 - inter / union
    dy = np.abs((s['yaw'][a] - r['yaw'][b] + np.pi) % (2 * np.pi) - np.pi)
    ave = np.linalg.norm(s['vel'][a] - r['vel'][b], axis=1)
    return dict(ATE=ate, ASE=ase, AOE=dy, AVE=ave)


def evaluate(frames, classes):
    npos = {c: sum(int((f['ref']['cls'] == c).sum()) for f in frames) for c in classes}
    rows, tp_rows = [], []

    # warianty odległościowe (własne parowanie jak w nuScenes)
    dist_ap = {}
    for thr in DIST_NUSC + (1.5,):
        dist_ap[thr] = {}
        for c in classes:
            tps, probs = [], []
            errs = {k: [] for k in ('ATE', 'ASE', 'AOE', 'AVE')}
            for f in frames:
                si, tp, pair = match_dist(f, c, thr)
                tps.append(tp)
                probs.append(f['sys']['prob'][si])
                if thr == DIST_TP:
                    e = tp_errors(f['sys'], f['ref'], si, pair)
                    for k in errs:
                        if not np.isscalar(e[k]):
                            errs[k].append(e[k])
            dist_ap[thr][c] = ap_nusc(np.concatenate(tps), np.concatenate(probs), npos[c])
            if thr == DIST_TP:
                tp_rows.append({'Class': c, **{k: np.nanmean(np.concatenate(v)) if v else np.nan
                                               for k, v in errs.items()}})

    rows.append({'Variant': 'nuScenes (0.5/1/2/4 m)',
                 **{c: np.mean([dist_ap[t][c] for t in DIST_NUSC]) for c in classes}})
    for t in DIST_NUSC + (1.5,):
        rows.append({'Variant': f'center distance {t} m', **dist_ap[t]})

    # warianty IoU / konfiguracja pracy (parowanie toolchaina)
    iou_ap = {}
    for name in IOU_VARIANTS:
        ap = {}
        for c in classes:
            tps, probs = [], []
            for f in frames:
                si, tp = tp_from_pairs(f, name, c)
                tps.append(tp)
                probs.append(f['sys']['prob'][si])
            ap[c] = ap_nusc(np.concatenate(tps), np.concatenate(probs), npos[c])
        iou_ap[name] = ap
        label = 'Thesis config (sequential)' if name == 'Thesis config' else name
        rows.append({'Variant': label, **ap})

    # konfiguracja pracy złożona: pojazdy z 3D IoU, VRU z odległości 1.5 m
    rows.append({'Variant': 'Thesis config (composed)',
                 **{c: iou_ap['3D IoU 0.35'][c] if c in VEHICLES else dist_ap[1.5][c] for c in classes}})

    ap_df = pd.DataFrame(rows).set_index('Variant')
    ap_df['mAP'] = ap_df[classes].mean(axis=1)

    tp_df = pd.DataFrame(tp_rows).set_index('Class')
    m = tp_df.mean()
    mAP = ap_df.loc['nuScenes (0.5/1/2/4 m)', 'mAP']
    nds = (5 * mAP + sum(1 - min(1, m[k]) for k in ('ATE', 'ASE', 'AOE', 'AVE'))) / 9   # bez mAAE
    return ap_df, tp_df, nds


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CACHE):
        data = pickle.load(open(CACHE, 'rb'))
    else:
        data = collect()
        pickle.dump(data, open(CACHE, 'wb'))

    classes = [c for c, on in Config().eval_classes.items() if on]
    with pd.ExcelWriter(os.path.join(OUT, 'ap_variants.xlsx')) as w:
        for model, frames in data.items():
            ap_df, tp_df, nds = evaluate(frames, classes)
            print(f'\n===== {model} =====')
            print(ap_df.round(3).to_string())
            print('\nTP errors (center distance 2 m):')
            print(tp_df.round(3).to_string())
            print('mean:', tp_df.mean().round(3).to_dict())
            print(f'NDS without mAAE: {nds:.3f}')
            ap_df.to_excel(w, sheet_name=f'{model}_AP')
            tp_df.to_excel(w, sheet_name=f'{model}_TP')
