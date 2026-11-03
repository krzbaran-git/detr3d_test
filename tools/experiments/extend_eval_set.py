import os
import pandas as pd

from config import Config
from Scene import Scene
from Results.ResultBuilder import ResultBuilder
from build_eval_set import (build_table, take, render_case, norm, METHODS, PATH, OUT, SEED)

ANNOTATED = os.path.join(OUT, 'annotated.csv')
N_EXTRA = 50
PLAN_EXTRA = {'disagree': 20, 'agree_match': 15, 'agree_none': 15}
EXTRA_CLASSES = None

if __name__ == '__main__':
    done = pd.read_csv(ANNOTATED, dtype=str, sep=None, engine='python')
    done['Frame'] = done['Frame'].astype(int)
    used_frames = set(zip(done['Scene'], done['Frame']))
    next_id = max(int(c[1:]) for c in done['case_id']) + 1

    base = build_table()
    base = base[[(s, f) not in used_frames for s, f in zip(base['Scene'], base['Frame'])]]   # nowe klatki
    if EXTRA_CLASSES:
        base = base[base['Sys_Class'].isin(EXTRA_CLASSES)]
    print('pula do losowania:', len(base), '\n', base['grp'].value_counts())

    sel = pd.concat([take(base[base.grp == g], n) for g, n in PLAN_EXTRA.items()])
    if len(sel) < N_EXTRA:
        sel = pd.concat([sel, take(base.drop(sel.index), N_EXTRA - len(sel))])
    sel = sel.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    sel['case_id'] = [f'c{next_id + i:03d}' for i in range(len(sel))]
    print(sel['grp'].value_counts())

    cfg = Config(path=PATH, detr_score_threshold=0.3, adatrack_score_threshold=0.3)
    rendered = set()
    for sc, grp in sel.groupby('Scene'):
        scene = Scene(os.path.join(cfg.path, sc), cfg, ResultBuilder.CLASS_MAP)
        scene.build_scene()
        for _, row in grp.iterrows():
            matches = {m: (row['ref_' + m], row['iou_' + m]) for m in METHODS}
            if render_case(scene, row, os.path.join(OUT, 'images', f"{row['case_id']}.jpg"), matches):
                rendered.add(row['case_id'])
    sel = sel[sel['case_id'].isin(rendered)]
    print(f'wyrenderowano {len(sel)} nowych przypadków')

    ann = sel[['case_id', 'Scene', 'Frame', 'Sys_TrackID', 'Sys_Class', 'Sys_Probability']].copy()
    ann['image'] = 'images/' + ann['case_id'] + '.jpg'
    ann['detection_quality'] = ''
    ann['correct_ref'] = ''
    ann['notes'] = ''
    ann.to_csv(os.path.join(OUT, 'annotation_extra.csv'), index=False)

    path_h = os.path.join(OUT, 'methods_hidden.csv')
    cols = ['case_id', 'grp'] + [c for m in METHODS for c in ('ref_' + m, 'iou_' + m)]
    old_h = pd.read_csv(path_h, dtype=str)
    pd.concat([old_h, sel[cols].astype(str)]).drop_duplicates('case_id', keep='first') \
        .to_csv(path_h, index=False)