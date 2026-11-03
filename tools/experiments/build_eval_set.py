import os
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from matplotlib.lines import Line2D

from config import Config
from Scene import Scene
from Results.ResultBuilder import ResultBuilder
from Sensors.Sensors import CameraSensor
from tools.CameraVisualizer import CameraVisualizer

PATH       = r'E:/scenes/val_scenes'
RUNS_DIR   = r'E:/runs'
OUT        = r'E:/eval_set_v2'
REUSE_FROM = r'E:/eval_set/annotation_template.csv'
METHODS    = ['3d', '2d', 'bev', 'dist', 'dist_score']

SEED = 42
PLAN = {'disagree': 40, 'agree_match': 30, 'agree_none': 30}
BALANCE_CLASSES = False
MAX_PER_SCENE = 4
KEY = ['Scene', 'Frame', 'Sys_TrackID']
RADIUS = 6.0
MARGIN = 200

METHOD_RGB = {'3d': (255, 0, 255), '2d': (255, 140, 0), 'bev': (0, 200, 255),
              'dist': (255, 215, 0), 'dist_score': (128, 0, 255)}
CAM_TH = [9, 7, 5, 3, 1]
BEV_LW = [7, 5.5, 4, 2.5, 1]

norm = lambda x: str(int(float(x)))
short = lambda s: s.astype(str).str[:4].str.lower()


def build_table():
    base = None
    for m in METHODS:
        d = pd.read_pickle(os.path.join(RUNS_DIR, m, 'paired_adatrack.pkl'))
        d = d[d['Sys_PosX'].notna() & d['Sys_TrackID'].notna()].copy()
        d['Sys_TrackID'] = d['Sys_TrackID'].map(norm)
        ok = d['Paired']
        d['ref_' + m] = np.where(ok, short(d['Ref_Instance']), 'none')
        d['iou_' + m] = d['IoU']
        d = d.drop_duplicates(KEY)
        if base is None:
            base = d[KEY + ['Sys_Class', 'Sys_Probability', 'Sample token', 'ref_' + m, 'iou_' + m]]
        else:
            base = base.merge(d[KEY + ['ref_' + m, 'iou_' + m]], on=KEY, how='inner')

    refs = base[['ref_' + m for m in METHODS]]
    base = base.copy()
    base['grp'] = np.where(refs.nunique(axis=1) > 1, 'disagree',
                           np.where((refs == 'none').all(axis=1), 'agree_none', 'agree_match'))
    return base


def take(df, n):
    df = df.sample(frac=1, random_state=SEED)
    df = df.groupby(['Scene', 'Frame']).head(1)
    df = df.groupby('Scene').head(MAX_PER_SCENE)
    if BALANCE_CLASSES:
        g = df.groupby('Sys_Class')
        per = max(1, n // max(1, g.ngroups))
        out = pd.concat([x.head(per) for _, x in g])
        rest = df.drop(out.index)
        out = pd.concat([out, rest.head(max(0, n - len(out)))])
        return out.head(n)
    return df.head(n)


def obj(r):
    return {k: r[k] for k in ['PosX', 'PosY', 'PosZ', 'Yaw', 'Pitch', 'Roll', 'Width', 'Length', 'Height']}


def footprint(r):
    l, w, yaw = r['Length'] / 2, r['Width'] / 2, r['Yaw']
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[l, w], [l, -w], [-l, -w], [-l, w]])
    return pts @ np.array([[c, -s], [s, c]]).T + np.array([r['PosX'], r['PosY']])


def _legend_text(m, partner, iou):
    return f"{m}: " + ('none' if partner == 'none' else f"{partner} IoU {iou:.2f}")


def render_bev(tgt, adat, refs_, ego_xy, row, matches):
    ex, ey = ego_xy
    rot = np.pi / 2 - np.arctan2(tgt['PosY'] - ey, tgt['PosX'] - ex)
    c, s = np.cos(rot), np.sin(rot)
    R = np.array([[c, -s], [s, c]])
    ctr = np.array([tgt['PosX'], tgt['PosY']])
    tf = lambda P: (np.atleast_2d(P) - ctr) @ R.T

    fig, ax = plt.subplots(figsize=(5.6, 5.6), dpi=100)

    def draw(r, color, lw, label=None):
        fp = footprint(r)
        ax.add_patch(MplPoly(tf(fp), closed=True, fill=False, ec=color, lw=lw, zorder=3))
        c0, f = tf([r['PosX'], r['PosY']])[0], tf(fp[:2].mean(axis=0))[0]
        ax.plot([c0[0], f[0]], [c0[1], f[1]], color=color, lw=lw, zorder=3)
        if label:
            ax.text(c0[0], c0[1], label, color=color, fontsize=8, ha='center', va='bottom', zorder=4)
        return c0

    near = lambda r: np.hypot(r['PosX'] - tgt['PosX'], r['PosY'] - tgt['PosY']) <= RADIUS
    partners = {p for p, _ in matches.values() if p != 'none'}

    for _, r in adat.iterrows():
        if norm(r['TrackID']) != row['Sys_TrackID'] and near(r):
            draw(r, 'tab:blue', 1, f"ID {norm(r['TrackID'])}")

    centers = {}
    for _, r in refs_.iterrows():
        inst = str(r['Instance'])[:4].lower()
        if near(r) or inst in partners:
            centers[inst] = draw(r, 'tab:green', 1.5, inst)
            ax.plot([0, centers[inst][0]], [0, centers[inst][1]], color='grey', ls=':', lw=0.7, zorder=1)

    for i, m in enumerate(METHODS):
        partner, _ = matches[m]
        if partner in centers:
            ax.plot([0, centers[partner][0]], [0, centers[partner][1]],
                    color=np.array(METHOD_RGB[m]) / 255, lw=BEV_LW[i], solid_capstyle='round', zorder=2)
    draw(tgt, 'red', 2.5, f"ID {row['Sys_TrackID']}")

    ax.legend(handles=[Line2D([0], [0], color=np.array(METHOD_RGB[m]) / 255, lw=3,
                              label=_legend_text(m, *matches[m])) for m in METHODS],
              fontsize=7, loc='lower left')
    lim = RADIUS + 2
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ego_d = np.hypot(tgt['PosX'] - ex, tgt['PosY'] - ey)
    ax.set_title(f"{row['case_id']} {row['Sys_Class']} p={row['Sys_Probability']:.2f} | {ego_d:.0f} m od ego",
                 fontsize=9)
    ax.annotate('', xy=(lim - 1, -lim + 3.5), xytext=(lim - 1, -lim + 0.5),
                arrowprops=dict(arrowstyle='->', color='k'))
    ax.text(lim - 3.2, -lim + 1.2, 'od ego', fontsize=7)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3][..., ::-1].copy()
    plt.close(fig)
    return img


def render_case(scene, row, path, matches):
    """matches: {metoda: (partner_4znaki_albo_'none', iou)}"""
    tok = row['Sample token']
    adat = scene.adatrack_data[scene.adatrack_data['Sample token'] == tok]
    refs_ = scene.labeling_data[scene.labeling_data['Sample token'] == tok]
    match = adat[adat['TrackID'].map(norm) == row['Sys_TrackID']]
    if match.empty:
        return False
    tgt = match.iloc[0]

    entries = [e for e in scene.sample_data
               if e['sample_token'] == tok and e['is_key_frame']
               and isinstance(scene.sensors.get(e['calibrated_sensor_token']), CameraSensor)]
    best = None
    for e in entries:
        cam = scene.sensors[e['calibrated_sensor_token']]
        ego = scene.ego_pose[e['ego_pose_token']]
        vis = CameraVisualizer(cam, os.path.join(scene.scene_path, scene.scene_name, e['filename']))
        pix = vis.project_object(obj(tgt), ego)
        if pix is None:
            continue
        c, (h, w) = pix.mean(axis=0), vis.img.shape[:2]
        if 0 <= c[0] < w and 0 <= c[1] < h:
            sc_ = -abs(c[0] - w / 2)
            if best is None or sc_ > best[0]:
                best = (sc_, vis, ego, pix)
    if best is None:
        return False
    _, vis, ego, pix = best

    near = lambda r: np.hypot(r['PosX'] - tgt['PosX'], r['PosY'] - tgt['PosY']) <= RADIUS
    partners = {p for p, _ in matches.values() if p != 'none'}
    tc = CameraVisualizer._pt(pix.mean(axis=0))

    for _, r in adat.iterrows():
        if norm(r['TrackID']) != row['Sys_TrackID'] and near(r):
            vis.draw_box(vis.project_object(obj(r), ego), (255, 0, 0), 1)

    ref_px = {}
    for _, r in refs_.iterrows():
        inst = str(r['Instance'])[:4].lower()
        if near(r) or inst in partners:
            p = vis.project_object(obj(r), ego)
            vis.draw_box(p, (0, 255, 0), 2)
            vis.draw_label(p, inst, (0, 255, 0))
            if p is not None:
                ref_px[inst] = CameraVisualizer._pt(p.mean(axis=0))

    for i, m in enumerate(METHODS):
        partner, _ = matches[m]
        rc = ref_px.get(partner)
        if tc is not None and rc is not None:
            r_, g_, b_ = METHOD_RGB[m]
            cv2.line(vis.img, tc, rc, (b_, g_, r_), CAM_TH[i])

    vis.draw_box(pix, (0, 0, 255), 4)
    vis.draw_label(pix, f"ID {row['Sys_TrackID']}", (0, 0, 255))

    h, w = vis.img.shape[:2]
    x0, y0 = max(0, int(pix[:, 0].min()) - MARGIN), max(0, int(pix[:, 1].min()) - MARGIN)
    x1, y1 = min(w, int(pix[:, 0].max()) + MARGIN), min(h, int(pix[:, 1].max()) + MARGIN)
    crop = vis.img[y0:y1, x0:x1].copy()
    for i, m in enumerate(METHODS):
        r_, g_, b_ = METHOD_RGB[m]
        txt = _legend_text(m, *matches[m])
        cv2.putText(crop, txt, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(crop, txt, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (b_, g_, r_), 1)

    bev = render_bev(tgt, adat, refs_, scene.ego_xy[tok], row, matches)
    H = max(crop.shape[0], 560)
    rs = lambda im: cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.hstack([rs(crop), rs(bev)]))
    return True


if __name__ == '__main__':
    base = build_table()
    print(base['grp'].value_counts())

    old = None
    if REUSE_FROM:
        old = pd.read_csv(REUSE_FROM, dtype=str, sep=None, engine='python')
        keys = old[['case_id', 'Scene', 'Frame', 'Sys_TrackID']].copy()
        keys['Frame'] = keys['Frame'].astype(int)
        keys['Sys_TrackID'] = keys['Sys_TrackID'].map(norm)
        sel = keys.merge(base, on=KEY, how='left')
        lost = sel['Sample token'].isna()
        if lost.any():
            print(f'UWAGA: {lost.sum()} przypadków ze starego arkusza nie ma w nowych danych:',
                  sel.loc[lost, 'case_id'].tolist())
            sel = sel[~lost]
    else:
        sel = pd.concat([take(base[base.grp == g], n) for g, n in PLAN.items()])
        sel = sel.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
        sel['case_id'] = [f'c{i:03d}' for i in range(len(sel))]
    print(sel['grp'].value_counts())

    cfg = Config(path=PATH, detr_score_threshold=0.3, adatrack_score_threshold=0.3)
    os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)

    rendered = set()
    for sc, grp in sel.groupby('Scene'):
        scene = Scene(os.path.join(cfg.path, sc), cfg, ResultBuilder.CLASS_MAP)
        scene.build_scene()
        for _, row in grp.iterrows():
            matches = {m: (row['ref_' + m], row['iou_' + m]) for m in METHODS}
            if render_case(scene, row, os.path.join(OUT, 'images', f"{row['case_id']}.jpg"), matches):
                rendered.add(row['case_id'])

    sel = sel[sel['case_id'].isin(rendered)]
    print(f'wyrenderowano {len(sel)} przypadków')

    ann = sel[['case_id', 'Scene', 'Frame', 'Sys_TrackID', 'Sys_Class', 'Sys_Probability']].copy()
    ann['image'] = 'images/' + ann['case_id'] + '.jpg'
    for c in ['detection_quality', 'correct_ref', 'notes']:
        ann[c] = ann['case_id'].map(old.set_index('case_id')[c]).fillna('') if old is not None else ''
    ann.to_csv(os.path.join(OUT, 'annotation_template.csv'), index=False)

    cols = ['case_id', 'grp'] + [c for m in METHODS for c in ('ref_' + m, 'iou_' + m)]
    sel[cols].to_csv(os.path.join(OUT, 'methods_hidden.csv'), index=False)