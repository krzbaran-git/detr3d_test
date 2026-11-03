import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import Config

OUT      = r'E:/eval_set_v2'
RUNS_DIR = r'E:/runs'
METHODS  = ['3d', '2d', 'bev', 'dist']
DIST_METHODS = {'dist'}
DIST_THR = Config().dist_threshold
GROUPS = {'OVERALL': None, **Config().class_groups}
KEY = ['Scene', 'Frame', 'Sys_TrackID']
LEVELS = {0: ('bad', 'red'), 1: ('mediocre', 'orange'), 2: ('good', 'green')}
norm = lambda x: str(int(float(x)))


def load_data():
    ann = pd.read_csv(os.path.join(OUT, 'annotated.csv'), dtype=str, sep=None, engine='python')
    n0 = len(ann)
    ann = ann[ann['notes'].fillna('').str.strip() == ''].copy()
    print(f'pominięto {n0 - len(ann)} wierszy z komentarzami, zostało {len(ann)}')

    ann['q'] = ann['detection_quality'].astype(int)
    ann['Frame'] = ann['Frame'].astype(int)
    ann['Sys_TrackID'] = ann['Sys_TrackID'].map(norm)

    hid = pd.read_csv(os.path.join(OUT, 'methods_hidden.csv'), dtype=str)
    df = ann.merge(hid, on='case_id', how='left')
    for m in METHODS:
        df['iou_' + m] = pd.to_numeric(df['iou_' + m], errors='coerce')

    for m in DIST_METHODS & set(METHODS):
        d = pd.read_pickle(os.path.join(RUNS_DIR, m, 'paired_adatrack.pkl'))
        d = d[d['Sys_PosX'].notna() & d['Sys_TrackID'].notna()].copy()
        d['Sys_TrackID'] = d['Sys_TrackID'].map(norm)
        d['dist_' + m] = np.hypot(d['Sys_PosX'] - d['Ref_PosX'], d['Sys_PosY'] - d['Ref_PosY'])
        d = d.drop_duplicates(KEY)[KEY + ['dist_' + m]]
        df = df.merge(d, on=KEY, how='left')

    for m in METHODS:                                                    # x tylko dla sparowanych
        src = df['dist_' + m] if m in DIST_METHODS else df['iou_' + m]
        df['x_' + m] = src.where(df['ref_' + m] != 'none')
    return df


def plot_method(ax, df, m, tag=''):
    use_dist = m in DIST_METHODS
    x = df['x_' + m]
    has = x.notna().to_numpy()
    rng = np.random.default_rng(0)

    if use_dist:
        none_x, xmax = DIST_THR * 1.12, DIST_THR * 1.25
        xv = x.fillna(none_x).to_numpy()
        spread = 0.02 * DIST_THR
        ticks = list(np.arange(0, DIST_THR + 1e-9, 0.5))
        labels = [f'{t:.2g}' for t in ticks]
        ticks.append(none_x); labels.append(f'>{DIST_THR:g}')
    else:
        none_x, xmax = 0.0, 1.03
        xv = x.fillna(none_x).to_numpy()
        spread = 0.012
        ticks = list(np.linspace(0, 1, 6))
        labels = [f'{t:.2g}' for t in ticks]

    xv = xv + np.where(has, 0, rng.uniform(-spread, spread, len(df)))
    y = df['q'].to_numpy() + rng.uniform(-0.15, 0.15, len(df))
    colors = [LEVELS[q][1] for q in df['q']]

    ax.scatter(xv, y, c=colors, s=45, edgecolor='k', linewidth=0.4, alpha=0.85, zorder=3)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.05 * xmax, xmax)
    ax.set_yticks(list(LEVELS))
    ax.set_yticklabels([LEVELS[k][0] for k in LEVELS])
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel('odległość środków XY [m]' if use_dist else 'IoU')
    ax.set_title(f'{tag}{m}  (n={len(df)})', fontsize=10)
    ax.grid(alpha=0.3, zorder=0)


if __name__ == '__main__':
    df_all = load_data()
    os.makedirs(os.path.join(OUT, 'plots'), exist_ok=True)
    handles = [Line2D([0], [0], marker='o', ls='', mfc=c, mec='k', label=l) for l, c in LEVELS.values()]

    for gname, classes in GROUPS.items():
        df = df_all if classes is None else df_all[df_all['Sys_Class'].isin(classes)]
        if df.empty:
            print(f'{gname}: brak przypadków, pomijam')
            continue
        print(f'{gname}: n={len(df)}')

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, m in zip(axes.ravel(), METHODS):
            plot_method(ax, df, m)
        fig.suptitle(f'{gname} (n={len(df)})', fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(os.path.join(OUT, 'plots', f'quality_vs_match_{gname}_grid.png'), dpi=200)
        plt.close(fig)

        for m in METHODS:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            plot_method(ax, df, m, tag=f'{gname} – ')
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, 'plots', f'quality_vs_match_{gname}_{m}.png'), dpi=200)
            plt.close(fig)

        for m in METHODS:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            plot_method(ax, df, m, tag=f'{gname} – ')
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, 'plots', f'quality_vs_match_{gname}_{m}.png'), dpi=200)
            plt.close(fig)
    print('zapisano w', os.path.join(OUT, 'plots'))