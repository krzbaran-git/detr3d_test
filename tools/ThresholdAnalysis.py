import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class ThresholdAnalysis:

    def __init__(self, cfg, class_map: dict):
        self.cfg = cfg
        self.class_map = class_map

    def _prep(self, paired_df: pd.DataFrame) -> pd.DataFrame:
        df = paired_df.copy()
        df['IoU'] = pd.to_numeric(df['IoU'], errors='coerce')
        df['Prob'] = pd.to_numeric(df['Sys_Probability'], errors='coerce')
        df['Ref_Class_Mapped'] = df['Ref_Class'].map(self.class_map)
        df['Is_Sys'] = df['Sys_Class'].notna()
        df['Is_Ref'] = df['Ref_Class_Mapped'].notna()
        df['Hit'] = (df['Paired'].astype(bool)
                     & (df['IoU'] >= self.cfg.iou_threshold)
                     & (df['Sys_Class'] == df['Ref_Class_Mapped']))
        return df

    def _score_grid(self, prob: np.ndarray) -> np.ndarray:
        grid = np.array(self.cfg.sweep_thresholds, dtype=float)
        pmin = np.nanmin(prob)
        below = grid[grid <= pmin]
        start = below.max() if len(below) else grid.min()
        return grid[grid >= start]

    def sweep(self, paired_df: pd.DataFrame) -> pd.DataFrame:
        df = self._prep(paired_df)
        keys = ['Scene', 'Sample token'] if 'Scene' in df.columns else ['Sample token']
        n_frames = max(len(df[keys].drop_duplicates()), 1)

        prob = df['Prob'].to_numpy(dtype=float)
        hit = df['Hit'].to_numpy()
        scores = self._score_grid(prob)

        groups = {'OVERALL': None, **self.cfg.class_groups}
        rows = []
        for name, members in groups.items():
            if members is None:
                ref_mask, sys_mask = df['Is_Ref'].to_numpy(), df['Is_Sys'].to_numpy()
            else:
                ref_mask = df['Ref_Class_Mapped'].isin(members).to_numpy()
                sys_mask = df['Sys_Class'].isin(members).to_numpy()
            n_ref = int(ref_mask.sum())
            if members is not None and n_ref == 0 and not sys_mask.any():
                continue

            for ts in scores:
                keep = sys_mask & (prob >= ts)
                n_sys = int(keep.sum())
                tp = int((keep & hit).sum())
                p = tp / n_sys if n_sys else np.nan
                r = tp / n_ref if n_ref else np.nan
                f1 = 2 * p * r / (p + r) if (p == p and r == r and (p + r) > 0) else np.nan
                rows.append({'Class': name, 'Score_thr': round(float(ts), 2),
                             'Sys': n_sys, 'GT': n_ref, 'TP': tp,
                             'Precision': p, 'Recall': r, 'F1': f1,
                             'Dets_per_frame': n_sys / n_frames,
                             'GT_per_frame': n_ref / n_frames})
        return pd.DataFrame(rows)

    def sweep_exact(self, frames: list) -> pd.DataFrame:
        from collections import Counter
        from tools.ObjectsMatcher import ObjectsMatcherPerClass

        matcher = ObjectsMatcherPerClass(self.cfg)
        iou_thr = self.cfg.iou_threshold
        n_frames = max(len(frames), 1)

        n_ref = Counter()
        for f in frames:
            n_ref.update(c for c in f['ref_cls'] if isinstance(c, str))

        scores = self._score_grid(np.concatenate([f['prob'] for f in frames]))
        groups = {'OVERALL': None, **self.cfg.class_groups}

        rows = []
        for ts in scores:
            n_sys, tp = Counter(), Counter()
            for f in frames:
                keep = f['prob'] >= ts
                n_sys.update(f['sys_cls'][keep].tolist())
                pairs = matcher.greedy(f['cands'], f['prob'], thr=ts, nr=len(f['ref_cls']))
                for s, r, v in pairs:
                    if v >= iou_thr and f['sys_cls'][s] == f['ref_cls'][r]:
                        tp[f['sys_cls'][s]] += 1

            for name, members in groups.items():
                pick = (lambda c: True) if members is None else (lambda c, m=members: c in m)
                g_ref = sum(v for c, v in n_ref.items() if pick(c))
                g_sys = sum(v for c, v in n_sys.items() if pick(c))
                g_tp = sum(v for c, v in tp.items() if pick(c))
                if members is not None and g_ref == 0 and g_sys == 0:
                    continue
                p = g_tp / g_sys if g_sys else np.nan
                r = g_tp / g_ref if g_ref else np.nan
                f1 = 2 * p * r / (p + r) if (p == p and r == r and (p + r) > 0) else np.nan
                rows.append({'Class': name, 'Score_thr': round(float(ts), 2),
                             'Sys': g_sys, 'GT': g_ref, 'TP': g_tp,
                             'Precision': p, 'Recall': r, 'F1': f1,
                             'Dets_per_frame': g_sys / n_frames,
                             'GT_per_frame': g_ref / n_frames})
        return pd.DataFrame(rows)

    @staticmethod
    def _annotate(ax, df, color):
        for _, r in df.iterrows():
            v = r['Score_thr']
            if np.isfinite(r['Precision']) and np.isfinite(r['Recall']) and abs(v * 10 - round(v * 10)) < 1e-6:
                ax.annotate(f'{v:.1f}', (r['Recall'], r['Precision']), fontsize=7, color=color,
                            xytext=(3, 3), textcoords='offset points')

    def export(self, sweeps: dict, output_dir: str):

        os.makedirs(output_dir, exist_ok=True)

        with pd.ExcelWriter(os.path.join(output_dir, 'threshold_sweep.xlsx')) as writer:
            for name, df in sweeps.items():
                df.to_excel(writer, sheet_name=name, index=False)

        for group in ['OVERALL', 'VEHICLES', 'VRU']:
            fig, ax = plt.subplots(figsize=(6.5, 6))
            for name, df in sweeps.items():
                g = df[df['Class'] == group].sort_values('Score_thr')
                if g.empty:
                    continue
                ax.plot(g['Recall'], g['Precision'], marker='o', ms=3, label=name)
                for _, r in g.iterrows():                       # etykiety progów co 0.1
                    if abs(r['Score_thr'] * 10 - round(r['Score_thr'] * 10)) < 1e-6:
                        ax.annotate(f"{r['Score_thr']:.1f}", (r['Recall'], r['Precision']),
                                    textcoords='offset points', xytext=(4, 4), fontsize=7)
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f'PR – {group} (IoU ≥ {self.cfg.iou_threshold})')
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(output_dir, f'PR_{group}.png'), dpi=200)
            plt.close(fig)