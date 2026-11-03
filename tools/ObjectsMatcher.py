import numpy as np
import pandas as pd

from tools.IoU import IoU3D, IoU2D, IoUBEV

HEADING_REJECT = (np.radians(70), np.radians(110))


def _empty():
    return np.array([], int), np.array([], int), np.array([], float), np.array([], float)


class ObjectsMatcher:

    def __init__(self, cfg):
        self.class_params   = cfg.class_params
        self.default_params = cfg.default_params
        self.iou_samples    = cfg.iou_samples
        self.order = 'cost' if getattr(cfg, 'match_order', 'iou') == 'iou' else 'score'

    def candidates(self, sys_df, ref_df, **ctx):
        sys_a = sys_df[IoU3D.COLS].to_numpy(float)
        ref_a = ref_df[IoU3D.COLS].to_numpy(float)
        if len(sys_a) == 0 or len(ref_a) == 0:
            return _empty()
        s_idx, r_idx = self._candidates(sys_df, sys_a, ref_a)
        if len(s_idx) == 0:
            return _empty()
        iou = self._compute_iou(sys_df, ref_df, sys_a, ref_a, s_idx, r_idx, **ctx)
        k = iou > 0
        return s_idx[k], r_idx[k], iou[k], -iou[k]

    def greedy(self, cand, score, s_ok=None, r_taken=None):
        s_idx, r_idx, val, cost = cand
        if len(s_idx) == 0:
            return []
        keep = np.ones(len(s_idx), bool)
        if s_ok is not None:
            keep &= s_ok[s_idx]
        if r_taken is not None:
            keep &= ~r_taken[r_idx]
        s_idx, r_idx, val, cost = s_idx[keep], r_idx[keep], val[keep], cost[keep]
        if self.order == 'cost':
            order = np.argsort(cost, kind='stable')
        else:
            order = np.lexsort((cost, -score[s_idx]))
        ms, mr, pairs = set(), set(), []
        for k in order:
            s, r = int(s_idx[k]), int(r_idx[k])
            if s in ms or r in mr:
                continue
            ms.add(s); mr.add(r)
            pairs.append((s, r, float(val[k])))
        return pairs

    def match(self, sys_df, ref_df, **ctx):
        ns, nr = len(sys_df), len(ref_df)
        cand = self.candidates(sys_df, ref_df, **ctx)
        pairs = self.greedy(cand, sys_df['Probability'].to_numpy(float))
        ms, mr = {p[0] for p in pairs}, {p[1] for p in pairs}
        return pairs, [s for s in range(ns) if s not in ms], [r for r in range(nr) if r not in mr]

    def _candidates(self, sys_df, sys_a, ref_a):
        params = [self.class_params.get(c, self.default_params) for c in sys_df['Class']]
        thr = np.array([p[0] for p in params])
        head = np.array([p[1] for p in params])

        dist = self._distance_matrix(sys_a, ref_a)
        dyaw = self._heading_diff_matrix(sys_a, ref_a)  # 0..π
        perpendicular = (dyaw >= HEADING_REJECT[0]) & (dyaw <= HEADING_REJECT[1])

        ok = (dist <= thr[:, None]) & (~head[:, None] | ~perpendicular)
        return np.nonzero(ok)

    def _compute_iou(self, sys_df, ref_df, sys_a, ref_a, s_idx, r_idx, **ctx):
        return IoU3D.compute_batch(sys_a[s_idx], ref_a[r_idx], self.iou_samples)

    @staticmethod
    def _distance_matrix(sys_a, ref_a):
        return np.linalg.norm(sys_a[:, None, :3] - ref_a[None, :, :3], axis=2)

    @staticmethod
    def _heading_diff_matrix(sys_a, ref_a):
        d = sys_a[:, None, 3] - ref_a[None, :, 3]
        return np.abs(np.arctan2(np.sin(d), np.cos(d)))


class ObjectsMatcher2D(ObjectsMatcher):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.iou2d = IoU2D(cfg.image_size, cfg.clip_to_image)

    def _compute_iou(self, sys_df, ref_df, sys_a, ref_a, s_idx, r_idx, egos, cameras, **_):
        return self.iou2d.compute_pairs(sys_df.reset_index(drop=True), ref_df.reset_index(drop=True),
                                        s_idx, r_idx, egos, cameras)


class ObjectsMatcherBEV(ObjectsMatcher):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.iou_bev = IoUBEV()

    def _compute_iou(self, sys_df, ref_df, sys_a, ref_a, s_idx, r_idx, **_):
        return self.iou_bev.compute_pairs(sys_df.reset_index(drop=True),
                                          ref_df.reset_index(drop=True), s_idx, r_idx)


class ObjectsMatcherDist(ObjectsMatcher):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.thr = cfg.dist_threshold
        self.order = 'cost' if cfg.dist_order == 'distance' else 'score'
        self.same_class = cfg.dist_same_class

    def candidates(self, sys_df, ref_df, **ctx):
        ns, nr = len(sys_df), len(ref_df)
        if ns == 0 or nr == 0:
            return _empty()
        sxy = sys_df[['PosX', 'PosY']].to_numpy(float)
        rxy = ref_df[['PosX', 'PosY']].to_numpy(float)
        d = np.linalg.norm(sxy[:, None] - rxy[None], axis=2)
        ok = d <= self.thr
        if self.same_class:
            ok &= sys_df['Class'].to_numpy()[:, None] == ref_df['Class'].to_numpy()[None]
        d = np.where(ok, d, np.inf)
        s_idx, r_idx = np.nonzero(np.isfinite(d))
        return s_idx, r_idx, np.ones(len(s_idx)), d[s_idx, r_idx]


MATCHERS = {'3d': ObjectsMatcher, '2d': ObjectsMatcher2D,
            'bev': ObjectsMatcherBEV, 'dist': ObjectsMatcherDist}
PRIORITY = ['3d', '2d', 'bev', 'dist']


class ObjectsMatcherPerClass:
    def __init__(self, cfg):
        self.cfg = cfg
        self.default = cfg.matching
        self.class_matching = cfg.class_matching
        names = {*self.class_matching.values(), self.default}
        self.names = sorted(names, key=PRIORITY.index)
        self.matchers = {n: MATCHERS[n](cfg) for n in self.names}

    def candidates(self, sys_df, ref_df, **ctx):
        out = {}
        if len(sys_df) == 0 or len(ref_df) == 0:
            return out
        method = sys_df['Class'].map(lambda c: self.class_matching.get(c, self.default)).to_numpy()
        for name in self.names:
            s_idx = np.nonzero(method == name)[0]
            if len(s_idx) == 0:
                continue
            s, r, v, c = self.matchers[name].candidates(
                sys_df.iloc[s_idx].reset_index(drop=True), ref_df.reset_index(drop=True), **ctx)
            out[name] = (s_idx[s], r, v, c)
        return out

    def greedy(self, cands, score, thr=-np.inf, nr=0):
        s_ok = score >= thr
        r_taken = np.zeros(nr, bool)
        pairs = []
        for name in self.names:
            if name not in cands:
                continue
            p = self.matchers[name].greedy(cands[name], score, s_ok, r_taken)
            for s, r, v in p:
                r_taken[r] = True
            pairs += p
        return pairs

    def match(self, sys_df, ref_df, **ctx):
        ns, nr = len(sys_df), len(ref_df)
        cands = self.candidates(sys_df, ref_df, **ctx)
        score = sys_df['Probability'].to_numpy(float)
        pairs = self.greedy(cands, score, nr=nr)
        ms, mr = {p[0] for p in pairs}, {p[1] for p in pairs}
        return pairs, [s for s in range(ns) if s not in ms], [r for r in range(nr) if r not in mr]