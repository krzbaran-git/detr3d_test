import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, box as sbox, Polygon

class IoU3D:
    COLS  = ['PosX', 'PosY', 'PosZ', 'Yaw', 'Pitch', 'Roll', 'Width', 'Length', 'Height']
    SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                     dtype=np.float32)

    def __init__(self, obj1, obj2, n):
        self.obj1    = obj1
        self.obj2    = obj2
        self.samples = n
        self.iou     = None

    def compute_iou(self):
        a = np.array([[self.obj1[c] for c in self.COLS]], dtype=float)
        b = np.array([[self.obj2[c] for c in self.COLS]], dtype=float)
        self.iou = float(self.compute_batch(a, b, self.samples)[0])
        return self.iou

    @classmethod
    def compute_batch(cls, A: np.ndarray, B: np.ndarray, n: int = 2000,
                      chunk: int = 256, seed: int = 0) -> np.ndarray:
        P   = len(A)
        out = np.zeros(P)
        u   = np.random.default_rng(seed).random((n, 3), dtype=np.float32)
        for i in range(0, P, chunk):
            out[i:i + chunk] = cls._iou_chunk(A[i:i + chunk], B[i:i + chunk], u)
        return out

    @staticmethod
    def _rotation_matrices(arr: np.ndarray) -> np.ndarray:
        return Rotation.from_euler('ZYX', arr[:, 3:6]).as_matrix().astype(np.float32)

    @classmethod
    def _iou_chunk(cls, A: np.ndarray, B: np.ndarray, u: np.ndarray) -> np.ndarray:
        A, B = A.astype(np.float32), B.astype(np.float32)
        RA, RB = cls._rotation_matrices(A), cls._rotation_matrices(B)
        cA, cB = A[:, :3], B[:, :3]
        hA = A[:, [7, 6, 8]] / 2
        hB = B[:, [7, 6, 8]] / 2

        M_BA = np.einsum('pji,pjk->pik', RA, RB)
        t_BA = np.einsum('pji,pj->pi',   RA, cB - cA)

        cornB_A = np.einsum('pik,pnk->pni', M_BA, cls.SIGNS[None] * hB[:, None, :]) + t_BA[:, None, :]
        lo   = np.minimum(cornB_A.min(axis=1), -hA)
        hi   = np.maximum(cornB_A.max(axis=1),  hA)
        span = hi - lo

        pts  = lo[:, None, :] + u[None] * span[:, None, :]
        in_A = (np.abs(pts) <= hA[:, None, :]).all(axis=2)

        M_AB  = M_BA.transpose(0, 2, 1)
        t_AB  = np.einsum('pji,pj->pi', RB, cA - cB)
        pts_B = np.einsum('pik,pnk->pni', M_AB, pts) + t_AB[:, None, :]
        in_B  = (np.abs(pts_B) <= hB[:, None, :]).all(axis=2)

        inter  = (in_A & in_B).mean(axis=1) * span.prod(axis=1)
        VA, VB = 8 * hA.prod(axis=1), 8 * hB.prod(axis=1)
        return np.clip(inter / (VA + VB - inter), 0.0, 1.0)


EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
NEAR = 0.1

class IoU2D:
    def __init__(self, image_size=(1600, 900), clip_to_image=False):
        self.frame = sbox(0, 0, *image_size) if clip_to_image else None

    # ---------- geometria ----------
    @staticmethod
    def _corners_global(df):
        l, w, h = (df['Length'].to_numpy(float) / 2, df['Width'].to_numpy(float) / 2,
                   df['Height'].to_numpy(float) / 2)
        sx = np.array([1, 1, -1, -1, 1, 1, -1, -1]); sy = np.array([1, -1, -1, 1, 1, -1, -1, 1])
        sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
        local = np.stack([l[:, None] * sx, w[:, None] * sy, h[:, None] * sz], axis=2)
        ang = np.c_[df['Yaw'], df.get('Pitch', 0 * df['Yaw']), df.get('Roll', 0 * df['Yaw'])].astype(float)
        R = Rotation.from_euler('ZYX', ang).as_matrix()
        ctr = df[['PosX', 'PosY', 'PosZ']].to_numpy(float)
        return np.einsum('nij,nkj->nki', R, local) + ctr[:, None, :]

    @staticmethod
    def _to_cam(corners, ego, cam):
        Re = Rotation.from_quat([*ego['rotation'][1:], ego['rotation'][0]])
        Rc = Rotation.from_quat([*cam.rotation[1:], cam.rotation[0]])
        n = corners.shape[0]
        p = Re.inv().apply((corners - np.array(ego['translation'])).reshape(-1, 3))
        p = Rc.inv().apply(p - np.array(cam.translation))
        return p.reshape(n, 8, 3)

    def _silhouette(self, c, K):
        """c: (8,3) rogi w ukl. kamery -> Polygon albo None."""
        pts = [p for p in c if p[2] >= NEAR]
        for i, j in EDGES:
            a, b = c[i], c[j]
            if (a[2] - NEAR) * (b[2] - NEAR) < 0:
                t = (NEAR - a[2]) / (b[2] - a[2])
                pts.append(a + t * (b - a))
        if len(pts) < 3:
            return None
        pix = (K @ np.array(pts).T).T
        pix = pix[:, :2] / pix[:, 2:3]
        hull = MultiPoint(pix).convex_hull
        if hull.geom_type != 'Polygon' or hull.area <= 0:
            return None
        if self.frame is not None:
            hull = hull.intersection(self.frame)
            if hull.is_empty or hull.geom_type != 'Polygon':
                return None
        return hull

    def _polygons(self, df, egos, cameras):
        cg = self._corners_global(df)
        out = []
        for cam, ego in zip(cameras, egos):
            K = np.array(cam.camera_intrinsic)
            cc = self._to_cam(cg, ego, cam)
            out.append([self._silhouette(cc[i], K) for i in range(len(df))])
        return out


    def compute_pairs(self, sys_df, ref_df, s_idx, r_idx, egos, cameras):
        sp = self._polygons(sys_df, egos, cameras)
        rp = self._polygons(ref_df, egos, cameras)
        iou = np.zeros(len(s_idx))
        for k, (s, r) in enumerate(zip(s_idx, r_idx)):
            best = 0.0
            for c in range(len(cameras)):
                a, b = sp[c][s], rp[c][r]
                if a is None or b is None:
                    continue
                inter = a.intersection(b).area
                if inter > 0:
                    best = max(best, inter / (a.area + b.area - inter))
            iou[k] = best
        return iou

class IoUBEV:
    @staticmethod
    def _footprints(df):
        x, y = df['PosX'].to_numpy(float), df['PosY'].to_numpy(float)
        l, w = df['Length'].to_numpy(float) / 2, df['Width'].to_numpy(float) / 2
        yaw = df['Yaw'].to_numpy(float)
        c, s = np.cos(yaw), np.sin(yaw)
        lx = np.stack([l, l, -l, -l], axis=1)
        ly = np.stack([w, -w, -w, w], axis=1)
        gx = x[:, None] + c[:, None] * lx - s[:, None] * ly
        gy = y[:, None] + s[:, None] * lx + c[:, None] * ly
        return [Polygon(np.c_[gx[i], gy[i]]) for i in range(len(df))]

    def compute_pairs(self, sys_df, ref_df, s_idx, r_idx):
        sp = self._footprints(sys_df)
        rp = self._footprints(ref_df)
        iou = np.zeros(len(s_idx))
        for k, (s, r) in enumerate(zip(s_idx, r_idx)):
            a, b = sp[s], rp[r]
            inter = a.intersection(b).area
            if inter > 0:
                iou[k] = inter / (a.area + b.area - inter)
        return iou