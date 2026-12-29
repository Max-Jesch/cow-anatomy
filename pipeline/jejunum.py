"""Small intestine: an elastic tube grows inside its share of the abdomen, folds under its own length and never overlaps itself.
jejunum.py outdir [length_m] [radius_mm]"""
import numpy as np, json, sys; sys.path.insert(0, 'pipeline')
from numba import njit; from vox import EDT; from geom import P, sweep; import scipy.ndimage as ndi
OUT = sys.argv[1]; LEN = float(sys.argv[2]) if len(sys.argv) > 2 else 26.; R = (float(sys.argv[3]) if len(sys.argv) > 3 else 15.5) / 1000
d = np.load('out/jejunum_zone.npz'); m, lo, h = d['m'], d['lo'], float(d['h']); l, n = ndi.label(m); c = np.bincount(l.ravel()); c[0] = 0; m = l == c.argmax(); vol = m.sum() * h ** 3 * 1e3
sd = (EDT(m, sampling=h) - EDT(~m, sampling=h)).astype(np.float32); sd = ndi.gaussian_filter(sd, 1.0); G = np.stack(np.gradient(sd, h), -1).astype(np.float32); print('zone %.1f L, tube volume %.1f L' % (vol, np.pi * R * R * LEN * 1e3))
start = np.array([P(a, b, y / 100) for a, b, y in [(1150, 345, -5), (1190, 400, -7), (1215, 500, -12), (1130, 485, -19), (1045, 460, -20), (1120, 490, -20), (1200, 560, -16), (1280, 578, -15), (1342, 520, -13), (1400, 430, -9), (1300, 400, -15), (1235, 390, -18)]])
ds = R * .62
@njit(cache=True)
def step(x, v, sd, G, lo, h, R, ds, reps, kn, seed):
    np.random.seed(seed); n = len(x); cell = 2.1 * R; mn = np.empty(3); mx = np.empty(3)
    for q in range(3): mn[q] = x[:, q].min() - cell; mx[q] = x[:, q].max() + cell
    for _ in range(reps):
        f = np.zeros((n, 3)); D = np.empty(3, np.int64)
        for q in range(3): D[q] = int((mx[q] - mn[q]) / cell) + 2
        head = -np.ones(D[0] * D[1] * D[2], np.int64); nxt = -np.ones(n, np.int64); ci = np.empty(n, np.int64)
        for i in range(n):
            a = min(max(int((x[i, 0] - mn[0]) / cell), 0), D[0] - 1); b = min(max(int((x[i, 1] - mn[1]) / cell), 0), D[1] - 1); c = min(max(int((x[i, 2] - mn[2]) / cell), 0), D[2] - 1); k = (a * D[1] + b) * D[2] + c; ci[i] = k; nxt[i] = head[k]; head[k] = i
        for i in range(n):
            k = ci[i]; c = k % D[2]; b = (k // D[2]) % D[1]; a = k // (D[1] * D[2])
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        aa, bb, cc = a + da, b + db, c + dc
                        if aa < 0 or bb < 0 or cc < 0 or aa >= D[0] or bb >= D[1] or cc >= D[2]: continue
                        j = head[(aa * D[1] + bb) * D[2] + cc]
                        while j >= 0:
                            if j > i + 4:
                                e0, e1, e2 = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]; L = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2) + 1e-9
                                if L < 2.04 * R:
                                    w = .30 * (2.04 * R - L) / L; f[i, 0] += e0 * w; f[i, 1] += e1 * w; f[i, 2] += e2 * w; f[j, 0] -= e0 * w; f[j, 1] -= e1 * w; f[j, 2] -= e2 * w
                            j = nxt[j]
        for i in range(n):
            p0, p1, p2 = (x[i, 0] - lo[0]) / h, (x[i, 1] - lo[1]) / h, (x[i, 2] - lo[2]) / h; a, b, c = int(p0), int(p1), int(p2)
            if a < 0 or b < 0 or c < 0 or a >= sd.shape[0] or b >= sd.shape[1] or c >= sd.shape[2]: continue
            s = sd[a, b, c]
            if s < R * .95:
                w = .5 * (R * .95 - s)
                for q in range(3): f[i, q] += G[a, b, c, q] * w
        for i in range(1, n - 1):
            for q in range(3): f[i, q] += .10 * (x[i - 1, q] + x[i + 1, q] - 2 * x[i, q]) + kn * np.random.randn()
        for i in range(1, n - 1):
            for q in range(3): v[i, q] = .55 * v[i, q] + f[i, q]; x[i, q] += v[i, q]
        for it in range(6):
            for i in range(n - 1):
                e0, e1, e2 = x[i + 1, 0] - x[i, 0], x[i + 1, 1] - x[i, 1], x[i + 1, 2] - x[i, 2]; L = np.sqrt(e0 * e0 + e1 * e1 + e2 * e2) + 1e-9; w = .5 * (L - ds) / L; wi = 0. if i == 0 else 1.; wj = 0. if i == n - 2 else 1.
                x[i, 0] += e0 * w * wi; x[i, 1] += e1 * w * wi; x[i, 2] += e2 * w * wi; x[i + 1, 0] -= e0 * w * wj; x[i + 1, 1] -= e1 * w * wj; x[i + 1, 2] -= e2 * w * wj
    return x, v
def resample(x, n): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; t = np.linspace(0, s[-1], n); return np.c_[tuple(np.interp(t, s, x[:, i]) for i in range(3))]
x = resample(start, int(np.linalg.norm(np.diff(start, axis=0), axis=1).sum() / ds)); v = np.zeros_like(x); rng = np.random.default_rng(4); k = 0
while (len(x) - 1) * ds < LEN:
    g = max(2, int(len(x) * .012)); i = np.sort(rng.choice(np.arange(2, len(x) - 3), g, replace=False)); x = np.insert(x, i + 1, (x[i] + x[i + 1]) / 2 + rng.normal(0, .0006, (g, 3)), axis=0); v = np.insert(v, i + 1, 0., axis=0); x, v = step(x, v, sd, G, lo, h, R, ds, 14, .00010, k); k += 1
x, v = step(x, v, sd, G, lo, h, R, ds, 900, .00002, 1); x, v = step(x, v, sd, G, lo, h, R, ds, 500, 0., 2)
from scipy.spatial import cKDTree
q = cKDTree(x).query_pairs(2 * R * .90, output_type='ndarray'); q = q[abs(q[:, 0] - q[:, 1]) > 6]; dd = np.linalg.norm(x[q[:, 0]] - x[q[:, 1]], axis=1) if len(q) else np.array([2 * R]); s = sd[tuple(np.clip(((x - lo) / h).astype(int), 0, np.array(sd.shape) - 1).T)]
print('points %d, length %.1f m, deepest self-contact %.1f mm of %.1f, points outside zone %.1f%%' % (len(x), (len(x) - 1) * ds, dd.min() * 1000, 2 * R * 1000, (s < 0).mean() * 100))
from scipy.interpolate import splprep, splev
xs = ndi.gaussian_filter1d(x, 1.6, axis=0, mode='nearest'); t, _ = splprep(xs.T, s=0, k=3); xs = np.array(splev(np.linspace(0, 1, len(x) * 2), t)).T; seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xs, axis=0), axis=1))]
rr = R * (.965 + .035 * np.sin(seg / .021 * 2 * np.pi) + .03 * np.sin(seg / .17 * 2 * np.pi)); T = np.gradient(xs, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; W = np.zeros_like(T); w = np.cross(T[0], [0, 0, 1.]); w /= np.linalg.norm(w)
for i in range(len(T)): w = w - (w @ T[i]) * T[i]; w /= np.linalg.norm(w); W[i] = w
V, F = sweep(xs, rr, rr, W, 16, 2.0); np.savez_compressed(f'{OUT}/jejunum.npz', v=V.astype(np.float32), f=F.astype(np.int32)); M = [e for e in json.load(open('out/organ_meta.json')) if e['key'] != 'jejunum']
M.append(dict(key='jejunum', latin='Jejunum et ileum', en='Small intestine', de='Dünndarm', group='digestive', litres=round(np.pi * R * R * LEN * 1e3, 1), length_m=round(LEN, 1), src='simulated; real length about 40 m (Sisson 1914)')); json.dump(M, open('out/organ_meta.json', 'w'), indent=0, ensure_ascii=False)
