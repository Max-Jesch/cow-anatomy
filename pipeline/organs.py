"""Thoracic and abdominal organs. organs.py <h_mm> labels.npz outdir
Every organ is described by a skeleton with radii at its textbook position (Sisson 1914) and grows inside the body cavity
until its volume matches the target; neighbours press against each other, so contact faces come out as in the living animal."""
import numpy as np, json, sys, os, glob, time
sys.path.insert(0, 'pipeline')
from vox import *; import scipy.ndimage as ndi; from scipy.spatial import cKDTree; from scipy.interpolate import RBFInterpolator, PchipInterpolator
from scipy.spatial.transform import Rotation as Rn
from geom import P, K, curve, sweep
H = float(sys.argv[1]) / 1000; LAB = sys.argv[2]; OUT = sys.argv[3]; os.makedirs(OUT, exist_ok=True)
t0 = time.time(); log = lambda *a: print('%5.0fs' % (time.time() - t0), *a, flush=True)
LO = np.array([-1.02, -.330, .40]); SH = tuple(int(round(x / H)) for x in (1.56, .660, .90))
X, Y, Z = [LO[i] + (np.arange(SH[i]) + .5) * H for i in range(3)]; px = 900 - X / K; py = 1065 - Z / K
XX, YY, ZZ = np.meshgrid(X, Y, Z, indexing='ij', sparse=True); PX = 900 - XX / K; PY = 1065 - ZZ / K
META = [];
def rast(f, mirror=False):
    q = np.load(f); v = q['v'].astype(float); fc = q['f']
    if mirror: v = v * [1, -1, 1]; fc = fc[:, ::-1]
    return winding(v, fc, LO, H, SH) if ((v.max(0) > LO) & (v.min(0) < LO + np.array(SH) * H)).all() else np.zeros(SH, bool)
def resample_labels():
    d = np.load(LAB); h, lo, lab, IC = float(d['h']), d['lo'], d['lab'], d['IC']; m = (lab > 0) | (IC > 0)
    ix = ((X - lo[0]) / h).astype(int); iz = ((Z - lo[2]) / h).astype(int); iy = ((np.abs(Y) - lo[1]) / h).astype(int); ok = lambda i, n: np.clip(i, 0, n - 1)
    return m[np.ix_(ok(ix, m.shape[0]), ok(iy, m.shape[1]), ok(iz, m.shape[2]))]
mus = resample_labels(); bone = np.zeros(SH, bool)
for f in glob.glob('out/bones/*.npz'):
    n = os.path.basename(f)[:-4]
    if n.startswith(('rib', 'T', 'L', 'cost', 'stern', 'xiph', 'sacrum', 'os_', 'Ca1', 'Ca2', 'femur', 'C7')):
        bone |= rast(f)
        if not json.load(open('out/skel_meta.json'))[n].get('sym'): bone |= rast(f, True)
trunk = rast('out/trunk.npz'); dt = EDT(trunk, sampling=H).astype(np.float32); log('masks')
# ------------------------------------------------------------------ diaphragm: caudal position (plate px) as a function of side and height
DP = [(1118, 0, 243), (1112, 4, 247), (1100, 8, 240), (1096, 15, 235), (1100, 23, 262), (1104, 26, 305), (1078, 26.4, 390), (1042, 25, 470), (1006, 22.5, 535), (962, 19.5, 585), (930, 13, 617), (904, 6, 640), (900, 0, 648),
      (1000, 0, 282), (985, 9, 276), (1000, 18, 285), (880, 0, 340), (868, 9, 345), (905, 18, 350), (822, 0, 420), (808, 8, 425), (850, 17, 420), (816, 0, 500), (806, 8, 500), (848, 16, 500), (842, 0, 575), (838, 7, 575), (880, 13, 575), (1060, 22, 300), (1015, 23.5, 390), (985, 22, 450), (955, 19.5, 510)]
DP = np.array([(a, s * b, c) for a, b, c in DP for s in ((1, -1) if b else (1,))], float)
rb = RBFInterpolator(np.c_[DP[:, 1] / 10, DP[:, 2] / 100], DP[:, 0], kernel='thin_plate_spline', smoothing=.02)
gy, gz = np.meshgrid(Y * 100, py, indexing='ij'); xd = rb(np.c_[gy.ravel() / 10, gz.ravel() / 100]).reshape(gy.shape); xd = xd - np.where(gy < 0, 10, 0) * np.exp(-((gz - 460) / 110) ** 2 - ((np.abs(gy) - 9) / 7) ** 2)   # right cupola slightly further forward
sdD = (PX - xd[None]) * K   # >0 caudal of the diaphragm (metres along the body axis)
gs = np.sqrt(1 + (np.gradient(xd * K, H, axis=0)) ** 2 + (np.gradient(xd * K, H, axis=1)) ** 2); sdD = sdD / gs[None]
inner = (dt > .0078) & ~bone & ~mus
thor = inner & (sdD < -.0022) & (PX > 556); abdo = (inner | (~bone & ~mus & trunk & (PX > 1230) & (dt > .004))) & (sdD > .0022)
dia = inner & (np.abs(sdD) <= .0022 + .0025 * np.exp(-((PY - 262) / 30.) ** 2) * (np.abs(YY) < .06))
log('thorax %.1f L, abdomen %.1f L, diaphragm %.2f L' % tuple(m.sum() * H ** 3 * 1e3 for m in (thor, abdo, dia)))
def save(key, field, latin, en, de, group, level=0., smooth=10, target=None, clean=.05, kg=None, src='Sisson 1914', dens=1.04):
    """field >level inside; written as smooth mesh"""
    m = field > level; idx = np.argwhere(m);
    if len(idx) < 30: log('EMPTY', key); return 0
    if clean:
        k = keep_big(m, clean); field = np.where(m & ~k, level - .001, field); idx = np.argwhere(field > level)
    a = np.maximum(idx.min(0) - 5, 0); b = np.minimum(idx.max(0) + 6, SH); w = tuple(slice(x, y) for x, y in zip(a, b)); f = np.pad(np.clip(field[w], level - .006, level + .006).astype(np.float32), 1, constant_values=level - .006)
    f = ndi.gaussian_filter(f, .9); v, fc = mesh(f, LO + (a - 1) * H, H, level=level, smooth=smooth, target=target); np.savez_compressed(f'{OUT}/{key}.npz', v=v.astype(np.float32), f=fc.astype(np.int32)); vol = (field > level).sum() * H ** 3 * 1e3
    META.append(dict(key=key, latin=latin, en=en, de=de, group=group, litres=round(float(vol), 3), target_litres=kg, src=src)); return vol
def savemesh(key, v, f, latin, en, de, group, src, **k):
    import trimesh; np.savez_compressed(f'{OUT}/{key}.npz', v=np.asarray(v, np.float32), f=np.asarray(f, np.int32)); META.append(dict(key=key, latin=latin, en=en, de=de, group=group, litres=round(abs(trimesh.Trimesh(v, f, process=False).volume) * 1e3, 3), src=src, **k))
def tube_sd(pts, r, n=160):
    """signed distance to a tube along pts (list of (px,py,ycm)), r radius (m, scalar or list)"""
    p = curve(np.array([P(a, b, c / 100) for a, b, c in pts]), n); rr = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r)); return poly_sd(p, rr), p, rr
def poly_sd(p, rr, reach=.05):
    """distance field evaluated only near the skeleton, elsewhere large"""
    out = np.full(SH, .5, np.float32); hi = p.max(0) + rr.max() + reach; lo = p.min(0) - rr.max() - reach; a = np.clip(((lo - LO) / H).astype(int), 0, SH); b = np.clip(((hi - LO) / H).astype(int) + 1, 0, SH)
    if (b <= a).any(): return out
    g = np.stack(np.meshgrid(*[np.arange(a[i], b[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3); q = LO + (g + .5) * H; seg = np.linalg.norm(np.diff(p, axis=0), axis=1); m = max(1, int(np.ceil(seg.max() / .0025))); s = np.linspace(0, 1, (len(p) - 1) * m + 1); s0 = np.linspace(0, 1, len(p)); pp = np.c_[tuple(np.interp(s, s0, p[:, i]) for i in range(3))]; r2 = np.interp(s, s0, rr)
    # additively weighted nearest neighbour: lift radius into a 4th coordinate
    R = r2.max(); d, j = cKDTree(pp).query(q, k=1, workers=-1); val = d - r2[j]
    if np.ptp(r2) > .003:
        d, j = cKDTree(pp[::2]).query(q, k=24, workers=-1); val = np.minimum(val, (d - r2[::2][j]).min(1))
    out[g[:, 0], g[:, 1], g[:, 2]] = val; return out
# ------------------------------------------------------------------ thorax
q = np.load('out/uni/heart_raw.npz'); vh = q['v'].astype(float); fh = q['f']; M = np.array([[-.7071, 0, -.7071], [-.7071, 0, .7071], [0, 1, 0]]); vh = vh @ M.T
vh = vh @ Rn.from_euler('y', 20, degrees=True).as_matrix().T @ Rn.from_euler('x', 7, degrees=True).as_matrix().T
low = vh[vh[:, 2] < np.quantile(vh[:, 2], .004)].mean(0); vh = vh - low + P(766, 622, .026)
savemesh('heart', vh, fh, 'Cor', 'Heart', 'Herz', 'thorax', 'Visible Heart Labs, scan of a real cow heart (CC-BY)', target_litres='2.2 kg muscle (AHDB) plus fat and chambers'); heart = winding(vh, fh, LO, H, SH); dh = EDT(~heart, sampling=H)
base = vh[vh[:, 2] > np.quantile(vh[:, 2], .93)].mean(0); bp = (900 - base[0] / K, 1065 - base[2] / K); log('heart base at plate px %.0f,%.0f y %.1f cm' % (bp[0], bp[1], base[1] * 100))
TUBES = dict(
 trachea=([(364, 380, 0), (425, 402, 0), (495, 432, 0), (560, 456, .3), (620, 452, .5), (690, 440, .3), (742, 432, -.2)], [.0235, .024, .024, .024, .0245, .025, .026], 'Trachea', 'Trachea', 'Luftröhre'),
 bronchus_sin=([(738, 432, -.2), (768, 442, 2.6), (810, 440, 6.0), (870, 420, 9.0), (930, 380, 11)], [.017, .015, .012, .009, .005], 'Bronchus principalis sinister', 'Left main bronchus', 'Linker Hauptbronchus'),
 bronchus_dex=([(738, 432, -.6), (768, 442, -3.4), (815, 440, -7.0), (875, 420, -10.5), (935, 380, -12.5)], [.017, .016, .013, .009, .005], 'Bronchus principalis dexter', 'Right main bronchus', 'Rechter Hauptbronchus'),
 bronchus_trachealis=([(672, 442, -1.0), (668, 455, -4.0), (650, 475, -6.5)], [.0095, .008, .005], 'Bronchus trachealis', 'Tracheal bronchus', 'Trachealbronchus'),
 oesophagus=([(350, 352, .8), (425, 366, 2.0), (500, 398, 3.2), (560, 420, 3.0), (620, 412, 1.8), (700, 392, 1.0), (780, 384, .8), (830, 380, 1.0), (882, 382, 1.6)], [.0125, .0125, .0125, .0125, .0125, .013, .0135, .014, .0155], 'Oesophagus', 'Oesophagus', 'Speiseröhre'))
TS = {}; med = np.full(SH, .5, np.float32)
for k, (pts, r, la, en, de) in TUBES.items():
    sd, p, rr = tube_sd(pts, r); TS[k] = (sd, p, rr); med = np.minimum(med, sd)
# mediastinal septum: midline plane pushed to the left by the heart
VES = {}; RAW = {}
for col in ('red', 'blue'):
    Vs, Fs, nn = [], [], 0
    for f in sorted(glob.glob(f'out/gb/Circulatory_System__{col}__*.npz')): q_ = np.load(f); Vs.append(q_['v'].astype(float)); Fs.append(q_['f'] + nn); nn += len(Vs[-1])
    RAW[col] = [np.vstack(Vs), np.vstack(Fs)]
def thick(inb, r): d_ = EDT(inb, sampling=H); core = d_ > r; return EDT(~core, sampling=H) <= r + .004   # morphological opening, slightly grown
ch = np.zeros(SH, bool)
for col in RAW: ch |= thick(winding(*RAW[col], LO, H, SH), .021)
lb, nl = ndi.label(ch); sz = np.bincount(lb.ravel()); sz[0] = 0; ch = lb == sz.argmax(); cc_ = LO + (np.argwhere(ch).mean(0) + .5) * H; hc = LO + (np.argwhere(heart).mean(0) + .5) * H + np.array([-.004, 0, .012]); log('reference heart at px %.0f,%.0f, scanned heart at %.0f,%.0f' % (900 - cc_[0] / K, 1065 - cc_[2] / K, 900 - hc[0] / K, 1065 - hc[2] / K))
for col, la, en, de in (('red', 'Arteriae', 'Arteries', 'Arterien'), ('blue', 'Venae', 'Veins', 'Venen')):
    v_, f_ = RAW[col]; r_ = np.linalg.norm((v_ - cc_) * [1, .8, 1], axis=1); v2 = v_ + (hc - cc_) * np.exp(-np.maximum(0, r_ - .07) ** 2 / .115 ** 2)[:, None]; g_ = np.clip(((v_[f_].mean(1) - LO) / H).astype(int), 0, np.array(SH) - 1); f_ = f_[~ch[g_[:, 0], g_[:, 1], g_[:, 2]]]; c2_ = v2[f_].mean(1); qx, qy = 900 - c2_[:, 0] / K, 1065 - c2_[:, 2] / K; f_ = f_[~((np.abs(c2_[:, 1]) < .115) & (qx > 640) & (qx < 850) & (qy > 508) & (qy < 628))]
    VES[col] = (v2, f_, la, en, de); inb = winding(v2, f_, LO, H, SH); inb = EDT(inb, sampling=H) > .0024; med = np.minimum(med, EDT(~inb, sampling=H).astype(np.float32) - .0026)
ym = .004 + .020 * np.exp(-((PX - 735) / 75.) ** 2 - ((PY - 540) / 80.) ** 2)
free = thor & (dh > .0045) & (med > .0018)
def line(pts): a = np.array(pts, float); return np.interp(py, a[:, 1], a[:, 0])[None, None, :]
# caudal lung margin leaves the costo-diaphragmatic recess empty (Sisson: 6th cartilage, middle of 9th rib, 11th space)
margin = line([(200, 1078), (240, 1062), (300, 1000), (370, 938), (430, 902), (500, 868), (560, 846), (620, 822), (680, 806)][::1] if False else [(1078, 200), (1062, 240), (1000, 300), (938, 370), (902, 430), (868, 500), (846, 560), (822, 620), (806, 680)])
def smin(*a, k=.006):
    m = np.minimum.reduce([np.broadcast_to(x, SH) for x in a]); return m - k * np.log(sum(np.exp(-np.clip((np.broadcast_to(x, SH) - m) / k, 0, 40)) for x in a))
vb = np.interp(px, [540, 575, 620, 680, 720, 790, 830, 870], [505, 560, 588, 600, 604, 622, 612, 560])[:, None, None]
front = (PX - (556 + 40 * ((PY - 470) / 130.) ** 2)) * K
sdt = smin(np.minimum(dt - .0095, .06), np.minimum(-sdD - .0035, .06), np.minimum(dh - .0045, .06), np.minimum(med - .0018, .06), np.minimum((vb - PY) * K * .9, .06), np.minimum(front, .06), k=.0045); log('lung field')
def fiss(pts, w=.0011): return np.abs(PX - line(pts) - 5 * np.sin(PY / 17.) * np.clip((np.abs(YY) - .06) / .08, 0, 1)) * K * .75 - w
Fc = [(720, 300), (735, 385), (768, 440), (815, 505), (846, 570), (862, 640)]      # caudal interlobar fissure
Fm = [(735, 380), (728, 430), (716, 480), (694, 540), (668, 610)]                  # within cranial lobe / towards middle lobe
Fr = [(738, 380), (742, 430), (752, 490), (756, 550), (752, 620)]
notch = lambda s: np.sqrt(((PX - 752) / (46 if s > 0 else 26)) ** 2 + ((PY - 632) / (62 if s > 0 else 44)) ** 2) - 1
def lobes():
    L = smin(sdt, np.minimum(YY - ym - .0022, .06), k=.004); R_ = smin(sdt, np.minimum(ym - .0022 - YY, .06), k=.004); L = np.minimum(L, notch(1) * .03); R_ = np.minimum(R_, notch(-1) * .03); L = np.minimum(L, (margin - PX) * K * .8 + .004); R_ = np.minimum(R_, (margin - PX) * K * .8 + .004); dors = np.clip((PY - 385) / 25, 0, 1); G = 9.
    def cut(f, F): return np.where(PY > 372, np.minimum(f, fiss(F) + (1 - dors) * .02), f)
    c = lambda F: PX - line(F)
    L = cut(cut(L, Fc), Fm); R_ = cut(cut(cut(R_, Fc), Fm), Fr); far = -.006
    return dict(lung_left_cranial_cr=(np.where(c(Fm) < 0, L, far), 'Pulmo sinister, lobus cranialis (pars cranialis)', 'Left lung, cranial lobe, front part', 'Linke Lunge, Spitzenlappen vorn'), lung_left_cranial_ca=(np.where((c(Fm) >= 0) & (c(Fc) < 0), L, far), 'Pulmo sinister, lobus cranialis (pars caudalis)', 'Left lung, cranial lobe, back part', 'Linke Lunge, Spitzenlappen hinten'), lung_left_caudal=(np.where(c(Fc) >= 0, L, far), 'Pulmo sinister, lobus caudalis', 'Left lung, caudal lobe', 'Linke Lunge, Zwerchfelllappen'),
                lung_right_cranial_cr=(np.where(c(Fm) < 0, R_, far), 'Pulmo dexter, lobus cranialis (pars cranialis)', 'Right lung, cranial lobe, front part', 'Rechte Lunge, Spitzenlappen vorn'), lung_right_cranial_ca=(np.where((c(Fm) >= 0) & (c(Fr) < 0), R_, far), 'Pulmo dexter, lobus cranialis (pars caudalis)', 'Right lung, cranial lobe, back part', 'Rechte Lunge, Spitzenlappen hinten'), lung_right_middle=(np.where((c(Fr) >= 0) & (c(Fc) < 0), R_, far), 'Pulmo dexter, lobus medius', 'Right lung, middle lobe', 'Rechte Lunge, Mittellappen'), lung_right_caudal=(np.where(c(Fc) >= 0, R_, far), 'Pulmo dexter, lobus caudalis', 'Right lung, caudal lobe', 'Rechte Lunge, Zwerchfelllappen'))
tot = 0
for k, (f, la, en, de) in lobes().items(): tot += save(k, np.where(np.broadcast_to(f, SH) > -.006, f, -.006), la, en, de, 'lung', smooth=12)
log('lungs %.1f L' % tot)
def sheet_mesh():
    """diaphragm as a real sheet: height field over the cross section, thickened along its normal"""
    n_ = xd.shape; G_ = np.stack([(900 - xd) * K, np.repeat(Y[:, None], n_[1], 1), np.repeat(Z[None], n_[0], 0)], -1); I_ = np.clip(((G_ - LO) / H).astype(int), 0, np.array(SH) - 1); ok_ = dt[I_[..., 0], I_[..., 1], I_[..., 2]] > .0035; ok_ &= med[I_[..., 0], I_[..., 1], I_[..., 2]] > -.004; ok_ = keep_big(ndi.binary_opening(ok_, iterations=2), .3)
    N_ = np.cross(np.gradient(G_, axis=0), np.gradient(G_, axis=1)); N_ /= np.linalg.norm(N_, axis=2, keepdims=True); N_ = np.stack([ndi.gaussian_filter(N_[..., q], 2) for q in range(3)], -1); th_ = .0021 + .0030 * np.exp(-((PY[0, 0][None] - 262) / 30.) ** 2) * (np.abs(Y[:, None]) < .06); A_ = (G_ + N_ * th_[..., None]).reshape(-1, 3); B_ = (G_ - N_ * th_[..., None]).reshape(-1, 3); m_ = n_[1]; i_, j_ = np.where(ok_[:-1, :-1] & ok_[1:, :-1] & ok_[:-1, 1:] & ok_[1:, 1:]); a_ = i_ * m_ + j_; q_ = np.stack([a_, a_ + 1, a_ + m_ + 1, a_ + m_], 1); t1 = np.r_[q_[:, [0, 1, 2]], q_[:, [0, 2, 3]]]; e_ = np.r_[q_[:, [0, 1]], q_[:, [1, 2]], q_[:, [2, 3]], q_[:, [3, 0]]]; key_ = {(int(a), int(b)) for a, b in e_}; rim = np.array([(a, b) for a, b in key_ if (b, a) not in key_]); O_ = len(A_); f_ = np.r_[t1, t1[:, ::-1] + O_, np.c_[rim[:, 1], rim[:, 0], rim[:, 0] + O_], np.c_[rim[:, 1], rim[:, 0] + O_, rim[:, 1] + O_]]; V_ = np.r_[A_, B_]; u_, k_ = np.unique(f_, return_inverse=True); v_, f_ = taubin(V_[u_], k_.reshape(-1, 3), 12), k_.reshape(-1, 3); vol_ = np.einsum('ij,ij->i', v_[f_[:, 0]], np.cross(v_[f_[:, 1]], v_[f_[:, 2]])).sum(); return v_, (f_ if vol_ > 0 else f_[:, ::-1])
savemesh('diaphragm', *sheet_mesh(), 'Diaphragma', 'Diaphragm (skirt and hanger)', 'Zwerchfell', 'thorax', 'attachments from Sisson 1914')
import trimesh as _t
for col, (v_, f_, la, en, de) in VES.items():
    # the reference heart chambers are replaced by the scanned heart: drop everything in and around it
    cxyz = v_[f_].mean(1); g_ = np.clip(((cxyz - LO) / H).astype(int), 0, np.array(SH) - 1); dd_ = dh[g_[:, 0], g_[:, 1], g_[:, 2]]; keep = dd_ > -.5 if False else ~(heart[g_[:, 0], g_[:, 1], g_[:, 2]] & (EDT(heart, sampling=H)[g_[:, 0], g_[:, 1], g_[:, 2]] > .012)); edge = np.linalg.norm(v_[f_[:, 0]] - v_[f_[:, 1]], axis=1); f2 = f_[keep]; cc = _t.graph.connected_components(_t.Trimesh(v_, f2, process=False).face_adjacency, nodes=np.arange(len(f2)), min_len=60); f2 = f2[np.concatenate(cc)]; u_, i_ = np.unique(f2, return_inverse=True); savemesh('arteries' if col == 'red' else 'veins', v_[u_], i_.reshape(-1, 3), la, en, de, 'vessel', 'Google Body cow (Leo White, Apache-2.0), warped to this skeleton')
for k, (pts, r, la, en, de) in TUBES.items():
    p, rr = TS[k][1:]; n = 28; T = np.gradient(p, axis=0); w = np.cross(T, [0.05, 1, .1]); v, f = sweep(p, rr, rr, w, n, 2.0); savemesh(k, v, f, la, en, de, 'airway' if k[:2] in ('tr', 'br') and 'cephal' not in k else ('digestive' if k == 'oesophagus' else 'vessel'), 'positions from Sisson 1914')
# ------------------------------------------------------------------ abdomen
ORG = []  # key, latin, en, de, litres, list of (points(px,py,y cm), radii cm)
def org(*a): ORG.append(a)
org('rumen', 'Rumen', 'Rumen', 'Pansen', 88, [([(905, 330, 8), (1010, 325, 9), (1150, 335, 9.5), (1290, 345, 10), (1352, 345, 9)], [9, 13, 14.5, 13.5, 11]), ([(965, 520, 7.5), (1080, 540, 8), (1200, 540, 8), (1290, 505, 8), (1352, 462, 7.5)], [9, 12, 12.5, 11, 8.5]), ([(880, 430, 6), (915, 480, 6.5)], [9, 9.5])])
org('reticulum', 'Reticulum', 'Reticulum (honeycomb)', 'Netzmagen', 7.2, [([(862, 545, 2.5), (872, 585, 2.0)], [8, 7.5])])
org('omasum', 'Omasum', 'Omasum (bible)', 'Blättermagen, Psalter', 9.5, [([(948, 480, -12.0), (968, 520, -11.5)], [8.4, 8.6])])
org('abomasum', 'Abomasum', 'Abomasum', 'Labmagen', 10.5, [([(905, 625, -1.5), (960, 640, -3.5), (1030, 648, -6), (1095, 622, -12), (1130, 585, -16.5), (1128, 545, -18.4)], [5.5, 7, 7.4, 6.8, 5.6, 3.6])])
org('liver', 'Hepar', 'Liver', 'Leber', 7.5, [([(842, 510, -3.0), (850, 430, -7.5), (880, 360, -11), (940, 305, -14), (1015, 270, -16), (1075, 262, -17.5)], [4.2, 5.5, 6.5, 6.8, 6.0, 4.0]), ([(840, 470, 1.0), (845, 500, -6)], [3.4, 4.2])])
org('caecum', 'Caecum', 'Caecum', 'Blinddarm', 6.0, [([(1195, 395, -18), (1270, 370, -17), (1350, 350, -13.5), (1432, 338, -7.5)], [4.6, 5.6, 5.8, 5.4])])
org('jejunum_zone', 'Jejunum et ileum', 'Small intestine', 'Dünndarm', 30, [([(1030, 430, -20.5), (1062, 495, -20), (1125, 480, -20), (1195, 545, -17.5), (1275, 575, -15.5), (1342, 520, -13.5), (1395, 450, -10), (1420, 395, -7)], [3.2, 4.0, 4.0, 6, 6.6, 6.2, 5.5, 4]), ([(1190, 450, -6.5), (1300, 420, -6)], [5, 5])])
# spiral colon: disc in a sagittal plane on the right of the mesentery, centripetal and centrifugal coils
def spiral():
    c = np.array([1205., 452.]); t = np.linspace(0, 1, 700); turns = 1.75; r0, r1 = 92, 16; a1 = 2 * np.pi * turns * t; ra = r0 + (r1 - r0) * t; a2 = a1[-1] - 2 * np.pi * turns * t + np.pi * .06; pitch = (r0 - r1) / turns
    A_ = np.c_[c[0] + ra * np.cos(a1 + 2.6) * 1.12, c[1] + ra * np.sin(a1 + 2.6)]; rb_ = r1 + (r0 - r1) * t + pitch / 2 * np.clip(t * 6, 0, 1); B_ = np.c_[c[0] + rb_ * np.cos(a1[-1] + 2.6 - a1) * 1.12, c[1] + rb_ * np.sin(a1[-1] + 2.6 - a1)]
    p = np.r_[A_, B_[6:]]; s = np.linspace(0, 1, len(p)); y = -12.6 - 1.0 * np.cos((p[:, 0] - c[0]) / 90 * 1.2); return np.c_[p, y]
SPIR = spiral(); E = []
def orgsd(o):
    f = np.full(SH, .5, np.float32)
    for pts, r in o[5]: f = np.minimum(f, tube_sd(pts, np.array(r) / 100, 90)[0])
    return f
CARVE = {}   # exact shapes that keep their form: gut tubes, kidneys, spleen
def gut(key, pts, r, latin, en, de, bulge=0., per=.03, kg=None):
    p = curve(np.array([P(a, b, c / 100) for a, b, c in pts]), 900 if len(pts) < 60 else len(pts)); seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; rr = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r)) / 100
    CARVE[key] = poly_sd(p, rr, .03); rv = rr * (1 + bulge * np.sin(seg / per * 2 * np.pi)); w = np.cross(np.gradient(p, axis=0), [.13, .97, .21]); v, f = sweep(p, rv, rv, w, 24, 2.0); savemesh(key, v, f, latin, en, de, 'digestive', 'Sisson 1914', length_m=round(float(seg[-1]), 2), target_litres=kg)
gut('duodenum', [(1128, 535, -18.5), (1095, 450, -21), (1040, 372, -19.5), (1055, 335, -18.5), (1150, 322, -18.5), (1270, 312, -16.5), (1370, 316, -11), (1398, 330, -7), (1360, 330, -3.4), (1250, 340, -3.6), (1150, 345, -5)], [1.7] * 11, 'Duodenum', 'Duodenum', 'Zwölffingerdarm')
gut('colon_desc', [(1085, 330, -4.5), (1170, 300, -.5), (1290, 290, 1.0), (1390, 285, 1.0), (1470, 245, .3), (1540, 205, 0), (1610, 178, 0), (1642, 172, 0)], [2.0, 2.0, 2.1, 2.4, 3.2, 3.8, 3.4, 2.0], 'Colon descendens et rectum', 'Descending colon and rectum', 'Absteigender Dickdarm und Mastdarm')
gut('colon_spiral', SPIR, 1.95, 'Ansa spiralis coli', 'Spiral colon', 'Kolonscheibe', .05, .035)
S_GB = 'Google Body cow (Leo White, Apache-2.0), scaled to 21 cm'
def kidney(key, src, c, L, ang, latin, en, de):
    q = np.load(f'out/gb/Urinary_Reproductive_System__kidney__{src}.npz'); v = q['v'].astype(float); v = v - v.mean(0); u = np.linalg.svd(v, full_matrices=False)[2]; e = np.ptp(v @ u.T, axis=0); v = v * (L / e[0]); v = v @ Rn.from_euler('y', ang, degrees=True).as_matrix().T + P(c[0], c[1], c[2] / 100); f = q['f']; savemesh(key, v, f, latin, en, de, 'urinary', S_GB); m = winding(v, f, LO, H, SH); CARVE[key] = np.where(m, -EDT(m, sampling=H), EDT(~m, sampling=H)).astype(np.float32)
ks = sorted(('000', '001'), key=lambda k: np.load(f'out/gb/Urinary_Reproductive_System__kidney__{k}.npz')['v'][:, 1].mean())
kidney('kidney_right', ks[0], (1118, 282, -8.8), .215, 0, 'Ren dexter', 'Right kidney', 'Rechte Niere'); kidney('kidney_left', ks[1], (1238, 300, -4.6), .205, 0, 'Ren sinister', 'Left kidney', 'Linke Niere')
from matplotlib.path import Path as MP
SP = curve(np.array([[1078, 258, 0], [1040, 255, 0], [975, 320, 0], [915, 410, 0], [880, 490, 0], [888, 528, 0], [925, 520, 0], [985, 440, 0], [1045, 350, 0], [1085, 285, 0], [1078, 258, 0]], float), 200)[:, :2]; A2, B2 = np.meshgrid(px, py, indexing='ij'); ms = MP(SP).contains_points(np.c_[A2.ravel(), B2.ravel()]).reshape(A2.shape); s2 = np.where(ms, -EDT(ms, sampling=H), EDT(~ms, sampling=H)); ws = np.minimum(dt - .0085, sdD - .004); T_ = .027 * np.sqrt(np.clip(-s2 / .045, 0, 1))[:, None, :]
CARVE['spleen'] = np.where((YY > .03) & (ws > 0), np.maximum(ws - T_, .001 - ws), .05).astype(np.float32); save('spleen', -CARVE['spleen'], 'Lien', 'Spleen', 'Milz', 'spleen', kg=.95)
cav = np.full(SH, .5, np.float32)
for k_ in CARVE: cav = np.minimum(cav, CARVE[k_])
sds = [orgsd(o) for o in ORG]; log('organ fields')
pel = ~bone & ~mus & (np.abs(YY) < .115) & (PX > 1440) & (PY > 150) & (PY < 330)
region = abdo | pel; keep_off = (med > .001); region &= keep_off & (cav > .0008)
FIX = {}
def assign(off):
    best = np.full(SH, 0., np.float32); lab = np.zeros(SH, np.uint8)
    for i, s in enumerate(sds): v = s - off[i]; m = v < best; best = np.where(m, v, best); lab[m] = i + 1
    lab[~region] = 0; return lab
tgt = np.array([o[4] for o in ORG]); off = np.zeros(len(ORG))
for it in range(26):
    lab = assign(off); vol = np.bincount(lab.ravel(), minlength=len(ORG) + 1)[1:] * H ** 3 * 1e3; r = vol / tgt; st = np.clip(np.cbrt(tgt / np.maximum(vol, .02)) - 1, -.12, .15) * np.cbrt(tgt / 1000 / 4.19) * 1.1; lim = np.array([FIX.get(o[0], .07) for o in ORG]); off = np.clip(off + st, -.03, lim)
log('organs: ' + ', '.join('%s %.1f/%.1f' % (o[0], a, b) for o, a, b in zip(ORG, vol, tgt)))
# boundary fields: own versus best competitor, limited by the cavity wall
b1 = np.full(SH, 0., np.float32); b2 = np.full(SH, 0., np.float32)
for i, s in enumerate(sds): v = s - off[i]; m = v < b1; b2 = np.where(m, b1, np.minimum(b2, v)); b1 = np.where(m, v, b1)
wall = (EDT(region, sampling=H) - EDT(~region, sampling=H)).astype(np.float32) - .0004; wall = ndi.gaussian_filter(wall, .7)
def orgfield(i, gap=.0007): v = sds[i] - off[i]; o = np.where(lab == i + 1, b2, b1); return np.minimum((o - v) * .5 - gap, np.minimum(-v, wall))
KIDX = {o[0]: i for i, o in enumerate(ORG)}
for i, o in enumerate(ORG):
    k = o[0]; f = orgfield(i)
    if k == 'rumen':
        # grooves between the sacs show on the surface as shallow furrows
        depth = np.where(lab == i + 1, EDT(lab == i + 1, sampling=H), 0); xl = PX - 900; lg = PY - (428 + 26 * np.sin((PX - 900) / 480 * np.pi)); cor = [np.abs(PX - (1318 + .25 * (PY - 340))) * (PY < 430), np.abs(PX - (1318 - .20 * (PY - 500))) * (PY >= 430)]; w = lambda d, s: np.exp(-(d * K / s) ** 2)
        g = .013 * w(lg, .010) * np.clip((PX - 930) / 40, 0, 1); g = np.maximum(g, .012 * w(cor[0] + cor[1], .010)); g = np.maximum(g, .010 * w(PX - 948 - .3 * (PY - 430), .011) * (PY > 400)); cr = .020 * w(lg, .016) * np.clip((PX - 1330) / 60, 0, 1); f = f - np.maximum(g, cr)
        f = ndi.gaussian_filter(f.astype(np.float32), 1.4)
    if k == 'jejunum_zone': np.savez_compressed('out/jejunum_zone.npz', m=(lab == i + 1), lo=LO, h=H); continue
    if k == 'liver': f = ndi.gaussian_filter(f.astype(np.float32), 1.1)
    save(k, f, o[1], o[2], o[3], 'liver' if k == 'liver' else 'digestive', kg=o[4], smooth=10)
json.dump(META, open('out/organ_meta.json', 'w'), indent=0, ensure_ascii=False); np.savez_compressed('out/organ_labels.npz', lab=lab, lo=LO, h=H, region=region, thor=thor); log('done', len(META), 'organ meshes')
