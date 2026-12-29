"""Tendons, ligaments, discs, spinal cord, eyes, udder, hooves. Writes out/soft/*.npz (left side unless sym)"""
import numpy as np, json, sys, os, glob; sys.path.insert(0, 'pipeline')
from geom import *; from vox import *; import trimesh; import scipy.ndimage as ndi
from skeleton import DISC, LV, FR, TIP, TAIL
os.makedirs('out/soft', exist_ok=True); [os.remove(f) for f in glob.glob('out/soft/*.npz')]; META = []
_b = {}
def bone(n):
    if n not in _b: _b[n] = np.load(f'out/bones/{n}.npz')['v'].astype(float)
    return _b[n]
def srf(n, py, o, side, dy=0., tol=.0035):
    """point on the cranial(+1) or caudal(-1) surface of a bone at plate height py, o mm away from it"""
    v = bone(n); z = (PY0 - py) * K; w = v[abs(v[:, 2] - z) < tol]; w = w if len(w) > 3 else v[np.argsort(abs(v[:, 2] - z))[:30]]
    yc = (w[:, 1].min() + w[:, 1].max()) / 2 + dy / 1000; u = w[abs(w[:, 1] - yc) < .006]; u = u if len(u) else w; x = u[:, 0].max() if side > 0 else u[:, 0].min(); return np.array([x + side * o / 1000, yc, z])
F = lambda n, py, o=2., dy=0.: srf(n, py, o, 1, dy); B = lambda n, py, o=2., dy=0.: srf(n, py, o, -1, dy); Q = lambda px, py, y: P(px, py, y / 100)
def save(key, v, f, latin, en, de, group, sym=False, src='courses from Sisson 1914 and the 1898 plates'):
    np.savez_compressed(f'out/soft/{key}.npz', v=np.asarray(v, np.float32), f=np.asarray(f, np.int32)); META.append(dict(key=key, latin=latin, en=en, de=de, group=group, sym=sym, src=src))
def cord(key, pts, w, t, latin, en, de, group='tendon', wide=(0, 1, 0), sym=False, n=90):
    """strap: half width w and half thickness t (mm), wide = direction of the broad side"""
    c = curve(np.array(pts), n); s = np.linspace(0, 1, n); W = np.interp(s, np.linspace(0, 1, len(np.atleast_1d(w))), np.atleast_1d(w)) / 1000; T = np.interp(s, np.linspace(0, 1, len(np.atleast_1d(t))), np.atleast_1d(t)) / 1000
    c = ndi.gaussian_filter1d(c, 2.2, axis=0, mode='nearest'); v, f = sweep(c, W, T, np.tile(np.array(wide, float), (n, 1)), 18, 2.2); save(key, v, f, latin, en, de, group, sym)
def sheet(key, top, bot, t, latin, en, de, group='ligament', sym=False, n=70, m=24):
    a, b = curve(np.array(top), n), curve(np.array(bot), n); s = np.linspace(0, 1, m)[:, None, None]; G = a[None] * (1 - s) + b[None] * s; N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12
    A, C = (G + N * t / 1000).reshape(-1, 3), (G - N * t / 1000).reshape(-1, 3); i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij'); q = (i * n + j).ravel(); f = np.r_[np.c_[q, q + 1, q + n + 1], np.c_[q, q + n + 1, q + n]]; o = m * n; rim = np.r_[np.arange(n - 1), (np.arange(m - 1) + 1) * n - 1, (m * n - 1) - np.arange(n - 1), (np.arange(m - 1, 0, -1)) * n]; nx = np.roll(rim, -1)
    f = np.r_[f, f[:, ::-1] + o, np.c_[rim, rim + o, nx + o], np.c_[rim, nx + o, nx]]; tm = trimesh.Trimesh(np.r_[A, C], f, process=False); trimesh.repair.fix_normals(tm); save(key, tm.vertices, tm.faces, latin, en, de, group, sym)
# ------------------------------------------------------------------ digits: helper for both limbs
def digit_pts(limb, d, side, o):
    r = []
    for b, fr in (('P1', (.80, .25)), ('P2', (.70,)), ('P3', (.80,) if side > 0 else (.35,))):
        v = bone(f'{limb}_{b}_{d}'); z0, z1 = v[:, 2].min(), v[:, 2].max()
        for q in fr: r.append(srf(f'{limb}_{b}_{d}', PY0 - (z0 + (z1 - z0) * q) / K, o, side))
    return r
mz = lambda n, q: PY0 - (bone(n)[:, 2].min() + np.ptp(bone(n)[:, 2]) * q) / K
MC, MT = 'metacarpus', 'metatarsus'
# ------------------------------------------------------------------ forelimb tendons
for d, dy, nm in (('lat', 9, 'lateral'), ('med', -9, 'medial')):
    cord(f'ext_fore_{d}', [Q(688, 758, 20.7 if d == 'lat' else 20.2), F('radius_ulna', 785, 3, dy * .5), F('carpal_intermediate', mz('carpal_intermediate', .5), 4, dy * .4), F(MC, mz(MC, .92), 3, dy * .5), F(MC, mz(MC, .55), 2.5, dy * .6), F(MC, mz(MC, .15), 3.5, dy * 1.2)] + digit_pts('fore', d, 1, 2.2), [5, 5, 5, 5.5, 6, 7], [2.4, 2.2, 2.0, 1.9], 'Tendo m. extensoris digitorum communis', f'Extensor tendon, {nm} toe (fore)', 'Strecksehne, vorn')
    cord(f'ddf_fore_{d}', [Q(724, 778, 18.4), Q(722, 812, 17.7), B(MC, mz(MC, .92), 7, dy * .2), B(MC, mz(MC, .5), 7, dy * .3), B(MC, mz(MC, .12), 9, dy * 1.1)] + digit_pts('fore', d, -1, 3.0), [7, 7, 6.5, 6.5, 7, 7.5], [4.6, 4.2, 3.6, 3.0], 'Tendo m. flexoris digitorum profundi', f'Deep flexor tendon, {nm} toe (fore)', 'Tiefe Beugesehne, vorn')
    cord(f'sdf_fore_{d}', [Q(732, 778, 18.6), Q(727, 812, 18.0), B(MC, mz(MC, .92), 13, dy * .3), B(MC, mz(MC, .5), 13, dy * .4), B(MC, mz(MC, .12), 15, dy * 1.2)] + digit_pts('fore', d, -1, 8.0)[:3], [7, 7, 7, 7, 7], [3.4, 3.0, 2.8, 2.2], 'Tendo m. flexoris digitorum superficialis', f'Superficial flexor tendon, {nm} toe (fore)', 'Oberflächliche Beugesehne, vorn')
    cord(f'ext_hind_{d}', [Q(1566, 712, 20.2 if d == 'lat' else 19.6), F('tibia', 735, 3, dy * .5), F('talus', mz('talus', .5), 5, dy * .4), F(MT, mz(MT, .94), 3, dy * .5), F(MT, mz(MT, .55), 2.5, dy * .6), F(MT, mz(MT, .15), 3.5, dy * 1.2)] + digit_pts('hind', d, 1, 2.2), [5, 5, 5, 5.5, 6, 7], [2.4, 2.2, 2.0, 1.9], 'Tendo m. extensoris digitorum longi', f'Extensor tendon, {nm} toe (hind)', 'Strecksehne, hinten')
    cord(f'ddf_hind_{d}', [Q(1603, 706, 18.2), Q(1622, 738, 17.4), B(MT, mz(MT, .94), 7, dy * .2), B(MT, mz(MT, .5), 7, dy * .3), B(MT, mz(MT, .12), 9, dy * 1.1)] + digit_pts('hind', d, -1, 3.0), [7, 7, 6.5, 6.5, 7, 7.5], [4.8, 4.4, 3.8, 3.0], 'Tendo m. flexoris digitorum profundi', f'Deep flexor tendon, {nm} toe (hind)', 'Tiefe Beugesehne, hinten')
    cal = bone('calcaneus'); top = cal[cal[:, 2] > cal[:, 2].max() - .008].mean(0)
    cord(f'sdf_hind_{d}', [Q(1596, 642, 19.1), Q(1616, 664, 19.6), top + [-.004, 0, .009], top + [-.026, 0, -.012], B('calcaneus', mz('calcaneus', .45), 5), B(MT, mz(MT, .94), 14, dy * .3), B(MT, mz(MT, .5), 13, dy * .4), B(MT, mz(MT, .12), 15, dy * 1.2)] + digit_pts('hind', d, -1, 8.0)[:3], [5, 7, 12, 9, 7.5, 7, 7, 7], [3.6, 3.4, 2.6, 2.8, 2.8, 2.2], 'Tendo m. flexoris digitorum superficialis', f'Superficial flexor tendon, {nm} toe (hind)', 'Oberflächliche Beugesehne, hinten')
    for l, M_, limb in (('fore', MC, 'fore'), ('hind', MT, 'hind')):
        s1 = bone(f'{limb}_sesamoid1_{d}').mean(0); cord(f'interosseus_{l}_{d}', [B(M_, mz(M_, .95), 1, 0), B(M_, mz(M_, .6), 2, dy * .3), B(M_, mz(M_, .3), 2.5, dy * .8), s1 + [.002, 0, .008]], [8, 8, 6, 6], [2.6, 2.8, 2.6], 'M. interosseus medius', f'Suspensory ligament, {nm} branch ({l})', 'Fesselträger', 'ligament')
cord('ecr_tendon', [Q(675, 770, 18.9), F('radius_ulna', 790, 3, -3), F('carpal_radial', mz('carpal_radial', .4), 4, 6), F(MC, mz(MC, .955), 1.5, -6)], [6, 6.5, 7, 8], [2.8, 2.4, 2.2], 'Tendo m. extensoris carpi radialis', 'Tendon of extensor carpi radialis', 'Sehne des Handstreckers')
cord('ecu_tendon', [Q(724, 765, 20.4), bone('carpal_accessory').mean(0) + [0, .008, .010]], [4, 5], [2.4, 2.2], 'Tendo m. extensoris carpi ulnaris', 'Tendon of ulnaris lateralis', 'Sehne des äußeren Ellbogenmuskels')
cord('fcu_tendon', [Q(730, 765, 17.6), bone('carpal_accessory').mean(0) + [-.004, -.006, .010]], [4, 5], [2.4, 2.2], 'Tendo m. flexoris carpi ulnaris', 'Tendon of flexor carpi ulnaris', 'Sehne des inneren Ellbogenmuskels')
# ------------------------------------------------------------------ hindlimb
cord('calcaneal_tendon', [Q(1574, 612, 19.0), Q(1596, 640, 19.3), top + [.010, -.002, .004], top + [.002, -.002, -.004]], [6, 8, 11, 10], [5, 6, 6, 5], 'Tendo calcaneus communis', 'Achilles tendon', 'Achillessehne')
pt = bone('patella'); pb = pt[pt[:, 2] < np.quantile(pt[:, 2], .12)].mean(0)
for k, a, b, w, en in (('lat', [.004, .017, .010], Q(1452, 552, 21.4), 6, 'lateral'), ('mid', [.010, 0, 0], Q(1444, 556, 19.6), 8, 'middle'), ('med', [.004, -.020, .010], Q(1450, 552, 17.6), 6, 'medial')):
    cord(f'patellar_lig_{k}', [pb + a, (pb + a) * .5 + b * .5 + [.012, 0, 0], b], w, 3.6, f'Lig. patellae ({en})', f'Patellar ligament, {en}', 'Kniescheibenband', 'ligament')
cord('tib_cran_tendon', [Q(1572, 726, 18.6), F('talus', mz('talus', .55), 4, -8), F(MT, mz(MT, .96), 2, -10)], [4, 5, 7], [2.2, 2], 'Tendo m. tibialis cranialis et peronei tertii', 'Tendon of tibialis cranialis and peroneus tertius', 'Sehne des vorderen Schienbeinmuskels')
cord('collat_stifle_lat', [Q(1470, 488, 22.4), Q(1480, 535, 22.4)], 6, 2.4, 'Lig. collaterale laterale genus', 'Lateral collateral ligament of the stifle', 'Äußeres Kniegelenksband', 'ligament', (1, 0, 0)); cord('collat_stifle_med', [Q(1470, 492, 15.6), Q(1482, 545, 15.8)], 7, 2.2, 'Lig. collaterale mediale genus', 'Medial collateral ligament of the stifle', 'Inneres Kniegelenksband', 'ligament', (1, 0, 0))
sheet('sacrosciatic_lig', [Q(1395, 178, 4.6), Q(1445, 160, 4.0), Q(1500, 142, 3.0), Q(1555, 130, 2.6)], [Q(1440, 228, 9.8), Q(1510, 246, 9.6), Q(1570, 236, 10.2), Q(1612, 212, 11.6)], 1.3, 'Lig. sacrotuberale latum', 'Sacrosciatic ligament', 'Breites Beckenband')
# ------------------------------------------------------------------ neck and back
cord('funiculus_nuchae', [Q(276, 196, 0), Q(330, 182, 0), Q(420, 172, 0), Q(520, 160, 0), Q(600, 153, 0), Q(676, 140, 0)], [11, 12, 13, 15, 17, 14], [7, 7.5, 8, 8, 6.5, 5], 'Lig. nuchae, funiculus', 'Nuchal ligament, cord', 'Nackenband, Strang', 'ligament', sym=True)
sheet('lamina_nuchae', [Q(372, 181, 0), Q(440, 175, 0), Q(520, 166, 0), Q(585, 160, 0)], [Q(388, 199, 0), Q(420, 231, 0), Q(476, 270, 0), Q(548, 232, 0)], 1.8, 'Lig. nuchae, lamina', 'Nuchal ligament, sheet', 'Nackenband, Platte', sym=True)
tips = [TIP[k] for k in LV if k in TIP and k[0] in 'TL' and k not in ('T1',)]; cord('supraspinous_lig', [Q(a, b - 2.5, 0) for a, b in tips] + [Q(1345, 127, 0), Q(1455, 106, 0)], [13, 11, 9, 8, 7, 6], 2.6, 'Lig. supraspinale', 'Supraspinous ligament', 'Dornfortsatzband', 'ligament', sym=True, n=200)
cord('linea_alba', [Q(905, 668, 0), Q(1010, 677, 0), Q(1125, 702, 0), Q(1190, 688, 0), Q(1255, 651, 0), Q(1330, 585, 0), Q(1400, 495, 0), Q(1455, 408, 0), Q(1488, 334, 0)], [5, 8, 10, 10, 8, 7, 6], 2.4, 'Linea alba', 'Linea alba', 'Weiße Linie', 'ligament', sym=True, n=160)
# ------------------------------------------------------------------ discs and spinal cord
for i in range(1, len(LV)):
    c = P(*DISC[i])[[0, 2]]; a, b = P(*DISC[i - 1])[[0, 2]], P(*DISC[i + 1])[[0, 2]]; e = unit(np.r_[(b - a)[0], 0, (b - a)[1]]); C = LV[i][0] == 'C' or LV[i] == 'T1'; w, hh, t = (.021, .019, .0032) if C else ((.0225, .0195, .0026) if LV[i][0] == 'T' else (.0265, .0205, .0040)); s = np.linspace(-1, 1, 9); cc = np.array([c[0], 0, c[1]]) + e[None] * (s * t)[:, None]; r = np.interp(abs(s), [0, .7, 1], [1.04, 1, .9]); v, f = sweep(cc, w * r, hh * r, np.tile([0, 1, 0.], (9, 1)), 36, 2.2); save(f'disc_{LV[i - 1]}_{LV[i]}', v, f, 'Discus intervertebralis', f'Disc {LV[i - 1]}/{LV[i]}', 'Bandscheibe', 'disc', True)
can = []
for i, n in enumerate(LV): tm, te, tn = FR[n]; q = tm + tn * (.030 if n[0] == 'C' else .034 if n[0] == 'T' else .035); can.append([q[0], 0, q[1]])
can = [P(292, 215, 0)] + can + [P(1370, 178, 0), P(1410, 160, 0)]; cord('spinal_cord', can, [9, 9, 8.5, 8, 7, 6.5, 6.5, 7, 6, 3], [7, 7, 6.6, 6, 5.6, 5.4, 5.4, 5.6, 5, 2.5], 'Medulla spinalis', 'Spinal cord', 'Rückenmark', 'nerve', sym=True, n=260)
# ------------------------------------------------------------------ eye
o = np.array(json.load(open('out/head_lm.json'))['orbit']); g = trimesh.creation.icosphere(4, .0178); save('eyeball', g.vertices * [1, .97, 1] + o * [1, 0, 1] + [-.002, .0935, .004], g.faces, 'Bulbus oculi', 'Eyeball', 'Augapfel', 'eye', src='Sisson 1914')
# ------------------------------------------------------------------ hooves: horn capsule around each P3
for limb in ('fore', 'hind'):
    for d in ('lat', 'med'):
        v3 = bone(f'{limb}_P3_{d}'); v2 = bone(f'{limb}_P2_{d}'); h = .0011; allv = np.r_[v3, v2]; lo = v3.min(0) - .03; lo[2] = -.003; hi = v3.max(0) + .035; sh = tuple(((hi - lo) / h).astype(int)); x, y, z = np.meshgrid(*[lo[i] + (np.arange(sh[i]) + .5) * h for i in range(3)], indexing='ij', sparse=True); c = (v3.min(0) + v3.max(0)) / 2; toe, heel = v3[:, 0].max() + .015, v3[:, 0].min() - .030; top_ = v3[:, 2].max() + .012; s_ = 1 if d == 'lat' else -1
        q = np.clip((x - heel) / (toe - heel), 0, 1); zt = top_ * (1.0 - .92 * np.clip((q - .28) / .72, 0, 1) ** 1.15) * (1 - .30 * np.clip((.28 - q) / .28, 0, 1)); wd = .0275 * np.sqrt(np.clip(1 - (np.clip((q - .32) / .70, 0, 1)) ** 2.4, 0, 1)) * (.72 + .28 * np.clip(q / .25, 0, 1)); cy = c[1] + s_ * .0015 + s_ * (-.010) * np.clip((q - .4) / .6, 0, 1) ** 1.5
        inner_flat = np.where((y - cy) * s_ < 0, .66, 1.0); heel_line = (x - heel) - .22 * z - .010 * np.exp(-(z / .012) ** 2) * 0; parts = [zt - z, z - .0005, wd * inner_flat * (1 + .10 * (1 - z / top_)) - np.abs(y - cy), (toe - x), heel_line]; parts = np.broadcast_arrays(*parts); mn = np.minimum.reduce(parts); kk = .0035; f_ = mn - kk * np.log(sum(np.exp(-np.clip((p_ - mn) / kk, 0, 30)) for p_ in parts)); f_ = np.minimum(f_, z - .0002); f_ = ndi.gaussian_filter(f_.astype(np.float32), 1.8); vv, ff = mesh(np.pad(f_, 1, constant_values=-.004), lo - h, h, level=0., smooth=12, target=16000); save(f'hoof_{limb}_{d}', vv, ff, 'Capsula ungulae', f'Claw, {limb} {d}', 'Klaue', 'hoof')
# dew claws
for limb, M_ in (('fore', MC), ('hind', MT)):
    for d, s_ in (('lat', 1), ('med', -1)): s1 = bone(f'{limb}_sesamoid1_{d}').mean(0); g = trimesh.creation.icosphere(4, 1); v = g.vertices * [.010, .0105, .017]; v[:, 2] = np.where(v[:, 2] > 0, v[:, 2] * .7, v[:, 2]); save(f'dewclaw_{limb}_{d}', v @ Rn.from_euler('y', 28, degrees=True).as_matrix().T + s1 + [-.019, s_ * .004, -.010], g.faces, 'Paradigitus', f'Dew claw, {limb} {d}', 'Afterklaue', 'hoof')
# ------------------------------------------------------------------ udder
h = .0025; lo = np.array([-1.02, -.20, .40]); sh = (240, 160, 190); X, Y, Z = np.meshgrid(*[lo[i] + (np.arange(sh[i]) + .5) * h for i in range(3)], indexing='ij', sparse=True)
def ell(c, r, y0): q = P(c[0], c[1], 0); return (np.sqrt(((X - q[0]) / r[0]) ** 2 + ((np.abs(Y) - y0) / r[1]) ** 2 + ((Z - q[2]) / r[2]) ** 2) - 1) * min(r)
def smin(a, b, k): m = np.minimum(a, b); return m - k * np.log(np.exp(-(a - m) / k) + np.exp(-(b - m) / k))
fq = ell((1378, 588), (.090, .072, .100), .060); rq = ell((1462, 572), (.088, .074, .125), .066); body = smin(fq, rq, .006)
trunk = np.load('out/trunk.npz'); tin = winding(trunk['v'].astype(float), trunk['f'], lo, h, sh); wall = EDT(~tin, sampling=h) - .024   # stays outside the abdominal wall
def teat(px, py, y0, L, r):
    a, b = P(px, py, y0), P(px - 3, py + L / K, y0 * 1.06); t = np.clip(((X - a[0]) * (b - a)[0] + (np.abs(Y) - a[1]) * (b - a)[1] + (Z - a[2]) * (b - a)[2]) / ((b - a) ** 2).sum(), 0, 1); return np.sqrt((X - a[0] - t * (b - a)[0]) ** 2 + (np.abs(Y) - a[1] - t * (b - a)[1]) ** 2 + (Z - a[2] - t * (b - a)[2]) ** 2) - r * (1.12 - .25 * t)
f_ = smin(body, np.minimum(teat(1370, 648, .064, .062, .0120), teat(1448, 650, .056, .055, .0115)), .007); f_ = np.maximum(f_, -wall); f_ = np.maximum(f_, .0016 - np.abs(Y)); f_ = ndi.gaussian_filter(np.broadcast_to(-f_, sh).astype(np.float32), .9); half = np.where(Y > 0, f_, -.01); vv, ff = mesh(np.pad(half, 1, constant_values=-.01), lo - h, h, level=0., smooth=10, target=60000); save('udder', vv, ff, 'Uber', 'Udder', 'Euter', 'udder', src='position from the 1898 plates'); print('udder litres (both halves) %.1f' % (2 * (half > 0).sum() * h ** 3 * 1e3))
json.dump(META, open('out/soft_meta.json', 'w'), indent=0, ensure_ascii=False); print(len(META), 'soft parts')
