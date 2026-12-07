"""Incremental SfM with learned features: DISK keypoints + LightGlue matching, multi-view tracks, GTSAM bundle adjustment.

A follow-up to sfm_tanit.ipynb. The notebook matches SIFT features between neighbouring images only and uses my own
8-point/RANSAC code. This script swaps in learned DISK features matched by LightGlue (through kornia), matches every
image against its next few neighbours, joins the matches into tracks that span several views, and bundle adjusts in
GTSAM the same way as the notebook. Geometric checks use OpenCV (MAGSAC for F, RANSAC for E and PnP).

Usage:
    python sfm_learned.py --dataset tanit            # leg 2 of the Tanit survey, as in the notebook
    python sfm_learned.py --dataset buddha
    python sfm_learned.py --root path/to/course/data  # folder that holds data/ and tanit/galley.seq.rad

Writes results/cloud_learned_<dataset>.ply and results/<dataset>_learned.npz (points, colours, camera poses, K).
The first run downloads the DISK and LightGlue weights through kornia.
"""
import argparse
import glob
import os
import time

import cv2
import gtsam
import kornia.feature as KF
import numpy as np
import torch
from gtsam.symbol_shorthand import L as LS
from gtsam.symbol_shorthand import X as XS

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["tanit", "buddha"], default="tanit")
ap.add_argument("--root", default=".", help="folder containing data/ and tanit/galley.seq.rad")
ap.add_argument("--leg", type=int, default=1, help="Tanit survey leg (0, 1 or 2)")
ap.add_argument("--window", type=int, default=5, help="match each image with the next WINDOW images")
ap.add_argument("--keypoints", type=int, default=8192, help="DISK keypoints per image")
ap.add_argument("--upsample", type=float, default=None, help="image scale before DISK (default: 2 for Tanit, 1 for Buddha)")
ap.add_argument("--max-side", type=int, default=1280, help="downscale large images to this longest side first")
ap.add_argument("--max-reproj", type=float, default=3.0, help="pixels: reject triangulations that reproject worse")
ap.add_argument("--min-angle", type=float, default=1.0, help="degrees: reject points seen from near-parallel rays")
args = ap.parse_args()
DS, WIN, MAX_REPROJ, MIN_ANGLE = args.dataset, args.window, args.max_reproj, args.min_angle
UPS = args.upsample if args.upsample is not None else (2.0 if DS == "tanit" else 1.0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()

# ---------- images and intrinsics (same focal-length guess as the notebooks) ----------
if DS == "tanit":
    legs, cur = [], []
    for line in open(os.path.join(args.root, "tanit", "galley.seq.rad")):
        line = line.strip()
        if line in ("#", ""):                 # a lone "#" separates survey legs
            if cur:
                legs.append(cur); cur = []
        elif line.startswith("#"):            # commented-out image
            continue
        else:
            cur.append(line)
    if cur:
        legs.append(cur)
    paths = [os.path.join(args.root, "data", "tanit", n) for n in legs[args.leg]]
else:
    paths = [p for p in sorted(glob.glob(os.path.join(args.root, "data", "buddha", "*"))) if cv2.imread(p) is not None]
imgs = [cv2.imread(p) for p in paths]
h0, w0 = imgs[0].shape[:2]
s = min(1.0, args.max_side / max(h0, w0)) * UPS
imgs = [cv2.resize(im, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) for im in imgs]
h, w = imgs[0].shape[:2]
f = 1.2 * max(h0, w0) * s                      # no EXIF focal length in either dataset, same guess as the notebooks
K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
N = len(imgs)
print(f"{DS}: {N} images at {w}x{h}, f = {f:.1f} px, window {WIN}, up to {args.keypoints} keypoints, device {dev}")

# ---------- DISK features ----------
disk = KF.DISK.from_pretrained("depth").to(dev).eval()
lg = KF.LightGlue("disk").to(dev).eval()
kps, descs = [], []
with torch.inference_mode():
    for im in imgs:
        t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None].to(dev) / 255
        ft = disk(t, n=args.keypoints, window_size=5, score_threshold=0.0, pad_if_not_divisible=True)[0]
        kps.append(ft.keypoints); descs.append(ft.descriptors)
kxy = [k.cpu().numpy().astype(np.float64) for k in kps]
print("keypoints per image:", [len(k) for k in kxy])

# ---------- LightGlue matching + epipolar check ----------
size = torch.tensor([[w, h]], device=dev, dtype=torch.float32)
pair_matches = {}
with torch.inference_mode():
    for i in range(N):
        for j in range(i + 1, min(N, i + 1 + WIN)):
            out = lg({"image0": {"keypoints": kps[i][None], "descriptors": descs[i][None], "image_size": size},
                      "image1": {"keypoints": kps[j][None], "descriptors": descs[j][None], "image_size": size}})
            m = out["matches"][0].cpu().numpy()
            if len(m) < 30:
                continue
            F, mask = cv2.findFundamentalMat(kxy[i][m[:, 0]], kxy[j][m[:, 1]], cv2.USAC_MAGSAC, 1.0, 0.9999, 10000)
            if F is None:
                continue
            pair_matches[(i, j)] = m[mask.ravel() > 0]
print(f"{len(pair_matches)} image pairs, {sum(len(m) for m in pair_matches.values())} verified matches")

# ---------- tracks: union-find over every keypoint ----------
off = np.cumsum([0] + [len(k) for k in kxy])
parent = np.arange(off[-1])

def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a

for (i, j), m in pair_matches.items():
    for a, b in m:
        ra, rb = find(off[i] + a), find(off[j] + b)
        if ra != rb:
            parent[rb] = ra
groups = {}
for i in range(N):
    for k in range(len(kxy[i])):
        groups.setdefault(find(off[i] + k), []).append((i, k))
tracks = []
for g in groups.values():
    ims = [i for i, _ in g]
    if len(g) >= 2 and len(set(ims)) == len(ims):   # drop tracks that hit one image twice
        tracks.append(g)
track_of = {(i, k): tid for tid, g in enumerate(tracks) for i, k in g}
print(f"{len(tracks)} tracks, median length {np.median([len(t) for t in tracks]):.0f}, longest {max(len(t) for t in tracks)}")

# ---------- incremental reconstruction ----------
def proj(Rt, Xw):
    R, t = Rt
    Xc = Xw @ R.T + t
    return (Xc[:, :2] / Xc[:, 2:3]) * f + K[:2, 2], Xc[:, 2]

def center(Rt):
    return -Rt[0].T @ Rt[1]

poses, pts = {}, {}                              # image -> (R, t) world-to-camera; track id -> 3D point

def triangulate_new():
    """Triangulate every track with 2+ registered views and no point yet (multi-view DLT), keep the good ones."""
    added = 0
    for tid, g in enumerate(tracks):
        if tid in pts:
            continue
        obs = [(i, k) for i, k in g if i in poses]
        if len(obs) < 2:
            continue
        A = []
        for i, k in obs:
            P = K @ np.c_[poses[i][0], poses[i][1]]
            x, y = kxy[i][k]
            A += [x * P[2] - P[0], y * P[2] - P[1]]
        Xh = np.linalg.svd(np.array(A))[2][-1]
        if abs(Xh[3]) < 1e-12:
            continue
        Xw = Xh[:3] / Xh[3]
        ok = True
        for i, k in obs:
            uv, z = proj(poses[i], Xw[None])
            if z[0] <= 0 or np.linalg.norm(uv[0] - kxy[i][k]) > MAX_REPROJ:
                ok = False; break
        if not ok:
            continue
        rays = [(Xw - c) / np.linalg.norm(Xw - c) for c in (center(poses[i]) for i, _ in obs)]
        ang = max(np.degrees(np.arccos(np.clip(rays[a] @ rays[b], -1, 1)))
                  for a in range(len(rays)) for b in range(a + 1, len(rays)))
        if ang >= MIN_ANGLE:
            pts[tid] = Xw; added += 1
    return added

def seed_pose(j):
    m = pair_matches[(0, j)]
    E, mk = cv2.findEssentialMat(kxy[0][m[:, 0]], kxy[j][m[:, 1]], K, cv2.RANSAC, 0.999, 1.0)
    _, Rj, tj, _ = cv2.recoverPose(E, kxy[0][m[:, 0]], kxy[j][m[:, 1]], K, mask=mk)
    return Rj, tj.ravel()

# Seed with the image-0 pair that triangulates the most points: neighbours can be too close together.
best = (-1, None)
for j in range(1, min(N, 1 + WIN)):
    if (0, j) not in pair_matches:
        continue
    poses.clear(); pts.clear()
    poses[0] = (np.eye(3), np.zeros(3)); poses[j] = seed_pose(j)
    cnt = triangulate_new()
    if cnt > best[0]:
        best = (cnt, j)
j = best[1]
poses.clear(); pts.clear()
poses[0] = (np.eye(3), np.zeros(3)); poses[j] = seed_pose(j)
print(f"seed pair 0-{j}: {triangulate_new()} points")

for n in [n for n in range(1, N) if n not in poses]:
    o3, o2 = [], []
    for k in range(len(kxy[n])):
        tid = track_of.get((n, k))
        if tid is not None and tid in pts:
            o3.append(pts[tid]); o2.append(kxy[n][k])
    if len(o3) < 12:
        print(f"image {n}: only {len(o3)} known points, stopping"); break
    ok, rv, tv, inl = cv2.solvePnPRansac(np.array(o3), np.array(o2), K, None, reprojectionError=MAX_REPROJ,
                                         iterationsCount=2000, confidence=0.999)
    if not ok or inl is None or len(inl) < 12:
        print(f"image {n}: PnP failed, stopping"); break
    poses[n] = (cv2.Rodrigues(rv)[0], tv.ravel())
    print(f"image {n:2d}: PnP {len(inl)}/{len(o3)} agree | +{triangulate_new()} points | total {len(pts)}")

# ---------- bundle adjustment (same factor graph as the notebook) ----------
def run_ba(poses, pts):
    graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
    cal = gtsam.Cal3_S2(f, f, 0.0, K[0, 2], K[1, 2])
    noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),
                                           gtsam.noiseModel.Isotropic.Sigma(2, 1.0))
    for tid, Xw in pts.items():
        for i, k in tracks[tid]:
            if i in poses:
                graph.add(gtsam.GenericProjectionFactorCal3_S2(kxy[i][k], noise, XS(i), LS(tid), cal))
        init.insert(LS(tid), gtsam.Point3(*Xw))
    for i, (R, t) in poses.items():
        init.insert(XS(i), gtsam.Pose3(gtsam.Rot3(R.T), gtsam.Point3(*center((R, t)))))
    graph.add(gtsam.PriorFactorPose3(XS(0), init.atPose3(XS(0)), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    first = next(iter(pts))                       # one point prior fixes the scale
    graph.add(gtsam.PriorFactorPoint3(LS(first), init.atPoint3(LS(first)), gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
    p = gtsam.LevenbergMarquardtParams(); p.setMaxIterations(100)
    res = gtsam.LevenbergMarquardtOptimizer(graph, init, p).optimize()
    new_poses = {}
    for i in poses:
        pose = res.atPose3(XS(i)); Rwc = pose.rotation().matrix()
        new_poses[i] = (Rwc.T, -Rwc.T @ np.array(pose.translation()))
    return new_poses, {tid: np.array(res.atPoint3(LS(tid))) for tid in pts}

def errors(poses, pts):
    return {tid: [np.linalg.norm(proj(poses[i], Xw[None])[0][0] - kxy[i][k]) for i, k in tracks[tid] if i in poses]
            for tid, Xw in pts.items()}

e0 = np.concatenate(list(errors(poses, pts).values()))
print(f"before BA: {len(poses)} cameras, {len(pts)} points, mean {e0.mean():.3f} px, median {np.median(e0):.3f} px")
poses_ba, pts_ba = run_ba(poses, pts)
bad = [tid for tid, ee in errors(poses_ba, pts_ba).items() if max(ee) > 2.0]   # still fits badly after BA
for tid in bad:
    pts_ba.pop(tid)
poses_ba, pts_ba = run_ba(poses_ba, pts_ba)
e1 = np.concatenate(list(errors(poses_ba, pts_ba).values()))
print(f"after BA:  {len(poses_ba)} cameras, {len(pts_ba)} points ({len(bad)} dropped), "
      f"mean {e1.mean():.3f} px, median {np.median(e1):.3f} px  (pixels at {w}x{h}; divide by {s:.2f} for original size)")

# ---------- save ----------
os.makedirs("results", exist_ok=True)
ids, tids = sorted(poses_ba), sorted(pts_ba)
P = np.array([pts_ba[t] for t in tids])
gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
col = np.array([np.mean([gray[i][int(round(kxy[i][k][1])), int(round(kxy[i][k][0]))] for i, k in tracks[t] if i in poses_ba])
                for t in tids]) / 255
np.savez(f"results/{DS}_learned.npz", K=K, P=P, col=col, R=np.array([poses_ba[i][0] for i in ids]),
         t=np.array([poses_ba[i][1] for i in ids]), ids=np.array(ids), w=w, h=h)
with open(f"results/cloud_learned_{DS}.ply", "w") as fh:
    fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for (x, y, z), g in zip(P, col):
        v = int(round(g * 255)); fh.write(f"{x:.5f} {y:.5f} {z:.5f} {v} {v} {v}\n")
print(f"saved results/cloud_learned_{DS}.ply and results/{DS}_learned.npz in {time.time() - t0:.0f} s")
