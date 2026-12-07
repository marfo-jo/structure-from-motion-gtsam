"""Render the point cloud from sfm_learned.py with the recovered camera poses drawn as frustums.

Every dot is a triangulated point, shaded by its mean brightness in the photos. Nothing is textured or meshed.

Usage:
    python render_cloud.py --dataset tanit      # reads results/tanit_learned.npz, writes images/tanit_learned_cloud.png
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["tanit", "buddha"], default="tanit")
args = ap.parse_args()

d = np.load(f"results/{args.dataset}_learned.npz")
P, g, R, t, K, w, h = d["P"], d["col"], d["R"], d["t"], d["K"], int(d["w"]), int(d["h"])
C = np.array([-r.T @ tt for r, tt in zip(R, t)])                  # camera centres
cen = np.median(P, 0)
keep = np.linalg.norm(P - cen, axis=1) < np.percentile(np.linalg.norm(P - cen, axis=1), 98.5)   # hide stray points
P, g = P[keep], g[keep]
BG, ORANGE, PATH = (20, 21, 23), (255, 79, 0), (236, 236, 238)


def look_at(eye, target, up):
    fw = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(fw, up); r /= np.linalg.norm(r)
    return np.array([r, -np.cross(r, fw), fw])                  # rows: right, down, forward


def render(eye, target, up, out, W=2400, H=1700, fov=62, splat=1.7, gain=1.05, frustum_depth=None):
    Rv = look_at(eye, target, np.asarray(up, float))
    fpx = (W / 2) / np.tan(np.radians(fov / 2))

    def proj(X):
        Xc = (np.atleast_2d(X) - eye) @ Rv.T
        return np.c_[fpx * Xc[:, 0] / Xc[:, 2] + W / 2, fpx * Xc[:, 1] / Xc[:, 2] + H / 2], Xc[:, 2]

    S = 2                                                         # draw at 2x, downsample for clean dots
    im = Image.new("RGB", (W * S, H * S), BG)
    dr = ImageDraw.Draw(im)
    uv, z = proj(P)
    zref = np.median(z[z > 0])
    for i in np.argsort(-z):                                      # far to near
        if z[i] <= 0:
            continue
        x, y = uv[i] * S
        r = splat * S * (zref / z[i]) ** 0.8
        v = int(np.clip(g[i] * 255 * gain, 0, 255))
        dr.ellipse([x - r, y - r, x + r, y + r], fill=(v, v, v))
    # camera path and frustums: apex at the camera centre, base = image corners pushed out along their rays
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    rays = (np.linalg.inv(K) @ np.c_[corners, np.ones(4)].T).T * frustum_depth
    cp, cz = proj(C)
    if (cz > 0).all():
        dr.line([tuple(q * S) for q in cp], fill=PATH, width=S)
    for r_, tt in zip(R, t):
        c = -r_.T @ tt
        q, zz = proj(np.vstack([c, (r_.T @ rays.T).T + c]))
        if (zz <= 0).any():
            continue
        q = q * S
        for j in range(4):
            dr.line([tuple(q[0]), tuple(q[1 + j])], fill=ORANGE, width=2 * S)
            dr.line([tuple(q[1 + j]), tuple(q[1 + (j + 1) % 4])], fill=ORANGE, width=2 * S)
    im = im.resize((W, H), Image.LANCZOS)
    a = np.asarray(im).astype(int)                                # crop to the drawing plus a margin
    ys, xs = np.nonzero(np.abs(a - np.array(BG)).sum(2) > 30)
    pad = 50
    im = im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, W), min(ys.max() + pad, H)))
    if im.width > 1500:
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
    im.save(out)
    print("saved", out, len(P), "points")


span = np.ptp(np.vstack([P, C]), 0).max()
mid = (cen + C.mean(0)) / 2
if args.dataset == "tanit":
    # above and to the side of the survey line, so the cameras sit over the seafloor
    render(mid + np.array([-0.7, 0.0, -1.0]) * span, mid, (1, 0, 0), "images/tanit_learned_cloud.png", frustum_depth=0.05 * span)
else:
    back = C.mean(0) - cen
    side = np.cross(back, [0, -1, 0]); side /= np.linalg.norm(side)
    eye = cen + back * 1.6 + side * np.linalg.norm(back) * 0.8 + np.array([0, -1, 0]) * np.linalg.norm(back) * 0.5
    render(eye, mid, (0, -1, 0), "images/buddha_learned_cloud.png", frustum_depth=0.05 * span)
