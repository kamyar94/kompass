import argparse
import datetime
import json
import math
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VERTICALS = [os.path.join(ROOT, "05_Data", "InstantHMR_Test", "verticals_2026-11-08.json"),
             r"E:\XRE_InstantHMR_Quest3\data\verticals_2026-11-08.json"]
OUT = os.path.join(ROOT, "05_Data", "Calibration", "training_area.json")
STATE = "http://127.0.0.1:8444/state"

CELL_M = 0.2
MIN_CAMERAS = 2
EXTENT = (-5.0, 5.0, -5.0, 7.0)          # the board room's floor searched
MARGIN = 0.03
NEAR_M = 0.4
FAR_M = 4.5
RUN_HOURS = 2.0
PHONE_SIZE = (540, 720)
KINECT_SIZE, KINECT_FOCAL = (960, 540), 529.3

# A standing person
BODY = [(0.0, 0.05, 0.12), (0.0, 0.05, -0.12), (0.0, 0.5, 0.0), (0.0, 0.95, 0.0), (0.0, 1.45, 0.22), (0.0, 1.45, -0.22),
        (0.0, 0.85, 0.3), (0.0, 0.85, -0.3), (0.0, 1.8, 0.0), (0.18, 1.0, 0.0), (-0.18, 1.0, 0.0)]


def newest(paths):
    out = {}
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        for name, e in (d.items() if isinstance(d, dict) else []):
            if isinstance(e, dict) and (name not in out or str(e.get("saved", "")) > str(out[name].get("saved", ""))):
                out[name] = e
    return out


def stamp(s):
    try:
        return datetime.datetime.strptime(str(s), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def service_sizes(url=STATE):
    try:
        d = json.loads(urllib.request.urlopen(url, timeout=2).read())
    except Exception:  # noqa: BLE001 (any failure: the usual sizes)
        return {}
    out = {}
    for c in d.get("cams", []):
        size = (c.get("model") or {}).get("size") or c.get("picture_size")
        if c.get("device") and isinstance(size, list) and len(size) == 2:
            out[c["device"]] = (int(size[0]), int(size[1]))
    return out


def cameras(entries, sizes=None):
    """The cameras of the newest run"""
    sizes = sizes or {}
    placed = [(n, e) for n, e in entries.items() if e.get("camera_on_board_m") and e.get("axes_on_board") and e.get("focal")]
    times = [stamp(e.get("saved")) for _, e in placed]
    times = [t for t in times if t is not None]
    if not times:
        return []
    last = max(times)
    out = []
    for name, e in placed:
        t = stamp(e.get("saved"))
        if t is None or (last - t).total_seconds() > RUN_HOURS * 3600:
            continue
        kinect = str(e.get("source", "")).startswith("kinect:") or name.startswith("Kinect")
        if kinect:
            focal, size = float(e.get("focal_kinect") or KINECT_FOCAL), KINECT_SIZE
        else:
            focal, size = float(e["focal"]), PHONE_SIZE
            served = sizes.get(name)
            if served:
                size = served if min(served) == min(PHONE_SIZE) else (int(round(served[0] * min(PHONE_SIZE) / min(served))),
                                                                      int(round(served[1] * min(PHONE_SIZE) / min(served))))
        out.append((name, np.array(e["camera_on_board_m"], float), np.array(e["axes_on_board"], float).T, focal, size))
    return out


def room_to_board(p):
    """A board-room point on the board's own frame"""
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def sees(cam, points_room):
    """Whether the camera sees every one of the points inside its picture, clear of its edges"""
    _, c, A, f, (w, h) = cam
    q = (room_to_board(points_room) - c) @ A.T                   # camera axes
    if (q[:, 2] < NEAR_M).any() or float(np.linalg.norm(q.mean(axis=0))) > FAR_M:
        return False
    u = f * q[:, 0] / q[:, 2] + w / 2.0
    v = f * q[:, 1] / q[:, 2] + h / 2.0
    mu, mv = MARGIN * w, MARGIN * h
    return bool(((u > mu) & (u < w - mu) & (v > mv) & (v < h - mv)).all())


def body_at(x, z, facing_deg):
    a = math.radians(facing_deg)
    fwd, side = np.array([math.sin(a), 0.0, math.cos(a)]), np.array([math.cos(a), 0.0, -math.sin(a)])
    return np.array([[x, 0.0, z] + f * fwd + np.array([0.0, up, 0.0]) + s * side for f, up, s in BODY])


def coverage(cams, extent=EXTENT, cell=CELL_M):
    """The count of cameras that see a whole standing body at each cell"""
    xs = np.arange(extent[0] + cell / 2, extent[1], cell)
    zs = np.arange(extent[2] + cell / 2, extent[3], cell)
    grid = np.zeros((len(zs), len(xs)), int)
    for j, z in enumerate(zs):
        for i, x in enumerate(xs):
            bodies = [body_at(x, z, a) for a in (0, 45, 90, 135)]
            grid[j, i] = sum(1 for cam in cams if all(sees(cam, b) for b in bodies))
    return xs, zs, grid


def outline(xs, zs, grid, cell=CELL_M, min_cameras=MIN_CAMERAS):
    mask = (grid >= min_cameras).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n <= 1:
        return [], 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = (labels == best).astype(np.uint8)
    k = 4
    big = cv2.resize(keep, (keep.shape[1] * k, keep.shape[0] * k), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0 * k, True).reshape(-1, 2).astype(float)
    x0, z0 = xs[0] - cell / 2, zs[0] - cell / 2
    pts = [[round(x0 + (u + 0.5) / k * cell, 3), round(z0 + (v + 0.5) / k * cell, 3)] for u, v in c]
    return pts, int(keep.sum())


def largest_rectangle(mask):
    """The largest rectangle of True cells, or None"""
    best, heights = None, np.zeros(mask.shape[1], int)
    for j in range(mask.shape[0]):
        heights = np.where(mask[j], heights + 1, 0)
        stack = []
        for i in range(len(heights) + 1):
            h = int(heights[i]) if i < len(heights) else 0
            start = i
            while stack and stack[-1][1] >= h:
                s, sh = stack.pop()
                if sh > 0 and (best is None or sh * (i - s) > best[4]):
                    best = (j - sh + 1, j, s, i - 1, sh * (i - s))
                start = s
            stack.append((start, h))
    return best


def inside(xs, zs, polygon, cell=CELL_M):
    """Which cells lie wholly inside polygon"""
    poly = np.array(polygon, np.float32).reshape(-1, 1, 2)
    h = cell / 2.0
    return np.array([[all(cv2.pointPolygonTest(poly, (float(x + dx), float(z + dz)), False) >= 0 for dx in (-h, h) for dz in (-h, h))
                      for x in xs] for z in zs])


def area(cams=None, write=False, out=OUT, sizes=None, boundary=None):
    cams = cameras(newest(VERTICALS), sizes if sizes is not None else service_sizes()) if cams is None else cams
    result = {"ok": False, "cameras": [c[0] for c in cams], "cell_m": CELL_M, "min_cameras": MIN_CAMERAS,
              "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if len(cams) < MIN_CAMERAS:
        return dict(result, message="Fewer than two room cameras are placed: calibrate with the board first.")
    xs, zs, grid = coverage(cams)
    pts, cells = outline(xs, zs, grid)
    if len(pts) < 3:
        return dict(result, message="No floor is seen whole by two cameras: turn the cameras toward the board's side of the room.")
    mask = grid >= MIN_CAMERAS
    if boundary is not None and len(boundary) >= 3:
        mask &= inside(xs, zs, boundary)
        result["boundary"] = [[round(float(x), 3), round(float(z), 3)] for x, z in boundary]
    rect = largest_rectangle(mask)
    if rect is None:
        return dict(result, outline=pts, cells=cells,
                    message="The cameras' area lies outside the headset's boundary: move the boundary or the cameras.")
    j0, j1, i0, i1, n = rect
    x0, x1 = float(xs[i0]) - CELL_M / 2, float(xs[i1]) + CELL_M / 2
    z0, z1 = float(zs[j0]) - CELL_M / 2, float(zs[j1]) + CELL_M / 2
    corners = [[round(x0, 3), round(z0, 3)], [round(x1, 3), round(z0, 3)], [round(x1, 3), round(z1, 3)], [round(x0, 3), round(z1, 3)]]
    result.update(ok=True, rectangle=corners, rectangle_cells=int(n), outline=pts, cells=cells,
                  area_m2=round((x1 - x0) * (z1 - z0), 2), size_m=[round(x1 - x0, 2), round(z1 - z0, 2)],
                  message=f"Where two or more cameras see a standing person: {x1 - x0:.1f} by {z1 - z0:.1f} m.")
    if write:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        for k in range(20):                               # a reader holding the file
            try:
                os.replace(out + ".tmp", out)
                break
            except PermissionError:
                if k == 19:
                    raise
                time.sleep(0.1)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--boundary", default="", help="the headset's boundary in the board room: x,z;x,z;...")
    a = ap.parse_args(argv)
    boundary = [[float(v) for v in pt.split(",")] for pt in a.boundary.split(";") if pt.strip()] if a.boundary else None
    r = area(write=a.write, boundary=boundary)
    print("RESULT " + json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
