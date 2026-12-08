"""Quest 3 marker check"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                 # the Quest 3 set
sys.path.insert(0, os.path.join(HERE, "..", "PoseCams"))
sys.path.insert(0, os.path.join(HERE, "..", "ObjectMarkers"))
import board as B  # noqa: E402
import objects_model as M  # noqa: E402
import tracker as T  # noqa: E402

FRAMES_ROOT = os.path.abspath(os.path.join(ROOT, "..", "02_Unity", "XR_GroupProject_Quest3", "Logs", "quest_marker_frames"))
SQUARE_M = 0.1097
SQUARES = (5, 7)
OUTER = np.array([[0, 0, 0], [5, 0, 0], [5, 7, 0], [0, 7, 0]], float) * SQUARE_M
FLIP_Z = np.diag([1.0, 1.0, -1.0])
CV_FROM_UNITY_CAM = np.diag([1.0, -1.0, 1.0])   # Unity camera axes to OpenCV's

# Which pictures count
SETTLE_JUMP = 0.30       # m in one step
SETTLE_S = 8.0
STILL_M = 0.02
STILL_DEG = 2.0

# What counts as a pass
CHECK_PX = 1.0
BOARD_MIN_VIEWS = 5
BOARD_MIN_SPREAD = 0.20
BOARD_AGREE = 0.015
BOARD_FIT_PX = 2.0       # the board's pose fit in each picture
BOARD_FLOOR = 0.05
BOARD_FLAT_DEG = 3.0
OBJ_MIN_VIEWS = 3        # pictures with one of an object's markers
OBJ_RMS_PX = 3.0         # the object's pose over all its pictures
OBJ_AGREE = 0.02


def quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def camera_in_room(entry):
    """The camera as OpenCV sees it, placed in the right-handed room"""
    Ru = quat_matrix(entry["rot"])
    R = FLIP_Z @ Ru @ CV_FROM_UNITY_CAM
    t = FLIP_Z @ np.asarray(entry["pos"], float)
    return R, t


def lens(entry):
    fx, fy, cx, cy = entry["K"]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def project(entry, world_unity):
    R, t = camera_in_room(entry)
    P = R.T @ (FLIP_Z @ np.asarray(world_unity, float) - t)
    uv = lens(entry) @ (P / P[2])
    return uv[:2]


def meta_pixel(entry):
    vx, vy = entry["check"]["viewport"]
    return np.array([vx * entry["w"] - 0.5, (1.0 - vy) * entry["h"] - 0.5])


def load(folder):
    entries = []
    with open(os.path.join(folder, "frames.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    return entries


def newest(root):
    runs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isfile(os.path.join(d, "frames.jsonl")))
    return runs[-1] if runs else None


def read_picture(folder, entry, flip):
    img = cv2.imread(os.path.join(folder, entry["file"]))
    if img is not None and flip:
        img = cv2.flip(img, 0)
    return img


def count_codes(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, M.DICTIONARY_NAME)), cv2.aruco.DetectorParameters())
    _, ids, _ = d.detectMarkers(gray)
    return 0 if ids is None else len(ids)


def choose_flip(folder, entries, sample=12):
    """Whether the saved pictures are upside down"""
    up = down = 0
    for e in entries[:: max(1, len(entries) // sample)][:sample]:
        img = read_picture(folder, e, False)
        if img is None:
            continue
        up += count_codes(img)
        down += count_codes(cv2.flip(img, 0))
    return down > up, up, down


def rigid_mean(corner_sets):
    return np.mean(np.stack(corner_sets), axis=0)


def board_frame(corners):
    """Board frame from four room points"""
    x = corners[1] - corners[0]
    y = corners[3] - corners[0]
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1), corners[0]


def rotation_deg(qa, qb):
    R = quat_matrix(qa).T @ quat_matrix(qb)
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def settled(entries):
    """The pictures after Link finished setting up its room"""
    start = 0
    t0 = entries[0].get("t", 0.0)
    for k in range(1, len(entries)):
        jump = np.linalg.norm(np.subtract(entries[k]["pos"], entries[k - 1]["pos"]))
        if jump > SETTLE_JUMP and entries[k].get("t", 0.0) - t0 <= SETTLE_S:
            start = k
    return entries[start:], start


def still(entries):
    keep = set()
    for k, e in enumerate(entries):
        ok = True
        for j in (k - 1, k + 1):
            if 0 <= j < len(entries):
                n = entries[j]
                if np.linalg.norm(np.subtract(e["pos"], n["pos"])) > STILL_M or rotation_deg(e["rot"], n["rot"]) > STILL_DEG:
                    ok = False
        if ok:
            keep.add(k)
    return keep


def check(folder, out_json=None):
    entries = load(folder)
    lines = [f"folder: {folder}", f"pictures: {len(entries)}"]
    results = {"folder": folder, "pictures": len(entries)}
    if not entries:
        return lines + ["RESULT: FAIL no pictures saved"], results
    entries, skipped = settled(entries)
    calm = still(entries)
    results.update(skipped_while_settling=skipped, still_pictures=len(calm))
    lines.append(f"left out {skipped} pictures while Link set up its room; {len(calm)} of the remaining {len(entries)} were taken with the head still")

    errs = [float(np.linalg.norm(project(e, e["check"]["world"]) - meta_pixel(e))) for e in entries if "check" in e]
    worst = max(errs) if errs else float("inf")
    results["projection_check_px"] = worst
    lines.append(f"projection against Meta's: worst {worst:.3f} px over {len(errs)} pictures -> {'PASS' if worst <= CHECK_PX else 'FAIL'}")

    flip, up, down = choose_flip(folder, entries)
    results["pictures_flipped"] = flip
    lines.append(f"picture orientation: {'stored upside down, turned' if flip else 'upright'} (codes read upright {up}, turned {down})")

    det = B.Detector(SQUARE_M, SQUARES, 0)
    finder = T.MarkerFinder()
    finder.anchors.every_s = 0.0
    views, cams, rms_list = [], [], []
    sightings = []
    data = M.load(os.path.join(ROOT, "05_Data", "Objects", "objects.json"))
    objs = [o for o in data.get("objects", []) if o.get("markers") and o.get("matched", True) and not o.get("retired") and not o.get("removed")]
    wanted = {int(m["id"]) for o in objs for m in o["markers"]}
    board_seen = codes_seen = 0
    for i, e in enumerate(entries):
        img = read_picture(folder, e, flip)
        if img is None:
            continue
        K = lens(e)
        R, t = camera_in_room(e)
        found = det.detect(img)
        if found is not None:
            board_seen += 1
            pts, ids = found
            Tbc = B.board_pose(pts, ids, det.corners3d, K, None)
            if Tbc is not None and i in calm:
                obj = det.corners3d[ids]
                proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(Tbc[:3, :3])[0], Tbc[:3, 3], K, None)
                rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1))))
                cam_pts = (Tbc[:3, :3] @ OUTER.T).T + Tbc[:3, 3]
                room_pts = (R @ cam_pts.T).T + t
                views.append(room_pts)
                cams.append(t)
                rms_list.append(rms)
        marks = finder.find(img, wanted)
        if marks:
            codes_seen += 1
        if marks and i in calm:
            cam = T.CameraModel(name=f"quest{i:03d}", index=i, focal=float((K[0, 0] + K[1, 1]) / 2), R=R, t=t,
                                size=(img.shape[1], img.shape[0]), centre=(float(K[0, 2]), float(K[1, 2])), ref_width=img.shape[1])
            sightings.append(T.Sighting(camera=cam, corners=marks, size=(img.shape[1], img.shape[0]), t=float(e.get("t", i))))

    spread = max((float(np.linalg.norm(a - b)) for a in cams for b in cams), default=0.0)
    results["board_views"] = len(views)
    results["board_view_spread_m"] = spread
    fit = float(np.median(rms_list)) if rms_list else float("nan")
    lines.append(f"board found in {board_seen} pictures, placed from {len(views)} still ones (camera positions up to "
                 f"{spread * 100:.0f} cm apart, pass >= {BOARD_MIN_SPREAD * 100:.0f}), pose fit rms {fit:.2f} px median (pass <= {BOARD_FIT_PX:.0f})")
    board_ok = False
    board_R = board_o = None
    if views:
        mean = rigid_mean(views)
        agree = float(np.sqrt(np.mean([np.sum((v - mean) ** 2, axis=1).mean() for v in views])))
        board_R, board_o = board_frame(mean)
        up = np.array([0.0, 1.0, 0.0])                   # the room's vertical
        flat = math.degrees(math.acos(min(1.0, abs(float(board_R[:, 2] @ up)))))
        floor = float(np.mean(mean[:, 1]))               # the board lies on the floor
        board_ok = (len(views) >= BOARD_MIN_VIEWS and spread >= BOARD_MIN_SPREAD and agree <= BOARD_AGREE
                    and fit <= BOARD_FIT_PX and abs(floor) <= BOARD_FLOOR and flat <= BOARD_FLAT_DEG)
        results.update(board_corners_room=mean.tolist(), board_agree_m=agree, board_fit_px=fit, board_height_m=floor, board_tilt_deg=flat)
        lines.append(f"board corners agree over the still pictures: {agree * 100:.1f} cm rms (pass <= {BOARD_AGREE * 100:.1f})")
        lines.append(f"board height in the Quest's room: {floor * 100:+.1f} cm from the Quest's floor (pass within {BOARD_FLOOR * 100:.0f})")
        lines.append(f"board lies {flat:.1f} degrees off flat (pass <= {BOARD_FLAT_DEG:.0f})")
        lines.append("board corner 1 in the room (m, right-handed, y up): " + ", ".join(f"{v:.3f}" for v in mean[0]))
    lines.append(f"RESULT board: {'PASS' if board_ok else 'FAIL'}")
    results["board_pass"] = board_ok

    results["objects"] = {}
    for o in objs:
        codes = {int(m["id"]) for m in o["markers"]}
        mine = [s for s in sightings if codes & set(s.corners)]
        name = f"{o['id']} ({o.get('name', '')})"
        if not mine:
            lines.append(f"{name}: none of its codes {sorted(codes)} read in any picture")
            results["objects"][o["id"]] = {"views": 0}
            continue
        per = []
        for s in mine:
            p = T.solve(o, [s])
            if p is not None:
                per.append(p.t)
        both = T.solve(o, mine)
        entry = {"views": len(mine), "codes_read": sorted({c for s in mine for c in s.corners if c in codes})}
        if both is None:
            lines.append(f"{name}: codes read in {len(mine)} pictures but no pose fitted")
            results["objects"][o["id"]] = entry
            continue
        agree = float(np.sqrt(np.mean([np.sum((p - both.t) ** 2) for p in per]))) if per else float("nan")
        ok = len(mine) >= OBJ_MIN_VIEWS and both.rms_px <= OBJ_RMS_PX and (per and agree <= OBJ_AGREE)
        entry.update(position_room=both.t.tolist(), rms_px=float(both.rms_px), agree_m=agree, single_poses=len(per), passed=bool(ok))
        lines.append(f"{name}: read in {len(mine)} pictures (codes {entry['codes_read']}), pose rms {both.rms_px:.2f} px, "
                     f"single-picture positions within {agree * 100:.1f} cm rms of the combined one")
        lines.append(f"{name} in the room (m): " + ", ".join(f"{v:.3f}" for v in both.t))
        if board_R is not None:
            rel = board_R.T @ (both.t - board_o)
            entry["position_from_board_m"] = rel.tolist()
            lines.append(f"{name} from board corner 1: {rel[0] * 100:.1f} cm along the 5-square edge, {rel[1] * 100:.1f} cm along "
                         f"the 7-square edge, {-rel[2] * 100:.1f} cm above the board")
        lines.append(f"RESULT {o['id']}: {'PASS' if ok else 'FAIL'}")
        results["objects"][o["id"]] = entry
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    return lines, results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="a session folder (default: the newest)")
    ap.add_argument("--json", help="also write the results here")
    a = ap.parse_args(argv)
    folder = a.folder or newest(FRAMES_ROOT)
    if not folder:
        print(f"RESULT: FAIL no saved session under {FRAMES_ROOT}")
        return 1
    lines, _ = check(folder, a.json)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
