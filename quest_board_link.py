"""Measures the Quest-to-SteamVR link from the floor board in the Quest's still pictures"""
import argparse
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quest_marker_check as Q  # noqa: E402

OUT = os.path.join(Q.ROOT, "05_Data", "Calibration", "quest_to_steamvr.json")
PLACEMENTS = [r"E:\XRE_InstantHMR_Quest3\data\steamvr_placement.json",
              r"E:\XRE_InstantHMR\data\steamvr_placement.json"]
MIN_VIEWS = 12
MAX_AGREE = 0.03
MAX_FIT = 0.03
MAX_TILT_DEG = 3.0
MAX_FLOOR = 0.05
WAIT_S = 1800            # s to wait for a Play when following
QUIET_S = 20


def steamvr_corners():
    for path in PLACEMENTS:
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        b = d.get("board") or {}
        c = b.get("corners_steamvr")
        if isinstance(c, dict):
            c = [c[k] for k in sorted(c, key=lambda s: int(s))]
        if c and len(c) == 4:
            return np.asarray(c, float), {"file": path, "touched": b.get("touched", ""), "by": b.get("by", ""),
                                          "saved": d.get("saved", "")}
    return None, None


def rigid_fit(A, B):
    """R, t with B ~ R A + t, and the rms of the residuals"""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    rms = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1))))
    return R, t, rms


def board_views(folder, entries):
    entries, skipped = Q.settled(entries)
    latest = entries[-1].get("space", "") if entries else ""
    if latest:
        before = len(entries)
        entries = [e for e in entries if e.get("space", "") == latest]
        skipped += before - len(entries)
    calm = Q.still(entries)
    det = Q.B.Detector(Q.SQUARE_M, Q.SQUARES, 0)
    flip, _, _ = Q.choose_flip(folder, entries) if entries else (False, 0, 0)
    views, spaces = [], set()
    for i, e in enumerate(entries):
        spaces.add(e.get("space", ""))
        if i not in calm:
            continue
        img = Q.read_picture(folder, e, flip)
        if img is None:
            continue
        found = det.detect(img)
        if found is None:
            continue
        T = Q.B.board_pose(found[0], found[1], det.corners3d, Q.lens(e), None)
        if T is None:
            continue
        R, t = Q.camera_in_room(e)
        views.append((R @ ((T[:3, :3] @ Q.OUTER.T).T + T[:3, 3]).T).T + t)
    return views, spaces, skipped, len(calm)


def solve(folder, out=OUT, allow_no_space=False, write=True):
    entries = Q.load(folder)
    lines = [f"session: {folder} ({len(entries)} pictures)"]
    if not entries:
        return False, lines + ["RESULT: FAIL no pictures"]
    views, spaces, skipped, calm = board_views(folder, entries)
    lines.append(f"left out {skipped} while Link settled; {calm} still pictures; board placed in {len(views)} of them")
    S, source = steamvr_corners()
    if S is None:
        return False, lines + ["RESULT: FAIL no board corners in SteamVR (calibrate the board with the wands first)"]
    lines.append(f"board in SteamVR from {source['file']} (by {source['by']}, touched {source['touched']})")
    if len(views) < MIN_VIEWS:
        return False, lines + [f"RESULT: FAIL the board was placed in {len(views)} still pictures (need {MIN_VIEWS}): look at it, head still"]
    Qc = np.mean(np.stack(views), axis=0)
    agree = float(np.sqrt(np.mean([np.sum((v - Qc) ** 2, axis=1).mean() for v in views])))
    R, t, rms = rigid_fit(Qc, S)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float((R @ np.array([0.0, 1.0, 0.0]))[1])))))
    centre_q = Qc.mean(0)
    floor_q = np.array([centre_q[0], 0.0, centre_q[2]])
    floor_off = float((R @ floor_q + t)[1] - S[:, 1].mean())
    lines.append(f"board corners agree over the pictures: {agree * 100:.1f} cm rms (limit {MAX_AGREE * 100:.0f})")
    lines.append(f"fit of the four corners, Quest to SteamVR: {rms * 100:.1f} cm rms (near 0 by construction)")
    lines.append(f"the Quest's vertical against SteamVR's: {tilt:.1f} degrees (limit {MAX_TILT_DEG:.0f})")
    lines.append(f"the Quest's floor against SteamVR's at the board: {floor_off * 100:+.1f} cm (limit {MAX_FLOOR * 100:.0f})")
    spaces.discard("")
    if len(spaces) > 1:
        return False, lines + [f"RESULT: FAIL the pictures come from {len(spaces)} Quest rooms (the room was re-centred during the Play): look again"]
    space = spaces.pop() if spaces else ""
    if not space and not allow_no_space:
        return False, lines + ["RESULT: FAIL the pictures carry no Quest room id (Assets/GroupProject/Quest3Tracking missing?)"]
    if agree > MAX_AGREE or rms > MAX_FIT or tilt > MAX_TILT_DEG or abs(floor_off) > MAX_FLOOR:
        return False, lines + ["RESULT: FAIL not written: the board in the Quest's pictures and in SteamVR do not agree well enough "
                               "(has the board moved since its wand calibration?)"]
    doc = {"axes": "right-handed", "R": [[round(float(v), 7) for v in row] for row in R], "t": [round(float(v), 5) for v in t],
           "at": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "board", "rms_m": round(rms, 4), "space": space,
           "agree_m": round(agree, 4), "tilt_deg": round(tilt, 2), "floor_offset_m": round(floor_off, 4), "views": len(views), "session": os.path.basename(os.path.normpath(folder)),
           "corners_quest": np.round(Qc, 4).tolist(), "corners_steamvr": np.round(S, 4).tolist(),
           "steamvr_from": source}
    if write:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        os.replace(tmp, out)
        lines.append(f"written: {out} (space {space or 'none'})")
    lines.append("RESULT: PASS link from the board" + ("" if write else " (not written)"))
    return True, lines


def follow(out, allow_no_space):
    root = Q.FRAMES_ROOT
    seen = set(glob.glob(os.path.join(root, "*")))
    print(f"waiting for the next Play under {root}", flush=True)
    end = time.time() + WAIT_S
    folder = None
    while time.time() < end and folder is None:
        new = [d for d in glob.glob(os.path.join(root, "*")) if d not in seen and os.path.isfile(os.path.join(d, "frames.jsonl"))]
        folder = sorted(new)[-1] if new else None
        time.sleep(1.0)
    if folder is None:
        print("RESULT: FAIL no Play came")
        return 1
    print(f"following {folder}", flush=True)
    last_n, last_change, tried = 0, time.time(), 0
    while True:
        n = sum(1 for _ in open(os.path.join(folder, "frames.jsonl"), encoding="utf-8"))
        if n != last_n:
            last_n, last_change = n, time.time()
        if n - tried >= 8:
            tried = n
            ok, lines = solve(folder, out, allow_no_space)
            if ok:
                print("\n".join(lines), flush=True)
                return 0
            print(f"{n} pictures: {lines[-1]}", flush=True)
        if time.time() - last_change > QUIET_S:
            ok, lines = solve(folder, out, allow_no_space)
            print("\n".join(lines), flush=True)
            return 0 if ok else 1
        time.sleep(1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="one finished session folder (default: follow the next Play)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--allow-no-space", action="store_true", help="write even when the pictures carry no Quest room id")
    ap.add_argument("--dry", action="store_true", help="fit and report only, write nothing")
    a = ap.parse_args(argv)
    if a.session:
        ok, lines = solve(a.session, a.out, a.allow_no_space, write=not a.dry)
        print("\n".join(lines))
        return 0 if ok else 1
    return follow(a.out, a.allow_no_space)


if __name__ == "__main__":
    sys.exit(main())
