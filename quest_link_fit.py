import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                 # the Quest 3 set
LINK_FILE = os.path.join(ROOT, "05_Data", "Calibration", "quest_to_steamvr.json")
LOG_FILE = os.path.join(ROOT, "05_Data", "Calibration", "quest_link_log.jsonl")

SQUARE_M = 0.1097
BOARD = np.array([[0, 0, 0], [5, 0, 0], [5, 7, 0], [0, 7, 0]], float) * SQUARE_M
BOARD_MAX_M = 0.02        # "Headset read the board"
CORNERS_MAX_M = 0.03
WAVE_RMS_M = 0.02
WAVE_MIN_S = 6.0
WAVE_MIN_SPREAD_M = 0.30  # and reaches this far
WAVE_MIN_TURN_DEG = 40.0  # and turns at least this much
WAVE_MIN_SAMPLES = 60


def yaw_matrix(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def turn_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))


def tilt_deg(R):
    """How far R tips the vertical"""
    return math.degrees(math.acos(max(-1.0, min(1.0, float((R @ np.array([0.0, 1.0, 0.0]))[1])))))


def fit_full(A, B, w=None):
    """B ~ R A + t for any rotation"""
    A, B = np.asarray(A, float), np.asarray(B, float)
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    ca, cb = (w[:, None] * A).sum(0) / w.sum(), (w[:, None] * B).sum(0) / w.sum()
    H = ((A - ca) * w[:, None]).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def fit_upright(A, B, w=None):
    """B ~ R A + t with R a turn about the vertical only"""
    A, B = np.asarray(A, float), np.asarray(B, float)
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    ca, cb = (w[:, None] * A).sum(0) / w.sum(), (w[:, None] * B).sum(0) / w.sum()
    a, b = A - ca, B - cb
    s = float(np.sum(w * (a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2])))
    c = float(np.sum(w * (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2])))
    R = yaw_matrix(math.atan2(s, c))
    return R, cb - R @ ca


def residuals(R, t, A, B):
    return np.linalg.norm((np.asarray(A, float) @ R.T + t) - np.asarray(B, float), axis=1)


def link_from_points(quest, steamvr, upright=True):
    """The link from matched points"""
    Rf, tf = fit_full(quest, steamvr)
    R, t = fit_upright(quest, steamvr) if upright else (Rf, tf)
    return R, t, residuals(R, t, quest, steamvr), tilt_deg(Rf)


def steamvr_board(source):
    d = source
    if isinstance(d, dict) and isinstance(d.get("board"), dict):
        d = d["board"]
    if isinstance(d, dict) and isinstance(d.get("placement"), dict) and isinstance(d["placement"].get("board"), dict):
        d = d["placement"]["board"]
    c = None
    if isinstance(d, dict):
        c = d.get("corners_steamvr", d.get("corners", d))
    if isinstance(c, dict):
        c = [c.get(str(k)) for k in range(4)]
    try:
        pts = np.array(c, float)
    except (TypeError, ValueError):
        pts = None
    if pts is None or pts.shape != (4, 3) or not np.all(np.isfinite(pts)):
        raise ValueError("SteamVR's room has no board with four corners: calibrate with the wands along the board first.")
    err = d.get("expected_error_m") if isinstance(d, dict) else None
    when = (d.get("touched") or d.get("time") or "") if isinstance(d, dict) else ""
    return pts, (float(err) if isinstance(err, (int, float)) else None), str(when)


def from_board(quest_press, steamvr_source, upright=True):
    out = {"ok": False, "by": "board", "space": str(quest_press.get("space") or "")}
    if not quest_press.get("ok"):
        return dict(out, message=quest_press.get("message") or "The headset didn't read the board.")
    try:
        S, wand_err, touched = steamvr_board(steamvr_source)
    except ValueError as e:
        return dict(out, message=str(e))
    Qc = np.array(quest_press["corners"], float)
    R, t, res, tilt = link_from_points(Qc, S, upright)
    rms, worst = float(np.sqrt(np.mean(res ** 2))), float(res.max())
    agree = float(quest_press.get("agree_m") or 0.0)
    expected = math.sqrt(agree ** 2 + (wand_err or 0.0) ** 2)
    out.update(R=np.round(R, 6).tolist(), t=np.round(t, 5).tolist(), rms_m=round(rms, 4), max_m=round(worst, 4),
               corners_m=np.round(res, 4).tolist(), full_fit_tilt_deg=round(tilt, 2), upright=bool(upright),
               expected_error_m=round(expected, 4), steamvr_board_at=touched, quest_views=quest_press.get("views"))
    if worst > BOARD_MAX_M:
        return dict(out, message=f"The headset's board and the wands' board differ by {worst * 100:.1f} cm: check that "
                    "nothing moved the board between the wands and the headset, and calibrate again.")
    return dict(out, ok=True, message=f"The headset is linked to the room ({worst * 100:.1f} cm). The board can be put away.")


# the floor board alone

BOARD_LINK_FILE = os.path.join(ROOT, "05_Data", "Calibration", "quest_to_board.json")
OLD_ROOM_FILE = os.path.join(ROOT, "05_Data", "Calibration", "steamvr_to_board_room.json")
PLACEMENT_FILE = os.path.join(ROOT, "05_Data", "InstantHMR_Test", "steamvr_placement.json")
BOARD_ROOM = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
BOARD_IN_ROOM = BOARD @ BOARD_ROOM.T                       # the board's corners in the board room


def from_floor_board(quest_press, upright=True):
    out = {"ok": False, "by": "board", "to": "board", "space": str(quest_press.get("space") or "")}
    if not quest_press.get("ok"):
        return dict(out, message=quest_press.get("message") or "The headset didn't read the board.")
    Qc = np.array(quest_press["corners"], float)
    Rr, tr, res, tilt = link_from_points(Qc, BOARD_IN_ROOM, upright)
    R, t = BOARD_ROOM.T @ Rr, BOARD_ROOM.T @ tr
    rms, worst = float(np.sqrt(np.mean(res ** 2))), float(res.max())
    out.update(R=np.round(R, 7).tolist(), t=np.round(t, 6).tolist(), R_room=np.round(Rr, 7).tolist(), t_room=np.round(tr, 6).tolist(),
               rms_m=round(rms, 4), max_m=round(worst, 4), corners_m=np.round(res, 4).tolist(), full_fit_tilt_deg=round(tilt, 2),
               upright=bool(upright), expected_error_m=round(float(quest_press.get("agree_m") or 0.0), 4),
               quest_views=quest_press.get("views"))
    if worst > BOARD_MAX_M:
        return dict(out, message=f"The headset's view of the board is {worst * 100:.1f} cm off its shape: keep the headset "
                    "still, facing the whole board, and press again.")
    return dict(out, ok=True, message=f"The headset read the board and is linked to the room ({worst * 100:.1f} cm).")


def steamvr_to_board_room(placement_path=PLACEMENT_FILE):
    with open(placement_path, encoding="utf-8") as f:
        d = json.load(f)
    b = d.get("board") or {}
    pose = b.get("board_in_steamvr") or {}
    Rb, tb = np.array(pose["R"], float), np.array(pose["t"], float)
    U, _, Vt = np.linalg.svd(Rb)                                  # the nearest rotation
    Rb = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    R = BOARD_ROOM @ Rb.T
    t = -R @ tb
    return {"about": ("The old VIVE SteamVR standing room (its last calibration with the wands on the floor board) in the "
                      "board room: p_room = R p_steamvr + t, right-handed, metres; for turning places saved in the old room's "
                      "coordinates into the board room once. The board room: y up, the origin at the floor board's corner 1, "
                      "x along corner 1 to 2, z along corner 1 to 4."),
            "axes": "right-handed", "R": np.round(R, 7).tolist(), "t": np.round(t, 6).tolist(),
            "from": os.path.basename(placement_path), "at": str(b.get("touched") or d.get("saved") or "")}


# the corners touched with a controller

def from_corners(samples, upright=True):
    out = {"ok": False, "by": "corners", "space": str(samples.get("space") or "")}
    try:
        tips = np.array(samples["tips_quest"], float)
    except (KeyError, TypeError, ValueError):
        tips = None
    if tips is None or tips.shape != (4, 3) or not np.all(np.isfinite(tips)):
        return dict(out, message="Touch all four corners in turn.")
    try:
        S, _, _ = steamvr_board(samples.get("board_steamvr"))
    except ValueError as e:
        return dict(out, message=str(e))
    side = np.linalg.norm(tips[[1, 2, 3, 0]] - tips, axis=1)
    want = np.linalg.norm(BOARD[[1, 2, 3, 0]] - BOARD, axis=1)
    if float(np.max(np.abs(side - want))) > 0.06:
        return dict(out, message="The touched corners don't make the board: touch them again in the order shown.")
    R, t, res, tilt = link_from_points(tips, S, upright)
    worst = float(res.max())
    out.update(R=np.round(R, 6).tolist(), t=np.round(t, 5).tolist(), rms_m=round(float(np.sqrt(np.mean(res ** 2))), 4),
               max_m=round(worst, 4), corners_m=np.round(res, 4).tolist(), full_fit_tilt_deg=round(tilt, 2), upright=bool(upright))
    if worst > CORNERS_MAX_M:
        return dict(out, message=f"The touched corners are {worst * 100:.1f} cm from the board's: touch them again, tip on the corner.")
    return dict(out, ok=True, message=f"The headset is linked to the room from the corners ({worst * 100:.1f} cm).")


def rot_axis_angle(R):
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0)))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-9 else np.zeros(3)), ang


def mean_rotation(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def rotation_between(A, B, w, upright=True):
    """The rotation R that best turns directions A onto B"""
    A, B, w = np.asarray(A, float), np.asarray(B, float), np.asarray(w, float)
    if upright:
        s = float(np.sum(w * (A[:, 2] * B[:, 0] - A[:, 0] * B[:, 2])))
        c = float(np.sum(w * (A[:, 0] * B[:, 0] + A[:, 2] * B[:, 2])))
        return yaw_matrix(math.atan2(s, c))
    H = (A * w[:, None]).T @ B
    U, _, Vt = np.linalg.svd(H)
    return Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T


def solve_wave(Rc, pc, Rw, pw, upright=True):
    """Hand-eye"""
    from scipy.optimize import least_squares
    n = len(Rc)
    A, Bv, w = [], [], []
    idx = list(range(0, n, max(1, n // 40)))
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            ac, angc = rot_axis_angle(Rc[i] @ Rc[j].T)
            aw, angw = rot_axis_angle(Rw[i] @ Rw[j].T)
            if min(angc, angw) < math.radians(10):
                continue
            A.append(ac)
            Bv.append(aw)
            w.append(math.sin(min(angc, math.radians(90))))
    R = rotation_between(A, Bv, w, upright) if len(A) >= 3 else np.eye(3)
    Rx = mean_rotation([Rc[i].T @ R.T @ Rw[i] for i in range(n)])
    Mx = np.zeros((3 * n, 6))
    y = np.zeros(3 * n)
    for i in range(n):
        Mx[3 * i:3 * i + 3, :3] = R @ Rc[i]
        Mx[3 * i:3 * i + 3, 3:] = np.eye(3)
        y[3 * i:3 * i + 3] = pw[i] - R @ pc[i]
    sol, *_ = np.linalg.lstsq(Mx, y, rcond=None)
    px, t = sol[:3], sol[3:]
    k = 1 if upright else 3

    def unpack(x):
        Rl = yaw_matrix(x[0]) if upright else rodrigues(x[:3])
        return Rl, x[k:k + 3], rodrigues(x[k + 3:k + 6]), x[k + 6:k + 9]

    def residual(x):
        Rl, tl, Rxx, pxx = unpack(x)
        out = []
        for i in range(n):
            out.append(Rl @ (Rc[i] @ pxx + pc[i]) + tl - pw[i])
            out.append(0.05 * (Rl @ Rc[i] @ Rxx - Rw[i]).ravel())
        return np.concatenate(out)

    first = [math.atan2(R[0, 2], R[0, 0])] if upright else list(rodrigues_vector(R))
    x0 = np.concatenate([first, t, rodrigues_vector(Rx), px])
    r = least_squares(residual, x0, loss="soft_l1", f_scale=0.02)
    Rl, tl, Rxx, pxx = unpack(r.x)
    res = np.array([np.linalg.norm(Rl @ (Rc[i] @ pxx + pc[i]) + tl - pw[i]) for i in range(n)])
    return (Rl, tl), (Rxx, pxx), res


def rodrigues(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def rodrigues_vector(R):
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


def from_wave(samples, upright=True):
    out = {"ok": False, "by": "wand 2", "space": str(samples.get("space") or "")}
    pairs = samples.get("pairs") or []
    try:
        Rc = np.array([p["controller"]["R"] for p in pairs], float)
        pc = np.array([p["controller"]["p"] for p in pairs], float)
        Rw = np.array([p["wand"]["R"] for p in pairs], float)
        pw = np.array([p["wand"]["p"] for p in pairs], float)
        ts = np.array([float(p.get("t", i)) for i, p in enumerate(pairs)])
    except (KeyError, TypeError, ValueError):
        return dict(out, message="The controller and wand 2 weren't both read.")
    if len(pairs) < WAVE_MIN_SAMPLES:
        return dict(out, message="Too few readings of the controller and wand 2 together: move them for the whole 10 seconds.")
    span = float(ts.max() - ts.min())
    spread = float(max(np.linalg.norm(pc - pc.mean(0), axis=1).max() * 2, 0.0))
    turn = max(turn_deg(Rc[i].T @ Rc[0]) for i in range(len(Rc)))
    out.update(samples=len(pairs), seconds=round(span, 1), spread_m=round(spread, 3), turn_deg=round(turn, 1))
    if span < WAVE_MIN_S:
        return dict(out, message="Keep moving wand 2 and the controller together for the whole 10 seconds.")
    if spread < WAVE_MIN_SPREAD_M or turn < WAVE_MIN_TURN_DEG:
        return dict(out, message="Move them further and turn them as you go, in front of the headset.")
    (R, t), (Rx, px), res = solve_wave(Rc, pc, Rw, pw, upright)
    rms, worst = float(np.sqrt(np.mean(res ** 2))), float(np.percentile(res, 95))
    out.update(R=np.round(R, 6).tolist(), t=np.round(t, 5).tolist(), rms_m=round(rms, 4), max_m=round(worst, 4), upright=bool(upright),
               offset={"R": np.round(Rx, 6).tolist(), "p": np.round(px, 4).tolist()})
    if rms > WAVE_RMS_M:
        return dict(out, message=f"Wand 2 and the controller didn't move as one ({rms * 100:.1f} cm): hold them firmly together in one hand and try again.")
    return dict(out, ok=True, message=f"The headset is linked to the room from wand 2 ({rms * 100:.1f} cm).")


def link_record(result, at=None):
    rec = {"axes": "right-handed", "R": result["R"], "t": result["t"], "at": at or time.strftime("%Y-%m-%d %H:%M:%S"),
           "by": result["by"], "rms_m": result.get("rms_m"), "space": result.get("space", ""),
           "max_m": result.get("max_m"), "upright": result.get("upright", True)}
    if result.get("to"):
        rec = dict({"axes": "right-handed", "to": result["to"]}, **rec)
    return rec


REPLACE_TRIES = 20
REPLACE_WAIT_S = 0.1


def replace(tmp, path, tries=REPLACE_TRIES, wait=REPLACE_WAIT_S):
    for k in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(wait)


def save(result, path=LINK_FILE, log=LOG_FILE, at=None):
    """Writes the link and adds it to the log beside it"""
    rec = link_record(result, at)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    replace(tmp, path)
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(rec, message=result.get("message", ""))) + "\n")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("how", choices=["floor", "old-room", "board", "corners", "wave"])
    ap.add_argument("--quest", help="board: quest_board_read.py press result (JSON)")
    ap.add_argument("--steamvr", help="board: steamvr_placement.json, GET /board_steamvr's answer, or a corners file")
    ap.add_argument("--samples", help="corners / wave: the trainer's samples (JSON)")
    ap.add_argument("--space", help="the headset room the pictures or samples came from (QuestTrackingSpace.Id)")
    ap.add_argument("--full", action="store_true", help="fit any rotation, not only a turn about the vertical")
    ap.add_argument("--write", action="store_true", help="save the link when it is good")
    ap.add_argument("--link", default=None, help="where to save it (floor: quest_to_board.json; else quest_to_steamvr.json)")
    ap.add_argument("--placement", default=PLACEMENT_FILE, help="old-room: the placement whose board places the old room")
    a = ap.parse_args(argv)

    def read(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    if a.how == "old-room":
        try:
            room = steamvr_to_board_room(a.placement)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print("RESULT " + json.dumps({"ok": False, "message": f"No board in {a.placement}: {e}"}))
            return 1
        with open(OLD_ROOM_FILE + ".tmp", "w", encoding="utf-8") as f:
            json.dump(room, f, indent=1)
        replace(OLD_ROOM_FILE + ".tmp", OLD_ROOM_FILE)
        print("RESULT " + json.dumps({"ok": True, "file": OLD_ROOM_FILE, "at": room["at"]}))
        return 0
    link = a.link or (BOARD_LINK_FILE if a.how == "floor" else LINK_FILE)
    try:
        if a.how == "floor":
            r = from_floor_board(read(a.quest), not a.full)
        elif a.how == "board":
            r = from_board(read(a.quest), read(a.steamvr), not a.full)
        elif a.how == "corners":
            r = from_corners(read(a.samples), not a.full)
        else:
            r = from_wave(read(a.samples), not a.full)
    except (OSError, ValueError) as e:
        r = {"ok": False, "message": f"The link could not be worked out: {e}"}
    if a.space is not None:
        r["space"] = a.space
    if r.get("ok") and a.write:
        r["saved"] = save(r, link, os.path.join(os.path.dirname(os.path.abspath(link)), "quest_link_log.jsonl"))
    print("RESULT " + json.dumps(r))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
