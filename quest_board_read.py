import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quest_marker_check as Q  # noqa: E402  (its paths put PoseCams and ObjectMarkers first)

B, M, T = Q.B, Q.M, Q.T
INNER = (Q.SQUARES[0] - 1) * (Q.SQUARES[1] - 1)       # 24 inner corners

PRESS_MIN_VIEWS = 8
PRESS_FIT_PX = 2.0        # each kept picture's board pose fit
PRESS_MIN_INNER = 8
PRESS_STRAY_M = 0.04
PRESS_AGREE_M = 0.015
PRESS_FLAT_DEG = 3.0
PRESS_FINAL_PX = 5.0

OBJ_RMS_PX = 3.0          # an object's pose over its pictures


def lens(K):
    fx, fy, cx, cy = [float(v) for v in K]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def picture(path, flip=False):
    img = cv2.imread(path)
    if img is not None and flip:
        img = cv2.flip(img, 0)
    return img


def rotation_vector_matrix(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


# the board in one picture

def look_board(img, K, detector=None):
    """How much of the board one picture shows"""
    det = detector or B.Detector(Q.SQUARE_M, Q.SQUARES, 0)
    found = det.detect(img)
    if found is None:
        codes = len(B.find_markers(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[1])
        return {"ok": True, "state": "none" if codes == 0 else "part", "points": 0, "of": INNER, "codes": int(codes), "outline": None,
                "inner": []}
    pts, ids = found
    inner = int(np.sum(ids < det.n_inner))
    order = np.argsort(ids)
    inner_uv = [[round(float(pts[k][0]), 1), round(float(pts[k][1]), 1)] for k in order if ids[k] < det.n_inner]
    codes = int(len({(int(i) - det.n_inner) // 4 for i in ids if i >= det.n_inner}))
    Kl = lens(K)
    Tbc = B.board_pose(pts, ids, det.corners3d, Kl, None)
    outline = None
    if Tbc is not None:
        uv, _ = cv2.projectPoints(Q.OUTER, cv2.Rodrigues(Tbc[:3, :3])[0], Tbc[:3, 3], Kl, None)
        outline = np.round(uv.reshape(-1, 2), 1).tolist()
    return {"ok": True, "state": "sees" if inner >= INNER else "part", "points": inner, "of": INNER, "codes": codes,
            "outline": outline, "inner": inner_uv}


def board_view(img, entry, detector):
    """One picture's board"""
    found = detector.detect(img)
    if found is None:
        return None
    pts, ids = found
    K = Q.lens(entry)
    Tbc = B.board_pose(pts, ids, detector.corners3d, K, None)
    if Tbc is None:
        return None
    obj = detector.corners3d[ids]
    proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(Tbc[:3, :3])[0], Tbc[:3, 3], K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1))))
    R, t = Q.camera_in_room(entry)
    cam_pts = (Tbc[:3, :3] @ Q.OUTER.T).T + Tbc[:3, 3]
    return {"pts": pts, "ids": ids, "K": K, "R": R, "t": t, "Tbc": Tbc, "rms": rms, "corners": (R @ cam_pts.T).T + t,
            "inner": int(np.sum(ids < detector.n_inner))}


def board_frame(corners):
    """The board's frame in the room from its four outer corners"""
    R, o = Q.board_frame(np.array(corners, float))
    return R, o


def fit_board(views):
    from scipy.optimize import least_squares
    R0, o0 = board_frame(Q.rigid_mean([v["corners"] for v in views]))
    x0 = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), o0])

    def residual(x):
        Rb, ob = rotation_vector_matrix(x[:3]), x[3:]
        out = []
        for v in views:
            obj = v["obj"]
            room = (Rb @ obj.T).T + ob
            cam = (v["R"].T @ (room - v["t"]).T).T
            uv = (v["K"] @ (cam / cam[:, 2:3]).T).T[:, :2]
            out.append((uv - v["pts"]).ravel())
        return np.concatenate(out)

    r = least_squares(residual, x0, loss="soft_l1", f_scale=1.5)
    res = residual(r.x).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return rotation_vector_matrix(r.x[:3]), r.x[3:].copy(), rms


PRESS_FAR_M = 3.0


def failed_read(seen, inner, far, left_out, pictures):
    if seen == 0:
        return "no board", ("The headset didn't see the board. Turn it to face the whole board, about 1 to 2.5 m away, "
                            "and press again.")
    n = int(np.median(inner)) if inner else 0
    d = float(np.median(far)) if far else 0.0
    if d > PRESS_FAR_M:
        return "too far", (f"The board was too far away ({d:.1f} m). Come within 2.5 m of it, with all of it in view, "
                           "and press again.")
    if n < PRESS_MIN_INNER or left_out.get("part in view", 0) > pictures // 2:
        return "part in view", (f"Only part of the board was in view ({n} of {INNER} points). Look at its middle, with all "
                                "of it in view, and press again.")
    if left_out.get("moving", 0) > pictures // 2:
        return "moving", "The headset moved while reading. Keep it still for 3 seconds and press again."
    return "too few", (f"The board was read in only {seen} of {pictures} pictures. Hold the headset still, facing the "
                       "whole board, and press again.")


def press(folder, entries=None):
    """The board in the Quest's room from the pictures saved at the press"""
    entries = Q.load(folder) if entries is None else entries
    out = {"ok": False, "folder": folder, "pictures": len(entries), "views": 0, "left_out": {}}
    if not entries:
        return dict(out, cause="no pictures", message="The headset's camera sent no pictures. Wake the headset and hang it on "
                    "its chair facing the board, or put it on and look at the board, and press again.")
    spaces = sorted({str(e.get("space", "")) for e in entries if e.get("space")})
    out["space"] = spaces[-1] if spaces else ""
    if len(spaces) > 1:
        entries = [e for e in entries if str(e.get("space", "")) == out["space"]]
    entries, skipped = Q.settled(entries)
    if any(e.get("flip") is None for e in entries):
        flip, _, _ = Q.choose_flip(folder, entries)
        for e in entries:
            if e.get("flip") is None:
                e["flip"] = bool(flip)
        out["flipped"] = bool(flip)
    calm = Q.still(entries)
    out.update(still=len(calm), left_out={"settling": skipped, "moving": len(entries) - len(calm)})
    det = B.Detector(Q.SQUARE_M, Q.SQUARES, 0)
    views = []
    seen = 0
    seen_inner, seen_far = [], []
    for i, e in enumerate(entries):
        img = picture(os.path.join(folder, e["file"]), bool(e.get("flip", False)))
        if img is None:
            continue
        v = board_view(img, e, det)
        if v is None:
            continue
        seen += 1
        seen_inner.append(v["inner"])
        seen_far.append(float(np.linalg.norm(v["Tbc"][:3, 3])))
        if i not in calm:
            continue
        if v["rms"] > PRESS_FIT_PX:
            out["left_out"]["poor fit"] = out["left_out"].get("poor fit", 0) + 1
            continue
        if v["inner"] < PRESS_MIN_INNER:
            out["left_out"]["part in view"] = out["left_out"].get("part in view", 0) + 1
            continue
        v["obj"] = det.corners3d[v["ids"]]
        views.append(v)
    out["board_seen"] = seen
    if views:
        middle = np.median(np.stack([v["corners"] for v in views]), axis=0)
        kept = [v for v in views if float(np.max(np.linalg.norm(v["corners"] - middle, axis=1))) <= PRESS_STRAY_M]
        if len(kept) < len(views):
            out["left_out"]["strays"] = len(views) - len(kept)
        views = kept
    out["views"] = len(views)
    if len(views) < PRESS_MIN_VIEWS:
        cause, msg = failed_read(seen, seen_inner, seen_far, out["left_out"], len(entries))
        return dict(out, cause=cause, message=msg)
    mean = Q.rigid_mean([v["corners"] for v in views])
    agree = float(np.sqrt(np.mean([np.sum((v["corners"] - mean) ** 2, axis=1).mean() for v in views])))
    Rb, ob, fit = fit_board(views)
    corners = (Rb @ Q.OUTER.T).T + ob
    up = np.array([0.0, 1.0, 0.0])
    tilt = math.degrees(math.acos(min(1.0, abs(float(Rb[:, 2] @ up)))))
    out.update(corners=np.round(corners, 5).tolist(), board_R=np.round(Rb, 6).tolist(), board_origin=np.round(ob, 5).tolist(),
               fit_px=round(fit, 3), agree_m=round(agree, 4), tilt_deg=round(tilt, 2),
               height_m=round(float(np.mean(corners[:, 1])), 4), inner_points=int(np.median([v["inner"] for v in views])),
               camera_distance_m=round(float(np.median([np.linalg.norm(v["t"] - corners.mean(axis=0)) for v in views])), 3))
    if agree > PRESS_AGREE_M:
        return dict(out, cause="moving", message="The headset's views of the board did not agree: hold still, with all of it "
                                                 "in view, and press again.")
    if fit > PRESS_FINAL_PX:
        return dict(out, cause="poor fit", message="The board did not fit the headset's pictures: hold still, with all of it "
                                                   "in view, and press again.")
    if tilt > PRESS_FLAT_DEG:
        return dict(out, cause="not flat", message="The board does not look flat to the headset: lay it flat on the floor and "
                                                   "press again.")
    return dict(out, ok=True, message="The headset read the board.")


def live_objects(path=None, ids=None):
    data = M.load(path or os.path.join(Q.ROOT, "05_Data", "Objects", "objects.json"))
    objs = [o for o in data.get("objects", []) if o.get("markers") and o.get("matched", True) and not o.get("retired") and not o.get("removed")]
    return [o for o in objs if not ids or o["id"] in ids]


def head_finder():
    """The objects' marker reader for the headset's pictures"""
    f = T.MarkerFinder()
    f.anchors.every_s = 0.0
    return f


def look_objects(frames, objs, finder=None):
    """Each object's pose in the right-handed Quest room from its codes in the given pictures"""
    finder = finder or head_finder()
    wanted = {int(m["id"]) for o in objs for m in o["markers"]}
    sightings, cams = [], []
    for k, f in enumerate(frames):
        img = f["img"]
        if img is None:
            continue
        entry = {"K": f["K"], "pos": f["pos"], "rot": f["rot"]}
        K = Q.lens(entry)
        R, t = Q.camera_in_room(entry)
        marks = finder.find(img, wanted)
        if not marks:
            continue
        cam = T.CameraModel(name=f"quest{k:02d}", index=k, focal=float((K[0, 0] + K[1, 1]) / 2), R=R, t=t,
                            size=(img.shape[1], img.shape[0]), centre=(float(K[0, 2]), float(K[1, 2])), ref_width=img.shape[1])
        sightings.append(T.Sighting(camera=cam, corners=marks, size=(img.shape[1], img.shape[0]), t=float(f.get("t", k))))
        cams.append(t)
    out = {}
    for o in objs:
        codes = {int(m["id"]) for m in o["markers"]}
        mine = [s for s in sightings if codes & set(s.corners)]
        if not mine:
            continue
        pose = T.solve(o, mine)
        if pose is None or not np.all(np.isfinite(pose.t)) or pose.rms_px > OBJ_RMS_PX:
            continue
        read = sorted({c for s in mine for c in s.corners if c in codes})
        dist = float(np.median([np.linalg.norm(s.camera.t - pose.t) for s in mine]))
        out[o["id"]] = {"R": np.round(pose.R, 6).tolist(), "t": np.round(pose.t, 5).tolist(), "codes": read,
                        "rms_px": round(float(pose.rms_px), 3), "distance_m": round(dist, 3), "pictures": len(mine)}
    return out


LOOK_MIN_INNER = 6
LOOK_MAX_RMS_PX = 2.0


def mean_pose(poses):
    """The mean of a few"""
    Rs = np.stack([R for R, _ in poses])
    U, _, Vt = np.linalg.svd(Rs.sum(axis=0))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    ts = np.stack([t for _, t in poses])
    t = ts.mean(axis=0)
    return R, t, float(np.max(np.linalg.norm(ts - t, axis=1)))


def look(frames, det=None, anchor_det=None):
    import quest_anchors as QA
    det = det or B.Detector(Q.SQUARE_M, Q.SQUARES, 0)
    anchor_det = anchor_det or QA.detector()
    board_poses, board_info, anchor_poses = [], [], {}
    for f in frames:
        img = f["img"]
        if img is None:
            continue
        entry = {"K": f["K"], "pos": f["pos"], "rot": f["rot"]}
        K = Q.lens(entry)
        Rc, tc = Q.camera_in_room(entry)
        v = board_view(img, entry, det)
        if v is not None and v["inner"] >= LOOK_MIN_INNER and v["rms"] <= LOOK_MAX_RMS_PX:
            board_poses.append((Rc @ v["Tbc"][:3, :3], Rc @ v["Tbc"][:3, 3] + tc))
            board_info.append((v["inner"], v["rms"], float(np.linalg.norm(v["Tbc"][:3, 3]))))
        for name, (obj, pts, markers) in QA.find(img, anchor_det).items():
            if markers < QA.MIN_MARKERS:
                continue
            T, rms = QA.pose_in_camera(obj, pts, K)
            if T is None or rms > QA.MAX_RMS_PX:
                continue
            dist = float(np.linalg.norm(T[:3, 3]))
            if dist > QA.MAX_DISTANCE_M:
                continue
            anchor_poses.setdefault(name, []).append((Rc @ T[:3, :3], Rc @ T[:3, 3] + tc, markers, rms, dist))
    out = {"board": None, "anchors": {}}
    if board_poses:
        R, t, spread = mean_pose(board_poses)
        out["board"] = {"R": np.round(R, 7).tolist(), "t": np.round(t, 6).tolist(), "views": len(board_poses),
                        "points": int(min(i for i, _, _ in board_info)), "rms_px": round(max(r for _, r, _ in board_info), 3),
                        "distance_m": round(float(np.median([d for _, _, d in board_info])), 3), "spread_m": round(spread, 4)}
    for name, ps in anchor_poses.items():
        R, t, spread = mean_pose([(r, tt) for r, tt, _, _, _ in ps])
        out["anchors"][name] = {"R": np.round(R, 7).tolist(), "t": np.round(t, 6).tolist(), "views": len(ps),
                                "markers": int(min(p[2] for p in ps)), "rms_px": round(max(p[3] for p in ps), 3),
                                "distance_m": round(float(np.median([p[4] for p in ps])), 3), "spread_m": round(spread, 4)}
    return out


def answer(req, state):
    cmd = req.get("cmd")
    if cmd == "board":
        first = bool(req.get("flip"))
        det = state.setdefault("det", B.Detector(Q.SQUARE_M, Q.SQUARES, 0))
        img = picture(req["file"], False)
        if img is None:
            return {"ok": False, "message": "picture not read"}
        r = look_board(cv2.flip(img, 0) if first else img, req["K"], det)
        if r["points"] == 0:
            other = look_board(img if first else cv2.flip(img, 0), req["K"], det)
            if other["points"] > 0:
                return dict(other, flipped=not first)
        if r["points"] > 0:
            r["flipped"] = first
        return r
    if cmd == "objects":
        frames = req.get("frames", [])
        flipped = None
        if frames and any(f.get("flip") is None for f in frames):
            first = picture(frames[0]["file"], False)
            if first is not None:
                up, down = Q.count_codes(first), Q.count_codes(cv2.flip(first, 0))
                if up != down:
                    flipped = down > up
        frames = [dict(f, img=picture(f["file"], bool(f.get("flip") if f.get("flip") is not None else flipped))) for f in frames]
        objs = live_objects(req.get("objects_file"), req.get("ids"))
        out = {"ok": True, "objects": look_objects(frames, objs, state.setdefault("finder", head_finder()))}
        if flipped is not None:
            out["flipped"] = flipped
        return out
    if cmd == "look":
        frames = req.get("frames", [])
        flipped = None
        if frames and any(f.get("flip") is None for f in frames):
            first = picture(frames[0]["file"], False)
            if first is not None:
                import quest_anchors as QA
                def codes(img):
                    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    n = len(B.find_markers(g)[1])
                    _, ids, _ = state.setdefault("anchor_det", QA.detector()).detectMarkers(g)
                    return n + (0 if ids is None else len(ids))
                up, down = codes(first), codes(cv2.flip(first, 0))
                if up != down:
                    flipped = down > up
        frames = [dict(f, img=picture(f["file"], bool(f.get("flip") if f.get("flip") is not None else flipped))) for f in frames]
        import quest_anchors as QA
        out = dict(look(frames, state.setdefault("det", B.Detector(Q.SQUARE_M, Q.SQUARES, 0)),
                        state.setdefault("anchor_det", QA.detector())), ok=True)
        if flipped is not None:
            out["flipped"] = flipped
        return out
    if cmd == "press":
        return press(req["folder"])
    return {"ok": False, "message": f"unknown request {cmd!r}"}


def serve(stdin=sys.stdin, stdout=sys.stdout):
    state = {}
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            stdout.write(json.dumps({"ok": False, "message": "not JSON"}) + "\n")
            stdout.flush()
            continue
        if req.get("cmd") == "quit":
            break
        try:
            reply = answer(req, state)
        except Exception as e:
            reply = {"ok": False, "message": f"{type(e).__name__}: {e}"}
        if "id" in req:
            reply["id"] = req["id"]
        stdout.write(json.dumps(reply) + "\n")
        stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["press", "serve"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--json", help="press: also write the result here")
    a = ap.parse_args(argv)
    if a.command == "serve":
        serve()
        return 0
    if not a.folder:
        print("RESULT " + json.dumps({"ok": False, "message": "Give the press folder."}))
        return 1
    r = press(a.folder)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1)
    print("RESULT " + json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
