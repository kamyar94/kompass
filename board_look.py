"""Look at the board"""

import argparse
import json
import math
import mmap
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import headset_camera_reader as R  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "05_Data", "Calibration", "board_look.json")
SERVICE = "http://127.0.0.1:8452"

SQUARE_M, SQUARES, MARKER_RATIO = 0.1097, (5, 7), 0.75
CORNERS_BOARD = np.array([[0.0, 0.0, 0.0], [0.5485, 0.0, 0.0], [0.5485, 0.7679, 0.0], [0.0, 0.7679, 0.0]])
MIN_CORNERS = 6
MIN_POINTS = 16
MAX_RMS_PX = 1.5          # the board's fit in the picture
MIN_SHARP = 8.0           # the board's sharpness
MAX_TURN_DEG_S = 30.0
OUTLIER_M = 0.04
MAX_SPREAD_MM = 20.0
MAX_FIT_PX = 1.2
MIN_USED = 8              # views needed
NEEDED = 60               # views aimed for
FLIP = np.diag([1.0, -1.0, -1.0])     # OpenCV's camera axes to OpenVR's
PORT = 8487
DEBUG = os.path.join(ROOT, "05_Data", "HeadsetCamera", "board_look_debug")
# The process that started this one
STARTED_BY = os.getppid()


def starter_alive():
    return R.alive(STARTED_BY)


SMALL_PX = 21
PART_CODES = 6

# Why a look did not place the board
CAUSES = {
    "no_pictures": "The headset's cameras send no pictures: put the headset on (its cameras run only while it is worn).",
    "no_codes": ("The headset's cameras see none of the board's codes: crouch beside the board, about 1 m from it, and "
                 "look straight down at it."),
    "too_small": ("The board's codes are too small in the headset's cameras ({px:.0f} px, about {need} are needed): come "
                  "closer, about 1 m from the board."),
    "partial": ("Only part of the board is in view ({codes} of 17 codes): look at the middle of the board so all of it is "
                "in view."),
    "moving": "The pictures were blurred by head movement: keep your head still for 3 seconds while looking at the board.",
    "disagree": "The views of the board disagree by {mm:.0f} mm: hold your head still and look at the board again.",
    "bad_fit": ("The board does not fit the pictures well: hold your head still and look at the board again, with all of it "
                "in view."),
}
TOO_FAR = CAUSES["no_codes"]


def diagnose(counts, views):
    """Why too few views placed the board, from what the look counted"""
    pictures = counts.get("pictures", 0)
    if pictures == 0:
        return "no_pictures", CAUSES["no_pictures"]
    moving = counts.get("moving_pictures", 0) >= 0.5 * pictures
    left_for_motion = counts.get("turning", 0) + counts.get("blurred", 0)
    if counts.get("codes_max", 0) == 0:
        return ("moving", CAUSES["moving"]) if moving else ("no_codes", CAUSES["no_codes"])
    if counts.get("seen", 0) > 0 and left_for_motion >= 0.5 * counts["seen"]:
        return "moving", CAUSES["moving"]
    if counts.get("code_px", 0.0) < SMALL_PX:
        return "too_small", CAUSES["too_small"].format(px=counts.get("code_px", 0.0), need=SMALL_PX)
    if counts.get("codes_max", 0) < PART_CODES:
        return "partial", CAUSES["partial"].format(codes=counts["codes_max"])
    if moving:
        return "moving", CAUSES["moving"]
    return "partial", CAUSES["partial"].format(codes=counts["codes_max"])


def make_board():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, SQUARE_M * MARKER_RATIO, d)


def lens(focal, centre):
    return np.array([[focal[0], 0.0, centre[0]], [0.0, focal[1], centre[1]], [0.0, 0.0, 1.0]])


def m44(m34):
    m = np.eye(4)
    m[:3] = np.asarray(m34, float).reshape(3, 4)
    return m


class Finder:
    """The board in one camera's picture"""

    def __init__(self):
        self.board = make_board()
        self.code_corners = {int(i): np.asarray(c, float).reshape(4, 3) for i, c in zip(self.board.getIds().ravel(), self.board.getObjPoints())}
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.012
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 43
        params.adaptiveThreshWinSizeStep = 4
        params.perspectiveRemovePixelPerCell = 8
        params.perspectiveRemoveIgnoredMarginPerCell = 0.2
        params.errorCorrectionRate = 0.8
        params.polygonalApproxAccuracyRate = 0.05
        self.detector = cv2.aruco.CharucoDetector(self.board, cv2.aruco.CharucoParameters(), params)

    def find(self, gray, K):
        """{codes, corners, code_px, seen} always"""
        corners, ids, mcorners, mids = self.detector.detectBoard(gray)
        n_codes = 0 if mids is None else len(mids)
        n_corners = 0 if ids is None else len(ids)
        code_px = float(np.median([np.mean([np.linalg.norm(c.reshape(4, 2)[(k + 1) % 4] - c.reshape(4, 2)[k]) for k in range(4)])
                                   for c in mcorners])) if n_codes else 0.0
        out = {"codes": n_codes, "corners": n_corners, "code_px": round(code_px, 1),
               "seen": (corners, ids, mcorners, mids)}
        objs, imgs = [], []
        if n_corners >= 4:
            o, i = self.board.matchImagePoints(corners, ids)
            if o is not None and len(o):
                objs.append(o.reshape(-1, 3))
                imgs.append(i.reshape(-1, 2))
        if n_corners < MIN_POINTS and n_codes >= 2:
            for c, i in zip(mcorners, np.asarray(mids).ravel()):
                if int(i) in self.code_corners:
                    objs.append(self.code_corners[int(i)])
                    imgs.append(np.asarray(c, float).reshape(4, 2))
        if not objs:
            return out
        obj = np.vstack(objs).astype(np.float64)
        img = np.vstack(imgs).astype(np.float64)
        if len(obj) < MIN_POINTS or (n_corners < MIN_CORNERS and n_codes < 3):
            return out
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return out
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        x0, y0 = np.floor(img.min(0)).astype(int)
        x1, y1 = np.ceil(img.max(0)).astype(int)
        h, w = gray.shape[:2]
        patch = gray[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)]
        sharp = float(cv2.Laplacian(patch, cv2.CV_64F).var()) if patch.size > 16 else 0.0
        Rm, _ = cv2.Rodrigues(rvec)
        out.update({"R": Rm, "t": tvec.reshape(3), "rvec": rvec, "tvec": tvec, "n": int(len(obj)), "rms": rms,
                    "sharp": sharp, "obj": obj, "img": img})
        return out


def draw(gray, found, K, label):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if found is not None:
        corners, ids, mcorners, mids = found["seen"]
        if mids is not None and len(mids):
            cv2.aruco.drawDetectedMarkers(img, mcorners, mids, (255, 200, 40))
        if ids is not None and len(ids):
            for pt in np.asarray(corners, float).reshape(-1, 2):
                cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), 5, (40, 230, 40), 2, cv2.LINE_AA)
        if "rvec" in found:
            cv2.drawFrameAxes(img, K, None, found["rvec"], found["tvec"], 0.2, 3)
    img = cv2.resize(img, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    n = 0 if found is None else found["corners"]
    codes = 0 if found is None else found["codes"]
    text = f"{label}: {n} of 24 corners, {codes} of 17 codes" + (f", codes {found['code_px']:.0f} px" if codes else "")
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(img, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class Feed:
    """Serves what the headset's cameras see, with reads drawn on it, for the tablet"""

    def __init__(self, port):
        import http.server
        import threading
        self.jpeg = None
        self.info = {"corners": [0, 0], "codes": [0, 0], "code_px": [0.0, 0.0], "state": "starting",
                     "message": "Starting the headset's cameras...", "time": time.time()}
        self.lock = threading.Lock()
        self.server = None
        feed = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                with feed.lock:
                    jpeg, info = feed.jpeg, dict(feed.info)
                if self.path.startswith("/view.jpg"):
                    if jpeg is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    body, kind = jpeg, "image/jpeg"
                elif self.path.startswith("/view.json"):
                    body, kind = json.dumps(info).encode("utf-8"), "application/json"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        class Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = False

        if port:
            try:
                self.server = Server(("127.0.0.1", port), Handler)
                self.server.daemon_threads = True
                threading.Thread(target=self.server.serve_forever, daemon=True).start()
            except OSError:
                self.server = None

    def show(self, frame, found, state, message):
        if self.server is None:
            return
        halves = [draw(frame["gray"][c], found[c], frame["K"][c], f"Camera {c + 1} ({'right' if c == 0 else 'left'})") for c in (0, 1)]
        ok, jpg = cv2.imencode(".jpg", np.hstack(halves), [cv2.IMWRITE_JPEG_QUALITY, 80])
        info = {"corners": [0 if f is None else f["corners"] for f in found], "codes": [0 if f is None else f["codes"] for f in found],
                "code_px": [0.0 if f is None else f["code_px"] for f in found], "state": state, "message": message, "time": time.time()}
        with self.lock:
            if ok:
                self.jpeg = jpg.tobytes()
            self.info = info

    def say(self, state, message):
        with self.lock:
            self.info = dict(self.info, state=state, message=message, time=time.time())

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


def to_standing(R_bc, t_bc, cam_to_head, head):
    M = m44(head) @ m44(cam_to_head)
    corners = np.array([(M @ np.append(FLIP @ (R_bc @ b + t_bc), 1.0))[:3] for b in CORNERS_BOARD])
    axes = M[:3, :3] @ FLIP @ R_bc
    return corners, axes


def fit_rectangle(corners):
    """The board's exact rectangle fitted to four corners"""
    A, B = CORNERS_BOARD, np.asarray(corners, float)
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Rm = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    fitted = (Rm @ (A - ca).T).T + cb
    rms = float(np.sqrt(np.mean(np.sum((fitted - B) ** 2, axis=1))))
    return fitted, Rm, rms


def world_to_camera(cam_to_head, head):
    """Standing space to a camera's OpenCV axes"""
    inv = np.linalg.inv(m44(head) @ m44(cam_to_head))
    return np.hstack([FLIP @ inv[:3, :3], (FLIP @ inv[:3, 3]).reshape(3, 1)])


def refine(observations, R0, t0):
    """One board pose fitted to every view's corners in its picture"""
    from scipy.optimize import least_squares

    def residuals(x):
        Rm, _ = cv2.Rodrigues(x[:3])
        out = []
        for obj, img, K, W in observations:
            p = (W[:, :3] @ (Rm @ obj.T + x[3:].reshape(3, 1)) + W[:, 3:4])
            uv = (K @ p)[:2] / p[2]
            out.append((uv.T - img).ravel())
        return np.concatenate(out)

    r0, _ = cv2.Rodrigues(R0)
    x0 = np.concatenate([r0.ravel(), np.asarray(t0, float)])
    sol = least_squares(residuals, x0, loss="huber", f_scale=1.0, x_scale="jac")
    Rm, _ = cv2.Rodrigues(sol.x[:3])
    res = residuals(sol.x).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return Rm, sol.x[3:], rms


def combine(views, observations=None):
    if len(views) < MIN_USED:
        return None, CAUSES["no_codes"]
    P = np.stack(views)
    middle = np.median(P, axis=0)
    dev = np.max(np.linalg.norm(P - middle, axis=2), axis=1)
    keep = dev <= OUTLIER_M
    if keep.sum() < MIN_USED:
        return None, CAUSES["disagree"].format(mm=float(np.median(dev)) * 1000)
    mean = P[keep].mean(axis=0)
    spread = float(np.sqrt(np.mean(np.sum((P[keep] - mean) ** 2, axis=2)))) * 1000.0
    if spread > MAX_SPREAD_MM:
        return None, CAUSES["disagree"].format(mm=spread)
    fitted, Rm, rms = fit_rectangle(mean)
    picture_rms = -1.0
    if observations is not None:
        kept = [o for o, k in zip(observations, keep) if k]
        Rm, t, picture_rms = refine(kept, Rm, fitted[0])
        if picture_rms > MAX_FIT_PX:
            return None, CAUSES["bad_fit"]
        fitted = (Rm @ CORNERS_BOARD.T).T + t
        rms = float(np.sqrt(np.mean(np.sum((fitted - mean) ** 2, axis=1))))
    tilt = math.degrees(math.acos(float(np.clip(np.dot(Rm[:, 2], [0.0, -1.0, 0.0]), -1.0, 1.0))))
    return {"corners": fitted, "board_origin": fitted[0], "board_R": Rm.T, "fit_rms_mm": rms * 1000.0, "spread_mm": spread,
            "picture_rms_px": picture_rms, "used": int(keep.sum()), "left_out": int((~keep).sum()), "tilt_deg": tilt}, ""


def corners_differ_mm(a, b):
    d = np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=1) * 1000.0
    out = {str(i): round(float(v), 1) for i, v in enumerate(d)}
    out["max"] = round(float(d.max()), 1)
    return out


# the reader's pictures

class Pictures:
    """The headset camera reader's shared memory"""

    def __init__(self, name=None):
        self.name = name or R.NAME
        self.mm = None
        self.last = None

    def open(self):
        if self.mm is not None:
            return True
        try:
            head = mmap.mmap(-1, R.HEADER, tagname=self.name)
        except OSError:
            return False
        magic, version = struct.unpack_from("<4sI", head, 0)
        w, h = struct.unpack_from("<II", head, 16)
        if magic != b"ITEC" or version != R.VERSION or w == 0:
            head.close()
            return False
        head.close()
        self.w, self.h = w, h
        self.frame = w * h * 3 // 2
        try:
            self.mm = mmap.mmap(-1, R.HEADER + R.SLOTS * self.frame, tagname=self.name)
        except OSError:
            return False
        return True

    def alive(self):
        return self.mm is not None and time.time() - struct.unpack_from("<d", self.mm, 40)[0] < 3.0

    def state(self):
        if self.mm is None:
            return -1, ""
        s = struct.unpack_from("<I", self.mm, 12)[0]
        msg = self.mm[88:344].split(b"\0")[0].decode("utf-8", "replace")
        return s, msg

    def newest(self):
        """The newest picture not yet taken, or None"""
        published, = struct.unpack_from("<Q", self.mm, 32)
        k, = struct.unpack_from("<i", self.mm, 28)
        if published == self.last or k < 0:
            return None
        self.last = published
        base = R.SLOT_HEAD + R.SLOT_STRIDE * k
        seq, taken = struct.unpack_from("<Qd", self.mm, base)
        steam_valid, = struct.unpack_from("<I", self.mm, base + 28)
        exp_valid, = struct.unpack_from("<I", self.mm, base + 80)
        if exp_valid:
            head = np.array(struct.unpack_from("<12f", self.mm, base + 84)).reshape(3, 4)
        elif steam_valid:
            head = np.array(struct.unpack_from("<12f", self.mm, base + 32)).reshape(3, 4)
        else:
            return None
        y = np.frombuffer(self.mm, np.uint8, self.w * self.h, R.HEADER + k * self.frame).reshape(self.h, self.w).copy()
        hh = self.h // 2
        focal = struct.unpack_from("<4f", self.mm, 48)
        centre = struct.unpack_from("<4f", self.mm, 64)
        cams = [np.array(struct.unpack_from("<12f", self.mm, 352 + 48 * c)).reshape(3, 4) for c in (0, 1)]
        return {"seq": seq, "taken": taken, "head": head, "at_exposure": bool(exp_valid), "gray": [y[:hh], y[hh:]],
                "K": [lens(focal[0:2], centre[0:2]), lens(focal[2:4], centre[2:4])], "cam_to_head": cams}

    def close(self):
        if self.mm is not None:
            try:
                self.mm.close()
            except (BufferError, ValueError):
                pass
            self.mm = None


def turn_deg_s(prev, now):
    """How fast the head turned between two pictures"""
    if prev is None:
        return 0.0
    dt = now["taken"] - prev["taken"]
    if dt <= 1e-3:
        return 0.0
    return math.degrees(R.angle_between(prev["head"][:, :3], now["head"][:, :3])) / dt


def spread_so_far(views):
    """How far the views' corners lie from their middle so far, or None with too few"""
    if len(views) < MIN_USED:
        return None
    P = np.stack(views)
    middle = np.median(P, axis=0)
    keep = np.max(np.linalg.norm(P - middle, axis=2), axis=1) <= OUTLIER_M
    if keep.sum() < MIN_USED:
        return None
    mean = P[keep].mean(axis=0)
    return round(float(np.sqrt(np.mean(np.sum((P[keep] - mean) ** 2, axis=2)))) * 1000.0, 1)


def look(pictures, seconds, say=print, wait_s=12.0, finder=None, progress=None, feed=None, keep=None):
    """Looks at the board for `seconds` of pictures"""
    finder = finder or Finder()
    views, observations, cams_used = [], [], set()
    counts = {"pictures": 0, "seen": 0, "blurred": 0, "turning": 0, "bad_fit": 0, "codes_max": 0, "corners_max": 0,
              "code_px": 0.0, "moving_pictures": 0, "cause": ""}
    kept_at = 0.0
    started, first, prev, told, ticked = time.time(), None, None, 0.0, 0.0
    say("Look at the board and keep your head still.")
    while True:
        now = time.time()
        if first is None and now - started > wait_s:
            s, msg = pictures.state()
            counts["cause"] = "no_pictures"
            if s == R.WAITING or s == -1 or not msg:
                return None, CAUSES["no_pictures"], counts
            return None, msg, counts
        if first is not None and (now - first >= seconds or (len(views) >= NEEDED and now - first >= 1.0)):
            break
        if not starter_alive():
            return None, "Stopped.", counts
        f = pictures.newest() if pictures.open() else None
        if f is None:
            time.sleep(0.003)
            continue
        first = first or now
        counts["pictures"] += 1
        turning = turn_deg_s(prev, f)
        prev = f
        if turning > MAX_TURN_DEG_S:
            counts["moving_pictures"] += 1
        found = [None, None]
        for c in (0, 1):
            r = finder.find(f["gray"][c], f["K"][c])
            found[c] = r
            if r["codes"] > counts["codes_max"]:
                counts["codes_max"], counts["code_px"] = r["codes"], r["code_px"]
            counts["corners_max"] = max(counts["corners_max"], r["corners"])
            if "R" not in r:
                continue
            counts["seen"] += 1
            if turning > MAX_TURN_DEG_S:
                counts["turning"] += 1
                continue
            if r["sharp"] < MIN_SHARP:
                counts["blurred"] += 1
                continue
            if r["rms"] > MAX_RMS_PX:
                counts["bad_fit"] += 1
                continue
            corners, _ = to_standing(r["R"], r["t"], f["cam_to_head"][c], f["head"])
            views.append(corners)
            observations.append((r["obj"], r["img"], f["K"][c], world_to_camera(f["cam_to_head"][c], f["head"])))
            cams_used.add(c)
        if feed is not None:
            feed.show(f, found, "looking", f"{len(views)} good views so far")
        if keep is not None and (now - kept_at >= 0.6 or (found[0] and found[0]["codes"]) or (found[1] and found[1]["codes"])) and len(keep) < 8:
            kept_at = now
            keep.append((f, found))
        if progress is not None and now - ticked >= 0.33:
            ticked = now
            progress({"pictures": counts["pictures"], "used": len(views), "needed": NEEDED, "spread_mm": spread_so_far(views)})
        if now - told >= 1.0:
            told = now
            say(f"Seeing the board: {len(views)} good views so far.")
    counts["views"] = len(views)
    counts["cameras_used"] = sorted(cams_used)
    result, message = combine(views, observations)
    if result is None:
        if len(views) < MIN_USED:
            counts["cause"], message = diagnose(counts, len(views))
        else:
            counts["cause"] = "bad_fit" if message == CAUSES["bad_fit"] else "disagree"
    return result, message, counts


# the skeleton service

def get_json(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url, body, timeout=10.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def touched_corners(service):
    """The corner touch the service holds, or None"""
    try:
        board = (get_json(service + "/board_steamvr") or {}).get("board") or None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if not board or board.get("by") == "look":
        return None
    c = board.get("corners")
    if isinstance(c, dict):
        if not all(str(i) in c for i in range(4)):
            return None
        c = [c[str(i)] for i in range(4)]
    if not isinstance(c, list) or len(c) != 4:
        return None
    return np.array(c, float)


def keep_pictures(kept, counts, out, failed):
    import shutil
    if not kept:
        return None
    folder = os.path.join(DEBUG, "last")
    try:
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)
        entries = []
        for i, (f, found) in enumerate(kept):
            names = []
            for c in (0, 1):
                name = f"pic{i:02d}_cam{c}.png"
                cv2.imwrite(os.path.join(folder, name), f["gray"][c])
                names.append(name)
            entries.append({"files": names, "head": np.round(f["head"], 6).tolist(), "K": [np.round(k, 4).tolist() for k in f["K"]],
                            "cam_to_head": [np.round(m, 6).tolist() for m in f["cam_to_head"]],
                            "found": [None if r is None else {k: r[k] for k in ("codes", "corners", "code_px")} for r in found]})
        with open(os.path.join(folder, "look.json"), "w", encoding="utf-8") as fh:
            json.dump({"result": out, "counts": {k: v for k, v in counts.items() if not isinstance(v, set)}, "pictures": entries}, fh, indent=1)
        if failed:
            dated = os.path.join(DEBUG, time.strftime("%Y-%m-%d_%H%M%S"))
            shutil.copytree(folder, dated)
            old = sorted(d for d in os.listdir(DEBUG) if d != "last")
            for d in old[:-10]:
                shutil.rmtree(os.path.join(DEBUG, d), ignore_errors=True)
        return folder
    except OSError:
        return None


def preview(args, say=print):
    pictures = Pictures(args.memory)
    feed = Feed(args.port)
    if feed.server is None:
        say(f"The view is served by another look already (port {args.port}).")
        return 0
    reader = None
    finder = Finder()
    try:
        if args.memory is None and not (pictures.open() and pictures.alive()):
            pictures.close()
            reader = start_reader()
        say("Showing what the headset's cameras see.")
        last_picture = time.time()
        while R.alive(args.parent) and starter_alive():
            f = pictures.newest() if pictures.open() else None
            if f is None:
                if time.time() - last_picture > 3.0:
                    s, msg = pictures.state()
                    feed.say("waiting", msg or "The headset's cameras send no pictures: wear the headset.")
                time.sleep(0.02)
                continue
            last_picture = time.time()
            found = [finder.find(f["gray"][c], f["K"][c]) for c in (0, 1)]
            best = max(found, key=lambda r: r["corners"])
            message = (f"{best['corners']} of 24 corners" if best["corners"] else
                       ("Codes seen but too small: come closer, about 1 m" if best["codes"] else "Board not seen yet"))
            feed.show(f, found, "preview", message)
            time.sleep(0.05)
        return 0
    finally:
        feed.close()
        pictures.close()
        if reader is not None and reader.poll() is None:
            reader.terminate()


def start_reader():
    """The camera reader, as a child of this process"""
    script = os.path.join(HERE, "headset_camera_reader.py")
    return subprocess.Popen([sys.executable, script, "--parent", str(os.getpid())], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def run(args, say=print, progress=None):
    pictures = Pictures(args.memory)
    reader = None
    feed = Feed(getattr(args, "port", 0))
    kept = []
    counts = {}
    out = {"ok": False, "message": "", "corners": None, "posted": False, "service": None, "touch_differs_mm": None,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if args.memory is None and not (pictures.open() and pictures.alive()):
            pictures.close()
            say("Starting the headset's cameras...")
            reader = start_reader()
        result, message, counts = look(pictures, args.seconds, say, progress=progress, feed=feed, keep=kept)
        out.update({k: counts.get(k) for k in ("pictures", "views", "cameras_used")})
        out["read"] = {"codes_max": counts.get("codes_max", 0), "corners_max": counts.get("corners_max", 0), "code_px": counts.get("code_px", 0.0)}
        out["reason"] = counts.get("cause", "")
        out["left_out"] = {k: counts.get(k, 0) for k in ("blurred", "turning", "bad_fit")}
        if result is None:
            out["message"] = message
            return out
        out.update({"corners": np.round(result["corners"], 5).tolist(), "board_origin": np.round(result["board_origin"], 5).tolist(),
                    "board_R": np.round(result["board_R"], 6).tolist(), "fit_rms_mm": round(result["fit_rms_mm"], 2),
                    "spread_mm": round(result["spread_mm"], 2), "picture_rms_px": round(result["picture_rms_px"], 3),
                    "used": result["used"], "tilt_deg": round(result["tilt_deg"], 1)})
        touch = touched_corners(args.service)
        if touch is not None:
            out["touch_differs_mm"] = corners_differ_mm(result["corners"], touch)
        line = f"Board placed from {result['used']} views (within {result['spread_mm']:.0f} mm of each other)"
        if out["touch_differs_mm"]:
            line += f"; {out['touch_differs_mm']['max']:.0f} mm from the corner touch at most"
        if args.no_post:
            out["ok"] = True
            out["message"] = line + "."
            return out
        say("Placing the board...")
        body = {"corners": out["corners"], "board_origin": out["board_origin"], "board_R": out["board_R"],
                "fit_rms_m": round(result["fit_rms_mm"] / 1000.0, 5), "spread_m": round(result["spread_mm"] / 1000.0, 5),
                "views": result["used"], "by": "look", "time": out["time"]}
        try:
            answer = post_json(args.service + "/board_steamvr", body)
        except (urllib.error.URLError, OSError, ValueError) as e:
            out["reason"] = "service"
            out["message"] = line + f", but the skeleton service did not answer ({e}): check that it runs, then look again."
            return out
        out["posted"] = True
        out["service"] = answer
        out["ok"] = bool(answer.get("ok"))
        if not out["ok"]:
            out["reason"] = "service"
        out["message"] = line + ". " + (answer.get("message") or "")
        return out
    finally:
        feed.say("done", out.get("message", ""))
        feed.close()
        pictures.close()
        if reader is not None and reader.poll() is None:
            reader.terminate()
        if getattr(args, "keep", False):
            out["pictures_kept"] = keep_pictures(kept, counts, out, not out.get("ok"))
        try:
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            with open(OUT, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
        except OSError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="Place the board in SteamVR's room by looking at it with the headset")
    ap.add_argument("--seconds", type=float, default=3.0, help="how long to look (seconds of pictures)")
    ap.add_argument("--no-post", action="store_true", help="find the board but do not send it to the skeleton service")
    ap.add_argument("--service", default=SERVICE, help="the skeleton service")
    ap.add_argument("--memory", default=None, help="the camera reader's shared memory (tests)")
    ap.add_argument("--port", type=int, default=PORT, help="where the view is served for the tablet (0: not served)")
    ap.add_argument("--preview", action="store_true", help="only show what the cameras see, until stopped")
    ap.add_argument("--parent", type=int, default=0, help="with --preview: end when this process ends")
    ap.add_argument("--no-keep", dest="keep", action="store_false", help="keep no pictures of the look")
    args = ap.parse_args(argv)
    if args.preview:
        return preview(args, lambda line: print(line, flush=True))
    try:
        out = run(args, lambda line: print(line, flush=True),
                  lambda p: print("PROGRESS " + json.dumps(p), flush=True))
    except Exception as e:
        out = {"ok": False, "message": f"The board could not be placed: {e}", "corners": None, "posted": False,
               "service": None, "touch_differs_mm": None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(out["message"], flush=True)
    print("RESULT " + json.dumps(out), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
