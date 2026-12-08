"""Tests of "Look at the board" without the headset"""

import http.server
import json
import math
import os
import sys
import threading
import time
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_look as B  # noqa: E402
import headset_camera_reader as R  # noqa: E402

S = 2000.0                                          # board picture
BOARD_IMG = B.make_board().generateImage((int(round(5 * B.SQUARE_M * S)), int(round(7 * B.SQUARE_M * S))), marginSize=0)

# The board on the floor
BOARD_ORIGIN = np.array([-0.274, 0.0, -1.6])
BOARD_AXES = np.column_stack([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
TRUE_CORNERS = np.array([BOARD_ORIGIN + BOARD_AXES @ c for c in B.CORNERS_BOARD])


def head_pose(yaw_deg=0.0, x=0.0):
    """The head 1.6 m up, 0.6 m back from the board's middle, looking down at it"""
    centre = BOARD_ORIGIN + BOARD_AXES @ np.array([0.27425, 0.38395, 0.0])
    eye = np.array([x, 1.6, centre[2] + 0.62])
    ahead = (centre - eye) / np.linalg.norm(centre - eye)
    yaw = math.radians(yaw_deg)
    Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    ahead = Ry @ ahead
    z = -ahead
    xaxis = np.cross([0.0, 1.0, 0.0], z)
    xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(z, xaxis)
    m = np.zeros((3, 4))
    m[:, :3] = np.column_stack([xaxis, yaxis, z])
    m[:, 3] = eye
    return m


def board_in_camera(head, k):
    """The board's pose in camera k"""
    M = B.m44(head) @ B.m44(R.VIVE_PRO_CAM_TO_HEAD[k])
    inv = np.linalg.inv(M)
    R_bc = B.FLIP @ inv[:3, :3] @ BOARD_AXES
    t_bc = B.FLIP @ (inv[:3, :3] @ BOARD_ORIGIN + inv[:3, 3])
    return R_bc, t_bc


def picture(head, k):
    """Camera k's picture of the board"""
    (f, c) = R.VIVE_PRO_LENS[k]
    K = B.lens(f, c)
    R_bc, t_bc = board_in_camera(head, k)
    H = K @ np.column_stack([R_bc[:, 0], R_bc[:, 1], t_bc]) @ np.diag([1.0 / S, 1.0 / S, 1.0])
    return cv2.warpPerspective(BOARD_IMG, H, (1224, 920), flags=cv2.INTER_AREA, borderValue=150)


class GeometryTests(unittest.TestCase):
    def test_board_found_where_it_lies(self):
        finder = B.Finder()
        head = head_pose()
        for k in (0, 1):
            (f, c) = R.VIVE_PRO_LENS[k]
            r = finder.find(picture(head, k), B.lens(f, c))
            self.assertIsNotNone(r, f"camera {k} sees the board")
            self.assertGreaterEqual(r["n"], 12)
            self.assertLess(r["rms"], 1.0)
            self.assertGreater(r["sharp"], B.MIN_SHARP)
            corners, axes = B.to_standing(r["R"], r["t"], R.VIVE_PRO_CAM_TO_HEAD[k], head)
            err = np.linalg.norm(corners - TRUE_CORNERS, axis=1).max() * 1000
            self.assertLess(err, 25.0, f"camera {k}: one view's corners within {err:.1f} mm")
            self.assertLess(math.degrees(math.acos(min(1.0, axes[:, 2] @ np.array([0.0, -1.0, 0.0])))), 1.0, "z into the floor")

    def test_views_combined(self):
        rng = np.random.default_rng(3)
        views = [TRUE_CORNERS + rng.normal(0, 0.002, (4, 3)) for _ in range(20)]
        views += [TRUE_CORNERS + np.array([0.08, 0.0, 0.0]), TRUE_CORNERS + np.array([0.0, 0.1, 0.05])]   # two strays
        res, msg = B.combine(views)
        self.assertIsNotNone(res, msg)
        self.assertEqual(res["used"], 20)
        self.assertEqual(res["left_out"], 2)
        self.assertLess(np.linalg.norm(res["corners"] - TRUE_CORNERS, axis=1).max(), 0.003)
        self.assertLess(res["spread_mm"], 5.0)
        self.assertLess(res["tilt_deg"], 1.0)
        np.testing.assert_allclose(res["board_R"][0], [1.0, 0.0, 0.0], atol=0.01)       # rows
        res, msg = B.combine(views[:3])
        self.assertIsNone(res)
        self.assertIn("crouch beside the board", msg)
        scattered = [TRUE_CORNERS + rng.normal(0, 0.025, (4, 3)) for _ in range(20)]
        res, msg = B.combine(scattered)
        self.assertIsNone(res)
        self.assertIn("hold your head still", msg)

    def test_rectangle_fit(self):
        bent = TRUE_CORNERS.copy()
        bent[2] += [0.004, 0.0, 0.0]
        fitted, Rm, rms = B.fit_rectangle(bent)
        self.assertLess(rms, 0.003)
        self.assertAlmostEqual(np.linalg.norm(fitted[1] - fitted[0]), 0.5485, places=5)
        self.assertAlmostEqual(np.linalg.norm(fitted[3] - fitted[0]), 0.7679, places=5)


def soft(img):
    """A picture as soft as the headset's cameras give it"""
    small = cv2.resize(img, (612, 460), interpolation=cv2.INTER_AREA)
    up = cv2.GaussianBlur(cv2.resize(small, (1224, 920), interpolation=cv2.INTER_LINEAR), (0, 0), 1.2)
    return np.clip(up + np.random.default_rng(1).normal(0, 4, up.shape), 0, 255).astype(np.uint8)


def head_at(distance, down_deg=60.0):
    """The head looking down at the board's middle from this far along the line of sight"""
    centre = BOARD_ORIGIN + BOARD_AXES @ np.array([0.27425, 0.38395, 0.0])
    a = math.radians(down_deg)
    eye = centre + np.array([0.0, distance * math.sin(a), distance * math.cos(a)])
    z = (eye - centre) / distance
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    m = np.zeros((3, 4))
    m[:, :3] = np.column_stack([x, np.cross(z, x), z])
    m[:, 3] = eye
    return m


REAL = os.path.join(HERE, "..", "..", "05_Data", "HeadsetCamera", "captures", "2026-11-25_172016")


class SoftPictureTests(unittest.TestCase):
    """The headset's cameras are soft"""

    def test_board_placed_from_a_soft_picture_at_1_m(self):
        finder = B.Finder()
        head = head_at(1.0)
        (f, c) = R.VIVE_PRO_LENS[1]
        r = finder.find(soft(picture(head, 1)), B.lens(f, c))
        self.assertIn("R", r, f"placed at 1 m: {r['corners']} corners, {r['codes']} codes")
        corners, _ = B.to_standing(r["R"], r["t"], R.VIVE_PRO_CAM_TO_HEAD[1], head)
        self.assertLess(np.linalg.norm(corners - TRUE_CORNERS, axis=1).max(), 0.03, "one soft view within 3 cm")

    def test_too_far_is_said(self):
        finder = B.Finder()
        (f, c) = R.VIVE_PRO_LENS[1]
        r = finder.find(soft(picture(head_at(1.8), 1)), B.lens(f, c))
        self.assertNotIn("R", r, "from 1.8 m the soft cameras do not place it")
        res, msg = B.combine([])
        self.assertIsNone(res)
        self.assertIn("crouch beside the board", B.TOO_FAR)

    @unittest.skipUnless(os.path.isdir(REAL), "the real pictures of 2026-11-25 17:20 are not here")
    def test_real_picture_without_the_board(self):
        """A real picture of the headset's cameras"""
        finder = B.Finder()
        meta = json.load(open(os.path.join(REAL, "frames.json"), encoding="utf-8"))
        for entry in meta["frames"][1:3]:
            for c in (0, 1):
                gray = cv2.imread(os.path.join(REAL, entry["files"][c]), cv2.IMREAD_GRAYSCALE)
                self.assertEqual(gray.shape, (920, 1224))
                r = finder.find(gray, np.array(entry["K"][c]))
                self.assertNotIn("R", r)
                self.assertEqual(r["corners"], 0)


class FeedTests(unittest.TestCase):
    def test_view_served_with_what_was_read(self):
        import socket
        import urllib.request
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        feed = B.Feed(port)
        try:
            head = head_pose()
            frame = {"gray": [picture(head, 0), picture(head, 1)],
                     "K": [B.lens(*R.VIVE_PRO_LENS[0]), B.lens(*R.VIVE_PRO_LENS[1])]}
            finder = B.Finder()
            found = [finder.find(frame["gray"][c], frame["K"][c]) for c in (0, 1)]
            feed.show(frame, found, "looking", "3 good views so far")
            jpg = urllib.request.urlopen(f"http://127.0.0.1:{port}/view.jpg", timeout=3).read()
            pic = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(pic.shape[:2], (460, 1224), "both cameras side by side")
            info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/view.json", timeout=3).read())
            self.assertEqual(info["corners"], [found[0]["corners"], found[1]["corners"]])
            self.assertGreater(min(info["codes"]), 5)
            self.assertEqual(info["state"], "looking")
            other = B.Feed(port)
            self.assertIsNone(other.server)
        finally:
            feed.close()

    def test_pictures_kept_for_later(self):
        import tempfile
        saved = B.DEBUG
        B.DEBUG = tempfile.mkdtemp()
        try:
            head = head_pose()
            frame = {"gray": [picture(head, 0), picture(head, 1)], "head": head,
                     "K": [B.lens(*R.VIVE_PRO_LENS[0]), B.lens(*R.VIVE_PRO_LENS[1])], "cam_to_head": [np.array(m) for m in R.VIVE_PRO_CAM_TO_HEAD]}
            finder = B.Finder()
            found = [finder.find(frame["gray"][c], frame["K"][c]) for c in (0, 1)]
            folder = B.keep_pictures([(frame, found)], {"pictures": 1, "codes_max": 9}, {"ok": False, "message": "test"}, True)
            self.assertTrue(os.path.isfile(os.path.join(folder, "pic00_cam1.png")))
            look = json.load(open(os.path.join(folder, "look.json"), encoding="utf-8"))
            self.assertEqual(look["pictures"][0]["found"][1]["corners"], found[1]["corners"])
            self.assertEqual(len([d for d in os.listdir(B.DEBUG) if d != "last"]), 1, "a failed look kept with its date")
        finally:
            import shutil
            shutil.rmtree(B.DEBUG, ignore_errors=True)
            B.DEBUG = saved


class FakePictures:
    """Pictures handed over in turn as the reader's would be, each with its head pose"""

    def __init__(self, frames, state=(R.RUNNING, ""), jitter=None):
        self.frames, self.i, self.st, self.jitter = frames, 0, state, jitter

    def open(self):
        return True

    def alive(self):
        return True

    def state(self):
        return self.st

    def newest(self):
        if not self.frames:
            return None
        f = dict(self.frames[self.i % len(self.frames)])
        self.i += 1
        f["taken"] = time.time()
        if self.jitter is not None:
            f["head"] = self.jitter(f["head"])
        return f

    def close(self):
        pass


def frame(head, soften=False, pitch_deg=0.0, published=None):
    """One picture of both cameras from a head, and the head pose handed with it"""
    if pitch_deg:
        b = math.radians(pitch_deg)
        Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        head = head.copy()
        head[:, :3] = head[:, :3] @ Rx
    gray = [picture(head, 0), picture(head, 1)]
    if soften:
        gray = [soft(g) for g in gray]
    return {"seq": 0, "head": published if published is not None else head, "at_exposure": True, "gray": gray,
            "K": [B.lens(*R.VIVE_PRO_LENS[0]), B.lens(*R.VIVE_PRO_LENS[1])],
            "cam_to_head": [np.array(m) for m in R.VIVE_PRO_CAM_TO_HEAD]}


def turned(head, yaw_deg):
    a = math.radians(yaw_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    out = head.copy()
    out[:, :3] = Ry @ head[:, :3]
    return out


class CauseTests(unittest.TestCase):
    """Tests each way a look can fail names its cause and plain fix"""

    def look(self, frames, seconds=0.8, state=(R.RUNNING, ""), wait_s=12.0, jitter=None):
        return B.look(FakePictures(frames, state, jitter), seconds, lambda _: None, wait_s=wait_s)

    def test_no_pictures(self):
        res, msg, counts = self.look([], state=(R.WAITING, "The cameras send nothing."), wait_s=0.3)
        self.assertIsNone(res)
        self.assertEqual(counts["cause"], "no_pictures")
        self.assertIn("put the headset on", msg)

    def test_no_codes_seen(self):
        res, msg, counts = self.look([frame(head_at(1.8), soften=True)])
        self.assertEqual(counts["cause"], "no_codes")
        self.assertEqual(msg, B.CAUSES["no_codes"])
        self.assertGreater(counts["pictures"], 0)

    def test_codes_too_small(self):
        res, msg, counts = self.look([frame(head_at(1.25), soften=True)])
        self.assertEqual(counts["cause"], "too_small", msg)
        self.assertIn("too small", msg)
        self.assertIn("come closer", msg)

    def test_only_part_of_the_board(self):
        res, msg, counts = self.look([frame(head_at(0.9), pitch_deg=66.0)])
        self.assertEqual(counts["cause"], "partial", msg)
        self.assertIn("Only part of the board is in view", msg)

    def test_head_moving(self):
        base = head_pose()
        frames = [frame(turned(base, 3.0)), frame(turned(base, -3.0))]       # 6 degrees between pictures
        res, msg, counts = self.look(frames)
        self.assertEqual(counts["cause"], "moving", msg)
        self.assertEqual(msg, B.CAUSES["moving"])
        self.assertGreater(counts["turning"], 0)

    def test_views_disagree(self):
        rng = np.random.default_rng(5)

        def off(head):
            moved = head.copy()
            moved[:, 3] += rng.normal(0, 0.04, 3)                             # each pose handed over some 4 cm off
            return moved

        res, msg, counts = self.look([frame(head_pose())], seconds=1.2, jitter=off)
        self.assertIsNone(res)
        self.assertEqual(counts["cause"], "disagree", msg)
        self.assertIn("disagree", msg)
        self.assertIn("hold your head still", msg)

    def test_every_cause_has_its_words(self):
        for cause in ("no_pictures", "no_codes", "too_small", "partial", "moving", "disagree", "bad_fit"):
            self.assertIn(cause, B.CAUSES)
        self.assertEqual(B.diagnose({"pictures": 0}, 0)[0], "no_pictures")
        self.assertEqual(B.diagnose({"pictures": 10, "codes_max": 0, "moving_pictures": 8}, 0)[0], "moving")


class Service(http.server.BaseHTTPRequestHandler):
    """A stand-in skeleton service"""
    posted = []
    touch = (TRUE_CORNERS + np.array([0.01, 0.0, 0.0])).tolist()

    def log_message(self, *a):
        pass

    def _answer(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._answer({"placed_by": "board", "board": {"corners": Service.touch, "tip_residual_m": 0.0015}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        Service.posted.append(json.loads(self.rfile.read(n)))
        self._answer({"ok": True, "pending": False, "placed_by": "board", "rms_m": 0.002, "message": "Placed from the board."})


class LookTests(unittest.TestCase):
    def test_look_through_the_reader_to_the_service(self):
        name = "ITE_HeadsetCamera2_test_%d" % os.getpid()
        saved_name = R.NAME
        R.NAME = name
        try:
            shared = R.Shared(1224, 1840)
        finally:
            R.NAME = saved_name
        shared.lens([273.42, 273.313, 273.248, 273.42], [613.699, 460.327, 613.397, 461.003])
        shared.cameras(R.VIVE_PRO_CAM_TO_HEAD, False)
        shared.state(R.RUNNING, "")
        shared.beat(30.0)
        pics = []
        for i in range(12):
            head = head_pose(yaw_deg=2.0 * math.sin(i / 12 * 2 * math.pi), x=0.01 * i)
            gray = np.vstack([picture(head, 0), picture(head, 1)])
            pics.append((cv2.cvtColor(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGBA), cv2.COLOR_RGBA2YUV_I420), head))
        stop = threading.Event()

        def publish():
            seq = 0
            while not stop.is_set():
                i420, head = pics[seq % len(pics)]
                np.copyto(shared.next_frame(), i420)
                seq += 1
                m = list(head.reshape(12))
                shared.publish(seq, time.time(), 0, -1.0, True, m, True, m)
                shared.beat(30.0)
                time.sleep(1 / 30)

        server = http.server.HTTPServer(("127.0.0.1", 0), Service)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        writer = threading.Thread(target=publish, daemon=True)
        writer.start()
        lines, ticks = [], []
        try:
            args = type("A", (), {"seconds": 1.5, "no_post": False, "service": f"http://127.0.0.1:{server.server_port}", "memory": name})()
            out = B.run(args, lines.append, ticks.append)
        finally:
            stop.set()
            writer.join(2)
            server.shutdown()
            shared.close()
        self.assertTrue(out["ok"], out["message"])
        self.assertTrue(out["posted"])
        self.assertEqual(out["cameras_used"], [0, 1], "both cameras used")
        err = np.linalg.norm(np.array(out["corners"]) - TRUE_CORNERS, axis=1).max() * 1000
        self.assertLess(err, 7.0, f"corners within {err:.1f} mm (one pose fitted to every view)")
        self.assertLess(out["spread_mm"], B.MAX_SPREAD_MM)
        self.assertLess(out["picture_rms_px"], 1.0)
        body = Service.posted[-1]
        self.assertEqual(body["by"], "look")
        self.assertEqual(len(body["corners"]), 4)
        self.assertEqual(len(body["board_R"]), 3)
        self.assertAlmostEqual(out["touch_differs_mm"]["max"], 10.0, delta=5.0)
        self.assertTrue(any(line.startswith("Look at the board") for line in lines))
        self.assertIn("Placed from the board.", out["message"])
        self.assertGreaterEqual(len(ticks), 3)
        self.assertEqual(set(ticks[-1]), {"pictures", "used", "needed", "spread_mm"})
        self.assertEqual(ticks[-1]["needed"], B.NEEDED)
        self.assertGreater(ticks[-1]["used"], ticks[0]["used"])
        self.assertIsNotNone(ticks[-1]["spread_mm"])

    def test_no_pictures_says_wear_the_headset(self):
        name = "ITE_HeadsetCamera2_empty_%d" % os.getpid()
        saved_name = R.NAME
        R.NAME = name
        try:
            shared = R.Shared(612, 920)
        finally:
            R.NAME = saved_name
        shared.state(R.WAITING, "The cameras send nothing: they start when the headset is worn.")
        shared.beat()
        try:
            pictures = B.Pictures(name)
            res, msg, counts = B.look(pictures, 1.0, lambda _: None, wait_s=1.0)
            pictures.close()
        finally:
            shared.close()
        self.assertIsNone(res)
        self.assertEqual(msg, B.CAUSES["no_pictures"])
        self.assertEqual(counts["cause"], "no_pictures")


if __name__ == "__main__":
    unittest.main()


class CommandLineTests(unittest.TestCase):
    def test_result_is_always_the_last_line(self):
        """Run as the tablet runs it, against a shared memory nobody writes"""
        import subprocess
        p = subprocess.run([sys.executable, "-u", os.path.join(HERE, "board_look.py"), "--seconds", "1", "--no-post",
                            "--no-keep", "--port", "0", "--memory", "ITE_HeadsetCamera2_nobody_%d" % os.getpid()],
                           capture_output=True, text=True, timeout=60)
        lines = [line for line in p.stdout.splitlines() if line.strip()]
        self.assertTrue(lines[-1].startswith("RESULT "), lines[-3:])
        out = json.loads(lines[-1][len("RESULT "):])
        self.assertFalse(out["ok"])
        self.assertTrue(out["message"])
        self.assertEqual(p.returncode, 1)
