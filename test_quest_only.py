"""Tests the Quest-only link pieces on made-up pictures drawn as Meta's camera model would see them"""
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quest_anchors as QA  # noqa: E402
import quest_board_read as QB  # noqa: E402
import quest_link_fit as LF  # noqa: E402
import test_quest_link as TL  # noqa: E402  (the chair spot, the board drawing)
import test_quest_marker_check as D  # noqa: E402  (Meta's camera model)

Q = QB.Q
F = Q.FLIP_Z


def room_from_board():
    """A known room frame"""
    a = math.radians(37.0)
    x = np.array([math.cos(a), 0.0, math.sin(a)])
    z = np.array([0.0, -1.0, 0.0])
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    return R, np.array([1.2, 0.0, -0.8])


def placement_with(R, t):
    return {"board": {"board_in_steamvr": {"R": R.tolist(), "t": t.tolist()}, "touched": "2026-12-01 00:59:41", "by": "wands"}}


def draw_anchor(img, name, Ru, pos, centre_u, ex_u, ey_u):
    """Draws an anchor board's grid where Meta's camera model would see it"""
    S = QA.SIDE_M
    ex, ey = np.asarray(ex_u, float), np.asarray(ey_u, float)
    O = np.asarray(centre_u, float) - S / 2 * (ex + ey)
    art = QA.grid_image(name, 1400)                                 # printed white on black
    pad = int(round(QA.FIELD_MM / 1000.0 / S * 1400))
    art = cv2.copyMakeBorder(art, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    art = cv2.copyMakeBorder(art, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)           # the paper beyond
    pad += 40
    n = art.shape[0]
    k = S / 1400.0
    corners = [O - pad * k * (ex + ey), O + (S + pad * k) * ex - pad * k * ey,
               O + (S + pad * k) * (ex + ey), O - pad * k * ex + (S + pad * k) * ey]
    src = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)
    dst = np.array([D.pixel(D.meta_viewport(Ru, pos, c)) for c in corners], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(art, Hm, (D.W, D.H), borderValue=0)
    mask = cv2.warpPerspective(np.full_like(art, 255), Hm, (D.W, D.H))
    img[mask > 0] = warped[mask > 0]
    xr, yr = F @ ex, F @ ey
    return np.stack([xr, yr, np.cross(xr, yr)], axis=1), F @ O


def frame(img, Ru, pos):
    return {"img": cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.6), cv2.COLOR_GRAY2BGR), "K": D.lens_like_unity(),
            "pos": np.asarray(pos, float).tolist(), "rot": D.quat_of(Ru)}


def turn_deg(Ra, Rb):
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1) / 2))))


class FloorBoardTests(unittest.TestCase):
    """Tests the press links the headset to the floor board alone, read back by the reader's parser"""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="quest_floor_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def press(self):
        folder = os.path.join(self.dir, "press")
        os.makedirs(folder)
        TL.write_press(folder, jitter_m=0.0005)
        r = QB.press(folder)
        self.assertTrue(r["ok"], r)
        return r

    def test_press_links_the_headset_to_the_board(self):
        r = LF.from_floor_board(self.press())
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["by"], r["to"]), ("board", "board"))
        self.assertIn("linked to the room", r["message"])
        R, t = np.array(r["R"]), np.array(r["t"])
        Qc = TL.true_corners_quest()
        self.assertLess(float(np.abs(Qc @ R.T + t - LF.BOARD).max()), 0.006)
        Rbq, obq = Q.board_frame(Qc)
        for p in (Qc.mean(axis=0) + np.array([0.0, 1.5, 0.0]), Qc[0] + np.array([2.0, 0.0, 1.0])):
            self.assertLess(float(np.linalg.norm(R @ p + t - Rbq.T @ (p - obq))), 0.006, p)

    def test_the_headset_reader_reads_it(self):
        sys.path.insert(0, os.path.join(HERE, "..", "InstantHMR_Test"))
        import tracked_devices as TD
        r = LF.from_floor_board(self.press())
        r["space"] = "20261202-030000-abc123/0"
        path = os.path.join(self.dir, "quest_to_board.json")
        LF.save(r, path, None, at="2026-12-02 03:00:00")
        with open(path, encoding="utf-8") as f:
            link = TD.parse_link(json.load(f))
        self.assertEqual((link["to"], link["by"], link["space"]), ("board", "board", "20261202-030000-abc123/0"))
        Qc = TL.true_corners_quest()
        got = Qc @ np.array(link["R_room"]).T + np.array(link["t_room"])
        self.assertLess(float(np.abs(got - LF.BOARD_IN_ROOM).max()), 0.006)

    def test_the_old_room_turns_into_the_board_room(self):
        Rb, tb = room_from_board()
        p = os.path.join(self.dir, "steamvr_placement.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(placement_with(Rb, tb), f)
        conv = LF.steamvr_to_board_room(p)
        R, t = np.array(conv["R"]), np.array(conv["t"])
        corners_old = LF.BOARD @ Rb.T + tb
        self.assertLess(float(np.abs(corners_old @ R.T + t - LF.BOARD_IN_ROOM).max()), 1e-5)
        self.assertEqual(conv["at"], "2026-12-01 00:59:41")


class AnchorReadTests(unittest.TestCase):
    def setUp(self):
        self.pos = np.array([0.0, 1.5, 0.0])

    def anchor_view(self, distance, name="B", tilt_deg=20.0):
        """An anchor on a wall straight ahead, turned tilt_deg about the vertical"""
        a = math.radians(tilt_deg)
        centre = np.array([0.1, 1.4, distance])
        ex = np.array([math.cos(a), 0.0, math.sin(a)])
        ey = np.array([0.0, -1.0, 0.0])
        Ru = D.look_at(self.pos, centre)
        img = np.full((D.H, D.W), 120, np.uint8)
        truth = draw_anchor(img, name, Ru, self.pos, centre, ex, ey)
        return frame(img, Ru, self.pos), truth

    def check(self, distance, name="B", metres=0.015, degrees=1.5):
        f, (Rt, tt) = self.anchor_view(distance, name)
        got = QB.look([f])
        self.assertIn(name, got["anchors"], got)
        a = got["anchors"][name]
        self.assertEqual(a["markers"], 4)
        self.assertLess(float(np.linalg.norm(np.array(a["t"]) - tt)), metres, (distance, a))
        self.assertLess(turn_deg(np.array(a["R"]), Rt), degrees, (distance, a))
        self.assertIsNone(got["board"])
        return a

    def test_anchor_placed_from_one_and_a_half_metres(self):
        self.check(1.5, "A", 0.01)

    def test_anchor_placed_within_the_link_distance(self):
        """Linking and learning use an anchor only within LINK_DISTANCE_M"""
        self.check(1.75, "B")

    def test_anchor_read_from_two_and_a_half_metres(self):
        """Read and named from 2.45 m, though too far to link from"""
        a = self.check(2.45, "C", metres=0.06, degrees=3.0)
        self.assertGreater(a["distance_m"], QA.LINK_DISTANCE_M)

    def test_too_far_is_left_out(self):
        f, _ = self.anchor_view(3.2, "A")
        self.assertEqual(QB.look([f])["anchors"], {})

    def test_anchor_learned_against_the_floor_board(self):
        pos = TL.CHAIR
        Ru = D.look_at(pos, TL.BOARD_MIDDLE)
        img = TL.draw_board(Ru, pos).copy()
        centre = np.array([0.42, 0.0, 1.1])
        truth = draw_anchor(img, "A", Ru, pos, centre, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0])
        got = QB.look([frame(img, Ru, pos)])
        self.assertIsNotNone(got["board"], got)
        self.assertIn("A", got["anchors"], got)
        Rb, tb = np.array(got["board"]["R"]), np.array(got["board"]["t"])
        Ra, ta = np.array(got["anchors"]["A"]["R"]), np.array(got["anchors"]["A"]["t"])
        rel_t = Rb.T @ (ta - tb)                                     # the anchor on the board's frame
        Qc = TL.true_corners_quest()
        Rbq, obq = Q.board_frame(Qc)
        self.assertLess(float(np.linalg.norm(rel_t - Rbq.T @ (truth[1] - obq))), 0.01)
        self.assertLess(turn_deg(Rb.T @ Ra, Rbq.T @ truth[0]), 1.5)

    def test_serve_look(self):
        f, _ = self.anchor_view(1.8, "B")
        d = tempfile.mkdtemp(prefix="quest_look_")
        try:
            path = os.path.join(d, "a.jpg")
            cv2.imwrite(path, f["img"])
            r = QB.answer({"cmd": "look", "frames": [{"file": path, "K": f["K"], "pos": f["pos"], "rot": f["rot"]}]}, {})
            self.assertTrue(r["ok"])
            self.assertIn("B", r["anchors"])
            self.assertEqual(r.get("flipped"), False)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class NeverMixedUpTests(unittest.TestCase):
    """The anchor boards are for the headset only"""

    @staticmethod
    def views(img, rng, n=40):
        """The picture at many sizes and slants on a grey background"""
        h, w = img.shape[:2]
        for k in range(n):
            scale = rng.uniform(0.08, 0.9)
            W, H = 1280, 960
            cx, cy = rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H
            sw, sh = w * scale * 0.5, h * scale * 0.5
            jit = rng.uniform(-0.25, 0.25, (4, 2)) * np.array([sw, sh])
            dst = np.array([[cx - sw, cy - sh], [cx + sw, cy - sh], [cx + sw, cy + sh], [cx - sw, cy + sh]]) + jit
            Hm = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), dst.astype(np.float32))
            out = cv2.warpPerspective(img, Hm, (W, H), borderValue=110)
            yield cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.2))

    def test_cameras_and_objects_never_read_the_anchors(self):
        rng = np.random.default_rng(4)
        det = Q.B.Detector(Q.SQUARE_M, Q.SQUARES, 0)
        finder = Q.T.MarkerFinder()
        raw = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000), cv2.aruco.DetectorParameters())
        seen_anchor = 0
        for name in QA.ANCHORS:
            page = QA.page(name, dpi=100)
            for img in self.views(page, rng):
                self.assertIsNone(det.detect(img), name)
                self.assertEqual(len(Q.B.find_markers(img)[1]), 0, name)
                self.assertEqual(finder.find(img), {}, name)
                _, ids, _ = raw.detectMarkers(img)
                self.assertIsNone(ids, name)
                seen_anchor += len(QA.find(img))
        self.assertGreater(seen_anchor, 60, "the anchors themselves are read in most of the same pictures")

    def test_anchors_never_read_the_floor_board_or_the_objects(self):
        rng = np.random.default_rng(5)
        board_art = Q.B.make_board(Q.SQUARE_M, Q.SQUARES, 0).generateImage((550, 770), marginSize=20)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
        objects = np.full((700, 700), 255, np.uint8)
        for k, code in enumerate((120, 121, 122, 123)):
            m = cv2.aruco.generateImageMarker(d, code, 260, borderBits=1)
            r, c = divmod(k, 2)
            objects[40 + r * 330:300 + r * 330, 40 + c * 330:300 + c * 330] = m
        for img in list(self.views(board_art, rng, 30)) + list(self.views(objects, rng, 30)):
            self.assertEqual(QA.find(img), {})


if __name__ == "__main__":
    unittest.main()


class TrainingAreaTests(unittest.TestCase):
    """The training area"""

    @staticmethod
    def camera(name, at_board, target_board, focal=540.0, size=(540, 720)):
        """A camera on the board's frame looking at a target, OpenCV's axes as rows"""
        c, tgt = np.array(at_board, float), np.array(target_board, float)
        z = tgt - c
        z /= np.linalg.norm(z)
        down = np.array([0.0, 0.0, 1.0])
        x = np.cross(down, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return (name, c, np.stack([x, y, z]), focal, size)

    def test_two_cameras_make_an_area_round_their_spot(self):
        import quest_training_area as TA
        spot_room = np.array([1.0, 0.0, 1.5])
        aim = TA.room_to_board(spot_room + [0.0, 0.9, 0.0])              # the person's middle
        cams = [self.camera("Phone A", [3.6, 1.5, -1.8], aim), self.camera("Phone B", [1.0, 4.4, -1.8], aim)]
        r = TA.area(cams=cams, sizes={})
        self.assertTrue(r["ok"], r)
        poly = np.array(r["outline"], np.float32)
        self.assertGreaterEqual(cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(spot_room[0]), float(spot_room[2])), False), 0, r)
        self.assertLess(r["area_m2"], 12.0)
        self.assertFalse(TA.area(cams=cams[:1], sizes={})["ok"])

    def test_the_area_shown_is_a_rectangle_inside_the_boundary(self):
        """A cell outline is jagged"""
        import quest_training_area as TA
        spot_room = np.array([1.0, 0.0, 1.5])
        aim = TA.room_to_board(spot_room + [0.0, 0.9, 0.0])
        cams = [self.camera("Phone A", [3.6, 1.5, -1.8], aim), self.camera("Phone B", [1.0, 4.4, -1.8], aim)]
        r = TA.area(cams=cams, sizes={})
        self.assertTrue(r["ok"], r)
        rect = np.array(r["rectangle"])
        self.assertEqual(rect.shape, (4, 2))
        self.assertEqual(len({x for x, _ in r["rectangle"]}), 2)            # square to the board
        self.assertEqual(len({z for _, z in r["rectangle"]}), 2)
        poly = np.array(r["outline"], np.float32).reshape(-1, 1, 2)
        for x, z in rect:
            self.assertGreater(cv2.pointPolygonTest(poly, (float(x), float(z)), True), -0.25)
        box = [[spot_room[0] - 0.3, spot_room[2] - 0.3], [spot_room[0] + 0.3, spot_room[2] - 0.3],
               [spot_room[0] + 0.3, spot_room[2] + 0.3], [spot_room[0] - 0.3, spot_room[2] + 0.3]]
        small = TA.area(cams=cams, sizes={}, boundary=box)
        self.assertTrue(small["ok"], small)
        self.assertLessEqual(small["area_m2"], 0.37)
        far = TA.area(cams=cams, sizes={}, boundary=[[9, 9], [10, 9], [10, 10]])
        self.assertFalse(far["ok"])
        self.assertIn("outside the headset's boundary", far["message"])

    def test_a_person_too_far_is_not_counted(self):
        import quest_training_area as TA
        far = TA.room_to_board(np.array([1.0, 0.9, 1.5]))
        cam = self.camera("Far", [1.0, 1.5 + 6.0, -1.8], far)
        self.assertFalse(TA.sees(cam, TA.body_at(1.0, 1.5, 0)))
        near = self.camera("Near", [1.0, 1.5 + 3.0, -1.8], far)
        self.assertTrue(TA.sees(near, TA.body_at(1.0, 1.5, 0)))

    def test_the_files_axes_are_read_as_the_camera_turned_into_the_board(self):
        """axes_on_board's columns are the camera's axes on the board"""
        import quest_training_area as TA
        aim = TA.room_to_board(np.array([0.5, 0.0, 0.4]))
        name, c, rows, f, size = self.camera("Kinect colour", [0.43, 2.33, -1.46], aim)
        entry = {"camera_on_board_m": c.tolist(), "axes_on_board": rows.T.tolist(), "focal": 529.3,
                 "saved": "2026-12-02 03:47:43", "source": "kinect:color"}
        cam = TA.cameras({"Kinect colour": entry})[0]
        self.assertLess(float(np.abs(cam[2] - rows).max()), 1e-9)
        q = cam[2] @ (aim - cam[1])
        self.assertGreater(q[2], 2.0)                                   # the board's middle ahead

    def test_cameras_of_the_newest_run_only(self):
        import quest_training_area as TA
        e = {"camera_on_board_m": [0.4, 2.3, -1.5], "axes_on_board": np.eye(3).tolist(), "focal": 540.0}
        entries = {"New phone": dict(e, saved="2026-12-02 03:15:33"), "Kinect colour": dict(e, saved="2026-12-02 03:15:29", source="kinect:color"),
                   "Old phone": dict(e, saved="2026-11-08 20:55:17")}
        names = sorted(c[0] for c in TA.cameras(entries))
        self.assertEqual(names, ["Kinect colour", "New phone"])
        kinect = next(c for c in TA.cameras(entries) if c[0] == "Kinect colour")
        self.assertEqual(kinect[4], TA.KINECT_SIZE)
