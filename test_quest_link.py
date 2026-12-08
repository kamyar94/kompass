"""Tests quest_board_read.py and quest_link_fit.py on made-up readings with a known link"""
import io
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
import quest_board_read as QB  # noqa: E402
import quest_link_fit as LF  # noqa: E402
import test_quest_marker_check as D  # noqa: E402  (Meta's camera model and the drawing helpers)

Q = QB.Q
SQ = Q.SQUARE_M
CHAIR = np.array([0.0, 1.0, 1.35 + 0.4])                 # Unity room
BOARD_MIDDLE = D.board_point(2.5 * SQ, 3.5 * SQ)
LINK_YAW = math.radians(37.0)
LINK_T = np.array([1.2, 0.012, -0.8])


def true_corners_quest():
    """The board's outer corners in the right-handed Quest room"""
    return np.array([Q.FLIP_Z @ D.board_point(*xy) for xy in ((0, 0), (5 * SQ, 0), (5 * SQ, 7 * SQ), (0, 7 * SQ))])


def to_steamvr(P, R=None, t=None):
    R = LF.yaw_matrix(LINK_YAW) if R is None else R
    t = LINK_T if t is None else t
    return np.asarray(P, float) @ R.T + t


def board_art():
    board = Q.B.make_board(SQ, Q.SQUARES, 0)
    bw, bh = int(5 * SQ * 2000), int(7 * SQ * 2000)
    return board.generateImage((bw, bh), marginSize=0), np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], np.float32)


def draw_board(Ru, pos, cover=None):
    art, src = board_art()
    corners = [D.board_point(*xy) for xy in ((0, 0), (5 * SQ, 0), (5 * SQ, 7 * SQ), (0, 7 * SQ))]
    dst = np.array([D.pixel(D.meta_viewport(Ru, pos, c)) for c in corners], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    img = np.full((D.H, D.W), 120, np.uint8)
    warped = cv2.warpPerspective(art, Hm, (D.W, D.H), borderMode=cv2.BORDER_CONSTANT, borderValue=120)
    mask = cv2.warpPerspective(np.full_like(art, 255), Hm, (D.W, D.H))
    img[mask > 0] = warped[mask > 0]
    if cover is not None:                                 # a part of the picture hidden
        x0, y0, x1, y1 = cover
        img[y0:y1, x0:x1] = 90
    return cv2.GaussianBlur(img, (3, 3), 0.6)


def write_press(folder, n=12, jitter_m=0.0, space="20261201-230000-abc123/0", pos=CHAIR, upside_down=False, moving=False, say_flip=True,
                cover=None):
    rng = np.random.default_rng(7)
    with open(os.path.join(folder, "frames.jsonl"), "w", encoding="utf-8") as f:
        for i in range(n):
            p = np.array(pos, float) + rng.normal(0, jitter_m, 3)
            if moving:
                p = p + np.array([0.06 * i, 0.0, 0.0])        # the chair being turned
            Ru = D.look_at(p, BOARD_MIDDLE)
            img = draw_board(Ru, p, cover)
            if upside_down:
                img = cv2.flip(img, 0)
            name = f"frame_{i:03d}.jpg"
            cv2.imwrite(os.path.join(folder, name), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            f.write(json.dumps({"i": i, "file": name, "t": 20.0 + i * 0.25, "w": D.W, "h": D.H, "K": D.lens_like_unity(),
                                "pos": p.tolist(), "rot": D.quat_of(Ru), "space": space,
                                **({"flip": bool(upside_down)} if say_flip else {})}) + "\n")


class BoardPressTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="quest_press_test_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_chair_spot_reads_the_whole_board(self):
        Ru = D.look_at(CHAIR, BOARD_MIDDLE)
        r = QB.look_board(draw_board(Ru, CHAIR), D.lens_like_unity())
        self.assertEqual(r["state"], "sees", r)
        self.assertEqual((r["points"], r["of"]), (24, 24))
        self.assertEqual(len(r["outline"]), 4)
        self.assertEqual(len(r["inner"]), 24)
        u, v = np.array(r["inner"]).T
        self.assertTrue((u > 0).all() and (u < D.W).all() and (v > 0).all() and (v < D.H).all())

    def test_part_of_the_board_and_no_board(self):
        Ru = D.look_at(CHAIR, BOARD_MIDDLE)
        part = QB.look_board(draw_board(Ru, CHAIR, cover=(0, 0, D.W, D.H // 2)), D.lens_like_unity())
        self.assertEqual(part["state"], "part", part)
        self.assertLess(part["points"], 24)
        none = QB.look_board(np.full((D.H, D.W), 120, np.uint8), D.lens_like_unity())
        self.assertEqual(none["state"], "none")

    def test_press_places_the_board(self):
        write_press(self.dir, jitter_m=0.0005)
        r = QB.press(self.dir)
        self.assertTrue(r["ok"], r)
        err = np.abs(np.array(r["corners"]) - true_corners_quest()).max()
        self.assertLess(err, 0.006, r)
        self.assertEqual(r["space"], "20261201-230000-abc123/0")
        self.assertEqual(r["inner_points"], 24)
        self.assertLess(r["tilt_deg"], 1.0)

    def test_press_with_pictures_upside_down(self):
        write_press(self.dir, upside_down=True)
        r = QB.press(self.dir)
        self.assertTrue(r["ok"], r)
        self.assertLess(np.abs(np.array(r["corners"]) - true_corners_quest()).max(), 0.006)

    def test_press_finds_out_the_pictures_are_upside_down(self):
        """The camera feed's saved pictures do not say how they are stored"""
        write_press(self.dir, upside_down=True, say_flip=False)
        r = QB.press(self.dir)
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["flipped"])
        self.assertLess(np.abs(np.array(r["corners"]) - true_corners_quest()).max(), 0.006)

    def test_press_refuses_a_moving_chair(self):
        write_press(self.dir, moving=True)
        r = QB.press(self.dir)
        self.assertFalse(r["ok"])
        self.assertIn("still", r["message"])
        self.assertEqual(r["cause"], "moving")

    def test_press_refuses_no_board(self):
        with open(os.path.join(self.dir, "frames.jsonl"), "w", encoding="utf-8") as f:
            for i in range(10):
                name = f"frame_{i:03d}.jpg"
                cv2.imwrite(os.path.join(self.dir, name), np.full((D.H, D.W, 3), 120, np.uint8))
                f.write(json.dumps({"i": i, "file": name, "t": 20.0 + i * 0.25, "w": D.W, "h": D.H, "K": D.lens_like_unity(),
                                    "pos": CHAIR.tolist(), "rot": D.quat_of(D.look_at(CHAIR, BOARD_MIDDLE))}) + "\n")
        r = QB.press(self.dir)
        self.assertFalse(r["ok"])
        self.assertIn("didn't see the board", r["message"])
        self.assertEqual(r["cause"], "no board")

    def test_press_says_only_part_was_in_view(self):
        write_press(self.dir, cover=(0, 0, D.W, int(D.H * 0.62)))
        r = QB.press(self.dir)
        self.assertFalse(r["ok"])
        self.assertEqual(r["cause"], "part in view", r)
        self.assertRegex(r["message"], r"Only part of the board was in view \(\d+ of 24 points\)\. Look at its middle")


WORN_PRESSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "05_Data", "Calibration", "HeadsetPress")
WORN = ["20261202_031301", "20261202_031341", "20261202_031439", "20261202_031525", "20261202_032600", "20261202_032617",
        "20261202_032636"]


@unittest.skipUnless(all(os.path.isdir(os.path.join(WORN_PRESSES, f)) for f in WORN), "the recorded presses are not here")
class WornPressTests(unittest.TestCase):
    """Tests that presses with the headset worn each read the board"""

    def test_each_worn_press_reads_the_board(self):
        for f in WORN:
            r = QB.press(os.path.join(WORN_PRESSES, f))
            self.assertTrue(r["ok"], (f, r.get("message")))
            self.assertLess(r["agree_m"], 0.01, f)
            self.assertGreaterEqual(r["views"], 20, f)


class BoardLinkTests(unittest.TestCase):
    def test_known_offset_from_the_corners(self):
        Qc = true_corners_quest()
        press = {"ok": True, "corners": Qc.tolist(), "space": "s/0", "agree_m": 0.002, "views": 12}
        steam = {"board": {"corners_steamvr": {str(i): v for i, v in enumerate(to_steamvr(Qc).tolist())}, "expected_error_m": 0.0116}}
        r = LF.from_board(press, steam)
        self.assertTrue(r["ok"], r)
        self.assert_link(r, 0.002, 0.1)
        self.assertEqual((r["by"], r["space"]), ("board", "s/0"))
        self.assertLess(r["max_m"], 0.001)

    def test_press_pictures_to_link(self):
        """End to end"""
        folder = tempfile.mkdtemp(prefix="quest_press_link_")
        try:
            write_press(folder, jitter_m=0.0005)
            press = QB.press(folder)
            steam = {"corners": to_steamvr(true_corners_quest()).tolist()}
            r = LF.from_board(press, steam)
            self.assertTrue(r["ok"], r)
            self.assert_link(r, 0.006, 0.5)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_moved_board_is_refused(self):
        Qc = true_corners_quest()
        S = to_steamvr(Qc)
        S[2] += np.array([0.05, 0.0, 0.0])                  # one corner 5 cm off
        r = LF.from_board({"ok": True, "corners": Qc.tolist(), "space": "s/0"}, {"corners": S.tolist()})
        self.assertFalse(r["ok"])
        self.assertIn("differ", r["message"])

    def test_steamvr_board_from_the_placement_file_form(self):
        Qc = true_corners_quest()
        placement = {"R": np.eye(3).tolist(), "board": {"corners_steamvr": {str(i): v for i, v in enumerate(to_steamvr(Qc).tolist())},
                                                       "touched": "2026-12-01 23:00:00", "by": "wands"}}
        r = LF.from_board({"ok": True, "corners": Qc.tolist(), "space": "s/0"}, placement)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["steamvr_board_at"], "2026-12-01 23:00:00")

    def test_full_fit_takes_a_tilt(self):
        tilt = cv2.Rodrigues(np.array([math.radians(2.0), 0.0, 0.0]).reshape(3, 1))[0]
        R = tilt @ LF.yaw_matrix(LINK_YAW)
        Qc = true_corners_quest()
        r = LF.from_board({"ok": True, "corners": Qc.tolist(), "space": "s/0"}, {"corners": to_steamvr(Qc, R).tolist()}, upright=False)
        self.assertTrue(r["ok"], r)
        self.assertLess(LF.turn_deg(np.array(r["R"]).T @ R), 0.05)
        self.assertAlmostEqual(r["full_fit_tilt_deg"], 2.0, places=1)

    def assert_link(self, r, metres, degrees, R=None, t=None):
        R = LF.yaw_matrix(LINK_YAW) if R is None else R
        t = LINK_T if t is None else t
        Rg, tg = np.array(r["R"]), np.array(r["t"])
        self.assertLess(LF.turn_deg(Rg.T @ R), degrees, r)
        for p in ([0, 0, 0], [3, 0, 0], [0, 0, -3], [3, 1.8, -3], [-1.5, 1.0, 1.0]):
            p = np.array(p, float)
            self.assertLess(float(np.linalg.norm((Rg @ p + tg) - (R @ p + t))), metres * (1 + 0.6 * np.linalg.norm(p)), (p, r))


class CornersTests(unittest.TestCase):
    def test_touched_corners_give_the_link(self):
        rng = np.random.default_rng(3)
        Qc = true_corners_quest()
        tips = Qc + rng.normal(0, 0.003, Qc.shape)
        r = LF.from_corners({"tips_quest": tips.tolist(), "board_steamvr": {"corners": to_steamvr(Qc).tolist()}, "space": "s/1"})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["by"], "corners")
        self.assertLess(LF.turn_deg(np.array(r["R"]).T @ LF.yaw_matrix(LINK_YAW)), 0.8)
        self.assertLess(float(np.linalg.norm(np.array(r["t"]) - LINK_T)), 0.012)

    def test_corners_out_of_order_refused(self):
        Qc = true_corners_quest()
        r = LF.from_corners({"tips_quest": Qc[[0, 2, 1, 3]].tolist(), "board_steamvr": {"corners": to_steamvr(Qc).tolist()}})
        self.assertFalse(r["ok"])
        self.assertIn("order", r["message"])


def wave_samples(seconds=10.0, rate=30.0, noise_m=0.002, rigid=True, offset=None, R=None, t=None):
    rng = np.random.default_rng(11)
    R = LF.yaw_matrix(LINK_YAW) if R is None else R
    t = LINK_T if t is None else t
    if offset is None:
        offset = (cv2.Rodrigues(np.array([0.3, -0.5, 0.2]).reshape(3, 1))[0], np.array([0.03, -0.05, 0.08]))
    Rx, px = offset
    pairs = []
    n = int(seconds * rate)
    for i in range(n):
        s = i / rate
        pc = np.array([0.25 * math.sin(0.9 * s), 1.2 + 0.15 * math.sin(1.3 * s), -0.6 + 0.2 * math.cos(0.7 * s)])
        Rc = cv2.Rodrigues(np.array([0.5 * math.sin(0.8 * s), 0.7 * math.sin(0.5 * s + 1), 0.4 * math.cos(0.6 * s)]).reshape(3, 1))[0]
        if rigid:
            Rw = R @ Rc @ Rx
            pw = R @ (Rc @ px + pc) + t + rng.normal(0, noise_m, 3)
        else:
            Rw = cv2.Rodrigues(rng.normal(0, 1, 3).reshape(3, 1))[0]
            pw = rng.normal(0, 0.5, 3)
        pairs.append({"t": s, "controller": {"p": pc.tolist(), "R": Rc.tolist()}, "wand": {"p": pw.tolist(), "R": Rw.tolist()}})
    return {"space": "s/2", "pairs": pairs}


class WaveTests(unittest.TestCase):
    def test_wand_2_with_a_controller_gives_the_link(self):
        r = LF.from_wave(wave_samples())
        self.assertTrue(r["ok"], {k: v for k, v in r.items() if k != "pairs"})
        self.assertEqual(r["by"], "wand 2")
        self.assertLess(LF.turn_deg(np.array(r["R"]).T @ LF.yaw_matrix(LINK_YAW)), 0.2)
        self.assertLess(float(np.linalg.norm(np.array(r["t"]) - LINK_T)), 0.005)
        self.assertLess(float(np.linalg.norm(np.array(r["offset"]["p"]) - np.array([0.03, -0.05, 0.08]))), 0.005)

    def test_not_held_together_is_refused(self):
        r = LF.from_wave(wave_samples(rigid=False))
        self.assertFalse(r["ok"])

    def test_too_short_is_refused(self):
        r = LF.from_wave(wave_samples(seconds=3.0))
        self.assertFalse(r["ok"])
        self.assertIn("10 seconds", r["message"])


class SavedLinkTests(unittest.TestCase):
    def test_the_saved_link_keeps_its_form(self):
        """The saved link reads back as the same link"""
        d = tempfile.mkdtemp(prefix="quest_link_save_")
        try:
            Qc = true_corners_quest()
            r = LF.from_board({"ok": True, "corners": Qc.tolist(), "space": "20261201-230000-abc123/0"}, {"corners": to_steamvr(Qc).tolist()})
            path = os.path.join(d, "quest_to_steamvr.json")
            LF.save(r, path, os.path.join(d, "quest_link_log.jsonl"), at="2026-12-01 23:10:00")
            with open(path, encoding="utf-8") as f:
                link = json.load(f)
            self.assertEqual((link["axes"], link["by"], link["space"]), ("right-handed", "board", "20261201-230000-abc123/0"))
            self.assertNotIn("to", link)
            p = np.array([0.4, 1.6, -1.1])
            got = np.array(link["R"]) @ p + np.array(link["t"])
            self.assertLess(float(np.linalg.norm(got - to_steamvr(p))), 0.001)
            with open(os.path.join(d, "quest_link_log.jsonl"), encoding="utf-8") as f:
                self.assertEqual(len(f.read().strip().splitlines()), 1)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class ReplaceRetryTests(unittest.TestCase):
    def test_a_reader_holding_the_file_never_drops_the_link(self):
        """Windows refuses the replace while a reader has the file open"""
        d = tempfile.mkdtemp(prefix="quest_link_retry_")
        real = LF.os.replace
        refusals = {"left": 3}

        def busy(src, dst):
            if refusals["left"] > 0:
                refusals["left"] -= 1
                raise PermissionError(13, "Access is denied")
            real(src, dst)

        try:
            Qc = true_corners_quest()
            r = LF.from_board({"ok": True, "corners": Qc.tolist(), "space": "s/0"}, {"corners": to_steamvr(Qc).tolist()})
            LF.os.replace = busy
            path = os.path.join(d, "quest_to_steamvr.json")
            LF.save(r, path, None, at="2026-12-01 23:59:00")
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["at"], "2026-12-01 23:59:00")
            self.assertEqual(refusals["left"], 0)
            refusals["left"] = 99                         # a reader that never lets go
            with self.assertRaises(PermissionError):
                LF.replace(path + ".tmp", path, tries=3, wait=0.0)
        finally:
            LF.os.replace = real
            shutil.rmtree(d, ignore_errors=True)


class ServeTests(unittest.TestCase):
    def test_serve_answers_line_by_line(self):
        d = tempfile.mkdtemp(prefix="quest_serve_")
        try:
            Ru = D.look_at(CHAIR, BOARD_MIDDLE)
            path = os.path.join(d, "live.jpg")
            cv2.imwrite(path, draw_board(Ru, CHAIR))
            reqs = [{"cmd": "board", "file": path, "K": D.lens_like_unity(), "id": 1}, "not json",
                    {"cmd": "nothing", "id": 2}, {"cmd": "quit"}, {"cmd": "board", "file": path, "K": D.lens_like_unity(), "id": 3}]
            stdin = io.StringIO("\n".join(r if isinstance(r, str) else json.dumps(r) for r in reqs) + "\n")
            out = io.StringIO()
            QB.serve(stdin, out)
            replies = [json.loads(x) for x in out.getvalue().strip().splitlines()]
            self.assertEqual(len(replies), 3, replies)
            self.assertEqual((replies[0]["id"], replies[0]["state"]), (1, "sees"))
            self.assertFalse(replies[1]["ok"])
            self.assertFalse(replies[2]["ok"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


class FlipTests(unittest.TestCase):
    def test_a_look_finds_out_the_picture_is_upside_down(self):
        d = tempfile.mkdtemp(prefix="quest_flip_")
        try:
            Ru = D.look_at(CHAIR, BOARD_MIDDLE)
            path = os.path.join(d, "live.jpg")
            cv2.imwrite(path, cv2.flip(draw_board(Ru, CHAIR), 0))
            r = QB.answer({"cmd": "board", "file": path, "K": D.lens_like_unity(), "flip": None}, {})
            self.assertEqual((r["state"], r["flipped"]), ("sees", True), r)
            cv2.imwrite(path, draw_board(Ru, CHAIR))
            r = QB.answer({"cmd": "board", "file": path, "K": D.lens_like_unity()}, {})
            self.assertEqual((r["state"], r["flipped"]), ("sees", False), r)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_a_wrong_way_learned_never_mirrors_every_look(self):
        d = tempfile.mkdtemp(prefix="quest_flip_")
        try:
            path = os.path.join(d, "live.jpg")
            cv2.imwrite(path, draw_board(D.look_at(CHAIR, BOARD_MIDDLE), CHAIR))
            r = QB.answer({"cmd": "board", "file": path, "K": D.lens_like_unity(), "flip": True}, {})
            self.assertEqual((r["state"], r["flipped"]), ("sees", False), r)
            self.assertGreater(r["points"], 0)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_a_picture_without_the_board_teaches_no_way(self):
        d = tempfile.mkdtemp(prefix="quest_flip_")
        try:
            path = os.path.join(d, "live.jpg")
            rng = np.random.default_rng(3)
            cv2.imwrite(path, rng.integers(60, 200, (D.H, D.W), dtype=np.uint8))
            for flip in (None, False, True):
                r = QB.answer({"cmd": "board", "file": path, "K": D.lens_like_unity(), "flip": flip}, {})
                self.assertEqual(r["points"], 0, r)
                self.assertNotIn("flipped", r)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class BoxReadTests(unittest.TestCase):
    def test_box_pose_in_the_quest_room(self):
        box = D.box_object()
        frames = []
        for spot in ((0.6, 1.5, 0.3), (0.9, 1.45, 0.1)):
            pos = np.array(spot)
            target = Q.FLIP_Z @ D.BOX_T_RH
            Ru = D.look_at(pos, target)
            img = np.full((D.H, D.W), 120, np.uint8)
            D.draw_box_markers(img, Ru, pos)
            frames.append({"img": cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.6), cv2.COLOR_GRAY2BGR),
                           "K": D.lens_like_unity(), "pos": pos.tolist(), "rot": D.quat_of(Ru)})
        got = QB.look_objects(frames, [box])
        self.assertIn(box["id"], got)
        b = got[box["id"]]
        self.assertLess(float(np.linalg.norm(np.array(b["t"]) - D.BOX_T_RH)), 0.02, b)
        self.assertGreaterEqual(len(b["codes"]), 2)
        self.assertLess(b["distance_m"], 2.0)


if __name__ == "__main__":
    unittest.main()
