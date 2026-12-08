"""Tests quest_marker_check.py on made-up Quest pictures"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quest_marker_check as Q  # noqa: E402

W, H = 1280, 960
SENSOR = (1280, 1280)
FOCAL = (868.0, 868.0)
PP = (632.0, 655.0)
C1 = np.array([-0.27, 0.0, 1.35])      # board corner 1 in Unity's room
EX, EY = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])


def crop():
    sx, sy = W / SENSOR[0], H / SENSOR[1]
    m = max(sx, sy)
    sx, sy = sx / m, sy / m
    return (SENSOR[0] * (1 - sx) * 0.5, SENSOR[1] * (1 - sy) * 0.5, SENSOR[0] * sx, SENSOR[1] * sy)


def meta_viewport(Ru, pos, P):
    """Meta's WorldToViewportPoint"""
    pc = Ru.T @ (np.asarray(P, float) - pos)
    ppv = (PP[0], SENSOR[1] - PP[1])
    sx = pc[0] / pc[2] * FOCAL[0] + ppv[0]
    sy = pc[1] / pc[2] * FOCAL[1] + ppv[1]
    cx, cy, cw, ch = crop()
    return np.array([(sx - cx) / cw, (sy - cy) / ch])


def pixel(vp):
    return np.array([vp[0] * W - 0.5, (1 - vp[1]) * H - 0.5])


def lens_like_unity():
    """The lens matrix as HeadsetCameraLinkTest.cs works it out"""
    cx, cy, cw, ch = crop()
    ppv = (PP[0], SENSOR[1] - PP[1])
    return [FOCAL[0] * W / cw, FOCAL[1] * H / ch, (ppv[0] - cx) * W / cw - 0.5, H - (ppv[1] - cy) * H / ch - 0.5]


def look_at(pos, target):
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(np.array([0.0, 1.0, 0.0]), f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    return np.stack([r, u, f], axis=1)


def quat_of(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [float(x), float(y), float(z), float(w)]


def board_point(bx, by):
    return C1 + bx * EX + by * EY


BOX_ID = "box_3"
BOX_T_RH = np.array([0.42, 0.0, -0.95])
BOX_YAW = np.radians(25.0)
BOX_R_RH = np.array([[np.cos(BOX_YAW), 0, np.sin(BOX_YAW)], [0, 1, 0], [-np.sin(BOX_YAW), 0, np.cos(BOX_YAW)]])


def box_object():
    data = Q.M.load(os.path.join(Q.ROOT, "05_Data", "Objects", "objects.json"))
    return [o for o in data["objects"] if o["id"] == BOX_ID][0]


def draw_box_markers(img, Ru, pos):
    """Draws the box's markers that face this camera, where Meta's camera model would see them"""
    K = np.array([[lens_like_unity()[0], 0, lens_like_unity()[2]], [0, lens_like_unity()[1], lens_like_unity()[3]], [0, 0, 1]])
    R = Q.FLIP_Z @ Ru @ Q.CV_FROM_UNITY_CAM
    t = Q.FLIP_Z @ pos
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    for m in box_object()["markers"]:
        world = (BOX_R_RH @ Q.M.marker_corners(m).T).T + BOX_T_RH
        P = (R.T @ (world - t).T).T
        if (P[:, 2] <= 0.1).any():
            continue
        uv = (K @ (P / P[:, 2:3]).T).T[:, :2]
        area = 0.5 * sum(uv[k, 0] * uv[(k + 1) % 4, 1] - uv[(k + 1) % 4, 0] * uv[k, 1] for k in range(4))
        if area < 400:
            continue
        side, margin = 240, 60
        art = np.full((side + 2 * margin, side + 2 * margin), 255, np.uint8)
        art[margin:margin + side, margin:margin + side] = cv2.aruco.generateImageMarker(d, int(m["id"]), side, borderBits=1)
        src = np.array([[margin, margin], [margin + side, margin], [margin + side, margin + side], [margin, margin + side]], np.float32)
        Hm = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
        warped = cv2.warpPerspective(art, Hm, (W, H), borderValue=0)
        mask = cv2.warpPerspective(np.full_like(art, 255), Hm, (W, H))
        img[mask > 0] = warped[mask > 0]


def make_session(folder, upside_down=False):
    board = Q.B.make_board(Q.SQUARE_M, Q.SQUARES, 0)
    px_per_m = 2000
    bw, bh = int(5 * Q.SQUARE_M * px_per_m), int(7 * Q.SQUARE_M * px_per_m)
    art = board.generateImage((bw, bh), marginSize=0)
    src = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], np.float32)
    target = board_point(2.5 * Q.SQUARE_M, 3.5 * Q.SQUARE_M)
    spots = [(0.0, 1.55, 0.35), (0.35, 1.45, 0.45), (-0.35, 1.5, 0.5), (0.1, 1.3, 0.6), (-0.15, 1.65, 0.25), (0.3, 1.6, 0.3)]
    spots = [s for s in spots for _ in range(3)]
    with open(os.path.join(folder, "frames.jsonl"), "w", encoding="utf-8") as f:
        for i, s in enumerate(spots):
            pos = np.array(s)
            Ru = look_at(pos, target)
            corners = [board_point(*xy) for xy in ((0, 0), (5 * Q.SQUARE_M, 0), (5 * Q.SQUARE_M, 7 * Q.SQUARE_M), (0, 7 * Q.SQUARE_M))]
            dst = np.array([pixel(meta_viewport(Ru, pos, c)) for c in corners], np.float32)
            Hm = cv2.getPerspectiveTransform(src, dst)
            img = np.full((H, W), 120, np.uint8)
            warped = cv2.warpPerspective(art, Hm, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=120)
            mask = cv2.warpPerspective(np.full_like(art, 255), Hm, (W, H))
            img[mask > 0] = warped[mask > 0]
            draw_box_markers(img, Ru, pos)
            img = cv2.GaussianBlur(img, (3, 3), 0.6)
            if upside_down:
                img = cv2.flip(img, 0)
            name = f"frame_{i:03d}.jpg"
            cv2.imwrite(os.path.join(folder, name), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            check_world = pos + Ru @ np.array([0.1, 0.05, 1.0])
            f.write(json.dumps({"i": i, "file": name, "t": i * 0.25 + (0.0 if i < 3 else 9.0), "w": W, "h": H, "K": lens_like_unity(),
                                "pos": pos.tolist(), "rot": quat_of(Ru),
                                "check": {"world": check_world.tolist(), "viewport": meta_viewport(Ru, pos, check_world).tolist()}}) + "\n")


class QuestMarkerCheckTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="quest_marker_test_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_check(self, upside_down):
        make_session(self.dir, upside_down)
        lines, r = Q.check(self.dir)
        return lines, r

    def assert_board(self, lines, r):
        self.assertLess(r["projection_check_px"], 1e-6, "\n".join(lines))
        self.assertGreaterEqual(r["board_views"], 6, "\n".join(lines))
        truth = np.array([Q.FLIP_Z @ board_point(*xy) for xy in ((0, 0), (5 * Q.SQUARE_M, 0), (5 * Q.SQUARE_M, 7 * Q.SQUARE_M), (0, 7 * Q.SQUARE_M))])
        got = np.array(r["board_corners_room"])
        self.assertLess(float(np.abs(got - truth).max()), 0.006, "\n".join(lines))
        self.assertLess(abs(r["board_height_m"]), 0.005)
        self.assertLess(r["board_tilt_deg"], 1.0)
        self.assertTrue(r["board_pass"], "\n".join(lines))

    def assert_box(self, lines, r):
        b = r["objects"][BOX_ID]
        self.assertGreaterEqual(b["views"], 3, "\n".join(lines))
        self.assertLess(float(np.linalg.norm(np.array(b["position_room"]) - BOX_T_RH)), 0.02, "\n".join(lines))
        self.assertTrue(b["passed"], "\n".join(lines))

    def test_upright_pictures(self):
        lines, r = self.run_check(False)
        self.assertFalse(r["pictures_flipped"])
        self.assert_board(lines, r)
        self.assert_box(lines, r)

    def test_upside_down_pictures(self):
        lines, r = self.run_check(True)
        self.assertTrue(r["pictures_flipped"])
        self.assert_board(lines, r)


if __name__ == "__main__":
    unittest.main()
