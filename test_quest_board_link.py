"""Tests quest_board_link.py"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quest_board_link as L  # noqa: E402
import quest_marker_check as Q  # noqa: E402
import test_quest_marker_check as M  # noqa: E402

YAW = np.radians(37.0)
R_TRUE = np.array([[np.cos(YAW), 0, np.sin(YAW)], [0, 1, 0], [-np.sin(YAW), 0, np.cos(YAW)]])
T_TRUE = np.array([0.8, 0.0, -1.3])


def true_corners_quest():
    return np.array([Q.FLIP_Z @ M.board_point(*xy) for xy in ((0, 0), (5 * Q.SQUARE_M, 0), (5 * Q.SQUARE_M, 7 * Q.SQUARE_M), (0, 7 * Q.SQUARE_M))])


class BoardLinkTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="quest_link_test_")
        self.session = os.path.join(self.dir, "session")
        os.makedirs(self.session)
        M.make_session(self.session)
        steam = true_corners_quest() @ R_TRUE.T + T_TRUE
        self.placement = os.path.join(self.dir, "steamvr_placement.json")
        with open(self.placement, "w", encoding="utf-8") as f:
            json.dump({"saved": "test", "board": {"corners_steamvr": steam.tolist(), "by": "wands", "touched": "test"}}, f)
        self.saved = L.PLACEMENTS, L.MIN_VIEWS
        L.PLACEMENTS = [self.placement]
        L.MIN_VIEWS = 5
        self.out = os.path.join(self.dir, "quest_to_steamvr.json")

    def tearDown(self):
        L.PLACEMENTS, L.MIN_VIEWS = self.saved
        shutil.rmtree(self.dir, ignore_errors=True)

    def set_spaces(self, spaces):
        path = os.path.join(self.session, "frames.jsonl")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        for r, s in zip(rows, spaces):
            r["space"] = s
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))

    def test_link_comes_back_and_is_written(self):
        self.set_spaces(["play1/0"] * 18)
        ok, lines = L.solve(self.session, self.out)
        self.assertTrue(ok, "\n".join(lines))
        d = json.load(open(self.out, encoding="utf-8"))
        self.assertEqual(d["axes"], "right-handed")
        self.assertEqual(d["space"], "play1/0")
        self.assertLess(float(np.abs(np.array(d["R"]) - R_TRUE).max()), 0.01)
        self.assertLess(float(np.abs(np.array(d["t"]) - T_TRUE).max()), 0.01)
        self.assertFalse(os.path.exists(self.out + ".tmp"))

    def test_only_the_latest_room_counts(self):
        self.set_spaces(["play1/0"] * 3 + ["play1/1"] * 15)
        ok, lines = L.solve(self.session, self.out)
        self.assertTrue(ok, "\n".join(lines))
        self.assertEqual(json.load(open(self.out, encoding="utf-8"))["space"], "play1/1")

    def test_no_room_id_is_refused(self):
        ok, lines = L.solve(self.session, self.out)
        self.assertFalse(ok)
        self.assertIn("no Quest room id", lines[-1])
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
