"""Tests of the headset camera reader without the headset"""

import math
import mmap
import os
import struct
import subprocess
import sys
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import headset_camera_reader as R  # noqa: E402

SCRIPT = os.path.join(HERE, "headset_camera_reader.py")


def start(*args):
    return subprocess.Popen([sys.executable, SCRIPT, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def header(mm):
    magic, version, pid, state = struct.unpack_from("<4sIII", mm, 0)
    w, h, slots, newest = struct.unpack_from("<IIIi", mm, 16)
    published, beat = struct.unpack_from("<Qd", mm, 32)
    fmt = struct.unpack_from("<I", mm, 84)[0]
    return dict(magic=magic, version=version, pid=pid, state=state, w=w, h=h, slots=slots, newest=newest,
                published=published, beat=beat, format=fmt)


def project(cam_to_head, head, focal, centre, point):
    """A point of standing space in a camera's picture, as the trainer's shader does"""
    cam = np.eye(4)
    cam[:3, :] = np.asarray(cam_to_head)
    hd = np.eye(4)
    hd[:3, :] = np.asarray(head)
    world_to_cam = np.linalg.inv(hd @ cam)
    p = world_to_cam @ np.append(point, 1.0)
    x, y, z = p[0], -p[1], -p[2]              # camera axes to the picture's
    return focal[0] * x / z + centre[0], focal[1] * y / z + centre[1]


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            p.wait()

    def wait_running(self, timeout=20.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                mm = mmap.mmap(-1, R.HEADER, tagname=R.NAME)
                h = header(mm)
                if h["magic"] == b"ITEC" and h["published"] > 0:
                    return mm, h
                mm.close()
            except OSError:
                pass
            time.sleep(0.1)
        self.fail("the reader published no picture")

    def test_pictures_through_shared_memory(self):
        self.procs.append(start("--pattern", "--seconds", "25"))
        mm, h = self.wait_running()
        self.assertEqual((h["version"], h["w"], h["h"], h["slots"], h["state"], h["format"]), (2, 1224, 1840, 3, R.RUNNING, R.FORMAT_I420))
        frame = h["w"] * h["h"] * 3 // 2
        full = mmap.mmap(-1, R.HEADER + R.SLOTS * frame, tagname=R.NAME)
        ages, last, got, lumas = [], None, 0, []
        end = time.time() + 3
        while time.time() < end:
            h = header(full)
            if h["published"] != last and h["newest"] >= 0:
                last = h["published"]
                base = R.SLOT_HEAD + R.SLOT_STRIDE * h["newest"]
                seq, taken = struct.unpack_from("<Qd", full, base)
                exp_valid = struct.unpack_from("<I", full, base + 80)[0]
                self.assertEqual(exp_valid, 1)
                lumas.append(struct.unpack_from("<2f", full, base + 132))
                ages.append((time.time() - taken) * 1000)
                got += 1
            time.sleep(0.002)
        self.assertGreater(got, 100, "about 60 pictures a second")
        self.assertLess(float(np.median(ages)), 20.0, "handed over within a few milliseconds")
        focal = struct.unpack_from("<4f", full, 48)
        self.assertAlmostEqual(focal[0], 273.42, places=1)
        cam1 = np.array(struct.unpack_from("<12f", full, 400)).reshape(3, 4)
        self.assertLess(cam1[0, 3], -0.03, "camera 1 is the left one")
        self.assertGreater(cam1[1, 1], 0.99, "both cameras given in the head's axes")
        self.assertTrue(all(0.2 < a < 0.8 for pair in lumas for a in pair))
        full.close()
        mm.close()

    def test_second_reader_refused(self):
        self.procs.append(start("--pattern", "--half", "--seconds", "15"))
        mm, _ = self.wait_running()
        mm.close()
        second = start("--pattern", "--half", "--seconds", "3")
        out, _ = second.communicate(timeout=20)
        self.assertIn("runs already", out)

    def test_ends_with_its_parent(self):
        parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(40)"])
        self.procs.append(parent)
        reader = start("--pattern", "--half", "--parent", str(parent.pid))
        self.procs.append(reader)
        mm, _ = self.wait_running()
        mm.close()
        parent.kill()
        parent.wait()
        reader.wait(timeout=5)
        self.assertIsNotNone(reader.returncode)


class GeometryTests(unittest.TestCase):
    def test_turned_camera_back_to_head_axes(self):
        steamvr = [[0.999932, 0.000568, 0.011675, -0.032391], [0.000397, -0.999906, 0.014641, 0.000434],
                   [0.011682, -0.014636, -0.999838, -0.05146]]
        m = R.to_head_axes(steamvr)
        np.testing.assert_allclose(m, R.VIVE_PRO_CAM_TO_HEAD[1], atol=1e-6)
        same = R.to_head_axes(R.VIVE_PRO_CAM_TO_HEAD[0])
        np.testing.assert_allclose(same, R.VIVE_PRO_CAM_TO_HEAD[0], atol=1e-9)

    def test_pose_between_readings(self):
        hist = R.PoseHistory(100)
        for i in range(11):
            yaw = math.radians(i * 3.0)
            m = np.zeros((3, 4))
            m[:, :3] = [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]
            m[:, 3] = [i * 0.01, 1.6, 0]
            hist.add(10.0 + i * 0.001, m)
        p = hist.at(10.0045)
        yaw = math.atan2(p[0, 2], p[0, 0])
        self.assertAlmostEqual(math.degrees(yaw), 13.5, places=3)
        self.assertAlmostEqual(p[0, 3], 0.045, places=6)
        self.assertIsNone(hist.at(9.0), "older than the history")
        self.assertIsNone(hist.at(10.1), "newer than the history")

    def test_lag_of_steamvr_pose_found(self):
        hist = R.PoseHistory(3000)
        lag = R.LagEstimate()

        def head(t):
            yaw = math.radians(60.0) * math.sin(2 * math.pi * t / 2.0)
            m = np.zeros((3, 4))
            m[:, :3] = [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]
            m[:, 3] = [0, 1.6, 0]
            return m

        for i in range(2500):
            hist.add(i * 0.001, head(i * 0.001))
        for j in range(20):
            t = 0.3 + j * 0.09
            lag.add(hist, t, head(t + 0.024))
        self.assertAlmostEqual(lag.value, 24.0, delta=2.0)

    def test_test_room_where_the_lens_puts_it(self):
        room = R.TestRoom(1224, 1840, R.VIVE_PRO_CAM_TO_HEAD, R.VIVE_PRO_LENS)
        head = np.zeros((3, 4))
        a = math.radians(-50.0)
        head[:, :3] = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
        head[:, 3] = [0.0, 1.6, 1.3]
        pic = room.draw(head)
        for k in (0, 1):
            (f, c) = R.VIVE_PRO_LENS[k]
            u, v = project(R.VIVE_PRO_CAM_TO_HEAD[k], head, f, c, np.array([0.0, 0.0, 0.0]))
            self.assertTrue(0 <= u < 1224 and 0 <= v < 920, (k, u, v))
            px = pic[int(round(v)) + 920 * k, int(round(u))]
            self.assertGreater(int(px[0]), 180, (k, u, v, px))
            self.assertLess(int(px[1]), 80, (k, u, v, px))


if __name__ == "__main__":
    unittest.main()
