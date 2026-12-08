"""Headset camera reader"""

import argparse
import ctypes
import json
import math
import mmap
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_headset_camera as P  # noqa: E402  (runtime folder, structures)

NAME = "ITE_HeadsetCamera2"
VERSION = 2
HEADER = 4096
SLOTS = 3
SLOT_HEAD = 512
SLOT_STRIDE = 192
FORMAT_I420 = 1
STARTING, RUNNING, WAITING, NO_STEAMVR, NO_CAMERA, FAILED, STOPPED = range(7)
UNDISTORTED = 1
WAIT_S = 0.5
CAMERAS_JSON = os.path.join(P.OUT, "vive_pro_cameras.json")

VIVE_PRO_CAM_TO_HEAD = [
    [[0.999717, 0.004742, -0.023317, 0.032522], [-0.004963, 0.999943, -0.009414, 0.0], [0.023271, 0.009527, 0.999684, -0.05]],
    [[0.999932, -0.000568, -0.011675, -0.032391], [0.000397, 0.999906, -0.014641, 0.000434], [0.011682, 0.014636, 0.999838, -0.05146]],
]
VIVE_PRO_LENS = [((273.42, 273.313), (613.699, 460.327)), ((273.248, 273.42), (613.397, 461.003))]
PROP_CAMERA_TO_HEAD = 2016
PROP_CAMERAS_TO_HEAD = 2055
TAG_MATRIX34 = 20


def alive(pid):
    if not pid:
        return True
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x00100000, False, int(pid))          # SYNCHRONIZE
    if not h:
        return False
    try:
        return k.WaitForSingleObject(h, 0) == 0x102           # WAIT_TIMEOUT
    finally:
        k.CloseHandle(h)


def to_head_axes(m):
    """A camera-to-head transform as OpenVR's head gives its own axes"""
    m = np.asarray(m, dtype=np.float64).reshape(3, 4).copy()
    if m[1, 1] < 0 and m[2, 2] < 0:
        m[:, 1] *= -1.0
        m[:, 2] *= -1.0
    return m


def mat_to_quat(r):
    """3 x 3 rotation to a quaternion"""
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, s):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + s * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - s) * th) * a + math.sin(s * th) * b) / math.sin(th)


def angle_between(ra, rb):
    """Angle between two rotations"""
    c = (np.trace(ra.T @ rb) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


class PoseHistory:
    """The head's poses as read, with the performance counter's time, for the pose at any recent instant"""

    def __init__(self, size=2000):
        self.t = np.zeros(size)
        self.m = np.zeros((size, 3, 4))
        self.n = 0
        self.i = 0
        self.size = size

    def add(self, t, m):
        self.t[self.i] = t
        self.m[self.i] = m
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def at(self, t):
        """The pose at time t, between the two poses read around it"""
        if self.n < 2:
            return None
        idx = (self.i - 1 - np.arange(self.n)) % self.size
        ts = self.t[idx]
        if t > ts[0] + 0.004 or t < ts[-1]:
            return None
        k = int(np.searchsorted(-ts, -t))                          # first one not newer than t
        k = min(max(k, 1), self.n - 1)
        a, b = idx[k], idx[k - 1]                                 # a older, b newer
        ta, tb = self.t[a], self.t[b]
        s = 0.0 if tb - ta < 1e-6 else min(1.0, max(0.0, (t - ta) / (tb - ta)))
        qa, qb = mat_to_quat(self.m[a][:, :3]), mat_to_quat(self.m[b][:, :3])
        out = np.zeros((3, 4))
        out[:, :3] = quat_to_mat(slerp(qa, qb, s))
        out[:, 3] = self.m[a][:, 3] + s * (self.m[b][:, 3] - self.m[a][:, 3])
        return out

    def speed(self, t, dt=0.02):
        """How fast the head turns about time t"""
        a, b = self.at(t - dt), self.at(t)
        if a is None or b is None:
            return 0.0
        return angle_between(a[:, :3], b[:, :3]) / dt


class LagEstimate:
    """Estimates how much later SteamVR's pose is than the picture's exposure, by matching history"""

    def __init__(self):
        self.samples = []

    def add(self, history, exposure_t, frame_pose):
        if history.speed(exposure_t) < math.radians(25):
            return
        best, best_err = None, None
        r = frame_pose[:, :3]
        for ms in range(-80, 82, 2):
            p = history.at(exposure_t + ms / 1000.0)
            if p is None:
                continue
            e = angle_between(p[:, :3], r)
            if best_err is None or e < best_err:
                best, best_err = ms, e
        if best is not None and abs(best) < 80:
            self.samples.append(best)
            self.samples = self.samples[-60:]

    @property
    def value(self):
        return float(np.median(self.samples)) if len(self.samples) >= 5 else float("nan")


# shared memory

class Shared:
    """The shared memory and its header"""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.frame = width * height * 3 // 2
        self.size = HEADER + SLOTS * self.frame
        self.mm = mmap.mmap(-1, self.size, tagname=NAME)
        magic, _, pid, _ = struct.unpack_from("<4sIII", self.mm, 0)
        beat = struct.unpack_from("<d", self.mm, 40)[0]
        if magic == b"ITEC" and pid != os.getpid() and alive(pid) and time.time() - beat < 3.0:
            self.mm.close()
            raise RuntimeError(f"a reader runs already (process {pid})")
        self.mm[0:HEADER] = b"\0" * HEADER
        struct.pack_into("<4sIII", self.mm, 0, b"ITEC", VERSION, os.getpid(), STARTING)
        struct.pack_into("<IIIi", self.mm, 16, width, height, SLOTS, -1)
        struct.pack_into("<I", self.mm, 84, FORMAT_I420)
        struct.pack_into("<f", self.mm, 448, float("nan"))
        self.published = 0
        self.slot = -1
        self.frames = [np.frombuffer(self.mm, dtype=np.uint8, count=self.frame, offset=HEADER + i * self.frame).reshape(height * 3 // 2, width)
                       for i in range(SLOTS)]

    def state(self, s, message=""):
        struct.pack_into("<I", self.mm, 12, s)
        data = message.encode("utf-8")[:255]
        self.mm[88:88 + 256] = data + b"\0" * (256 - len(data))

    def beat(self, fps=None):
        struct.pack_into("<d", self.mm, 40, time.time())
        if fps is not None:
            struct.pack_into("<f", self.mm, 80, fps)

    def lens(self, focal, centre):
        struct.pack_into("<4f", self.mm, 48, *focal)
        struct.pack_into("<4f", self.mm, 64, *centre)

    def cameras(self, transforms, from_steamvr):
        struct.pack_into("<II", self.mm, 344, 1 if from_steamvr else 0, 0)
        for k, m in enumerate(transforms[:2]):
            struct.pack_into("<12f", self.mm, 352 + 48 * k, *np.asarray(m, dtype=np.float64).reshape(12))

    def lag(self, ms, samples, unit):
        struct.pack_into("<fIf", self.mm, 448, ms, samples, unit)

    def next_frame(self):
        """The picture of the slot to fill next"""
        return self.frames[(self.slot + 1) % SLOTS]

    def publish(self, seq, taken, exposure, delay_ms, pose_valid, pose, exp_valid, exp_pose):
        k = (self.slot + 1) % SLOTS
        f = self.frames[k]
        h = self.h
        y = f[:h]
        luma0 = float(y[:h // 2:8, ::8].mean()) / 255.0
        luma1 = float(y[h // 2::8, ::8].mean()) / 255.0
        uv = f[h:].reshape(-1)
        quarter = uv.size // 2
        u = float(uv[:quarter:61].mean()) / 255.0 - 0.5
        v = float(uv[quarter::61].mean()) / 255.0 - 0.5
        base = SLOT_HEAD + SLOT_STRIDE * k
        struct.pack_into("<QdQfI12f", self.mm, base, seq, taken, exposure, delay_ms, 1 if pose_valid else 0, *pose)
        struct.pack_into("<I12f", self.mm, base + 80, 1 if exp_valid else 0, *exp_pose)
        struct.pack_into("<4f", self.mm, base + 132, luma0, luma1, u, v)
        self.slot = k
        self.published += 1
        struct.pack_into("<iQ", self.mm, 28, k, self.published)

    def close(self):
        try:
            self.state(STOPPED, "Stopped.")
            self.frames = None
            self.mm.close()
        except (ValueError, OSError, BufferError):
            pass


class ExposureClock:
    """Converts SteamVR's exposure time to this computer's performance counter seconds"""

    def __init__(self):
        self.scale = None
        freq = ctypes.c_int64()
        ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(freq))
        self.ticks = float(freq.value)

    def now(self):
        c = ctypes.c_int64()
        ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(c))
        return c.value / self.ticks

    def seconds(self, exposure):
        """The exposure on the performance counter's clock, or None while the unit is not known"""
        if not exposure:
            return None
        if self.scale is None:
            now = self.now()
            for scale in (1e-6, 1e-9, 1.0 / self.ticks, 1e-7):
                if 0.0 <= now - exposure * scale < 0.5:
                    self.scale = scale
                    break
            if self.scale is None:
                return None
        return exposure * self.scale

    def delay_ms(self, exposure):
        t = self.seconds(exposure)
        return -1.0 if t is None else (self.now() - t) * 1000.0


# test pictures

class TestRoom:
    """A room drawn as the two cameras see it"""

    def __init__(self, width, height, cam_to_head, lens):
        self.w, self.h = width, height
        self.cams = [np.asarray(m) for m in cam_to_head]
        hh = height // 2
        ys, xs = np.mgrid[0:hh, 0:width].astype(np.float32)
        self.rays = []
        for (f, c) in lens:
            d = np.stack([(xs - c[0]) / f[0], -(ys - c[1]) / f[1], -np.ones_like(xs)], -1)   # camera axes
            self.rays.append(d.reshape(-1, 3))

    @staticmethod
    def head(t):
        yaw = math.radians(20.0) * math.sin(2 * math.pi * t / 8.0)
        c, s = math.cos(yaw), math.sin(yaw)
        m = np.zeros((3, 4))
        m[:, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        m[:, 3] = [0.0, 1.6, 0.0]
        return m

    def draw(self, head):
        out = np.empty((self.h, self.w, 4), np.uint8)
        out[..., 3] = 255
        hh = self.h // 2
        for k in (0, 1):
            cam = self.cams[k]
            r = head[:, :3] @ cam[:, :3]
            o = head[:, :3] @ cam[:, 3] + head[:, 3]
            d = self.rays[k] @ r.T.astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                tf = np.where(d[:, 1] < -1e-4, -o[1] / d[:, 1], np.inf)
                tx = np.where(np.abs(d[:, 0]) > 1e-4, (np.sign(d[:, 0]) * 2.5 - o[0]) / d[:, 0], np.inf)
                tz = np.where(np.abs(d[:, 2]) > 1e-4, (np.sign(d[:, 2]) * 2.5 - o[2]) / d[:, 2], np.inf)
            tw = np.minimum(tx, tz)
            t = np.minimum(tf, tw)
            p = o + d * t[:, None]
            floor = tf <= tw
            check = ((np.floor(p[:, 0] / 0.5) + np.floor(p[:, 2] / 0.5)) % 2 == 0)
            disc = (p[:, 0] ** 2 + p[:, 2] ** 2) < 0.15 ** 2
            along = np.where(tx < tz, p[:, 2], p[:, 0])
            stripe = (np.floor(along / 0.25) % 2 == 0)
            band = (np.abs(p[:, 1] - 1.0) < 0.05)
            g = np.where(floor, np.where(check, 200, 70), np.where(stripe, 170, 110))
            g = np.where(~floor & band, 230, g)
            rgb = np.stack([g, g, g], -1).astype(np.uint8)
            rgb[floor & disc] = (220, 40, 40)
            rgb[~floor & band] = (60, 120, 220)
            out[k * hh:(k + 1) * hh, :, :3] = rgb.reshape(hh, self.w, 3)
        return out


def pattern(args):
    import cv2
    w, h = (612, 920) if args.half else (1224, 1840)
    k = 2 if args.half else 1
    lens = [((f[0] / k, f[1] / k), ((c[0] + 0.5) / k - 0.5, (c[1] + 0.5) / k - 0.5)) for f, c in VIVE_PRO_LENS]
    try:
        shared = Shared(w, h)
    except RuntimeError as e:
        print(f"[reader] {e}", flush=True)
        return 0
    shared.lens([lens[0][0][0], lens[0][0][1], lens[1][0][0], lens[1][0][1]], [lens[0][1][0], lens[0][1][1], lens[1][1][0], lens[1][1][1]])
    shared.cameras(VIVE_PRO_CAM_TO_HEAD, False)
    shared.state(STARTING, "Drawing the test pictures.")
    small = [((f[0] / 2, f[1] / 2), ((c[0] + 0.5) / 2 - 0.5, (c[1] + 0.5) / 2 - 0.5)) for f, c in VIVE_PRO_LENS]
    room = TestRoom(612, 920, VIVE_PRO_CAM_TO_HEAD, small)
    steps, period_s = 32, 8.0
    pictures, heads = [], []
    for i in range(steps):
        shared.beat()
        head = TestRoom.head(i * period_s / steps)
        pic = room.draw(head)
        if k == 1:
            pic = cv2.resize(pic, (w, h), interpolation=cv2.INTER_LINEAR)
        pictures.append(cv2.cvtColor(pic, cv2.COLOR_RGBA2YUV_I420))
        heads.append(list(head.reshape(12)))
        if not alive(args.parent):
            shared.close()
            return 0
    shared.state(RUNNING, "Test pictures.")
    end = time.time() + args.seconds if args.seconds else None
    seq, count, since, start = 0, 0, time.time(), time.time()
    period = 1.0 / max(1.0, args.pattern_fps)
    try:
        while alive(args.parent) and (end is None or time.time() < end):
            t0 = time.time()
            i = int((t0 - start) * steps / period_s) % steps
            np.copyto(shared.next_frame(), pictures[i])
            seq += 1
            shared.publish(seq, time.time(), 0, -1.0, True, heads[i], True, heads[i])
            count += 1
            now = time.time()
            if now - since >= 1.0:
                shared.beat(count / (now - since))
                count, since = 0, now
            else:
                shared.beat()
            time.sleep(max(0.0, period - (time.time() - t0)))
        return 0
    finally:
        shared.close()


# SteamVR

class Matrix34(ctypes.Structure):
    _fields_ = [("m", (ctypes.c_float * 4) * 3)]


class System:
    """The few IVRSystem calls used"""

    def __init__(self, api):
        err = ctypes.c_int(0)
        table = None
        for version in (22, 21, 20, 19):
            table = api.VR_GetGenericInterface(f"FnTable:IVRSystem_{version:03d}".encode(), ctypes.byref(err))
            if table:
                break
        if not table:
            raise RuntimeError("this SteamVR offers no known IVRSystem version")
        s = ctypes.cast(table, ctypes.POINTER(ctypes.c_void_p))
        U, I, PI = ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        self._poses = ctypes.CFUNCTYPE(None, I, ctypes.c_float, ctypes.POINTER(P.Pose), U)(s[11])
        self._m34 = ctypes.CFUNCTYPE(Matrix34, U, I, PI)(s[25])
        self._array = ctypes.CFUNCTYPE(U, U, I, U, ctypes.c_void_p, U, PI)(s[26])
        self._pose = (P.Pose * 1)()

    def head(self):
        self._poses(P.STANDING, 0.0, self._pose, 1)
        p = self._pose[0]
        if not p.valid:
            return None
        return np.array([[p.m[r][c] for c in range(4)] for r in range(3)])

    def camera_to_head(self):
        """Each camera's place on the headset, in the head's axes"""
        err = ctypes.c_int(0)
        buf = (ctypes.c_float * 48)()
        n = self._array(P.HMD, PROP_CAMERAS_TO_HEAD, TAG_MATRIX34, buf, ctypes.sizeof(buf), ctypes.byref(err))
        if err.value == 0 and n >= 96:
            vals = list(buf)
            return [to_head_axes(vals[12 * k:12 * k + 12]) for k in range(n // 48)]
        m = self._m34(P.HMD, PROP_CAMERA_TO_HEAD, ctypes.byref(err))
        if err.value == 0:
            first = to_head_axes([m.m[r][c] for r in range(3) for c in range(4)])
            second = first.copy()
            second[0, 3] = -first[0, 3]
            return [first, second]
        return None


def save_cameras(transforms, lens, size):
    try:
        os.makedirs(P.OUT, exist_ok=True)
        data = {"saved": time.strftime("%Y-%m-%d %H:%M:%S"), "picture": list(size), "layout": "camera 0 on top",
                "note": "camera to head: OpenVR 3 x 4 rows, head axes (x right, y up, -z ahead); camera 0 is the right one",
                "cameras": [{"camera_to_head": np.round(np.asarray(m), 6).tolist(), "focal": list(f), "centre": list(c)}
                            for m, (f, c) in zip(transforms, lens)]}
        with open(CAMERAS_JSON, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
    except OSError:
        pass


def run(args):
    if args.pattern:
        return pattern(args)
    rt = P.runtime_folder()
    dll = os.path.join(rt, "bin", "win64", "openvr_api.dll")
    shared = None
    try:
        os.add_dll_directory(os.path.dirname(dll))
        api = ctypes.CDLL(dll)
    except OSError as e:
        print(f"[reader] SteamVR's library could not be loaded: {e}", flush=True)
        return 1
    api.VR_InitInternal2.restype = ctypes.c_uint32
    api.VR_InitInternal2.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p]
    api.VR_GetGenericInterface.restype = ctypes.c_void_p
    api.VR_GetGenericInterface.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    end = time.time() + args.seconds if args.seconds else None
    w, h = (612, 920) if args.half else (1224, 1840)
    try:
        shared = Shared(w, h)
    except RuntimeError as e:
        print(f"[reader] {e}", flush=True)
        return 0
    told = None
    try:
        while alive(args.parent) and (end is None or time.time() < end):
            err = ctypes.c_int(0)
            api.VR_InitInternal2(ctypes.byref(err), P.BACKGROUND, None)
            if err.value != 0:
                msg = P.INIT_ERRORS.get(err.value, f"SteamVR could not be joined (error {err.value})") + "."
                shared.state(NO_STEAMVR, msg)
                if told != msg:
                    print(f"[reader] {msg}", flush=True)
                    told = msg
                for _ in range(30):
                    shared.beat()
                    time.sleep(0.1)
                continue
            try:
                code = stream(api, shared, args, end)
            finally:
                api.VR_ShutdownInternal()
            if code is not None:
                return code
        return 0
    finally:
        if shared is not None:
            shared.close()


def stream(api, shared, args, end):
    import cv2
    err = ctypes.c_int(0)
    table = api.VR_GetGenericInterface(b"FnTable:IVRTrackedCamera_006", ctypes.byref(err))
    if not table:
        shared.state(NO_CAMERA, "This SteamVR offers no camera interface.")
        return 2
    system = System(api)
    s = ctypes.cast(table, ctypes.POINTER(ctypes.c_void_p))
    I, U, Pp = ctypes.c_int, ctypes.c_uint32, ctypes.POINTER
    has_camera = ctypes.CFUNCTYPE(I, U, Pp(ctypes.c_bool))(s[1])
    frame_size = ctypes.CFUNCTYPE(I, U, I, Pp(U), Pp(U), Pp(U))(s[2])
    intrinsics = ctypes.CFUNCTYPE(I, U, U, I, Pp(P.Vec2), Pp(P.Vec2))(s[3])
    acquire = ctypes.CFUNCTYPE(I, U, Pp(ctypes.c_uint64))(s[5])
    release = ctypes.CFUNCTYPE(I, ctypes.c_uint64)(s[6])
    frame = ctypes.CFUNCTYPE(I, ctypes.c_uint64, I, ctypes.c_void_p, U, Pp(P.FrameHeader), U)(s[7])
    set_space = ctypes.CFUNCTYPE(None, I)(s[12])
    has = ctypes.c_bool(False)
    if has_camera(P.HMD, ctypes.byref(has)) != 0 or not has.value:
        shared.state(NO_CAMERA, "SteamVR finds no camera on the headset. Turn on its camera in SteamVR's settings and restart SteamVR.")
        time.sleep(3)
        return None
    w, h, n = U(0), U(0), U(0)
    frame_size(P.HMD, UNDISTORTED, ctypes.byref(w), ctypes.byref(h), ctypes.byref(n))
    k = 2 if shared.w * 2 == w.value else 1
    if (w.value // k, h.value // k) != (shared.w, shared.h):
        shared.state(FAILED, f"The camera's pictures are {w.value} x {h.value}, not the size expected.")
        return 3
    focal, centre, lens = [], [], []
    for cam in (0, 1):
        f, c = P.Vec2(), P.Vec2()
        intrinsics(P.HMD, cam, UNDISTORTED, ctypes.byref(f), ctypes.byref(c))
        fx, fy = f.v[0] / k, f.v[1] / k
        cx, cy = (c.v[0] + 0.5) / k - 0.5, (c.v[1] + 0.5) / k - 0.5
        focal += [fx, fy]
        centre += [cx, cy]
        lens.append(((fx, fy), (cx, cy)))
    shared.lens(focal, centre)
    transforms = system.camera_to_head()
    from_steamvr = transforms is not None and len(transforms) >= 2
    if not from_steamvr:
        transforms = [np.asarray(m) for m in VIVE_PRO_CAM_TO_HEAD]
    shared.cameras(transforms, from_steamvr)
    if from_steamvr:
        save_cameras(transforms, lens, (shared.w, shared.h))
    set_space(P.STANDING)
    handle = ctypes.c_uint64(0)
    if acquire(P.HMD, ctypes.byref(handle)) != 0 or not handle.value:
        shared.state(FAILED, "The headset's camera stream could not be opened.")
        time.sleep(3)
        return None
    buf = (ctypes.c_uint8 * n.value)()
    view = np.frombuffer(buf, dtype=np.uint8).reshape(h.value, w.value, 4)
    header = P.FrameHeader()
    size = ctypes.sizeof(P.FrameHeader)
    clock = ExposureClock()
    history = PoseHistory()
    lag = LagEstimate()
    header_only = True
    last_seq, last_new, count, since, frames = None, time.time(), 0, time.time(), 0
    shared.state(WAITING, "Waiting for the cameras' first picture.")
    print(f"[reader] streaming {w.value} x {h.value}, shared as {shared.w} x {shared.h} I420; camera places "
          f"{'from SteamVR' if from_steamvr else 'as stored'}", flush=True)
    try:
        while alive(args.parent) and (end is None or time.time() < end):
            head = system.head()
            if head is not None:
                history.add(clock.now(), head)
            if header_only:
                e = frame(handle.value, UNDISTORTED, None, 0, ctypes.byref(header), size)
                if e not in (0, 113):
                    header_only = False
                    print(f"[reader] the header alone is refused (error {e}); copying each picture", flush=True)
                    continue
                fresh = e == 0 and header.sequence != last_seq
                if fresh:
                    e = frame(handle.value, UNDISTORTED, buf, n.value, ctypes.byref(header), size)
                    fresh = e == 0
            else:
                e = frame(handle.value, UNDISTORTED, buf, n.value, ctypes.byref(header), size)
                fresh = e == 0 and header.sequence != last_seq
            now = time.time()
            if fresh:
                last_seq = header.sequence
                last_new = now
                dst = shared.next_frame()
                if k > 1:
                    cv2.cvtColor(cv2.resize(view, (shared.w, shared.h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGBA2YUV_I420, dst=dst)
                else:
                    cv2.cvtColor(view, cv2.COLOR_RGBA2YUV_I420, dst=dst)
                m = np.array([[header.pose.m[r][c] for c in range(4)] for r in range(3)])
                t_exp = clock.seconds(header.exposure)
                at = history.at(t_exp) if t_exp is not None else None
                if at is not None and header.pose.valid and frames % 3 == 0:
                    lag.add(history, t_exp, m)
                frames += 1
                shared.publish(header.sequence, now, header.exposure, clock.delay_ms(header.exposure), header.pose.valid,
                               list(m.reshape(12)), at is not None, list((at if at is not None else m).reshape(12)))
                count += 1
                shared.state(RUNNING, "")
            elif now - last_new > WAIT_S:
                shared.state(WAITING, "The cameras send nothing: they start when the headset is worn.")
            if now - since >= 1.0:
                shared.beat(count / (now - since))
                shared.lag(lag.value, len(lag.samples), clock.scale or 0.0)
                count, since = 0, now
            else:
                shared.beat()
            time.sleep(0.001 if header_only else 0.004)
        return 0
    finally:
        release(handle.value)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The headset's cameras into shared memory for the trainer")
    ap.add_argument("--parent", type=int, default=0, help="end when this process ends")
    ap.add_argument("--half", action="store_true", help="share the pictures at half size (612 x 920 for both)")
    ap.add_argument("--seconds", type=float, default=0.0, help="end after this long (0: run on)")
    ap.add_argument("--pattern", action="store_true", help="test pictures without SteamVR")
    ap.add_argument("--pattern-fps", type=float, default=60.0, help="test pictures a second")
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
