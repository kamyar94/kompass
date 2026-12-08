"""Probes whether the VIVE Pro's front cameras can be read through SteamVR's OpenVR library"""

import argparse
import ctypes
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "05_Data", "HeadsetCamera")
VRPATHS = os.path.join(os.environ.get("LOCALAPPDATA", ""), "openvr", "openvrpaths.vrpath")
FALLBACK_RUNTIME = r"D:\Program Files (x86)\Steam\steamapps\common\SteamVR"
BACKGROUND = 3                       # EVRApplicationType
STANDING = 1
HMD = 0                              # the headset is always device 0
UNDISTORTED = 1                      # EVRTrackedCameraFrameType
INIT_ERRORS = {121: "SteamVR is not running", 108: "no headset found", 126: "the headset is not connected",
               110: "SteamVR is not installed"}
CAMERA_ERRORS = {0: "none", 100: "operation failed", 101: "invalid handle", 102: "invalid frame header version",
                 103: "out of handles", 104: "IPC failure", 105: "not supported for this device",
                 106: "shared memory failure", 107: "frame buffering failure", 108: "stream setup failure",
                 109: "invalid GL texture id", 110: "invalid shared texture handle", 111: "failed to get GL texture id",
                 112: "shared texture failure", 113: "no frame available", 114: "invalid argument",
                 115: "invalid frame buffer size"}


class Vec2(ctypes.Structure):
    _fields_ = [("v", ctypes.c_float * 2)]


class Pose(ctypes.Structure):        # TrackedDevicePose_t
    _fields_ = [("m", (ctypes.c_float * 4) * 3), ("vel", ctypes.c_float * 3), ("avel", ctypes.c_float * 3),
                ("result", ctypes.c_int), ("valid", ctypes.c_bool), ("connected", ctypes.c_bool)]


class FrameHeader(ctypes.Structure):  # CameraVideoStreamFrameHeader_t
    _fields_ = [("type", ctypes.c_int), ("width", ctypes.c_uint32), ("height", ctypes.c_uint32),
                ("bpp", ctypes.c_uint32), ("sequence", ctypes.c_uint32), ("pose", Pose),
                ("exposure", ctypes.c_uint64)]


def runtime_folder():
    try:
        with open(VRPATHS, encoding="utf-8") as f:
            return json.load(f)["runtime"][0]
    except (OSError, ValueError, KeyError, IndexError):
        return FALLBACK_RUNTIME


def log_lines(runtime):
    logs = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(runtime))), "logs", "vrserver.txt")
    out = []
    try:
        with open(logs, encoding="utf-8", errors="replace") as f:
            for line in f:
                if re.search(r"TrackedCamera|InitTrackedCamera|Camera services", line):
                    out.append(line.strip())
    except OSError:
        pass
    return out[-8:]


def probe(seconds):
    rt = runtime_folder()
    result = {"ok": False, "message": "", "steamvr_running": False, "has_camera": False, "width": 0, "height": 0,
              "bytes": 0, "cameras": [], "frames": 0, "fps": 0.0, "picture": "", "log": log_lines(rt),
              "runtime": rt, "interface": ""}
    dll = os.path.join(rt, "bin", "win64", "openvr_api.dll")
    if not os.path.exists(dll):
        result["message"] = "SteamVR's OpenVR library was not found."
        return result
    os.add_dll_directory(os.path.dirname(dll))
    api = ctypes.CDLL(dll)
    api.VR_InitInternal2.restype = ctypes.c_uint32
    api.VR_InitInternal2.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p]
    api.VR_GetGenericInterface.restype = ctypes.c_void_p
    api.VR_GetGenericInterface.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    err = ctypes.c_int(0)
    api.VR_InitInternal2(ctypes.byref(err), BACKGROUND, None)
    if err.value != 0:
        result["message"] = INIT_ERRORS.get(err.value, f"SteamVR could not be joined (error {err.value})") + "."
        return result
    result["steamvr_running"] = True
    try:
        table = api.VR_GetGenericInterface(b"FnTable:IVRTrackedCamera_006", ctypes.byref(err))
        if not table:
            result["message"] = "This SteamVR does not offer the tracked-camera interface (version 6)."
            return result
        result["interface"] = "IVRTrackedCamera_006"
        s = ctypes.cast(table, ctypes.POINTER(ctypes.c_void_p))
        I, U, P = ctypes.c_int, ctypes.c_uint32, ctypes.POINTER
        has_camera = ctypes.CFUNCTYPE(I, U, P(ctypes.c_bool))(s[1])
        frame_size = ctypes.CFUNCTYPE(I, U, I, P(U), P(U), P(U))(s[2])
        intrinsics = ctypes.CFUNCTYPE(I, U, U, I, P(Vec2), P(Vec2))(s[3])
        acquire = ctypes.CFUNCTYPE(I, U, P(ctypes.c_uint64))(s[5])
        release = ctypes.CFUNCTYPE(I, ctypes.c_uint64)(s[6])
        frame = ctypes.CFUNCTYPE(I, ctypes.c_uint64, I, ctypes.c_void_p, U, P(FrameHeader), U)(s[7])
        set_space = ctypes.CFUNCTYPE(None, I)(s[12])
        has = ctypes.c_bool(False)
        e = has_camera(HMD, ctypes.byref(has))
        result["has_camera"] = bool(has.value) and e == 0
        if not result["has_camera"]:
            result["message"] = ("SteamVR reports no camera on the headset" +
                                 (f" ({CAMERA_ERRORS.get(e, e)})" if e else "") +
                                 ". Turn on the camera in SteamVR's settings and check that the headset's camera is connected.")
            return result
        w, h, n = U(0), U(0), U(0)
        e = frame_size(HMD, UNDISTORTED, ctypes.byref(w), ctypes.byref(h), ctypes.byref(n))
        result.update(width=w.value, height=h.value, bytes=n.value)
        for cam in (0, 1):
            f, c = Vec2(), Vec2()
            if intrinsics(HMD, cam, UNDISTORTED, ctypes.byref(f), ctypes.byref(c)) == 0:
                result["cameras"].append({"focal": [round(f.v[0], 2), round(f.v[1], 2)], "centre": [round(c.v[0], 2), round(c.v[1], 2)]})
        set_space(STANDING)
        handle = ctypes.c_uint64(0)
        e = acquire(HMD, ctypes.byref(handle))
        if e != 0 or not handle.value:
            result["message"] = f"The camera's picture stream could not be opened ({CAMERA_ERRORS.get(e, e)})."
            return result
        buf = (ctypes.c_uint8 * n.value)()
        header = FrameHeader()
        last_seq, frames, t0, picture = None, 0, time.time(), None
        while time.time() - t0 < seconds:
            e = frame(handle.value, UNDISTORTED, buf, n.value, ctypes.byref(header), ctypes.sizeof(FrameHeader))
            if e == 0 and header.sequence != last_seq:
                last_seq = header.sequence
                frames += 1
                picture = np.frombuffer(buf, np.uint8).reshape(h.value, w.value, -1).copy()
            time.sleep(0.005)
        release(handle.value)
        result["frames"] = frames
        result["fps"] = round(frames / max(1e-3, seconds), 1)
        if picture is not None:
            import cv2
            os.makedirs(OUT, exist_ok=True)
            path = os.path.join(OUT, time.strftime("headset_camera_%Y-%m-%d_%H%M%S.png"))
            cv2.imwrite(path, cv2.cvtColor(picture, cv2.COLOR_RGBA2BGR) if picture.shape[2] == 4 else picture)
            result["picture"] = path
        result["ok"] = frames > 0
        result["message"] = (f"The headset's cameras work: {w.value} x {h.value} pictures at about {result['fps']} a second."
                             if frames else "The cameras answered but sent no picture: SteamVR pauses them while the headset is not worn. Put it on and run this again.")
        return result
    finally:
        api.VR_ShutdownInternal()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Can the VIVE Pro's cameras be read through SteamVR?")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args(argv)
    r = probe(args.seconds)
    print(r["message"], flush=True)
    for line in r["log"]:
        print("  SteamVR log: " + line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "last_probe.json"), "w", encoding="utf-8") as f:
        json.dump(dict(r, when=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
    print("RESULT " + json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
