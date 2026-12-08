"""Saves a few headset camera pictures with head pose, lenses and brightness for offline study"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_look as B  # noqa: E402
import headset_camera_reader as R  # noqa: E402


def save(folder, f, i):
    names = []
    for c in (0, 1):
        name = f"pic{i:02d}_cam{c}.png"
        cv2.imwrite(os.path.join(folder, name), f["gray"][c])
        names.append(name)
    return {"files": names, "seq": int(f["seq"]), "taken": f["taken"], "head": np.round(f["head"], 6).tolist(),
            "at_exposure": f["at_exposure"], "K": [np.round(k, 4).tolist() for k in f["K"]],
            "cam_to_head": [np.round(m, 6).tolist() for m in f["cam_to_head"]],
            "mean": [round(float(g.mean()), 1) for g in f["gray"]], "std": [round(float(g.std()), 1) for g in f["gray"]]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Save a few headset camera pictures")
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wait", type=float, default=12.0)
    args = ap.parse_args(argv)
    folder = args.out or os.path.join(R.P.OUT, "captures", time.strftime("%Y-%m-%d_%H%M%S"))
    pictures = B.Pictures()
    reader = None
    out = {"ok": False, "message": "", "folder": folder, "saved": 0}
    try:
        if not (pictures.open() and pictures.alive()):
            pictures.close()
            reader = B.start_reader()
        entries, last, start = [], 0.0, time.time()
        while len(entries) < args.count and time.time() - start < args.wait + args.count * args.every:
            f = pictures.newest() if pictures.open() else None
            if f is None or time.time() - last < args.every:
                time.sleep(0.01)
                continue
            last = time.time()
            os.makedirs(folder, exist_ok=True)
            entries.append(save(folder, f, len(entries)))
        if entries:
            with open(os.path.join(folder, "frames.json"), "w", encoding="utf-8") as fh:
                json.dump({"saved": time.strftime("%Y-%m-%d %H:%M:%S"), "size": [pictures.w, pictures.h // 2], "frames": entries}, fh, indent=1)
            out.update(ok=True, saved=len(entries), message=f"Saved {len(entries)} pictures of both cameras.")
        else:
            s, msg = pictures.state()
            out["message"] = msg or "No picture came: the cameras send pictures only while the headset is worn."
    finally:
        pictures.close()
        if reader is not None and reader.poll() is None:
            reader.terminate()
    print(out["message"], flush=True)
    print("RESULT " + json.dumps(out), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
