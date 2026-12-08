import argparse
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "05_Data", "Calibration", "AnchorBoards")

DICTIONARY = cv2.aruco.DICT_5X5_50
MARKER_M = 0.085
GAP_M = 0.012
GRID = (2, 2)
ANCHORS = {"A": [0, 1, 2, 3], "B": [4, 5, 6, 7], "C": [8, 9, 10, 11]}
SIDE_M = GRID[0] * MARKER_M + (GRID[0] - 1) * GAP_M          # 0.182 m
MAX_DISTANCE_M = 2.5      # read from up to this far
LINK_DISTANCE_M = 1.8
MIN_MARKERS = 2
MAX_RMS_PX = 2.0

LETTER_MM = (215.9, 279.4)
FIELD_MM = 8.0
DPI = 300


def dictionary():
    return cv2.aruco.getPredefinedDictionary(DICTIONARY)


def board(name):
    return cv2.aruco.GridBoard(GRID, MARKER_M, GAP_M, dictionary(), np.array(ANCHORS[name], dtype=np.int32))


def anchor_of(code):
    for name, ids in ANCHORS.items():
        if code in ids:
            return name
    return None


def mm_px(mm, dpi=DPI):
    return int(round(mm / 25.4 * dpi))


def grid_image(name, side_px):
    """The anchor's 2 x 2 grid printed white on black"""
    return 255 - board(name).generateImage((side_px, side_px), marginSize=0, borderBits=1)


DOT_MM = 15.0
DOTS = {"A": 1, "B": 2, "C": 3}


def page(name, dpi=DPI):
    """Page 1, the sheet that goes up"""
    W, H = mm_px(LETTER_MM[0], dpi), mm_px(LETTER_MM[1], dpi)
    img = np.full((H, W), 255, np.uint8)
    side = mm_px(SIDE_M * 1000, dpi)
    field = mm_px(FIELD_MM, dpi)
    x0, y0 = (W - side) // 2, mm_px(30, dpi)
    img[y0 - field:y0 + side + field, x0 - field:x0 + side + field] = 0
    img[y0:y0 + side, x0:x0 + side] = grid_image(name, side)
    y = y0 + side + field + mm_px(22, dpi)
    a = mm_px(28, dpi)
    b = a + mm_px(100, dpi)
    thick = max(2, mm_px(0.6, dpi))
    cv2.line(img, (a, y), (b, y), 0, thick)
    for x in (a, b):
        cv2.line(img, (x, y - mm_px(4, dpi)), (x, y + mm_px(4, dpi)), 0, thick)
    r = mm_px(DOT_MM / 2, dpi)
    for k in range(DOTS[name]):
        cx = b + mm_px(16 + k * (DOT_MM + 6), dpi) + r
        cv2.circle(img, (cx, y), r, 0, -1, cv2.LINE_AA)
    return img


def wrap(text, font, scale, thick, width):
    """The paragraph's lines, broken between words so each fits the width"""
    words, lines, line = text.split(), [], ""
    for w in words:
        trial = (line + " " + w).strip()
        if cv2.getTextSize(trial, font, scale, thick)[0][0] <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines


def instructions(name, dpi=DPI):
    """Page 2"""
    W, H = mm_px(LETTER_MM[0], dpi), mm_px(LETTER_MM[1], dpi)
    img = np.full((H, W), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    s = dpi / 300.0
    body, thick = 1.65 * s, max(2, int(3 * s))
    dots = {1: "one dot", 2: "two dots", 3: "three dots"}[DOTS[name]]
    paragraphs = [
        ("title", f"Quest anchor {name}"),
        ("text", f"The sheet with {dots} beside its line is anchor {name}. One dot is A, two dots B, three dots C."),
        ("text", "For the headset only: the room cameras and the objects ignore it. Optional: the headset links itself "
                 "to the room from the floor board alone."),
        ("step", "1. Print page 1 at actual size (100%). Its line must measure 100 mm."),
        ("step", "2. Tape page 1 flat where the headset sees it while you train, and leave it there."),
        ("step", "3. Put the three sheets on different walls or surfaces, about head height, at least 1 m apart, where "
                 "people watching will not stand in front of them."),
        ("step", "4. Look at the floor board and this sheet together once: the headset learns where the sheet is, and "
                 "uses it when the floor board is out of view."),
        ("step", "5. Keep this page out of the room: its text is not for the cameras."),
    ]
    left, width = mm_px(20, dpi), W - mm_px(40, dpi)
    y = mm_px(32, dpi)
    line_gap = mm_px(7.5, dpi)
    for kind, text in paragraphs:
        if kind == "title":
            cv2.putText(img, text, (left, y), font, 3.0 * s, 0, max(3, int(7 * s)), cv2.LINE_AA)
            y += mm_px(16, dpi)
            continue
        for line in wrap(text, font, body, thick, width):
            cv2.putText(img, line, (left, y), font, body, 0, thick, cv2.LINE_AA)
            y += line_gap
        y += mm_px(4, dpi)
    return img


def write_pages(out=OUT, dpi=DPI):
    """The three PDFs and a picture of each sheet"""
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    files = []
    for name in ANCHORS:
        sheet, note = page(name, dpi), instructions(name, dpi)
        pdf = os.path.join(out, f"Quest anchor {name}.pdf")
        Image.fromarray(sheet).convert("L").save(pdf, "PDF", resolution=float(dpi), save_all=True,
                                                append_images=[Image.fromarray(note).convert("L")])
        png = os.path.join(out, f"Quest anchor {name}.png")
        cv2.imwrite(png, cv2.resize(sheet, (sheet.shape[1] // 3, sheet.shape[0] // 3), interpolation=cv2.INTER_AREA))
        files += [pdf, png]
    return files


def detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.detectInvertedMarker = True
    return cv2.aruco.ArucoDetector(dictionary(), params)


def find(img, det=None):
    """Each anchor seen in one picture"""
    det = det or detector()
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        name = anchor_of(int(i))
        if name is None:
            continue
        b = board(name)
        k = list(ANCHORS[name]).index(int(i))
        obj = np.asarray(b.getObjPoints()[k], float).reshape(4, 3)
        o, p, m = out.get(name, (np.zeros((0, 3)), np.zeros((0, 2)), 0))
        out[name] = (np.vstack([o, obj]), np.vstack([p, c.reshape(4, 2).astype(float)]), m + 1)
    return out


def pose_in_camera(obj, pts, K):
    """The anchor's pose in the camera and its fit, or None"""
    flag = cv2.SOLVEPNP_IPPE if len(obj) == 4 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj, pts, K, None, flags=flag)
    if not ok:
        return None, float("inf")
    rvec, tvec = cv2.solvePnPRefineLM(obj, pts, K, None, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, rms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pages"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    for f in write_pages(a.out):
        print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
