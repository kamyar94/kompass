# kompass

Tools that read the floor board and the anchor boards with the headset's camera and link the headset's tracking space
to the board's room, so the trainer, the cameras and the headset share one room.

Part of [konstruct](https://github.com/kamyar94/konstruct); it lives at `Quest3/03_Tools/HeadsetCamera` there.

## What it does

The floor board is the large ChArUco board on the floor (5 x 7 squares of 109.7 mm, `DICT_4X4_50`). It defines the
**board room**: right-handed, y up, metres, origin at the board's corner 1, x along corner 1 to 2, z along corner 1
to 4. The skeleton service (korpus) places the cameras and the Kinect in it; these tools place the headset in it.

**Quest 3.** The trainer saves pictures from the Quest's camera over Link (`frames.jsonl` with each picture's pose and
lens, and `frame_NNN.jpg`). The tools read them:

- **`quest_board_read.py`** reads the board in the still pictures saved at a press: only pictures of the latest
  tracking space, after the room settles, with the head still. One board pose is fitted to every kept picture. A press
  passes with at least 8 pictures that agree within 1.5 cm, a fit within 5 px and the board flat within 3 degrees.
  A failed press gives a `cause` (`no pictures`, `no board`, `too far`, `part in view`, `moving`, `too few`,
  `poor fit`, `not flat`) and a plain `message`. In `serve` mode the trainer keeps it running and asks it one JSON
  line at a time (see Run).
- **`quest_link_fit.py`** solves the link and saves it. `floor` fits the press's board corners to the board's own
  corners and writes `quest_to_board.json` (`p_board = R p_quest + t`), which the headset reader (korpus) reads.
  `board`, `corners` and `wave` give a link to SteamVR's room (`quest_to_steamvr.json`), from the wands' board reading,
  a controller tip touched on the four corners, or a wand and a controller moved together. `old-room` writes the fixed
  conversion of a SteamVR placement into the board room. By default the link turns only about the vertical; `--full`
  fits any rotation. Each saved link is also added to `quest_link_log.jsonl` beside it.
- **`quest_anchors.py`** makes the optional anchor sheets A, B and C: a 2 x 2 grid of 85 mm `DICT_5X5_50` markers with
  12 mm gaps (codes 0 to 3, 4 to 7, 8 to 11), white on black, with 1, 2 or 3 dots to tell them apart and a 100 mm
  ruler. Each PDF's second page holds the instructions. It also gives the anchors' detector and pose, which
  `quest_board_read.py` uses.
- **`quest_marker_check.py`** checks a saved picture folder: the board's corners in the Quest's room and every object's
  pose from its markers, each with a PASS or FAIL line.
- **`quest_board_link.py`** measures the link to SteamVR's room from the board in a picture folder's still pictures and
  the board corners in a SteamVR placement.
- **`quest_training_area.py`** finds the training area: the largest rectangle of 20 cm floor cells, square to the board,
  where two or more cameras see a standing person whole, kept inside the headset's boundary. It reads the cameras'
  board reading and their picture sizes from the camera service.

**VIVE Pro over SteamVR.** These read the VIVE Pro's two front cameras through SteamVR's own OpenVR library
(`openvr_api.dll` of the installed SteamVR):

- **`headset_camera_reader.py`** shares each new picture of both cameras, with the head's pose at the exposure, the
  cameras' lenses and places on the headset, and the brightness, in the named shared memory `ITE_HeadsetCamera2`.
- **`board_look.py`** places the board in SteamVR's room by looking at it for about 3 seconds, and sends the corners to
  the skeleton service (`POST /board_steamvr` on 8452). It starts the reader itself when none runs.
- **`capture_frames.py`** saves a few pictures with the head's pose, lenses and brightness.
- **`probe_headset_camera.py`** says whether the headset's cameras can be read, and saves one picture.

Most tools print a last `RESULT` line, as JSON for the ones the trainer runs.

## Requirements

- Windows 10 or 11, Python 3.11.
- Packages: `numpy`, `opencv-python` (with `cv2.aruco`), `scipy` (`board_look.py`, `quest_board_read.py`,
  `quest_link_fit.py`) and `Pillow` (the anchor PDFs).
- The neighbouring folders in konstruct: `PoseCams` (kamera's `board.py`, the floor board's detector) and
  `ObjectMarkers` (karton's `objects_model.py` and `tracker.py`). `quest_marker_check.py` imports them, and through it
  `quest_board_read.py` and `quest_board_link.py`.
- The Quest tools read pictures the trainer saves from a Quest 3 over Link. The VIVE Pro tools need SteamVR running,
  with the headset's camera turned on in SteamVR's settings.

## Run

```bat
python quest_board_read.py press <folder> [--json out.json]
python quest_board_read.py serve
python quest_link_fit.py floor --quest press.json --space <tracking space id> [--full] [--write] [--link FILE]
python quest_link_fit.py board --quest press.json --steamvr <placement or answer> [--space <id>] [--write]
python quest_link_fit.py corners|wave --samples samples.json [--space <id>] [--write]
python quest_link_fit.py old-room [--placement steamvr_placement.json]
python quest_anchors.py pages [--out FOLDER]
python quest_marker_check.py [picture folder] [--json out.json]
python quest_board_link.py [--session FOLDER] [--out FILE] [--allow-no-space] [--dry]
python quest_training_area.py [--write] [--boundary x,z;x,z;...]

python headset_camera_reader.py [--parent PID] [--half] [--seconds N] [--pattern] [--pattern-fps 60]
python board_look.py [--seconds 3] [--no-post] [--service http://127.0.0.1:8452] [--port 8487] [--preview] [--parent PID] [--no-keep]
python capture_frames.py [--count 6] [--every 0.5] [--out FOLDER] [--wait 12]
python probe_headset_camera.py [--seconds 5]
```

- `quest_link_fit.py` saves only with `--write` and only a good link; `--space` marks the link with the tracking space
  the pictures came from. `--steamvr` takes a `steamvr_placement.json`, the skeleton service's `GET /board_steamvr`
  answer, or a corners file.
- `quest_marker_check.py` reads the newest picture folder under
  `02_Unity/XR_GroupProject_Quest3/Logs/quest_marker_frames` (beside the `Quest3` folder) when none is given.
  `quest_board_link.py` without `--session` waits for the next new folder there and solves it as its pictures come in;
  `--dry` fits and reports only.
- `quest_training_area.py --boundary` gives the headset's boundary in the board room; `--write` saves the area.
- `headset_camera_reader.py --pattern` shares moving test pictures without SteamVR; `--parent` ends the reader when that
  process ends. `board_look.py --preview` only serves what the cameras see, until stopped.

`quest_board_read.py serve` takes one JSON object per line on standard input and answers one line on standard output
(an `"id"` in the request comes back in the answer):

| `cmd` | Request | Answer |
|---|---|---|
| `board` | `file`, `K` (`[fx, fy, cx, cy]`), `flip` | how much of the board one picture shows: `state` `sees`, `part` or `none`, the inner points and the outline |
| `look` | `frames` | the floor board's and each anchor's pose in the Quest's room from a few still pictures |
| `objects` | `frames`, `objects_file`, `ids` | each object's pose in the Quest's room |
| `press` | `folder` | the press read, as `press` above |
| `quit` | | ends the reader |

A picture whose orientation isn't given is tried both ways; the answer's `flipped` says which one read.

## HTTP endpoints

`board_look.py` serves what the headset's cameras see, with what was read drawn on it, on `127.0.0.1:8487` while a
look or a preview runs:

| Method | Path | What it does |
|---|---|---|
| GET | `/view.jpg` | both cameras side by side, with the codes, the board corners and the board's axes drawn |
| GET | `/view.json` | the corners, codes and code size per camera, the state and the message |

The other tools serve nothing.

## Configuration

There is no settings file or environment variable. The tools read and write konstruct's `Quest3/05_Data`:

| File | Written by | Read by |
|---|---|---|
| `Calibration/quest_to_board.json` | `quest_link_fit.py floor` | the headset reader (korpus) |
| `Calibration/quest_to_steamvr.json`, `quest_link_log.jsonl` | `quest_link_fit.py`, `quest_board_link.py` | |
| `Calibration/steamvr_to_board_room.json` | `quest_link_fit.py old-room` | |
| `Calibration/training_area.json` | `quest_training_area.py --write` | the trainer |
| `Calibration/AnchorBoards/Quest anchor <A, B, C>.pdf` and `.png` | `quest_anchors.py pages` | printed |
| `Calibration/board_look.json` | `board_look.py` | |
| `HeadsetCamera/` | the VIVE Pro tools: `last_probe.json`, pictures, `captures/`, `board_look_debug/`, `vive_pro_cameras.json` | |
| `InstantHMR_Test/verticals_2026-11-08.json` | korpus's board reading | `quest_training_area.py` |
| `InstantHMR_Test/steamvr_placement.json` | a SteamVR placement of the board | `quest_link_fit.py old-room` |
| `Objects/objects.json` | the object service (karton) | `quest_marker_check.py`, `quest_board_read.py` |

`quest_board_link.py` takes the board's SteamVR corners from `steamvr_placement.json` in the GPU computer's data folder
(`E:\XRE_InstantHMR_Quest3\data`, else `E:\XRE_InstantHMR\data`). `quest_training_area.py` also reads the GPU
computer's copy of the verticals file there when it is reachable, and asks the camera service
(`http://127.0.0.1:8444/state`) for the cameras' picture sizes.

## Files

| File | What it is |
|---|---|
| `quest_board_read.py` | reads the board and anchors in the Quest's pictures; the press and the `serve` reader |
| `quest_link_fit.py` | solves and saves the headset's link |
| `quest_anchors.py` | the anchor sheets, their detector and pose |
| `quest_marker_check.py` | checks the board and objects in a saved Quest picture folder |
| `quest_board_link.py` | the link to SteamVR's room from a Quest picture folder |
| `quest_training_area.py` | the training area from the cameras' placements |
| `headset_camera_reader.py` | the VIVE Pro's cameras into shared memory |
| `board_look.py` | places the board in SteamVR's room by looking at it (serves 8487) |
| `capture_frames.py`, `probe_headset_camera.py` | save pictures; probe the VIVE Pro's cameras |
| `test_*.py` | offline tests |

## Tests

From this folder:

```bat
python -m unittest discover -p "test_*.py"
```

The tests use `unittest` and drawn pictures; they need no headset or SteamVR. They use the neighbouring folders in
konstruct (`PoseCams`, `ObjectMarkers`, and `InstantHMR_Test` for the headset reader's link parser), so run them in a
konstruct checkout with its submodules. Tests that need saved real pictures skip themselves when those are missing.

## Licence

All rights reserved. See LICENSE.md.
