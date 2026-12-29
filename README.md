# Groove Match

A dance game driven by live 3D body pose from **one ordinary camera**. A see-through guide dances famous hook steps
(Bollywood, Tollywood, global hits, viral reels, street dance) to their songs; you follow it, and every two beats the
game scores how well your body matches. Nail a step and the next one is harder (EASY, MEDIUM, HARD, HEAVY); your own
avatar dances with you in the browser, or on a photoreal stage rendered by NVIDIA Isaac Sim (RTX) and streamed into
the page.

- **Pose on the GPU**: NLF-L (3D body points, the default), YOLO26/YOLO11 + a 3D lifter, RTMW3D, ViTPose+ or MediaPipe,
  switchable, about 30 poses/s at 25-60 ms from camera to pose. With several people in view, the one in the middle plays.
- **49 dance steps**, each with its song from YouTube (official uploads, played in YouTube's player), danced at the
  song's tempo with the beat lined up to the playing video, fading from song to song.
- **Players and a leaderboard** (with animated rank changes), three videos of every round (the camera, the camera with
  the estimated pose, the avatar view) in a library, a split-screen mode without avatar.
- **One command** to start, stop or restart everything, from the server or from the Windows PC with the cameras.

The parts: a capture client on the computer with the camera, a pose server in a Docker container on a GPU machine
(which also serves the game's web pages), the browser, and optionally Isaac Sim for the RTX stage.

```
 camera PC                         GPU server (Linux, NVIDIA GPU)                         any browser on the LAN
┌──────────────────┐  JPEG frames  ┌──────────────────────────────────────────────┐ pages, ┌───────────────────────┐
│ webcam_stream.py │ ────────────▶ │ container groove-match                       │ poses  │ http://server:8522/play│
│ or basler_stream │   port 9870   │  pose server: NLF-L / YOLO / ... on the GPU  │ ─────▶ │ the game: guide,       │
└──────────────────┘               │  web pages, players, videos, songs (8522)    │ (WS)   │ scoring, music, HUD,   │
                                   └──────────────────────────────────────────────┘        │ YouTube player         │
                                   ┌──────────────────────────────────────────────┐ WebRTC │                       │
                                   │ container isaac-sim (NVIDIA, optional)       │ ─────▶ │ RTX stage stream      │
                                   │  RTX stage: extension isaac/groove.stage     │ 49300  └───────────────────────┘
                                   └──────────────────────────────────────────────┘
```

## Requirements

| | Needed | Tested with |
|---|---|---|
| GPU server | Linux, NVIDIA GPU with a driver for CUDA 12.8 (driver 570 or newer), Docker with the NVIDIA Container Toolkit, ~25 GB disk (image + models) | Ubuntu 26.04, RTX PRO 6000 Blackwell (96 GB), driver 595 |
| Camera | any webcam (USB or IP), or Basler USB3 cameras (pylon) | Basler daA1280-54uc |
| Browser | Chrome or Edge on the LAN, **with internet access** for the songs (YouTube) | Microsoft Edge |
| RTX stage (optional) | the same GPU server, Isaac Sim 6.1 container from NGC (NVIDIA account), ~40 GB more | Isaac Sim 6.1.0 |
| Network | wired LAN recommended (full-size frames are ~10 MB/s; on weak Wi-Fi use half size) | 1 Gbit/s |

The GPU engines need about 6 GB of GPU memory (NLF-L ~3 GB); the RTX stage another ~10-16 GB.

## Quick start

### 1. The GPU server

```bash
git clone https://github.com/SanaJayaKrishna/groove-match.git ~/groove-match
cd ~/groove-match
docker pull sanajayakrishna/groove-match:latest          # ~5 GB download
# read THIRD_PARTY.md: the GPU pose models have their own licenses (NLF-L: SMPL, non-commercial research)
ACCEPT_MODEL_LICENSES=1 scripts/groove.sh start           # first start downloads ~4.5 GB of models
```

`groove.sh start` creates the container `groove-match` (`--init --gpus all --network host --restart unless-stopped`, data on
the docker volume `groove-data`), waits until the pose engine is loaded, starts the RTX stage if Isaac Sim is set up
(see below) and prints the status. Without `ACCEPT_MODEL_LICENSES=1` the game runs with MediaPipe on the CPU.

The same without the script:

```bash
docker run -d --name groove-match --init --gpus all --network host --restart unless-stopped \
  -e ACCEPT_MODEL_LICENSES=1 -e GROOVE_PUBLIC_NAME=$(hostname) -v groove-data:/app/data \
  sanajayakrishna/groove-match:latest            # modes: game (default) | full | server | fetch | shell
docker logs -f groove-match
```

### 2. The camera

On the computer with the camera (Windows, Linux or macOS, Python 3.10+):

```bash
pip install opencv-python numpy
python client/webcam_stream.py --server <server-name>             # webcam 0; --source 1, a file or a URL
```

Put the camera 2.5-3.5 m in front of the dancer, at chest height, head to feet in view. With **Basler** cameras use
`client\run_client.bat --server <server-name>` instead (Windows, needs Basler pylon; `client\setup_client.bat` makes
its Python environment once; `--size full` sends 1280x960 frames, the default half size suits Wi-Fi).

### 3. Play

Open **`http://<server-name>:8522/play`** in Chrome or Edge, type the player's name, choose the options and press PLAY.
Use the server's **name**, not its IP address: YouTube refuses to play most music videos in pages opened by a bare IP
address (player error 150; the Play page moves itself to the name when it can, set `GROOVE_PUBLIC_NAME`). Raise both
hands to start a round, one hand to browse; F11 for full screen.

If the songs do not start, click once anywhere on the game page (browsers only let a page start sound by itself after
you have interacted with it), or allow autoplay for the site (Edge: `edge://settings/content/mediaAutoplay`, Chrome:
site settings, Sound / Autoplay).

## The RTX stage (optional)

The stage renders the guide, your avatar (or a photoreal character) and a venue with RTX in a second Kit process
inside NVIDIA's Isaac Sim container, and streams it to the game page over WebRTC.

```bash
docker login nvcr.io                                            # your NGC API key
docker pull nvcr.io/nvidia/isaac-sim:6.1.0
ACCEPT_ISAAC_EULA=1 scripts/isaac_up.sh                         # read NVIDIA's Isaac Sim license first
python3 tools/fetch_assets.py --hdri ~/docker/isaac-sim/workspace/groove_assets/hdri    # 8 venues, CC0, ~1.3 GB
python3 tools/fetch_ov_web_rtc.py                               # NVIDIA's browser streaming library (its license)
scripts/groove.sh restart                                       # mounts the library, starts the stage
```

`scripts/stage_up.sh` copies `isaac/groove.stage` to `~/isaacsim_exts/` and starts the stage (control port 8640,
WebRTC 49300/48300). On the Play page choose *Graphics: RTX stage*. Only one browser window can show the stream at a
time; the newest window takes it, "Next player" hands it over cleanly. Without the stage the game draws everything in
the browser (three.js).

## Songs

`web/game/songs.json` gives each of the 49 steps its song: the official YouTube upload, its tempo and the time of the
hook. The game dances the step at the song's tempo (or half/double, whichever is nearest the step's own), pre-rolls the
next song muted, measures its downbeat from the playing video and moves the step's first beat onto it, corrects drift,
lets a late song join in step, and falls back to its own synthesized music when a song cannot play.

The hook times come from synced lyrics and are close, not beat-exact. If a step's guide looks a fraction of a beat off,
open **Song sync** (`http://<server-name>:8522/static/game/songs.html`, linked on the Play page): play the hook, tap
Space on the beat 8 times or nudge the start, and save. You can also paste any other YouTube link for a step. Changes
are kept in the data volume (`data/audio/songs.json`).

Local songs win over YouTube: put audio files named by step id (`naatu_naatu.mp3`) into `data/audio/steps/`
(README.txt there lists the ids); their tempo and downbeat are measured in the browser.

## Players, recordings, library

Every round goes to the player's account (`data/players/players.json`): the leaderboard ranks total points (accuracy
below 40 % credits 90 % of a round's score). The server records the camera and the camera with the estimated pose
(VP8 WebM, 640 px, 15 fps); the browser records the avatar view with the game's sound and the round's sound for the
camera videos. **My dances** on the category screen plays them, with the round's YouTube songs along from YouTube;
deleting videos keeps the score. Without an avatar ("None") the screen splits: the guide on the left third, the camera
with your pose on the right two thirds.

## Start, stop, restart

| | On the GPU server | From the Windows PC (`pc\`) |
|---|---|---|
| start everything not running | `scripts/groove.sh start` | `Groove Start.bat` (also the camera client and the Play page) |
| stop | `scripts/groove.sh stop` | `Groove Stop.bat` |
| restart (when anything misbehaves) | `scripts/groove.sh restart` | `Groove Restart.bat` |
| status | `scripts/groove.sh status` | `Groove Status.bat` |
| logs | `scripts/groove.sh logs` | `pc\groove.bat logs` |
| newest image | `scripts/groove.sh update` | |

The PC scripts run `groove.sh` over ssh: set `GROOVE_HOST` (the server's name, ssh key login) and `GROOVE_REPO`
(where you cloned the repository on the server), or edit their defaults. The pose server container restarts itself
after a crash; a watchdog restarts the RTX stage if it stops answering for 90 s.

Settings for `groove.sh`: `GROOVE_IMAGE`, `GROOVE_NAME`, `GROOVE_DATA` (volume or folder), `GROOVE_CAM` (default 0),
`GROOVE_ENGINE` (nlf, yolo26 or mediapipe; default the best one downloaded), `ACCEPT_MODEL_LICENSES`, `GROOVE_GPUS`
("" for CPU only), `GROOVE_STAGE` (0 = no RTX stage), `GROOVE_PUBLIC_NAME`.

Ports (host network): 9870 camera frames in; 8521 control API (127.0.0.1 only); 8522 web pages, poses, players (read
only, LAN); 8523 camera video; 8520 Streamlit UI (`full` mode); 8640 stage control; 49300/48300 stage WebRTC.

## Build the image yourself

```bash
docker build -t groove-match -f docker/Dockerfile .
GROOVE_IMAGE=groove-match scripts/groove.sh start
```

The build installs exactly the versions in `docker/requirements.lock` (torch 2.11.0+cu128 from download.pytorch.org,
the rest from PyPI). Without access to download.pytorch.org, put the Linux cp312 wheels into `docker/wheels/` first.

## Develop

The code can also run from your checkout, mounted into a container (no rebuild after a change):

```bash
GROOVE_DEV_IMAGE=sanajayakrishna/groove-match:latest scripts/container_up.sh   # container groove-dev, /workspace = repo
docker exec groove-dev python tools/fetch_assets.py --avatars --models --accept-licenses
scripts/tmux_up.sh                      # tmux session "groove": pose server (full mode), Streamlit UI, shell
scripts/game_mode.sh on 0 nlf           # or: the game mode in that session
```

The full mode serves the Streamlit UI on port 8520: Cameras (several cameras, live pose), Pose engines (compare the
engines side by side, benchmark), Avatar (an avatar driven by your pose), 3D setup (multi-camera calibration and
triangulated 3D pose) and the Dance game.

Tests (inside the container; they download a sample photo from Pixabay):

```bash
docker exec groove-dev python tests/smoke_test.py          # server, protocol, pages, UI
docker exec groove-dev python tests/game_mode_test.py      # game mode, songs, videos (needs the GPU engines)
docker exec groove-dev python tests/central_person_test.py # several people: the middle one plays
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| No songs, the game plays its own music | Page opened by IP (error 150): open it by name. Autoplay blocked: click once on the page or allow autoplay. YouTube blocked: allow youtube.com. In the console (F12) `__game.errors` says which |
| "RTX stage busy ... retrying" | a window closed without saying goodbye keeps the stream for up to a minute; it connects by itself. "Retry RTX" restarts the stream after several failed tries |
| Camera delay of seconds | the link is too slow for full-size frames: use half size, or a wired connection |
| Pose engine "error" in the status | its weights are missing: start with `ACCEPT_MODEL_LICENSES=1` (internet needed once) |
| `could not select device driver "" with capabilities: [[gpu]]` | install the NVIDIA Container Toolkit; after a driver update reboot the machine |
| The stage does not start | `scripts/groove.sh logs`; Isaac Sim needs its first start to compile shaders (several minutes) |

## Repository layout

| Path | What |
|---|---|
| server/ | pose server (`pose_server.py`), engines (`engines/`), players and videos, songs and clips, multi-camera rig, engine lab |
| web/ | the pages: `play/` (launcher), `game/` (the game, Song sync), `avatar/`, `rig/`, three.js (`vendor/`), avatars (`avatars/`, fetched) |
| client/ | capture clients: `webcam_stream.py` (any camera), `basler_stream.py` (Basler, Windows) |
| isaac/groove.stage/ | the RTX stage: an Isaac Sim / Kit extension |
| app/ | Streamlit UI (full mode) |
| docker/ | Dockerfile, entrypoint, requirements.lock |
| scripts/ | `groove.sh` (start/stop/restart), `isaac_up.sh`, `stage_up.sh`, `status.sh`, development scripts |
| pc/ | Windows scripts for the PC with the cameras |
| tools/ | `fetch_assets.py`, `fetch_ov_web_rtc.py`, the tools that made the dance steps |
| tests/ | smoke, game-mode, multi-camera, scoring tests and a fake camera client |

## Licenses

The project's code and data: MIT (LICENSE). Third-party software, models, avatars and songs keep their own licenses;
some are not redistributable and are fetched from their publishers instead: **THIRD_PARTY.md** lists every one.
