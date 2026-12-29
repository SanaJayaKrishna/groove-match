# Third-party software, models and assets

Groove Match's own code and data are MIT-licensed (LICENSE). Everything below belongs to its authors and keeps its
own license. Files marked **fetched** are not in this repository or in the Docker image: `tools/fetch_assets.py`
downloads them from the original publisher (checksums checked), and only after you accept the license where one has
to be accepted (`--accept-licenses`, or `ACCEPT_MODEL_LICENSES=1` for the container).

## In the Docker image (Python packages, exact versions in docker/requirements.lock)

| Package | License |
|---|---|
| PyTorch 2.11, torchvision 0.26 (CUDA 12.8 builds) | BSD-3-Clause |
| NVIDIA CUDA libraries (nvidia-*-cu12 wheels: cuBLAS, cuDNN, NCCL, ...) | NVIDIA Software License (redistributable wheels) |
| ONNX Runtime GPU 1.26 | MIT |
| Ultralytics 8.4 | **AGPL-3.0** (source: https://github.com/ultralytics/ultralytics). If you offer a modified version to others over a network, the AGPL applies to that service |
| Hugging Face Transformers 5.x | Apache-2.0 |
| MediaPipe 1.4 and its Pose Landmarker models (in the image) | Apache-2.0 |
| OpenCV (opencv-contrib-python) | Apache-2.0 |
| Streamlit, Plotly, NumPy, websockets and the rest of the lock file | their own permissive licenses (Apache-2.0, MIT, BSD) |

## In the repository

| Path | Source | License |
|---|---|---|
| web/vendor/three/ | three.js r160 | MIT (Draco decoder: Apache-2.0) |
| web/game/hooks.json | 30 hook steps authored for this project (simplified loops inspired by famous dances; the songs are only named as references) and 19 street-dance steps from AIST++ (keypoints3d, AIST / Google) | ours: MIT; AIST++ part: CC BY 4.0, credited in the file |
| web/game/moves.json | aerobics loops from CC BY workout videos (credited in the file) | CC BY 4.0 |
| web/game/songs.json | YouTube video ids, titles, tempos and hook times of the official uploads (no audio) | the songs belong to their owners; see "Songs" |

## Fetched: GPU pose models (`tools/fetch_assets.py --models --accept-licenses`)

| File | Publisher | License |
|---|---|---|
| nlf_l_multi.torchscript | NLF, István Sárándi & Gerard Pons-Moll (github.com/isarandi/nlf, release v0.3.2) | code MIT; the weights contain the **SMPL** body model: SMPL Model License, non-commercial research only (https://smpl.is.tue.mpg.de/modellicense.html) |
| yolo26x-pose.pt, yolo11x-pose.pt, yolo11l-pose.pt, yolo11m.pt | Ultralytics (github.com/ultralytics/assets releases) | AGPL-3.0 |
| rtmw3d-x.onnx | RTMW3D-x, OpenMMLab RTMPose3D (Hugging Face Soykaf/RTMW3D-x) | Apache-2.0 |
| vitpose-plus-huge/ | ViTPose+ huge (Hugging Face usyd-community/vitpose-plus-huge) | Apache-2.0 |
| vp3d_1frame.pth, vp3d_27frames.pth | VideoPose3D lifters, MMPose model zoo (download.openmmlab.com) | Apache-2.0 code; trained on Human3.6M: research use |

Without them the game still runs, with MediaPipe on the CPU.

## Fetched: avatars (`tools/fetch_assets.py --avatars`, done by the container on start)

| File | Source | License |
|---|---|---|
| male_soldier.glb, female_michelle.glb, robot_x_bot.glb | three.js r160 examples (Soldier, Michelle, Xbot) | Mixamo characters (Adobe): free to use in projects, not to redistribute as files |
| male_big_vegas.glb, other_white_clown.glb, other_goblin.glb | Babylon.js Assets repository (mixamo/Characters) | Mixamo characters, same terms |
| female_hv_girl.glb | Babylon.js Assets repository (meshes/HVGirl.glb) | CC BY 4.0, credit: Babylon.js |
| female_vroid_sample.vrm | pixiv three-vrm examples (VRM1_Constraint_Twist_Sample), (c) 2022 pixiv Inc. | VRM Public License 1.0 |
| female_seed_san.vrm | VRM Consortium vrm-specification samples (Seed-san) | VRM Public License 1.0, credit: "Seed-san model by VirtualCast, Inc." |

## Fetched: RTX stage venues (`tools/fetch_assets.py --hdri DIR`)

Eight 8K HDRIs from Poly Haven (dancing_hall, music_hall_01, ballroom, neon_photostudio, circus_arena,
park_music_stage, modern_buildings_night, hotel_rooftop_balcony): CC0.

## Not included: install them yourself

| What | Why / how |
|---|---|
| NVIDIA Isaac Sim 6.1 (the RTX stage runs in it) | NVIDIA's license does not allow redistributing it. Pull `nvcr.io/nvidia/isaac-sim:6.1.0` from NGC with your own account and accept its license (`scripts/isaac_up.sh`). The stage extension in isaac/groove.stage is this project's code (MIT) |
| NVIDIA ov-web-rtc (the browser side of the stage stream) | Proprietary NVIDIA library: `python tools/fetch_ov_web_rtc.py` downloads it from NVIDIA's npm registry (its LICENSE.txt is kept next to it) |
| Basler pylon / pypylon (the Basler camera client) | pypylon BSD-3-Clause; the pylon runtime and USB driver come with Basler's own license (install pylon) |
| Photoreal characters for the stage (optional) | The stage can use Reallusion Character Creator exports (Debra, Worker: /workspace/groove_assets/Debra/Debra.usd, Worker/Worker.usd) if you own them; they cannot be redistributed. Without them the stage uses the avatars above |

## Songs

Each dance step plays its song from YouTube, in YouTube's own embedded player (kept visible, as YouTube's terms
require). Nothing is downloaded, copied or re-hosted: songs.json lists only the video ids of the labels' and artists'
official uploads. The songs belong to their owners; YouTube's Terms of Service apply. Recordings of rounds never
contain the YouTube audio: the game's library plays the songs along from YouTube when you watch a round again.
