#!/usr/bin/env python3
"""
Download the third-party files Groove Match uses but does not redistribute, from their original publishers, and check
them against known SHA-256 sums.

    python tools/fetch_assets.py --avatars                     the 9 avatars (into web/avatars/)
    python tools/fetch_assets.py --models --accept-licenses    the GPU pose models (into $POSE_MODEL_DIR/engines)
    python tools/fetch_assets.py --hdri DIR                    the 8 venue HDRIs of the RTX stage (Poly Haven, CC0)

Files already present with the right checksum are skipped, so it is safe to run on every start (the container's
entrypoint does). Downloads go to a cache (default data/assets/) and are copied or linked into place.

Why not in the repository or the image: the Mixamo characters may be used in projects but not redistributed as files
(Adobe); the NLF-L weights contain the SMPL body model (Max Planck license, no redistribution); VideoPose3D was trained
on Human3.6M (research license). The other models are open (Apache-2.0 / AGPL-3.0) but large; they are fetched the
same way to keep the image small. --accept-licenses means you have read and accept each model's license (listed below
and in THIRD_PARTY.md).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {"User-Agent": "groove-match-fetch-assets/1.0"}
CACHE_ONLY = False      # --cache-only: use what was downloaded before, download nothing

THREE = "https://raw.githubusercontent.com/mrdoob/three.js/r160/examples/models/gltf"
BABYLON = "https://raw.githubusercontent.com/BabylonJS/Assets/master"
AVATARS = [  # (file in web/avatars, url, sha256, license)
    ("male_soldier.glb", f"{THREE}/Soldier.glb",
     "dfb230fc1f942f259dd00281a1186953ad602fc5d69067ce63e24b2aa439736b", "Mixamo character (Adobe terms)"),
    ("female_michelle.glb", f"{THREE}/Michelle.glb",
     "7a87e15a99ccbc5e5877be66e1e4ecae0a581adcafa0cce1a5569f49909e968e", "Mixamo character (Adobe terms)"),
    ("robot_x_bot.glb", f"{THREE}/Xbot.glb",
     "002f8d269de68e5dce3d25195caf390d1aa359bbfaae3fcf4c8dc78ec36c3ba5", "Mixamo character (Adobe terms)"),
    ("male_big_vegas.glb", f"{BABYLON}/mixamo/Characters/Big%20Vegas_optimized.glb",
     "cd6812b6d01b0d15f7bf9f389b6533e43dd7f827cb3b96aaae1c18fda2d9f2b3", "Mixamo character (Adobe terms)"),
    ("other_white_clown.glb", f"{BABYLON}/mixamo/Characters/Whiteclown%20N%20Hallin.glb",
     "01ac3743df6627c56f6af3cd305acc6a4c65f727be227759c56990b27e54462e", "Mixamo character (Adobe terms)"),
    ("other_goblin.glb", f"{BABYLON}/mixamo/Characters/goblin_d_shareyko_optimized.glb",
     "5d6f2978e5340eacc23cafe7f7f026924a2eda64a0e7b6be1d30532593642d51", "Mixamo character (Adobe terms)"),
    ("female_hv_girl.glb", f"{BABYLON}/meshes/HVGirl.glb",
     "ca7840ac8726d771ea75ad49df05e3d404a0654c5a8bf96edf2018802c37f5d7", "CC BY 4.0, Babylon.js Assets"),
    ("female_vroid_sample.vrm",
     "https://raw.githubusercontent.com/pixiv/three-vrm/dev/packages/three-vrm/examples/models/VRM1_Constraint_Twist_Sample.vrm",
     "12c2b97e95e700783a6a550dc0eee2d7880aeedccef9ae67bc4c5a2f0f2631a2", "VRM Public License 1.0, (c) 2022 pixiv Inc."),
    ("female_seed_san.vrm", "https://raw.githubusercontent.com/vrm-c/vrm-specification/master/samples/Seed-san/vrm/Seed-san.vrm",
     "624d0d554bc205bbdc33e22a68a2c3c20edebb3e573011ead8878a65e5329b23",
     "VRM Public License 1.0, credit: Seed-san model by VirtualCast, Inc."),
]

UL = "https://github.com/ultralytics/assets/releases/download"
HF_VIT = "https://huggingface.co/usyd-community/vitpose-plus-huge/resolve/main"
MODELS = [  # (path under engines/, url, sha256, license)
    ("nlf_l_multi.torchscript", "https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript",
     "52bee28edb6ea9148691331df87cfc238d7e3d9134dc60104a5aaed282a9ddad",
     "NLF (Sarandi & Pons-Moll, NeurIPS 2024): code MIT; the weights contain the SMPL body model: SMPL Model License "
     "(non-commercial research, https://smpl.is.tue.mpg.de/modellicense.html)"),
    ("yolo26x-pose.pt", f"{UL}/v8.4.0/yolo26x-pose.pt",
     "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d", "Ultralytics YOLO26: AGPL-3.0"),
    ("yolo11x-pose.pt", f"{UL}/v8.3.0/yolo11x-pose.pt",
     "013c43543b0751b8918486ba96e01ee44a59040683a07f96cc22bcc2cb7785f8", "Ultralytics YOLO11: AGPL-3.0"),
    ("yolo11l-pose.pt", f"{UL}/v8.3.0/yolo11l-pose.pt",
     "61921abe1f2ed930bf28328a16b3162278cdb239a1e8280b6ac827119f13cee0", "Ultralytics YOLO11: AGPL-3.0"),
    ("yolo11m.pt", f"{UL}/v8.3.0/yolo11m.pt",
     "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95", "Ultralytics YOLO11 (person detector): AGPL-3.0"),
    ("rtmw3d-x.onnx", "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx",
     "4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd", "RTMW3D-x (OpenMMLab RTMPose3D): Apache-2.0"),
    ("vitpose-plus-huge/config.json", f"{HF_VIT}/config.json",
     "4484df364ec92bd4f8d7e32ca779e1c2d41227cb3f6010b2eb6afd72086deba9", "ViTPose+ huge: Apache-2.0"),
    ("vitpose-plus-huge/preprocessor_config.json", f"{HF_VIT}/preprocessor_config.json",
     "9b11cadc98c30b968a70cc1658ce1fbd74b721b0f21402a2ff8bc1dc9d1474a0", "ViTPose+ huge: Apache-2.0"),
    ("vitpose-plus-huge/model.safetensors", f"{HF_VIT}/model.safetensors",
     "0ecb49f1ab0b18cc2f18446b8100442cec88bd99dd53779ad5a7f8c71aa08506", "ViTPose+ huge: Apache-2.0"),
    ("vp3d_1frame.pth",
     "https://download.openmmlab.com/mmpose/body3d/videopose/videopose_h36m_1frame_fullconv_supervised_cpn_ft-5c3afaed_20210527.pth",
     "5c3afaed131bfa1851ad4ea2590a697f6a66b8b683b5133ad92e8f4aae9ca4e2",
     "VideoPose3D 1-frame lifter (MMPose model zoo, Apache-2.0 code; trained on Human3.6M: research use)"),
    ("vp3d_27frames.pth",
     "https://download.openmmlab.com/mmpose/body3d/videopose/videopose_h36m_27frames_fullconv_supervised-fe8fbba9_20210527.pth",
     "fe8fbba98b4aa2265de3e58f349878ca003829e0ff302464deb7683affa6e364",
     "VideoPose3D 27-frame lifter (MMPose model zoo, Apache-2.0 code; trained on Human3.6M: research use)"),
]

HDRIS = ["dancing_hall", "music_hall_01", "ballroom", "neon_photostudio", "circus_arena", "park_music_stage",
         "modern_buildings_night", "hotel_rooftop_balcony"]   # Poly Haven names; files <name>_8k.hdr (CC0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(dst, want):
    """dst has the wanted checksum (a stamp file next to it, with the size, saves hashing it again on every start)."""
    if not os.path.isfile(dst):
        return False
    if want is None:
        return True
    stamp = dst + ".sha256"
    size = str(os.path.getsize(dst))
    try:
        with open(stamp) as f:
            if f.read().split() == [want, size]:
                return True
    except OSError:
        pass
    if sha256(dst) != want:
        return False
    with open(stamp, "w") as f:
        f.write(f"{want} {size}\n")
    return True


def download(url, dst, want=None, quiet=False):
    """url -> dst (via dst.part); True if dst is there with the right checksum afterwards."""
    if verified(dst, want):
        return True
    if CACHE_ONLY:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not quiet:
        print(f"  downloading {os.path.basename(dst)} <- {url}", flush=True)
    for attempt in range(1, 6):                     # flaky networks (connections reset, timeouts): try again
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            break
        except OSError as e:
            if attempt == 5:
                print(f"  FAILED {url}: {e}", file=sys.stderr)
                return False
            time.sleep(3 * 2 ** (attempt - 1))     # 3, 6, 12, 24 s
    got = sha256(dst + ".part")
    if want and got != want:
        print(f"  FAILED {os.path.basename(dst)}: checksum {got[:16]}..., expected {want[:16]}... (file changed at the source?)",
              file=sys.stderr)
        os.remove(dst + ".part")
        return False
    os.replace(dst + ".part", dst)
    if want:
        with open(dst + ".sha256", "w") as f:
            f.write(f"{want} {os.path.getsize(dst)}\n")
    return True


def fetch_avatars(cache, quiet):
    dst_dir = os.path.join(ROOT, "web", "avatars")
    ok = 0
    for name, url, want, _lic in AVATARS:
        c = os.path.join(cache, "avatars", name)
        if download(url, c, want, quiet):
            d = os.path.join(dst_dir, name)
            if not (os.path.isfile(d) and os.path.getsize(d) == os.path.getsize(c)):
                shutil.copyfile(c, d)                 # a copy: the web server only serves files inside web/
            ok += 1
    print(f"avatars: {ok}/{len(AVATARS)} in web/avatars")
    return ok == len(AVATARS)


def fetch_models(cache, model_dir, quiet):
    eng = os.path.join(model_dir, "engines")
    os.makedirs(eng, exist_ok=True)
    ok = 0
    for rel, url, want, _lic in MODELS:
        c = os.path.join(cache, "models", rel)
        if download(url, c, want, quiet):
            d = os.path.join(eng, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if os.path.realpath(d) != os.path.realpath(c):
                if os.path.lexists(d):
                    os.remove(d)
                os.symlink(c, d)
            ok += 1
    print(f"pose models: {ok}/{len(MODELS)} in {eng}")
    return ok == len(MODELS)


def fetch_hdri(dst_dir, quiet):
    ok = 0
    for name in HDRIS:
        try:
            files = json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.polyhaven.com/files/{name}",
                                                                            headers=UA), timeout=60))
            url = files["hdri"]["8k"]["hdr"]["url"]
        except (OSError, KeyError, ValueError) as e:
            print(f"  FAILED {name}: {e}", file=sys.stderr)
            continue
        ok += download(url, os.path.join(dst_dir, f"{name}_8k.hdr"), None, quiet)
    print(f"HDRIs: {ok}/{len(HDRIS)} in {dst_dir}")
    return ok == len(HDRIS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--avatars", action="store_true", help="the 9 avatars into web/avatars/")
    p.add_argument("--models", action="store_true", help="the GPU pose models (needs --accept-licenses)")
    p.add_argument("--accept-licenses", action="store_true", help="you accept each model's license (see the list)")
    p.add_argument("--hdri", metavar="DIR", help="the RTX stage's venue HDRIs into DIR")
    p.add_argument("--cache", default=os.path.join(ROOT, "data", "assets"), help="download cache (default data/assets)")
    p.add_argument("--model-dir", default=os.environ.get("POSE_MODEL_DIR", "/models"), help="default $POSE_MODEL_DIR or /models")
    p.add_argument("--list", action="store_true", help="list every file with its source and license, download nothing")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--cache-only", action="store_true", help="only link files downloaded before; download nothing")
    a = p.parse_args()
    global CACHE_ONLY
    CACHE_ONLY = a.cache_only
    if a.list or not (a.avatars or a.models or a.hdri):
        for name, url, _w, lic in AVATARS + MODELS:
            print(f"{name:45s} {lic}\n{'':45s} {url}")
        return 0
    ok = True
    if a.avatars:
        ok &= fetch_avatars(a.cache, a.quiet)
    if a.models:
        if not a.accept_licenses:
            print("pose models: not downloaded. Read their licenses (python tools/fetch_assets.py --list, THIRD_PARTY.md) "
                  "and add --accept-licenses (in the container: -e ACCEPT_MODEL_LICENSES=1).", file=sys.stderr)
            ok = False
        else:
            ok &= fetch_models(a.cache, a.model_dir, a.quiet)
    if a.hdri:
        ok &= fetch_hdri(a.hdri, a.quiet)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
