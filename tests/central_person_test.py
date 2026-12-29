"""
Several people in view: only the person in the middle plays (engines/common.py MainPerson, central_pose).

    python tests/central_person_test.py              unit checks, then NLF-L and YOLO26 on a picture with the test
                                                     person twice: off to the left and in the middle (GPU, in the
                                                     groove-match container; skipped without PyTorch/CUDA)
Uses /tmp/person.jpg like the smoke test.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
from engines import common as C  # noqa: E402

checks = []


def check(name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def box(cx, h=600, w=250, y1=900):
    return [cx - w / 2, y1 - h, cx + w / 2, y1]


def units():
    W = 1280
    t = C.MainPerson()
    check("one person alone plays, even off to the side", t.pick([box(200)], width=W) == 0)
    t = C.MainPerson()
    check("two people: the one nearer the middle plays", t.pick([box(250), box(700)], width=W) == 1)
    t = C.MainPerson()
    check("a small person further back in the middle does not count; the player near the middle does",
          t.pick([box(640, h=250), box(470)], width=W) == 1)
    t = C.MainPerson()
    t.pick([box(600)], width=W)                                          # the player, 40 px left of the middle
    j = t.pick([box(600), box(650)], width=W)                            # someone else, a little nearer the middle
    check("the player keeps the place against someone only a little nearer the middle", j == 0)
    t = C.MainPerson()
    t.pick([box(400)], width=W)                                          # alone, well off to the side
    j = t.pick([box(400), box(650)], width=W)                            # someone steps into the middle
    check("someone clearly nearer the middle takes over", j == 1 and t.switches == 1, f"switches {t.switches}")
    j = t.pick([box(410), box(645)], width=W)
    check("and keeps it (no swapping back)", j == 1)
    # MediaPipe-style normalised poses
    def pose(cx):
        return {"image": [[cx + 0.05 * np.sin(k), 0.2 + 0.02 * k, 0, 1.0, 1.0] for k in range(33)], "world": []}
    out = C.central_pose([pose(0.15), pose(0.52), pose(0.85)], {})
    check("normalised poses (MediaPipe): only the middle one is kept", len(out) == 1 and abs(out[0]["image"][0][0] - 0.52) < 0.01)


def engines():
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA")
    except Exception as e:
        print(f"SKIP engines ({e})")
        return
    import cv2
    from engines import gpu_engines as G
    person = cv2.imread("/tmp/person.jpg")
    if person is None:
        print("SKIP engines (no /tmp/person.jpg)")
        return
    h, w = person.shape[:2]
    canvas = np.full((h, 3 * w, 3), 128, np.uint8)
    canvas[:, :w] = person                                               # left third
    canvas[:, w:2 * w] = person                                          # middle third
    jpeg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    for key in ("nlf", "yolo26"):
        e = G.make(key)
        e.load()
        ctx = {}
        xs = []
        for _ in range(40 if key == "nlf" else 3):                      # NLF: past a re-detection (every 30 frames)
            poses = e.infer_jpeg(jpeg, 3 * w, h, ctx)
            if poses:
                im = poses[0]["image"]
                xs.append(float(np.median([p[0] for p in (im[11], im[12], im[23], im[24])])))
        mid = float(np.median(xs)) if xs else -1
        check(f"{key}: two copies of the person, the middle one plays", 1 / 3 < mid < 2 / 3,
              f"torso at {mid:.2f} of the width over {len(xs)} frames (left copy 0.17, middle copy 0.50)")
        del e
        torch.cuda.empty_cache()


if __name__ == "__main__":
    units()
    engines()
    passed = sum(c["ok"] for c in checks)
    print(json.dumps({"passed": passed, "total": len(checks)}))
    sys.exit(0 if passed == len(checks) else 1)
