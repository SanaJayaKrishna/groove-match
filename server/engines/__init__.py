"""
Pose engines the server can run on one camera, chosen at run time (POST /config {"engine": key}).

    key        engine                                   output              runs on
    mediapipe  MediaPipe Pose Landmarker lite/full/heavy 33 points, 3D       CPU (one tracker per camera)
    rtmw3d     RTMW3D-x (OpenMMLab, Apache-2.0)          133 points, 3D      GPU (ONNX Runtime)
    nlf        NLF-L (Sarandi & Pons-Moll, NeurIPS 2024) SMPL body fit, 3D  GPU (TorchScript)
    vitpose    ViTPose+ huge (Apache-2.0)                17 points + lifter  GPU (transformers)
    yolo11     YOLO11x-pose (Ultralytics, AGPL-3.0)      17 points + lifter  GPU
    yolo26     YOLO26x-pose (Ultralytics, AGPL-3.0)      17 points + lifter  GPU

Engines load in the background the first time they are asked for; until then the camera keeps the engine it had.
"""
import os
import threading
import time
import traceback

from . import common as C

INFO = {
    "mediapipe": {"label": "MediaPipe Pose (BlazePose)", "kind": "3d", "points": 33, "device": "CPU",
                  "license": "Apache-2.0",
                  "notes": "Fast and light; tracks between frames. Loses limbs that are hidden or crossed."},
    "rtmw3d": {"label": "RTMW3D-x", "kind": "3d", "points": 133, "device": "GPU", "license": "Apache-2.0",
               "notes": "Top-down whole body (feet, hands, face) with depth. Strong on partly hidden people."},
    "nlf": {"label": "NLF-L (3D body points)", "kind": "3d", "points": "SMPL", "device": "GPU",
            "license": "code MIT, weights non-commercial research",
            "notes": "Neural localizer field trained with a 3D body model: hidden limbs still get a plausible place; the "
                     "steadiest depth. About 30 ms a frame (39 points, no body fit)."},
    "vitpose": {"label": "ViTPose+ huge", "kind": "2d+lift", "points": 17, "device": "GPU", "license": "Apache-2.0",
                "notes": "Top-down vision transformer (huge), very accurate 2D even when partly hidden; depth from a lifter "
                         "network. About 15 poses/s."},
    "yolo11": {"label": "YOLO11x-pose", "kind": "2d+lift", "points": 17, "device": "GPU", "license": "AGPL-3.0",
               "notes": "One stage, very fast, several people at once; depth from a lifter network."},
    "yolo26": {"label": "YOLO26x-pose", "kind": "2d+lift", "points": 17, "device": "GPU", "license": "AGPL-3.0",
               "notes": "Newest Ultralytics model (end to end, no NMS); depth from a lifter network."},
}
ORDER = ["mediapipe", "rtmw3d", "nlf", "vitpose", "yolo11", "yolo26"]
FILES = {"rtmw3d": ["rtmw3d-x.onnx", "yolo11m.pt", "vp3d_1frame.pth"], "nlf": ["nlf_l_multi.torchscript"],
         "vitpose": ["vitpose-plus-huge/model.safetensors", "yolo11m.pt", "vp3d_1frame.pth"],
         "yolo11": ["yolo11x-pose.pt", "vp3d_1frame.pth"], "yolo26": ["yolo26x-pose.pt", "vp3d_1frame.pth"]}


def missing_files(key):
    return [f for f in FILES.get(key, []) if not os.path.exists(os.path.join(C.MODEL_DIR, "engines", f))]


class Manager:
    """Loads GPU engines once (in a background thread) and hands them out."""

    def __init__(self, log=print):
        self.log = log
        self.lock = threading.Lock()
        self.engines = {}          # key -> loaded engine
        self.state = {}            # key -> "loading" | "ready" | "error: ..."
        self.load_s = {}

    def status(self):
        out = []
        with self.lock:
            for k in ORDER:
                st = "ready" if k == "mediapipe" else self.state.get(k, "not loaded")
                miss = missing_files(k)
                out.append({"key": k, **INFO[k], "state": "missing files: " + ", ".join(miss) if miss else st,
                            "load_s": self.load_s.get(k)})
        return out

    def get(self, key):
        """The loaded engine, or None (and start loading it)."""
        if key == "mediapipe":
            return None
        with self.lock:
            if key in self.engines:
                return self.engines[key]
            if self.state.get(key) == "loading" or str(self.state.get(key, "")).startswith("error"):
                return None
            if missing_files(key):
                self.state[key] = "error: missing " + ", ".join(missing_files(key))
                return None
            self.state[key] = "loading"
        threading.Thread(target=self._load, args=(key,), daemon=True, name=f"load-{key}").start()
        return None

    def retry(self, key):
        with self.lock:
            if str(self.state.get(key, "")).startswith("error"):
                self.state.pop(key, None)

    def _load(self, key):
        t0 = time.perf_counter()
        try:
            from . import gpu_engines
            e = gpu_engines.make(key)
            e.load()
            with self.lock:
                self.engines[key] = e
                self.state[key] = "ready"
                self.load_s[key] = round(time.perf_counter() - t0, 1)
            self.log(f"engine {key} ready in {self.load_s[key]} s" +
                     (f" ({getattr(e, 'provider', '')})" if getattr(e, "provider", "") else ""))
        except Exception as ex:
            with self.lock:
                self.state[key] = f"error: {type(ex).__name__}: {str(ex)[:300]}"
            self.log(f"engine {key} failed: {type(ex).__name__}: {ex}")
            traceback.print_exc()

    def wait(self, key, timeout=300):
        """Block until the engine is loaded (tests and the benchmark). Returns it or raises."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            e = self.get(key)
            if e is not None:
                return e
            st = self.state.get(key, "")
            if str(st).startswith("error"):
                raise RuntimeError(st)
            time.sleep(0.2)
        raise TimeoutError(f"engine {key} not loaded after {timeout} s")
