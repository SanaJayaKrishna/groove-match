"""
GPU pose engines (each loaded once per process and shared by the cameras and the comparison lab; a lock keeps
one inference at a time per engine, per-camera tracking state lives in the caller's `ctx` dict):

    yolo11 / yolo26   Ultralytics YOLO11x-pose / YOLO26x-pose: one stage, 17 COCO points, 2D -> 3D by the lifter
    rtmw3d            RTMW3D-x (OpenMMLab): top-down, 133 whole-body points (feet, hands, face) with depth
    vitpose           ViTPose+ huge (transformers): top-down heatmaps, 17 COCO points, 2D -> 3D by the lifter
    nlf               NLF-L (Neural Localizer Fields): top-down SMPL body fit, full 3D even for hidden limbs
"""
import os
import threading
import time

import numpy as np

from . import common as C

ENG_DIR = os.path.join(C.MODEL_DIR, "engines")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# the container runs as a uid without a passwd entry: getpass.getuser() (torch, transformers caches) needs a name
os.environ.setdefault("USER", "avatar")
os.environ.setdefault("LOGNAME", "avatar")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")

_torch = None


def torch():
    global _torch
    if _torch is None:
        import torch as t
        # no cuDNN autotuning: PyTorch keeps its results per thread, so every new thread (the camera worker, the lab)
        # re-tuned every layer on its first frame: YOLO26x stalled 23 s; without it 1.4 s, and 17.5 vs 18.3 ms after
        t.backends.cudnn.benchmark = False
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        _torch = t
    return _torch


_shared = {}
_shared_lock = threading.Lock()


def shared(name, factory):
    """One instance per process of the person detector and the lifter."""
    with _shared_lock:
        if name not in _shared:
            _shared[name] = factory()
        return _shared[name]


class PersonDetector:
    """Ultralytics YOLO11m, person class only."""

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(os.path.join(ENG_DIR, "yolo11m.pt"))
        self.lock = threading.Lock()
        self.model.predict(np.zeros((480, 640, 3), np.uint8), classes=[0], verbose=False, device=0, quantize=16)

    def __call__(self, bgr, conf=0.35):
        with self.lock:
            r = self.model.predict(bgr, classes=[0], conf=conf, verbose=False, device=0, quantize=16, imgsz=640)[0]
        return r.boxes.xyxy.float().cpu().numpy(), r.boxes.conf.float().cpu().numpy()


def lifter():
    return shared("lifter", lambda: C.Lifter("cuda"))


def detector():
    return shared("detector", PersonDetector)


def coco_pose(kp, conf, bgr, box, lift, size=None):
    """17 COCO points (pixels) -> MediaPipe-format pose, with the 3D from the single-frame lifter.
    size: (w, h) of the frame when there is no decoded picture (bgr None)."""
    h, w = bgr.shape[:2] if bgr is not None else (size[1], size[0])
    world17 = lift(C.coco_to_h36m(kp[:, :2]))
    world = np.zeros((33, 3), np.float32)
    have = np.zeros(33, bool)
    for hi, mi in C.H36M_TO_MP.items():
        world[mi] = world17[hi]
        have[mi] = True
    img = np.zeros((33, 2), np.float32)
    cf = np.zeros(33, np.float32)
    have2d = np.zeros(33, bool)
    for ci, mi in C.COCO_TO_MP.items():
        img[mi] = kp[ci, :2]
        cf[mi] = conf[ci]
        have2d[mi] = True
    # the lifter has no eyes or ears: put them at the head the lifter found, the 2D says where they are in the image
    pose = C.make_pose(img, cf, world, have, w, h, native=C.native_kp(kp, conf, w, h, "coco17"), box=box)
    # the image points the engine found itself replace the projected ones (make_pose projected the made-up ones)
    for i in np.nonzero(have2d)[0]:
        pose["image"][i][0] = round(float(img[i, 0] / w), 5)
        pose["image"][i][1] = round(float(img[i, 1] / h), 5)
        pose["image"][i][3] = round(float(cf[i]), 3)
        pose["image"][i][4] = round(float(min(1.0, cf[i] + 0.05)), 3)
    return pose


class Engine:
    key = label = ""
    kind = "2d+lift"
    per_camera = False

    def __init__(self):
        self.lock = threading.Lock()
        self.loaded = False

    def load(self):
        raise NotImplementedError

    def infer(self, bgr, rgb, ts_ms, ctx):
        raise NotImplementedError


class YoloPose(Engine):
    kind = "2d+lift"

    def __init__(self, key, weights, label):
        super().__init__()
        self.key, self.weights, self.label = key, weights, label

    def load(self):
        from ultralytics import YOLO
        self.model = YOLO(os.path.join(ENG_DIR, self.weights))
        self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False, device=0, quantize=16)
        lifter()
        # warm the GPU path once (nvJPEG, resize kernels, cuDNN tuning: the first call takes about 3 s), so the camera's
        # first frames are not held up
        import cv2
        dummy = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (960, 1280, 3), dtype=np.uint8))[1].tobytes()
        for _ in range(2):
            self.infer_jpeg(dummy, 1280, 960, {})
        self.loaded = True

    def infer(self, bgr, rgb, ts_ms, ctx):
        with self.lock:
            r = self.model.predict(bgr, conf=0.3, verbose=False, device=0, quantize=16, imgsz=640)[0]
        if r.keypoints is None or not len(r.boxes):
            ctx.setdefault("track", C.MainPerson()).pick([])
            return []
        boxes = r.boxes.xyxy.float().cpu().numpy()
        kps = r.keypoints.data.float().cpu().numpy()          # N x 17 x 3 (x, y, conf)
        j = ctx.setdefault("track", C.MainPerson()).pick(boxes, r.boxes.conf.float().cpu().numpy(), width=bgr.shape[1])
        kp = kps[j]
        return [coco_pose(kp[:, :2], kp[:, 2], bgr, boxes[j], lifter())]

    def infer_jpeg(self, jpeg, w, h, ctx, width=640, preview=False):
        """The camera's JPEG straight to the GPU (nvJPEG decode, resize to `width` wide, a multiple of 32 high), no CPU
        decode: the dance game's realtime path. Keypoints come back in the frame's own pixels.
        preview=True also leaves ctx["preview"]: the resized picture as a JPEG encoded on the GPU (about 0.5 ms), for
        the page's small camera view instead of the full-size frame."""
        t = torch()
        import torch.nn.functional as F
        from torchvision.io import decode_jpeg
        img = decode_jpeg(t.frombuffer(bytearray(jpeg), dtype=t.uint8), device="cuda")      # 3 x H x W, RGB
        H, W = int(img.shape[1]), int(img.shape[2])
        size = (max(32, int(round(H * width / W / 32)) * 32), width)
        x = F.interpolate(img[None].half() / 255.0, size=size, mode="bilinear", antialias=True, align_corners=False)
        with self.lock:
            r = self.model.predict(x, conf=0.3, verbose=False, device=0, quantize=16)[0]
        if preview:
            from torchvision.io import encode_jpeg
            ctx["preview"] = encode_jpeg((x[0] * 255).clamp(0, 255).to(t.uint8), quality=80).cpu().numpy().tobytes()
        if r.keypoints is None or not len(r.boxes):
            ctx.setdefault("track", C.MainPerson()).pick([])
            return []
        sx, sy = W / size[1], H / size[0]
        boxes = r.boxes.xyxy.float().cpu().numpy() * np.array([sx, sy, sx, sy], np.float32)
        kps = r.keypoints.data.float().cpu().numpy()
        kps[..., 0] *= sx
        kps[..., 1] *= sy
        j = ctx.setdefault("track", C.MainPerson()).pick(boxes, r.boxes.conf.float().cpu().numpy(), width=W)
        kp = kps[j]
        return [coco_pose(kp[:, :2], kp[:, 2], None, boxes[j], lifter(), size=(W, H))]


def _crop_box(box, w, h, pad=1.25, aspect=0.75):
    """Square-ish crop around a person box, the way top-down pose models expect (centre, size)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * pad, (y1 - y0) * pad
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    return np.array([cx, cy], np.float32), np.array([bw, bh], np.float32)


class RTMW3D(Engine):
    kind = "3d"
    key, label = "rtmw3d", "RTMW3D-x (whole body, 3D)"
    INPUT = (288, 384)
    Z_RANGE = 2.1744869
    MEAN = np.array([123.675, 116.28, 103.53], np.float32)
    STD = np.array([58.395, 57.12, 57.375], np.float32)
    # standard adult bone lengths (m) used to put x, y (crop pixels) and z (metres) on one scale
    BONES = [((5, 7), 0.29), ((7, 9), 0.25), ((6, 8), 0.29), ((8, 10), 0.25), ((11, 13), 0.42), ((13, 15), 0.41),
             ((12, 14), 0.42), ((14, 16), 0.41), ((5, 6), 0.36), ((11, 12), 0.22), ((5, 11), 0.50), ((6, 12), 0.50)]

    def load(self):
        import onnxruntime as ort
        try:
            ort.preload_dlls()                   # CUDA / cuDNN from the pip packages torch installed
        except Exception:
            pass
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(os.path.join(ENG_DIR, "rtmw3d-x.onnx"), opts,
                                         providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                                                    "CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        self.input_name = self.sess.get_inputs()[0].name
        detector()
        self.sess.run(None, {self.input_name: np.zeros((1, 3, 384, 288), np.float32)})
        self.loaded = True

    def _affine(self, center, size):
        import cv2
        w, h = self.INPUT
        src = np.array([center, center + [0, -size[1] / 2], center + [size[0] / 2, -size[1] / 2]], np.float32)
        dst = np.array([[w / 2, h / 2], [w / 2, 0], [w, 0]], np.float32)
        return cv2.getAffineTransform(src, dst)

    def infer(self, bgr, rgb, ts_ms, ctx):
        import cv2
        h, w = bgr.shape[:2]
        boxes, scores = detector()(bgr)
        j = ctx.setdefault("track", C.MainPerson()).pick(boxes, scores, width=w)
        if j is None:
            return []
        center, size = _crop_box(boxes[j], w, h)
        M = self._affine(center, size)
        crop = cv2.warpAffine(rgb, M, self.INPUT, flags=cv2.INTER_LINEAR)
        x = ((crop.astype(np.float32) - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        with self.lock:
            sx, sy, sz = self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})
        # SimCC decoding: argmax per axis, 2 bins per pixel
        ix, iy, iz = sx[0].argmax(-1), sy[0].argmax(-1), sz[0].argmax(-1)
        conf = np.minimum(sx[0].max(-1), sy[0].max(-1))
        loc = np.stack([ix, iy, iz], -1).astype(np.float32) / 2.0
        z_m = (loc[:, 2] / (self.INPUT[1] / 2) - 1) * self.Z_RANGE
        crop_xy = loc[:, :2]
        img_xy = crop_xy / np.array(self.INPUT, np.float32) * size + center - 0.5 * size
        conf = np.clip(conf, 0, 1)
        # metres per crop pixel (x, y come in crop pixels, z in metres): each visible bone of standard length L gives
        # an estimate sqrt(L^2 - dz^2) / its 2D length; the median of those, smoothed over time (the crop's scale
        # changes slowly), puts the three axes on one scale
        est = []
        for (a, b), L in self.BONES:
            if conf[a] > 0.3 and conf[b] > 0.3:
                d = float(np.linalg.norm(crop_xy[a] - crop_xy[b]))
                if d > 4:
                    est.append(np.sqrt(max(L * L - (z_m[a] - z_m[b]) ** 2, 0.2 * L * L)) / d)
        s_prev = ctx.get("rtm_scale")
        if len(est) >= 3:
            s_now = float(np.median(est))
            s = s_now if s_prev is None else s_prev + 0.12 * (s_now - s_prev)
        else:
            s = s_prev or 1.7 / self.INPUT[1] / 0.8
        ctx["rtm_scale"] = s
        world133 = np.concatenate([(crop_xy - crop_xy[[11, 12]].mean(0)) * s, z_m[:, None]], 1)
        world = np.zeros((33, 3), np.float32)
        img = np.zeros((33, 2), np.float32)
        cf = np.zeros(33, np.float32)
        have = np.zeros(33, bool)
        for wi, mi in C.WB_TO_MP.items():
            world[mi], img[mi], cf[mi], have[mi] = world133[wi], img_xy[wi], conf[wi], True
        return [C.make_pose(img, cf, world, have, w, h, native=C.native_kp(img_xy, conf, w, h, "wb133"), box=boxes[j])]


class ViTPose(Engine):
    kind = "2d+lift"
    key, label = "vitpose", "ViTPose+ huge"

    def load(self):
        t = torch()
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        d = os.path.join(ENG_DIR, "vitpose-plus-huge")
        self.processor = AutoProcessor.from_pretrained(d)
        self.model = VitPoseForPoseEstimation.from_pretrained(d, dtype=t.float16).to("cuda").eval()
        self.mean = t.tensor(self.processor.image_mean, device="cuda").view(1, 3, 1, 1)
        self.std = t.tensor(self.processor.image_std, device="cuda").view(1, 3, 1, 1)
        detector()
        lifter()
        self.loaded = True

    def infer(self, bgr, rgb, ts_ms, ctx):
        import cv2
        t = torch()
        h, w = bgr.shape[:2]
        boxes, scores = detector()(bgr)
        j = ctx.setdefault("track", C.MainPerson()).pick(boxes, scores, width=w)
        if j is None:
            return []
        center, size = _crop_box(boxes[j], w, h)
        W, H = 192, 256
        src = np.array([center, center + [0, -size[1] / 2], center + [size[0] / 2, -size[1] / 2]], np.float32)
        dst = np.array([[W / 2, H / 2], [W / 2, 0], [W, 0]], np.float32)
        M = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR)
        x = t.from_numpy(crop).to("cuda").permute(2, 0, 1)[None].float() / 255.0
        x = ((x - self.mean) / self.std).half()
        with self.lock, t.inference_mode():
            heat = self.model(pixel_values=x, dataset_index=t.tensor([0], device="cuda")).heatmaps[0].float()
        k, hh, ww = heat.shape
        flat = heat.reshape(k, -1)
        conf, idx = flat.max(-1)
        ys, xs = (idx // ww).float(), (idx % ww).float()
        # quarter-pixel refinement towards the higher neighbour
        hm = heat
        xi, yi = xs.long().clamp(1, ww - 2), ys.long().clamp(1, hh - 2)
        ar = t.arange(k, device=heat.device)
        dx = hm[ar, yi, xi + 1] - hm[ar, yi, xi - 1]
        dy = hm[ar, yi + 1, xi] - hm[ar, yi - 1, xi]
        xs = xs + 0.25 * t.sign(dx)
        ys = ys + 0.25 * t.sign(dy)
        crop_xy = t.stack([xs, ys], -1).cpu().numpy() * (W / ww)
        conf = conf.clamp(0, 1).cpu().numpy()
        Mi = cv2.invertAffineTransform(M)
        kp = crop_xy @ Mi[:, :2].T + Mi[:, 2]
        return [coco_pose(kp, conf, bgr, boxes[j], lifter())]


class NLF(Engine):
    """NLF-L, the fast way: the localizer field predicts just the 39 points the game needs (24 SMPL joints + nose, eyes,
    ears, heels, toes, fingertips) in 3D and 2D, without fitting the SMPL body to all 1048 points (the fit is what
    made `detect_smpl_batched` CPU-bound: 105-135 ms; this path 29 ms with a box, 37 ms when it also detects; joints
    within 7.5 px / 59 mm of the fitted ones). The person's box is taken from the previous frame's points, so the
    built-in detector runs only once a second or when the person is lost."""
    kind = "3d"
    key, label = "nlf", "NLF-L (3D body points)"
    REDETECT = 30                       # frames between detector runs while the person is followed

    def load(self):
        t = torch()
        import torchvision  # noqa: F401  (registers torchvision::nms and friends, which the TorchScript model calls)
        self.model = m = t.jit.load(os.path.join(ENG_DIR, "nlf_l_multi.torchscript")).cuda().eval()
        # canonical (template) positions of the points: the joints are given (cano_all rows 1024-1047); surface points
        # are the nearest of the fitter's 1024 canonical vertices to the SMPL vertex we want (within 0-18 mm)
        ca = m.cano_all["smpl"].float()
        vsub = m.fitters.smpl.body_model.v_template.float()
        full = m.body_models.smpl.v_template.float()
        self.surface = list(C.SMPL_VERTS.items()) + list(C.SMPL_FINGERTIPS.items())     # [(mp index, smpl vertex)]
        near = [int(t.argmin(t.linalg.norm(vsub - full[v], dim=1))) for _, v in self.surface]
        canon = t.cat([ca[1024:1048], ca[near]], 0).cuda()
        with t.inference_mode(), t.device("cuda"):
            self.W = m.get_weights_for_canonical_points(canon)
            z = t.zeros((1, 3, 960, 1280), dtype=t.uint8, device="cuda")
            for _ in range(2):
                m.detect_poses_batched(z, self.W, num_aug=1)
                m.estimate_poses_batched(z, [t.tensor([[400.0, 100.0, 400.0, 800.0]], device="cuda")], self.W, num_aug=1)
        self.loaded = True

    def _core(self, img, ctx):
        """img: uint8 3 x H x W on the GPU."""
        t = torch()
        m = self.model
        H, W = int(img.shape[1]), int(img.shape[2])
        kw = {"num_aug": 1}
        K = ctx.get("intrinsics")
        if K is not None:
            kw["intrinsic_matrix"] = t.tensor(np.asarray(K, np.float32)[None], device="cuda")
            if ctx.get("distortion") is not None:
                kw["distortion_coeffs"] = t.tensor(np.asarray(ctx["distortion"], np.float32)[None], device="cuda")
        track = ctx.setdefault("track", C.MainPerson())
        box, n = ctx.get("nlf_box"), ctx.get("nlf_n", 0)
        with self.lock, t.inference_mode(), t.device("cuda"):
            if box is None or n % self.REDETECT == 0:
                d = m.detect_poses_batched(img[None], self.W, **kw)
                bx = d["boxes"][0].float().cpu().numpy()            # x, y, w, h, confidence
                if not len(bx):
                    track.pick([])
                    ctx["nlf_box"], ctx["nlf_n"] = None, 0
                    return []
                xyxy = np.c_[bx[:, 0], bx[:, 1], bx[:, 0] + bx[:, 2], bx[:, 1] + bx[:, 3]]
                j = track.pick(xyxy, bx[:, 4] if bx.shape[1] > 4 else None, width=W)
                p3, p2, u = d["poses3d"][0][j], d["poses2d"][0][j], d["uncertainties"][0][j]
            else:
                q = m.estimate_poses_batched(img[None], [t.tensor([box], dtype=t.float32, device="cuda")], self.W, **kw)
                p3, p2, u = q["poses3d"][0][0], q["poses2d"][0][0], q["uncertainties"][0][0]
            p3 = p3.float().cpu().numpy() / 1000.0                      # mm -> m, camera axes
            p2 = p2.float().cpu().numpy()
            u = u.float().cpu().numpy()                                 # metres: ~0.03-0.06 in view, ~0.1+ hidden
        ctx["nlf_n"] = n + 1
        # the next frame's box: this frame's points, padded (a lost person - huge uncertainty - makes it detect again)
        lo, hi = p2.min(0), p2.max(0)
        bw, bh = hi[0] - lo[0], hi[1] - lo[1]
        if float(np.median(u)) > 0.2 or bw < 20 or bh < 40:
            ctx["nlf_box"] = None
        else:
            x0, y0 = max(0.0, lo[0] - 0.25 * bw), max(0.0, lo[1] - 0.12 * bh)
            x1, y1 = min(W - 1.0, hi[0] + 0.25 * bw), min(H - 1.0, hi[1] + 0.12 * bh)
            ctx["nlf_box"] = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
            track.pick([[x0, y0, x1, y1]], width=W)
        conf = np.clip(1.0 - (u - 0.04) / 0.25, 0.5, 1.0)       # the body model keeps hidden points plausible: >= 0.5
        world = np.zeros((33, 3), np.float32)
        img2 = np.zeros((33, 2), np.float32)
        cf = np.zeros(33, np.float32)
        have = np.zeros(33, bool)
        for si, mi in C.SMPL_TO_MP.items():
            world[mi], img2[mi], cf[mi], have[mi] = p3[si], p2[si], conf[si], True
        for k, (mi, _) in enumerate(self.surface):
            world[mi], img2[mi], cf[mi], have[mi] = p3[24 + k], p2[24 + k], conf[24 + k], True
        for mi in C.SMPL_FINGERTIPS:                                    # knuckles: halfway wrist -> fingertip (thumb 35 %)
            wr = C.L_WR if mi in (C.L_INDEX, C.L_PINKY, C.L_THUMB) else C.R_WR
            f = 0.35 if mi in (C.L_THUMB, C.R_THUMB) else 0.5
            world[mi] = world[wr] + (world[mi] - world[wr]) * f
            img2[mi] = img2[wr] + (img2[mi] - img2[wr]) * f
        x0, y0 = p2.min(0)
        x1, y1 = p2.max(0)
        native = C.native_kp(p2[:24], conf[:24], W, H, "smpl24")
        return [C.make_pose(img2, cf, world, have, W, H, native=native, box=[x0, y0, x1, y1])]

    def infer(self, bgr, rgb, ts_ms, ctx):
        t = torch()
        return self._core(t.from_numpy(rgb).to("cuda").permute(2, 0, 1).contiguous(), ctx)

    def infer_jpeg(self, jpeg, w, h, ctx, width=640, preview=False):
        t = torch()
        from torchvision.io import decode_jpeg
        img = decode_jpeg(t.frombuffer(bytearray(jpeg), dtype=t.uint8), device="cuda")
        poses = self._core(img, ctx)
        if preview:
            import torch.nn.functional as F
            from torchvision.io import encode_jpeg
            H, W = int(img.shape[1]), int(img.shape[2])
            small = F.interpolate(img[None].float(), size=(max(32, int(round(H * width / W))), width), mode="bilinear",
                                  antialias=True, align_corners=False)[0].clamp(0, 255).to(t.uint8)
            ctx["preview"] = encode_jpeg(small, quality=80).cpu().numpy().tobytes()
        return poses


def make(key):
    return {"yolo11": lambda: YoloPose("yolo11", "yolo11x-pose.pt", "YOLO11x-pose"),
            "yolo26": lambda: YoloPose("yolo26", "yolo26x-pose.pt", "YOLO26x-pose"),
            "rtmw3d": RTMW3D, "vitpose": ViTPose, "nlf": NLF}[key]()


def gpu_info():
    try:
        t = torch()
        return {"cuda": t.cuda.is_available(), "device": t.cuda.get_device_name(0) if t.cuda.is_available() else None,
                "torch": t.__version__, "mem_gb": round(t.cuda.memory_allocated() / 1e9, 2)}
    except Exception as e:  # torch missing
        return {"cuda": False, "error": str(e)[:200]}


del time
