"""
Shared pieces of the pose engines: the MediaPipe 33-landmark target format, keypoint-set conversions (COCO-17,
COCO-WholeBody-133, SMPL, Human3.6M-17), the 2D->3D lifter for 2D-only engines, person tracking and smoothing.

Every engine returns poses in the format the rest of the POC already uses (MediaPipe Pose Landmarker):
    {"image": 33 x [x, y, z, visibility, presence]   x, y normalised to the image (0..1), z relative depth
     "world": 33 x [x, y, z]                          metres, origin between the hips, x right, y down, z away
     "native": {"set": "coco17" | "wb133" | ..., "kp": N x [x, y, conf]}   the engine's own keypoints (for drawing)
     "box": [x0, y0, x1, y1]  normalised}
so the avatar, the dance game, the multi-camera rig and the RTX stage work with any engine unchanged.
"""
import math
import os

import numpy as np

MODEL_DIR = os.environ.get("POSE_MODEL_DIR", "/models")

# MediaPipe landmark indices
NOSE, L_EYE_IN, L_EYE, L_EYE_OUT, R_EYE_IN, R_EYE, R_EYE_OUT, L_EAR, R_EAR, MOUTH_L, MOUTH_R = range(11)
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB = range(11, 23)
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE = range(23, 33)
BODY = [L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]   # the 12 that matter most

# COCO-17 -> MediaPipe index (the points both sets have)
COCO_TO_MP = {0: NOSE, 1: L_EYE, 2: R_EYE, 3: L_EAR, 4: R_EAR, 5: L_SH, 6: R_SH, 7: L_EL, 8: R_EL, 9: L_WR, 10: R_WR,
              11: L_HIP, 12: R_HIP, 13: L_KNEE, 14: R_KNEE, 15: L_ANK, 16: R_ANK}
COCO_SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
                 (11, 13), (13, 15), (12, 14), (14, 16)]

# COCO-WholeBody-133: 0-16 body (COCO), 17-22 feet, 23-90 face (68 points), 91-111 left hand, 112-132 right hand
WB_TO_MP = dict(COCO_TO_MP)
WB_TO_MP.update({17: L_TOE, 19: L_HEEL, 20: R_TOE, 22: R_HEEL,
                 23 + 42: L_EYE_IN, 23 + 45: L_EYE_OUT, 23 + 39: R_EYE_IN, 23 + 36: R_EYE_OUT,
                 23 + 54: MOUTH_L, 23 + 48: MOUTH_R,
                 91 + 17: L_PINKY, 91 + 5: L_INDEX, 91 + 3: L_THUMB, 112 + 17: R_PINKY, 112 + 5: R_INDEX, 112 + 3: R_THUMB})
WB_SKELETON = COCO_SKELETON + [(15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)] + \
    [(91 + a, 91 + b) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
                                   (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
                                   (18, 19), (19, 20)]] + \
    [(112 + a, 112 + b) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
                                     (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
                                     (18, 19), (19, 20)]]

# SMPL joints (NLF): 0 pelvis 1 L hip 2 R hip 3 spine1 4 L knee 5 R knee 6 spine2 7 L ankle 8 R ankle 9 spine3
# 10 L foot 11 R foot 12 neck 13 L collar 14 R collar 15 head 16 L shoulder 17 R shoulder 18 L elbow 19 R elbow
# 20 L wrist 21 R wrist 22 L hand 23 R hand
SMPL_TO_MP = {16: L_SH, 17: R_SH, 18: L_EL, 19: R_EL, 20: L_WR, 21: R_WR, 1: L_HIP, 2: R_HIP, 4: L_KNEE, 5: R_KNEE,
              7: L_ANK, 8: R_ANK}
# SMPL mesh vertices for points the joints lack (the vertex ids the SMPL-X / OpenPose fits use)
SMPL_VERTS = {NOSE: 332, L_EYE: 2800, R_EYE: 6260, L_EAR: 583, R_EAR: 4071, L_HEEL: 3387, R_HEEL: 6787,
              L_TOE: 3216, R_TOE: 6617}
SMPL_FINGERTIPS = {L_INDEX: 2319, L_PINKY: 2673, L_THUMB: 2746, R_INDEX: 5782, R_PINKY: 6133, R_THUMB: 6191}
SMPL_SKELETON = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (7, 10), (8, 11), (9, 12),
                 (9, 13), (9, 14), (12, 15), (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21), (20, 22),
                 (21, 23)]

# Human3.6M-17 (the lifter): 0 pelvis 1 R hip 2 R knee 3 R ankle 4 L hip 5 L knee 6 L ankle 7 spine 8 thorax
# 9 neck/nose 10 head 11 L shoulder 12 L elbow 13 L wrist 14 R shoulder 15 R elbow 16 R wrist
H36M_TO_MP = {1: R_HIP, 2: R_KNEE, 3: R_ANK, 4: L_HIP, 5: L_KNEE, 6: L_ANK, 9: NOSE, 11: L_SH, 12: L_EL, 13: L_WR,
              14: R_SH, 15: R_EL, 16: R_WR}


def coco_to_h36m(kp):
    """COCO-17 (N x >=2) -> Human3.6M-17 2D, the conversion MMPose's two-stage 3D demo uses."""
    out = np.zeros((17, kp.shape[1]), np.float32)
    out[0] = (kp[11] + kp[12]) / 2
    out[8] = (kp[5] + kp[6]) / 2
    out[7] = (out[0] + out[8]) / 2
    out[10] = (kp[1] + kp[2]) / 2
    out[[1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 14, 15, 16]] = kp[[12, 14, 16, 11, 13, 15, 0, 5, 7, 9, 6, 8, 10]]
    return out


# ---------------------------------------------------------------- building the MediaPipe-format pose
def _unit(v, fallback):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.asarray(fallback, np.float32)


def body_frame(world):
    """left, up, forward unit vectors of the body (camera axes: x right, y down, z away)."""
    left = _unit(world[L_HIP] - world[R_HIP] + world[L_SH] - world[R_SH], (1, 0, 0))
    up = _unit((world[L_SH] + world[R_SH]) / 2 - (world[L_HIP] + world[R_HIP]) / 2, (0, -1, 0))
    fwd = _unit(np.cross(left, up), (0, 0, -1))
    up = _unit(np.cross(fwd, left), (0, -1, 0))
    return left, up, fwd


def fill_missing(world, have):
    """Make up the MediaPipe points an engine does not give (face, hands, feet) from the ones it does, in 3D.
    `have`: bool[33]. Returns the completed world array and a bool[33] of the points that were made up."""
    w = world.copy()
    made = np.zeros(33, bool)
    left, up, fwd = body_frame(w)

    def put(i, value):
        if not have[i]:
            w[i] = value
            made[i] = True

    # head: nose, eyes, ears, mouth around the head centre
    sh_mid = (w[L_SH] + w[R_SH]) / 2
    sh_w = max(0.2, float(np.linalg.norm(w[L_SH] - w[R_SH])))
    if have[NOSE]:
        head = w[NOSE] - fwd * 0.09
    elif have[L_EAR] and have[R_EAR]:
        head = (w[L_EAR] + w[R_EAR]) / 2
    else:
        head = sh_mid + up * 0.25
    put(NOSE, head + fwd * 0.10)
    put(L_EAR, head + left * 0.075)
    put(R_EAR, head - left * 0.075)
    put(L_EYE, w[NOSE] + left * 0.032 + up * 0.035 - fwd * 0.02)
    put(R_EYE, w[NOSE] - left * 0.032 + up * 0.035 - fwd * 0.02)
    put(L_EYE_IN, (w[L_EYE] * 2 + w[NOSE]) / 3)
    put(R_EYE_IN, (w[R_EYE] * 2 + w[NOSE]) / 3)
    put(L_EYE_OUT, w[L_EYE] + left * 0.02)
    put(R_EYE_OUT, w[R_EYE] - left * 0.02)
    put(MOUTH_L, w[NOSE] - up * 0.045 + left * 0.025 - fwd * 0.01)
    put(MOUTH_R, w[NOSE] - up * 0.045 - left * 0.025 - fwd * 0.01)
    # hands: continue the forearm; index and pinky knuckles a little to either side
    for wr, el, idx, pinky, thumb, side in ((L_WR, L_EL, L_INDEX, L_PINKY, L_THUMB, 1), (R_WR, R_EL, R_INDEX, R_PINKY, R_THUMB, -1)):
        d = _unit(w[wr] - w[el], -up)
        across = _unit(np.cross(d, fwd), left) * side
        put(idx, w[wr] + d * 0.085 + across * 0.02)
        put(pinky, w[wr] + d * 0.075 - across * 0.025)
        put(thumb, w[wr] + d * 0.05 + across * 0.04 + fwd * 0.02)
    # feet: heel under and behind the ankle, toes forward on the floor
    for ank, heel, toe in ((L_ANK, L_HEEL, L_TOE), (R_ANK, R_HEEL, R_TOE)):
        put(heel, w[ank] - up * 0.06 - fwd * 0.05)
        put(toe, w[ank] - up * 0.07 + fwd * 0.14)
    del sh_w
    return w, made


def weak_projection(world, image_xy, have2d):
    """Scale s and offset t with image ~= world[:, :2] * s + t (least squares over points known in both)."""
    idx = [i for i in BODY + [NOSE] if have2d[i]]
    if len(idx) < 3:
        return None
    a, b = world[idx, :2], image_xy[idx]
    am, bm = a.mean(0), b.mean(0)
    den = float(((a - am) ** 2).sum())
    if den < 1e-9:
        return None
    s = float(((a - am) * (b - bm)).sum()) / den
    return s, bm - am * s


def make_pose(image_xy, conf, world, have, w, h, native=None, box=None):
    """Assemble one MediaPipe-format pose.
    image_xy: 33 x 2 pixels (rows where have=False are ignored), conf: 33 confidences (0..1),
    world: 33 x 3 metres (camera axes, any origin) for the points in `have` (or a complete array), w/h image size."""
    have = np.asarray(have, bool)
    world = np.asarray(world, np.float32)
    image_xy = np.asarray(image_xy, np.float32)
    conf = np.asarray(conf, np.float32)
    world, made = fill_missing(world, have)
    hip = (world[L_HIP] + world[R_HIP]) / 2
    world = world - hip
    # points without their own image position: project the 3D ones (weak perspective fitted on the known ones)
    proj = weak_projection(world, image_xy, have)
    img = image_xy.copy()
    if proj is not None:
        s, t = proj
        img[~have] = world[~have, :2] * s + t
        zscale = s / w
    else:
        zscale = 1.0 / max(w, 1)
    vis = conf.copy()
    parent = {L_PINKY: L_WR, L_INDEX: L_WR, L_THUMB: L_WR, R_PINKY: R_WR, R_INDEX: R_WR, R_THUMB: R_WR,
              L_HEEL: L_ANK, L_TOE: L_ANK, R_HEEL: R_ANK, R_TOE: R_ANK}
    for i in np.nonzero(made)[0]:
        vis[i] = 0.9 * conf[parent[i]] if i in parent else 0.9 * float(np.mean(conf[[L_SH, R_SH]]))
    image = [[round(float(img[i, 0] / w), 5), round(float(img[i, 1] / h), 5), round(float(world[i, 2] * zscale), 5),
              round(float(vis[i]), 3), round(float(min(1.0, vis[i] + 0.05)), 3)] for i in range(33)]
    out = {"image": image, "world": [[round(float(c), 4) for c in world[i]] for i in range(33)]}
    if native is not None:
        out["native"] = native
    if box is not None:
        out["box"] = [round(float(box[0] / w), 4), round(float(box[1] / h), 4), round(float(box[2] / w), 4),
                      round(float(box[3] / h), 4)]
    return out


def native_kp(kp, conf, w, h, name):
    return {"set": name, "kp": [[round(float(x / w), 4), round(float(y / h), 4), round(float(c), 3)]
                                for (x, y), c in zip(kp[:, :2], conf)]}


# ---------------------------------------------------------------- the 2D -> 3D lifter (VideoPose3D, single frame)
class Lifter:
    """Human3.6M-17 2D -> 3D (metres, root-relative, camera axes) with MMPose's single-frame VideoPose3D
    (videopose_h36m_1frame_fullconv_supervised_cpn_ft): 4 residual blocks of 1024-wide 1x1 convolutions.
    The 2D pose is first moved and scaled into a virtual 1000-px frame the way the Human3.6M subjects appear
    (about 450 px tall, centred), so a small or off-centre person is still in the training distribution."""

    def __init__(self, device):
        import torch
        import torch.nn as nn

        class Unit(nn.Module):
            def __init__(self, cin, cout):
                super().__init__()
                self.conv = nn.Conv1d(cin, cout, 1, bias=False)
                self.bn = nn.BatchNorm1d(cout, momentum=0.1)

            def forward(self, x):
                return torch.relu(self.bn(self.conv(x)))

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Sequential(Unit(1024, 1024))
                self.conv2 = nn.Sequential(Unit(1024, 1024))

            def forward(self, x):
                return x + self.conv2(self.conv1(x))

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.expand_conv = Unit(34, 1024)
                self.tcn_blocks = nn.ModuleList([Block() for _ in range(4)])

            def forward(self, x):
                x = self.expand_conv(x)
                for b in self.tcn_blocks:
                    x = b(x)
                return x

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(1024, 51, 1)

            def forward(self, x):
                return self.conv(x)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = Backbone()
                self.keypoint_head = Head()

            def forward(self, x):
                return self.keypoint_head(self.backbone(x))

        self.torch = torch
        self.device = device
        ckpt = torch.load(os.path.join(MODEL_DIR, "engines", "vp3d_1frame.pth"), map_location="cpu", weights_only=False)
        net = Net()
        net.load_state_dict(ckpt["state_dict"])
        self.net = net.eval().to(device)

    def __call__(self, h36m_xy):
        """h36m_xy: 17 x 2 pixels -> 17 x 3 metres (root-relative)."""
        p = np.asarray(h36m_xy, np.float32)
        lo, hi = p.min(0), p.max(0)
        size = max(float(hi[1] - lo[1]), float(hi[0] - lo[0]) * 0.8, 1.0)
        centre = (lo + hi) / 2
        v = (p - centre) * (450.0 / size) + 500.0           # virtual 1000 x 1000 frame
        v = v / 1000.0 * 2 - 1.0
        x = self.torch.from_numpy(v.reshape(1, 34, 1)).to(self.device)
        with self.torch.inference_mode():
            out = self.net(x).reshape(17, 3).float().cpu().numpy()
        return out - out[0]


# ---------------------------------------------------------------- choosing the player among several people
class MainPerson:
    """The player, when several people are in view: of the people about as tall as the tallest one (at least 55 %: a
    person further back does not count), the one nearest the middle of the picture, left to right. The current player
    keeps the place until someone else is clearly nearer the middle (by 8 % of the picture's width), so two people
    near the middle do not swap from frame to frame. One person alone is always the player."""

    MIN_REL_HEIGHT = 0.55
    MARGIN = 0.08

    def __init__(self):
        self.box = None
        self.lost = 0
        self.switches = 0

    @staticmethod
    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0

    def pick(self, boxes, scores=None, width=None):
        """boxes: [x0, y0, x1, y1] each; width: the picture's width (same units). Returns the player's index (or None)."""
        if not len(boxes):
            self.lost += 1
            if self.lost > 15:
                self.box = None
            return None
        boxes = [[float(c) for c in b[:4]] for b in boxes]
        if width is None:                                   # no picture size: the widest span of the boxes
            width = max(b[2] for b in boxes) - min(b[0] for b in boxes) or 1.0
            mid = (max(b[2] for b in boxes) + min(b[0] for b in boxes)) / 2
        else:
            mid = width / 2
        tall = max(b[3] - b[1] for b in boxes)
        cand = [i for i, b in enumerate(boxes) if b[3] - b[1] >= self.MIN_REL_HEIGHT * tall]
        off = {i: abs((boxes[i][0] + boxes[i][2]) / 2 - mid) / width for i in cand}
        best = min(cand, key=lambda i: off[i])
        if self.box is not None:                            # the current player, if still among them
            cur = max(cand, key=lambda i: self.iou(self.box, boxes[i]))
            if self.iou(self.box, boxes[cur]) > 0.25:
                if off[cur] <= off[best] + self.MARGIN:
                    best = cur
                else:
                    self.switches += 1
        self.box = boxes[best]
        self.lost = 0
        return best


def central_pose(poses, ctx):
    """Engines that give several people (MediaPipe with num_poses > 1): only the player (MainPerson), from each
    pose's visible image points (normalised 0..1)."""
    if len(poses) <= 1:
        return poses
    boxes = []
    for p in poses:
        pts = [q for q in p["image"] if len(q) < 4 or q[3] >= 0.3] or p["image"]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    j = ctx.setdefault("track", MainPerson()).pick(boxes, width=1.0)
    return [poses[j]]


# ---------------------------------------------------------------- smoothing
class OneEuro:
    """One Euro filter over a whole array (Casiez et al. 2012): little lag on fast moves, little jitter at rest."""

    def __init__(self, min_cutoff=1.5, beta=0.5, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self.x is None or self.x.shape != x.shape or t - self.t > 0.5 or t <= self.t:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = self.dx + a_d * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)
        self.x = self.x + a * (x - self.x)
        self.t = t
        return self.x


class PoseSmoother:
    """One Euro on the image and world landmarks of the first pose; `strength` 0 (off) .. 1 (smoothest)."""

    def __init__(self):
        self.img = OneEuro()
        self.world = OneEuro()

    def __call__(self, poses, t, strength):
        if not poses or strength <= 0:
            return poses
        mc = 4.0 + (0.5 - 4.0) * strength           # Hz at rest: 4 (light) .. 0.5 (heavy)
        for f in (self.img, self.world):
            f.min_cutoff, f.beta = mc, 0.8
        p = poses[0]
        img = np.asarray(p["image"], np.float64)
        img[:, :3] = self.img(img[:, :3], t)
        p["image"] = [[round(float(v), 5) for v in row[:3]] + list(map(float, row[3:])) for row in img]
        if p.get("world"):
            wv = self.world(np.asarray(p["world"], np.float64), t)
            p["world"] = [[round(float(v), 4) for v in row] for row in wv]
        return poses
