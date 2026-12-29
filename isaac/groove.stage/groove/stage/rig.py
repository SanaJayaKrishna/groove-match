"""A rigged USD avatar driven by MediaPipe-style landmarks (Python port of web/avatar/puppet.js).

Retargeting, every frame, from the avatar's rest pose:
  1. hips:  rotate so the hip line and torso direction match the person's
  2. spine: Spine, Spine1, Spine2 share the rotation that matches the shoulder line
  3. head:  neck and head share the rotation that matches ears (left-right) and nose (forward)
  4. limbs: aim upper arm, forearm, hand, thigh, shin and foot along the person's segments (swing only)
Limbs whose landmarks are not visible keep the rest pose. The joint rotations go to a UsdSkel.Animation bound to the
avatar's skeleton; the avatar is placed by its root Xform (stand on the floor, or lift for a jump).

Landmarks: (33, 3) metres in the stage axes (y up; a person facing the camera at +z has their left on +x).
Rigs: Mixamo bone names with any prefix, VRoid (J_Bip_*) names, Reallusion CC names (Hip, Waist, L_Upperarm ...), or
Blender/Rigify-style names (upper_arm_L ...).
"""
import math

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

HEAD_HEIGHT = 1.55
LIMBS = [
    ("LeftArm", "LeftForeArm", 11, 13), ("LeftForeArm", "LeftHand", 13, 15), ("LeftHand", "LeftHandMiddle1", 15, (17, 19)),
    ("RightArm", "RightForeArm", 12, 14), ("RightForeArm", "RightHand", 14, 16), ("RightHand", "RightHandMiddle1", 16, (18, 20)),
    ("LeftUpLeg", "LeftLeg", 23, 25), ("LeftLeg", "LeftFoot", 25, 27), ("LeftFoot", "LeftToeBase", 27, 31),
    ("RightUpLeg", "RightLeg", 24, 26), ("RightLeg", "RightFoot", 26, 28), ("RightFoot", "RightToeBase", 28, 32),
]
NEEDED = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandMiddle1",
          "RightArm", "RightForeArm", "RightHand", "RightHandMiddle1", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
          "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
REQUIRED = ["Hips", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg"]
FEET = ["LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot"]
LOW = ["LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot", "LeftLeg", "RightLeg"]
VROID = {"Hips": "J_Bip_C_Hips", "Spine": "J_Bip_C_Spine", "Spine1": "J_Bip_C_Chest", "Spine2": "J_Bip_C_UpperChest",
         "Neck": "J_Bip_C_Neck", "Head": "J_Bip_C_Head"}
RIGIFY = {"Hips": ["hips", "pelvis"], "Spine": ["spine"], "Spine1": ["chest", "spine1", "spine_01"],
          "Spine2": ["upper_chest", "spine2", "spine_02"], "Neck": ["neck"], "Head": ["head", "head_1"]}
for _s, _c in (("Left", "L"), ("Right", "R")):
    RIGIFY.update({f"{_s}Arm": [f"upper_arm_{_c}", f"upperarm_{_c}", f"upper_arm.{_c}"],
                   f"{_s}ForeArm": [f"forearm_{_c}", f"lower_arm_{_c}", f"forearm.{_c}"],
                   f"{_s}Hand": [f"hand_{_c}", f"hand.{_c}"], f"{_s}HandMiddle1": [f"palm_03_{_c}", f"f_middle_01_{_c}", f"middle_01_{_c}"],
                   f"{_s}UpLeg": [f"thigh_{_c}", f"upper_leg_{_c}", f"thigh.{_c}"], f"{_s}Leg": [f"shin_{_c}", f"lower_leg_{_c}", f"shin.{_c}"],
                   f"{_s}Foot": [f"foot_{_c}", f"foot.{_c}"], f"{_s}ToeBase": [f"toe_{_c}", f"toes_{_c}", f"toe.{_c}"]})
# Reallusion Character Creator (CC3/CC4 "GameBase" and the NVIDIA digital humans): Hip, Waist, Spine01, L_Upperarm ...,
# with or without the CC_Base_ prefix
CC = {"Hips": "Hip", "Spine": "Waist", "Spine1": "Spine01", "Spine2": "Spine02", "Neck": "NeckTwist01", "Head": "Head"}
for _s, _c in (("Left", "L"), ("Right", "R")):
    CC.update({f"{_s}Arm": f"{_c}_Upperarm", f"{_s}ForeArm": f"{_c}_Forearm", f"{_s}Hand": f"{_c}_Hand",
               f"{_s}HandMiddle1": f"{_c}_Mid1", f"{_s}UpLeg": f"{_c}_Thigh", f"{_s}Leg": f"{_c}_Calf",
               f"{_s}Foot": f"{_c}_Foot", f"{_s}ToeBase": f"{_c}_ToeBase"})
for _s, _c in (("Left", "L"), ("Right", "R")):
    VROID.update({f"{_s}Arm": f"J_Bip_{_c}_UpperArm", f"{_s}ForeArm": f"J_Bip_{_c}_LowerArm", f"{_s}Hand": f"J_Bip_{_c}_Hand",
                  f"{_s}HandMiddle1": f"J_Bip_{_c}_Middle1", f"{_s}UpLeg": f"J_Bip_{_c}_UpperLeg",
                  f"{_s}Leg": f"J_Bip_{_c}_LowerLeg", f"{_s}Foot": f"J_Bip_{_c}_Foot", f"{_s}ToeBase": f"J_Bip_{_c}_ToeBase"})


# ---------------------------------------------------------------- small rotation helpers (3x3, column vectors)
def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rot_between(a, b):
    """Shortest-arc rotation taking direction a onto direction b."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:                                   # opposite: any perpendicular axis
        axis = unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]))
        return axis_angle(axis, math.pi)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def axis_angle(axis, ang):
    x, y, z = unit(np.asarray(axis, float))
    c, s, t = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def fraction(R, f):
    """The rotation R scaled to a fraction f of its angle."""
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-9:
        return np.eye(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(axis) < 1e-9:
        return R if f >= 0.5 else np.eye(3)
    return axis_angle(axis, ang * f)


def basis(x, up):
    X = unit(np.asarray(x, float))
    Z = np.cross(X, up)
    if np.dot(Z, Z) < 1e-10:
        return None
    Z = unit(Z)
    Y = np.cross(Z, X)
    return np.stack([X, Y, Z], axis=1)


def between(xc, uc, xt, ut):
    C, T = basis(xc, uc), basis(xt, ut)
    if C is None or T is None:
        return None
    return T @ C.T


def rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def quat_of(R):
    q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()   # Gf is row-vector: pass R transposed
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


def quats_np(R):
    """(N, 3, 3) rotation matrices -> (N, 4) quaternions (w, x, y, z), vectorised (Shepperd's method)."""
    R = np.asarray(R, float)
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    q = np.empty((len(R), 4))
    c0 = tr > 0
    c1 = ~c0 & (m00 > m11) & (m00 > m22)
    c2 = ~c0 & ~c1 & (m11 > m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (R[c0, 2, 1] - R[c0, 1, 2]) / s, (R[c0, 0, 2] - R[c0, 2, 0]) / s, (R[c0, 1, 0] - R[c0, 0, 1]) / s], 1)
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2
    q[c1] = np.stack([(R[c1, 2, 1] - R[c1, 1, 2]) / s, 0.25 * s, (R[c1, 0, 1] + R[c1, 1, 0]) / s, (R[c1, 0, 2] + R[c1, 2, 0]) / s], 1)
    s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2
    q[c2] = np.stack([(R[c2, 0, 2] - R[c2, 2, 0]) / s, (R[c2, 0, 1] + R[c2, 1, 0]) / s, 0.25 * s, (R[c2, 1, 2] + R[c2, 2, 1]) / s], 1)
    s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2
    q[c3] = np.stack([(R[c3, 1, 0] - R[c3, 0, 1]) / s, (R[c3, 0, 2] + R[c3, 2, 0]) / s, (R[c3, 1, 2] + R[c3, 2, 1]) / s, 0.25 * s], 1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def gf_to_np(m):
    """Gf.Matrix4d (row vectors, translation in row 3) -> numpy 4x4 for column vectors."""
    return np.array([[m[r][c] for c in range(4)] for r in range(4)]).T


class SkelRig:
    """One avatar: a prim (root Xform we own) that references a converted model with a UsdSkel skeleton."""

    def __init__(self, stage, root_path, floor_y=0.0, head_height=HEAD_HEIGHT):
        self.stage = stage
        self.root = stage.GetPrimAtPath(root_path)
        skel_prim = next((p for p in Usd.PrimRange(self.root) if p.IsA(UsdSkel.Skeleton)), None)
        if skel_prim is None:
            raise RuntimeError(f"{root_path}: no UsdSkel.Skeleton found")
        self.skel = UsdSkel.Skeleton(skel_prim)
        self.joints = list(self.skel.GetJointsAttr().Get())
        n = len(self.joints)
        index = {j: i for i, j in enumerate(self.joints)}
        self.parent = [index.get(j.rsplit("/", 1)[0], -1) if "/" in j else -1 for j in self.joints]
        self.children = [[] for _ in range(n)]
        for i, p in enumerate(self.parent):
            if p >= 0:
                self.children[p].append(i)
        rest = self.skel.GetRestTransformsAttr().Get()
        if rest and len(rest) == n and max(abs(gf_to_np(m)[:3, 3]).max() for m in rest) < 1e-9:
            rest = None                                   # a broken rest pose (all at the origin): use the bind pose
        if not rest or len(rest) != n:                    # no rest pose: local = parent bind^-1 x bind
            bind = [gf_to_np(m) for m in self.skel.GetBindTransformsAttr().Get()]
            rest_np = [bind[i] if self.parent[i] < 0 else np.linalg.inv(bind[self.parent[i]]) @ bind[i] for i in range(n)]
        else:
            rest_np = [gf_to_np(m) for m in rest]
        self.t = np.array([m[:3, 3] for m in rest_np])
        self.s = np.array([np.linalg.norm(m[:3, :3], axis=0) for m in rest_np])
        self.R0 = np.array([m[:3, :3] / np.maximum(self.s[i], 1e-12) for i, m in enumerate(rest_np)])
        self.R = self.R0.copy()
        # the bones by name
        names = [j.rsplit("/", 1)[-1] for j in self.joints]
        B = {}
        hips = next((i for i, nm in enumerate(names) if nm.endswith("Hips")), None)
        cc_prefix = next((nm[:-3] for nm in names if nm.endswith("Hip") and (nm[:-3] + "L_Thigh") in names), None)
        if cc_prefix is not None:
            for nm, v in CC.items():
                if cc_prefix + v in names:
                    B[nm] = names.index(cc_prefix + v)
        elif hips is not None and names[hips] != VROID["Hips"]:
            prefix = names[hips][:-4]
            for nm in NEEDED:
                if prefix + nm in names:
                    B[nm] = names.index(prefix + nm)
        elif VROID["Hips"] in names:
            for nm, v in VROID.items():
                if v in names:
                    B[nm] = names.index(v)
        else:
            low = [x.lower() for x in names]
            for nm, cands in RIGIFY.items():
                hit = next((c for c in cands if c.lower() in low), None)
                if hit:
                    B[nm] = low.index(hit.lower())
        lacking = [nm for nm in REQUIRED if nm not in B]
        if lacking:
            raise RuntimeError(f"{root_path}: the skeleton lacks bones {lacking}")
        self.B = B
        self.missing = [nm for nm in NEEDED if nm not in B]
        keep = set()
        for j in B.values():
            while j >= 0 and j not in keep:
                keep.add(j)
                j = self.parent[j]
        self.keep = keep                                   # FK only over these (fingers etc. are never read)
        # transform from our root Xform to the skeleton's space (constant: whatever the model file has inside)
        xf = UsdGeom.Xformable(self.root)
        xf.ClearXformOpOrder()
        self.op_t = xf.AddTranslateOp()
        self.op_r = xf.AddRotateYOp()
        self.op_s = xf.AddScaleOp()
        self.op_t.Set(Gf.Vec3d(0, 0, 0))
        self.op_r.Set(0.0)
        self.op_s.Set(Gf.Vec3f(1, 1, 1))
        cache = UsdGeom.XformCache()
        w_root = cache.GetLocalToWorldTransform(self.root)
        w_skel = cache.GetLocalToWorldTransform(skel_prim)
        self.inner = gf_to_np(w_skel * w_root.GetInverse())
        self.inner_rot = self.inner[:3, :3] / np.linalg.norm(self.inner[:3, :3], axis=0)
        # our animation, bound to the skeleton (an override on the referenced model)
        self.anim = UsdSkel.Animation.Define(stage, self.root.GetPath().AppendChild("GrooveAnim"))
        self.anim.GetJointsAttr().Set(self.joints)
        self.anim.GetTranslationsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in self.t]))
        self.anim.GetScalesAttr().Set(Vt.Vec3hArray([Gf.Vec3h(*map(float, v)) for v in self.s]))
        UsdSkel.BindingAPI.Apply(skel_prim).CreateAnimationSourceRel().SetTargets([self.anim.GetPath()])
        self.fk()
        # face +z and one size for all models
        self.yaw = 180.0 if self.pos(B["LeftUpLeg"])[0] < self.pos(B["RightUpLeg"])[0] else 0.0
        feet = min(self.pos(B[nm])[1] for nm in FEET if nm in B) if any(nm in B for nm in FEET) else \
            self.hip_mid()[1] - 1.1 * np.linalg.norm(self.sh_mid() - self.hip_mid())
        head = self.pos(B["Head"])[1] if "Head" in B else self.sh_mid()[1] + 0.2 * np.linalg.norm(self.sh_mid() - self.hip_mid())
        if head - feet < 1e-4:
            raise RuntimeError(f"{root_path}: the converted skeleton has no height (its bones did not survive the conversion)")
        self.scale = head_height / max(1e-6, head - feet)
        self.floor_y = floor_y
        self.pos_root = np.zeros(3)
        self.head_rest = self.wrot(B["Head"]).copy() if "Head" in B else None
        self.height = head_height
        self.write()
        self.place_floor(0.0, 0.0, 0.0)

    # ------------------------------------------------------------ forward kinematics (in the root's space)
    def fk(self, start=None):
        n = len(self.joints)
        if start is None:
            if not hasattr(self, "W"):
                self.W = np.zeros((n, 4, 4))
            order = [j for j in range(n) if j in self.keep] if hasattr(self, "keep") else range(n)
        else:
            order, stack = [], [start]
            while stack:
                j = stack.pop()
                order.append(j)
                stack.extend(c for c in self.children[j] if c in self.keep)
        for j in order:
            L = np.eye(4)
            L[:3, :3] = self.R[j] * self.s[j]
            L[:3, 3] = self.t[j]
            p = self.parent[j]
            self.W[j] = (self.inner if p < 0 else self.W[p]) @ L

    def pos(self, j):
        return self.W[j][:3, 3]

    def wrot(self, j):
        M = self.W[j][:3, :3]
        return M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)

    def hip_mid(self):
        return (self.pos(self.B["LeftUpLeg"]) + self.pos(self.B["RightUpLeg"])) / 2

    def sh_mid(self):
        return (self.pos(self.B["LeftArm"]) + self.pos(self.B["RightArm"])) / 2

    def rotate_world(self, j, q):
        p = self.parent[j]
        parent_rot = self.inner_rot if p < 0 else self.wrot(p)
        self.R[j] = parent_rot.T @ q @ self.wrot(j)
        self.fk(j)

    def aim(self, j, child, a, b):
        cur = self.pos(child) - self.pos(j)
        tgt = b - a
        if np.dot(cur, cur) < 1e-12 or np.dot(tgt, tgt) < 1e-10:
            return
        self.rotate_world(j, rot_between(cur, tgt))

    # ------------------------------------------------------------ pose from landmarks
    def apply_pose(self, P, vis, min_vis=0.5):
        B = self.B
        Ry = rot_y(-self.yaw)                               # stage directions -> the root's space
        P = np.asarray(P, float) @ Ry.T
        self.R = self.R0.copy()
        self.fk()

        def seen(*ids):
            return all(vis[i] >= min_vis for i in ids)

        def pt(i):
            return (P[i[0]] + P[i[1]]) / 2 if isinstance(i, tuple) else P[i]

        torso_up = (P[11] + P[12]) / 2 - (P[23] + P[24]) / 2
        q = between(self.pos(B["LeftUpLeg"]) - self.pos(B["RightUpLeg"]), self.sh_mid() - self.hip_mid(), P[23] - P[24], torso_up)
        if q is not None:
            self.rotate_world(B["Hips"], q)
        q = between(self.pos(B["LeftArm"]) - self.pos(B["RightArm"]), self.sh_mid() - self.hip_mid(), P[11] - P[12], torso_up)
        spine = [B[nm] for nm in ("Spine", "Spine1", "Spine2") if nm in B]
        if q is not None and spine:
            part = fraction(q, 1 / len(spine))
            for j in spine:
                self.rotate_world(j, part)
        if "Neck" in B and "Head" in B and self.head_rest is not None and seen(0, 7, 8):
            x = P[7] - P[8]
            fwd = P[0] - (P[7] + P[8]) / 2
            up = np.cross(fwd, x)
            now = self.wrot(B["Head"]) @ self.head_rest.T
            q = between(now @ np.array([1.0, 0, 0]), now @ np.array([0, 1.0, 0]), x, up)
            if q is not None:
                half = fraction(q, 0.5)
                self.rotate_world(B["Neck"], half)
                self.rotate_world(B["Head"], half)
        for bone, child, a, b in LIMBS:
            ids = [a] + (list(b) if isinstance(b, tuple) else [b])
            if bone in B and child in B and seen(*ids):
                self.aim(B[bone], B[child], pt(a), pt(b))
        self.write()

    def write(self):
        q = quats_np(self.R)
        self.anim.GetRotationsAttr().Set(Vt.QuatfArray([Gf.Quatf(float(w), float(x), float(y), float(z)) for w, x, y, z in q]))

    # ------------------------------------------------------------ placement on the stage
    def to_stage(self, p):
        return self.pos_root + self.scale * (rot_y(self.yaw) @ p)

    def lowest(self):
        ys = [self.to_stage(self.pos(self.B[nm]))[1] for nm in LOW if nm in self.B]
        ys.append(self.to_stage(self.hip_mid())[1] - 0.06 * self.height)
        return min(ys)

    def place_floor(self, lift=0.0, x=0.0, z=0.0):
        h = self.to_stage(self.hip_mid())
        self.pos_root = self.pos_root + np.array([x - h[0], 0.0, z - h[2]])
        self.pos_root[1] += self.floor_y + lift - self.lowest()
        self.op_t.Set(Gf.Vec3d(*map(float, self.pos_root)))
        self.op_r.Set(float(self.yaw))
        self.op_s.Set(Gf.Vec3f(float(self.scale), float(self.scale), float(self.scale)))

    def joint_stage(self, name):
        return self.to_stage(self.pos(self.B[name])) if name in self.B else None

    def set_visible(self, on):
        img = UsdGeom.Imageable(self.root)
        if on:
            img.MakeVisible()
        else:
            img.MakeInvisible()


class OneEuro:
    def __init__(self):
        self.x = None
        self.dx = 0.0
        self.t = 0.0

    def filter(self, v, t, min_cutoff=2.5, beta=0.6):
        if self.x is None:
            self.x, self.t = v, t
            return v
        dt = max(1e-3, t - self.t)
        self.t = t

        def alpha(cut):
            return 1 / (1 + 1 / (2 * math.pi * cut) / dt)

        self.dx += alpha(1.0) * ((v - self.x) / dt - self.dx)
        self.x += alpha(min_cutoff + beta * abs(self.dx)) * (v - self.x)
        return self.x
