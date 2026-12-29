"""Stick lines for the guide: glowing sticks along the guide's bones and dots at its joints, so the pose to follow
reads at a glance through the see-through ghost (the same stick figure as the browser game draws).

Sticks(stage, path).update(rig) every frame after the guide is posed (positions from SkelRig.joint_stage).
"""
import math

import numpy as np
from pxr import Gf, UsdGeom

from .stage_builder import bind, omni_pbr

# pairs of SkelRig bone names; "hips" and "neck" are the midpoints of the hip and shoulder joints
SEGMENTS = [("LeftArm", "RightArm"), ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
            ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"), ("LeftUpLeg", "RightUpLeg"),
            ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"),
            ("hips", "neck"), ("neck", "Head")]
DOTS = ["LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftUpLeg", "RightUpLeg",
        "LeftLeg", "RightLeg", "LeftFoot", "RightFoot"]


class Sticks:
    def __init__(self, stage, root="/World/GuideSticks", color=(1.0, 0.78, 0.18), radius=0.03):
        self.stage = stage
        UsdGeom.Xform.Define(stage, root)
        self.mat, self.shader = omni_pbr(stage, f"{root}/Looks/Stick", color=(0, 0, 0), emissive=color, intensity=9000,
                                         rough=0.4)
        self.sticks = []
        for i, _ in enumerate(SEGMENTS):
            c = UsdGeom.Cylinder.Define(stage, f"{root}/s{i:02d}")
            c.CreateRadiusAttr(radius)
            c.CreateHeightAttr(1.0)
            c.CreateAxisAttr("Y")
            x = UsdGeom.Xformable(c.GetPrim())
            ops = (x.AddTranslateOp(), x.AddOrientOp(), x.AddScaleOp())
            bind(c.GetPrim(), self.mat)
            self.sticks.append(ops)
        self.dots = []
        for i, _ in enumerate(DOTS + ["head"]):
            s = UsdGeom.Sphere.Define(stage, f"{root}/d{i:02d}")
            s.CreateRadiusAttr(0.09 if i == len(DOTS) else 0.045)
            op = UsdGeom.Xformable(s.GetPrim()).AddTranslateOp()
            bind(s.GetPrim(), self.mat)
            self.dots.append(op)
        self.img = UsdGeom.Imageable(stage.GetPrimAtPath(root))
        self.visible = True

    def set_color(self, rgb):
        self.shader.GetInput("emissive_color").Set(Gf.Vec3f(*rgb))

    def set_visible(self, on):
        if on != self.visible:
            (self.img.MakeVisible if on else self.img.MakeInvisible)()
            self.visible = on

    def update(self, rig):
        P = {n: rig.joint_stage(n) for n in set(DOTS) | {"Head"}}
        if any(P[n] is None for n in ("LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg")):
            return
        P["hips"] = (P["LeftUpLeg"] + P["RightUpLeg"]) / 2
        P["neck"] = (P["LeftArm"] + P["RightArm"]) / 2
        for (a, b), (t, o, s) in zip(SEGMENTS, self.sticks):
            if P.get(a) is None or P.get(b) is None:
                continue
            pa, pb = np.asarray(P[a], float), np.asarray(P[b], float)
            d = pb - pa
            n = float(np.linalg.norm(d))
            if n < 1e-6:
                continue
            d /= n
            # rotation taking +Y onto d
            axis = np.cross([0.0, 1.0, 0.0], d)
            sa = float(np.linalg.norm(axis))
            ang = math.atan2(sa, float(d[1]))
            if sa < 1e-8:
                q = Gf.Quatf(1, 0, 0, 0) if d[1] > 0 else Gf.Quatf(0, 1, 0, 0)
            else:
                axis /= sa
                h = math.sin(ang / 2)
                q = Gf.Quatf(math.cos(ang / 2), Gf.Vec3f(*(axis * h).tolist()))
            t.Set(Gf.Vec3d(*((pa + pb) / 2).tolist()))
            o.Set(q)
            s.Set(Gf.Vec3f(1.0, n, 1.0))
        for name, op in zip(DOTS, self.dots):
            if P.get(name) is not None:
                op.Set(Gf.Vec3d(*np.asarray(P[name], float).tolist()))
        if P.get("Head") is not None:                   # head circle a little above the head joint
            self.dots[-1].Set(Gf.Vec3d(*(np.asarray(P["Head"], float) + [0, 0.09, 0]).tolist()))
