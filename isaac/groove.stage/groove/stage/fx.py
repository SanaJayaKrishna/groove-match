"""Physics effects (PhysX): confetti cannons, balloons that drop on the stage, and the player's hands and feet as
kinematic spheres, so the player can punch and kick the balloons.

Pieces are made once and recycled: a burst teleports the next pieces to a cannon and gives them a velocity and spin.
The simulation runs while the timeline plays (the extension starts it).
"""
import math
import random

from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

from .stage_builder import PODIUM_TOP, bind, omni_pbr

COLORS = [(1.0, 0.25, 0.75), (0.25, 0.9, 1.0), (1.0, 0.85, 0.2), (0.4, 1.0, 0.5), (0.6, 0.35, 1.0), (1.0, 0.45, 0.2)]
PARK_Y = -20.0


class PhysicsFX:
    def __init__(self, stage, root="/World/FX", n_confetti=200, n_balloons=16):
        self.stage = stage
        self.root = root
        UsdGeom.Xform.Define(stage, root)
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, -1, 0))
        scene.CreateGravityMagnitudeAttr(9.81)
        PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        # colliders: the floor, the podium (a flat box is enough), and a catch shelf for parked pieces
        for name, t, s in (("FloorCol", (0, -0.05, 0), (18, 0.1, 18)), ("PodiumCol", (0, PODIUM_TOP / 2, 0), (3.0, PODIUM_TOP, 3.0)),
                           ("Shelf", (0, PARK_Y - 1, 0), (40, 0.2, 40))):
            c = UsdGeom.Cube.Define(stage, f"{root}/{name}")
            c.CreateSizeAttr(1.0)
            c.AddTranslateOp().Set(Gf.Vec3d(*t))
            c.AddScaleOp().Set(Gf.Vec3f(*s))
            c.CreatePurposeAttr(UsdGeom.Tokens.guide)                  # invisible
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        bouncy = UsdShade.Material.Define(stage, f"{root}/Bouncy")
        pm = UsdPhysics.MaterialAPI.Apply(bouncy.GetPrim())
        pm.CreateRestitutionAttr(0.75)
        pm.CreateStaticFrictionAttr(0.4)
        pm.CreateDynamicFrictionAttr(0.3)
        looks = [omni_pbr(stage, f"{root}/Looks/C{i}", color=c, rough=0.35, emissive=c, intensity=60)[0]
                 for i, c in enumerate(COLORS)]
        self.confetti = []
        UsdGeom.Xform.Define(stage, f"{root}/Confetti")
        for i in range(n_confetti):
            p = self._body(f"{root}/Confetti/c{i:03d}", "cube", (0.045, 0.004, 0.03), looks[i % len(looks)],
                           (random.uniform(-8, 8), PARK_Y, random.uniform(-8, 8)), density=60, lin_damp=3.5, ang_damp=1.2)
            self.confetti.append(p)
        self.balloons = []
        UsdGeom.Xform.Define(stage, f"{root}/Balloons")
        balloon_looks = [omni_pbr(stage, f"{root}/Looks/B{i}", color=c, rough=0.18, metal=0.0, specular=0.9)[0]
                         for i, c in enumerate(COLORS)]
        for i in range(n_balloons):
            p = self._body(f"{root}/Balloons/b{i:02d}", "sphere", 0.16, balloon_looks[i % len(balloon_looks)],
                           (random.uniform(-8, 8), PARK_Y, random.uniform(-8, 8)), density=8, lin_damp=1.1, ang_damp=0.8,
                           material=bouncy)
            self.balloons.append(p)
        # the player's hands and feet: kinematic spheres that follow the avatar
        self.limbs = {}
        UsdGeom.Xform.Define(stage, f"{root}/Hands")
        for name, r in (("LeftHand", 0.09), ("RightHand", 0.09), ("LeftFoot", 0.1), ("RightFoot", 0.1)):
            s = UsdGeom.Sphere.Define(stage, f"{root}/Hands/{name}")
            s.CreateRadiusAttr(r)
            s.CreatePurposeAttr(UsdGeom.Tokens.guide)
            op = s.AddTranslateOp()
            op.Set(Gf.Vec3d(0, PARK_Y, 0))
            UsdPhysics.CollisionAPI.Apply(s.GetPrim())
            rb = UsdPhysics.RigidBodyAPI.Apply(s.GetPrim())
            rb.CreateKinematicEnabledAttr(True)
            self.limbs[name] = op
        self.next_c = 0
        self.next_b = 0
        self.fired = 0

    def _body(self, path, kind, size, look, pos, density, lin_damp, ang_damp, material=None):
        if kind == "cube":
            g = UsdGeom.Cube.Define(self.stage, path)
            g.CreateSizeAttr(1.0)
        else:
            g = UsdGeom.Sphere.Define(self.stage, path)
            g.CreateRadiusAttr(size)
        t = g.AddTranslateOp()
        t.Set(Gf.Vec3d(*pos))
        o = g.AddOrientOp()
        o.Set(Gf.Quatf(1, 0, 0, 0))
        if kind == "cube":
            g.AddScaleOp().Set(Gf.Vec3f(*size))
        bind(g.GetPrim(), look)
        prim = g.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(density)
        px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        px.CreateLinearDampingAttr(lin_damp)
        px.CreateAngularDampingAttr(ang_damp)
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
        return {"prim": prim, "t": t, "o": o, "rb": rb}

    @staticmethod
    def _launch(p, pos, vel, spin):
        p["t"].Set(Gf.Vec3d(*pos))
        q = Gf.Rotation(Gf.Vec3d(random.random(), random.random(), random.random()).GetNormalized(), random.uniform(0, 360)).GetQuat()
        p["o"].Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()])))
        p["rb"].GetVelocityAttr().Set(Gf.Vec3f(*vel))
        p["rb"].GetAngularVelocityAttr().Set(Gf.Vec3f(*spin))

    def confetti_burst(self, n=60, power=1.0):
        """Two cannons at the front corners of the stage."""
        for k in range(n):
            p = self.confetti[self.next_c]
            self.next_c = (self.next_c + 1) % len(self.confetti)
            side = -1 if k % 2 == 0 else 1
            pos = (side * 2.3 + random.uniform(-0.1, 0.1), 0.25, 1.4 + random.uniform(-0.1, 0.1))
            vel = (-side * random.uniform(0.8, 2.6) * power, random.uniform(6.5, 10.0) * power, random.uniform(-1.6, 0.4))
            spin = tuple(random.uniform(-900, 900) for _ in range(3))
            self._launch(p, pos, vel, spin)
        self.fired += n

    def balloon_drop(self, n=8):
        for k in range(n):
            p = self.balloons[self.next_b]
            self.next_b = (self.next_b + 1) % len(self.balloons)
            pos = (random.uniform(-2.2, 2.2), random.uniform(4.0, 5.5), random.uniform(-1.2, 1.4))
            self._launch(p, pos, (random.uniform(-0.3, 0.3), 0, random.uniform(-0.3, 0.3)), (0, 0, 0))

    def follow(self, positions):
        """positions: {"LeftHand": (x, y, z) or None, ...} in stage metres."""
        for name, op in self.limbs.items():
            p = positions.get(name)
            op.Set(Gf.Vec3d(*(p if p is not None else (0, PARK_Y, 0))))
