"""The concert stage: glossy floor, a podium with an LED ring, an LED wall, truss with moving-head lights and their
beams, key/fill/rim lights, a dome light for reflections, and the camera. Everything is made in code (no downloads).

ConcertStage.update(t, beat_phase, energy, tier, match) animates it every frame: the LED wall runs colour waves on
the beat, the moving heads sweep, the ring pulses, and the palette changes with the tier (warm EASY, cool MEDIUM,
hot HARD, red-and-white HEAVY with strobes).
"""
import glob
import math

from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

PALETTES = {                    # per tier: main, second, accent (linear-ish RGB 0..1)
    1: [(1.0, 0.62, 0.25), (1.0, 0.36, 0.62), (1.0, 0.92, 0.8)],
    2: [(0.2, 0.85, 1.0), (0.25, 0.4, 1.0), (0.85, 0.95, 1.0)],
    3: [(1.0, 0.5, 0.05), (1.0, 0.2, 0.8), (1.0, 0.9, 0.3)],
    4: [(1.0, 0.1, 0.22), (1.0, 1.0, 1.0), (0.55, 0.15, 1.0)],
}
PODIUM_TOP = 0.10
HDRI_DIR = "/workspace/groove_assets/hdri"     # 8K Poly Haven HDRIs (CC0), copied into the Isaac Sim container
# Venues: "concert" is the built set (LED wall, truss, moving heads, fog); the others put the podium in a real place
# photographed as an HDRI (Poly Haven, CC0): the dome light shows it as the background and lights the dancer with it.
# rot: dome turn (degrees) so the nicest part faces the camera; dome: dome intensity; keys: key/fill/rim factor.
VENUES = {
    "concert": {"label": "Concert stage (light show)"},
    "dancing_hall": {"label": "Dancing hall", "hdri": "dancing_hall_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.5},
    "music_hall": {"label": "Music hall", "hdri": "music_hall_01_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.5},
    "ballroom": {"label": "Ballroom", "hdri": "ballroom_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.5},
    "neon_studio": {"label": "Neon studio", "hdri": "neon_photostudio_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.4},
    "circus_arena": {"label": "Circus arena", "hdri": "circus_arena_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.5},
    "park_stage": {"label": "Park music stage", "hdri": "park_music_stage_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.35},
    "city_night": {"label": "City at night", "hdri": "modern_buildings_night_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.6},
    "rooftop": {"label": "Hotel rooftop", "hdri": "hotel_rooftop_balcony_8k.hdr", "rot": 0, "dome": 1000.0, "keys": 0.35},
}
AUTO_VENUES = {1: "dancing_hall", 2: "music_hall", 3: "neon_studio", 4: "concert"}   # "auto": by the step's tier


def _mix(a, b, f):
    return tuple(x + (y - x) * f for x, y in zip(a, b))


def omni_pbr(stage, path, color=(0.5, 0.5, 0.5), rough=0.4, metal=0.0, emissive=None, intensity=0.0, opacity=None,
             specular=0.5):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metal)
    sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(specular)
    if emissive is not None:
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(intensity)
    if opacity is not None:
        sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(opacity)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateVolumeOutput("mdl"), mat.CreateDisplacementOutput("mdl")):
        o.ConnectToSource(out)
    return mat, sh


def bind(prim, mat, stronger=False):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    api.Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants if stronger else UsdShade.Tokens.fallbackStrength)


def xform(stage, path, t=(0, 0, 0), r=None, s=None):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*t))
    if r is not None:
        x.AddRotateXYZOp().Set(Gf.Vec3f(*r))
    if s is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*s))
    return x


def cube(stage, path, t, s, mat=None, r=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*t))
    if r is not None:
        c.AddRotateXYZOp().Set(Gf.Vec3f(*r))
    c.AddScaleOp().Set(Gf.Vec3f(*s))
    if mat is not None:
        bind(c.GetPrim(), mat)
    return c


def cylinder(stage, path, t, radius, height, axis="Y", mat=None, r=None):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateAxisAttr(axis)
    c.AddTranslateOp().Set(Gf.Vec3d(*t))
    if r is not None:
        c.AddRotateXYZOp().Set(Gf.Vec3f(*r))
    if mat is not None:
        bind(c.GetPrim(), mat)
    return c


def look_at_matrix(eye, target, up=(0, 1, 0)):
    """Gf.Matrix4d for a camera at eye looking at target (USD cameras look down -Z)."""
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
    return m.GetInverse()


class ConcertStage:
    def __init__(self, stage, root="/World/Stage"):
        self.stage = stage
        self.root = root
        UsdGeom.Xform.Define(stage, root)
        L = f"{root}/Looks"
        UsdGeom.Scope.Define(stage, L)
        # floor and podium
        self.m_floor, _ = omni_pbr(stage, f"{L}/Floor", color=(0.02, 0.02, 0.03), rough=0.12, metal=0.0, specular=0.8)
        self.m_podium, _ = omni_pbr(stage, f"{L}/Podium", color=(0.05, 0.05, 0.07), rough=0.2, metal=0.3)
        self.m_metal, _ = omni_pbr(stage, f"{L}/Truss", color=(0.55, 0.56, 0.6), rough=0.35, metal=1.0)
        self.m_dark, _ = omni_pbr(stage, f"{L}/Dark", color=(0.03, 0.03, 0.035), rough=0.6)
        cylinder(stage, f"{root}/Floor", (0, -0.01, 0), 9.0, 0.02, mat=self.m_floor)
        cylinder(stage, f"{root}/Podium", (0, PODIUM_TOP / 2, 0), 1.7, PODIUM_TOP, mat=self.m_podium)
        # LED ring around the podium (48 segments, one material)
        self.m_ring, self.s_ring = omni_pbr(stage, f"{L}/Ring", color=(0, 0, 0), emissive=(1, 0.6, 0.3), intensity=1500)
        UsdGeom.Xform.Define(stage, f"{root}/Ring")
        for i in range(48):
            a = 2 * math.pi * i / 48
            cube(stage, f"{root}/Ring/s{i:02d}", (1.72 * math.sin(a), PODIUM_TOP - 0.02, 1.72 * math.cos(a)),
                 (0.2, 0.025, 0.04), mat=self.m_ring, r=(0, math.degrees(a), 0))
        # LED wall: 24 x 10 small tiles with dark gaps, 8 materials (diagonal groups) so colour waves cost little
        self.wall = []
        NG = 8
        for g in range(NG):
            m, sh = omni_pbr(stage, f"{L}/Wall{g}", color=(0.0, 0.0, 0.0), emissive=(1, 1, 1), intensity=300, rough=0.3)
            self.wall.append((m, sh))
        UsdGeom.Xform.Define(stage, f"{root}/Wall")
        cube(stage, f"{root}/Wall/back", (0, 2.3, -4.45), (8.6, 4.6, 0.1), mat=self.m_dark)
        for c in range(24):
            for r in range(10):
                g = (c + 2 * r) % NG
                cube(stage, f"{root}/Wall/t{c:02d}{r}", (-4.03 + c * 0.35, 0.42 + r * 0.42, -4.37), (0.27, 0.32, 0.04),
                     mat=self.wall[g][0])
        # side speaker towers
        for sx in (-3.4, 3.4):
            for k in range(3):
                cube(stage, f"{root}/Spk{'L' if sx < 0 else 'R'}{k}", (sx, 0.42 + 0.84 * k, -2.6), (0.9, 0.8, 0.7),
                     mat=self.m_dark)
        # truss: two bars over the stage and four posts
        for z in (-2.0, 1.2):
            cylinder(stage, f"{root}/TrussBar{'B' if z < 0 else 'F'}", (0, 3.7, z), 0.06, 8.4, axis="X", mat=self.m_metal)
        for x in (-4.1, 4.1):
            for z in (-2.0, 1.2):
                cylinder(stage, f"{root}/Post{'L' if x < 0 else 'R'}{'B' if z < 0 else 'F'}", (x, 1.85, z), 0.07, 3.7,
                         mat=self.m_metal)
        # moving heads with beams (light + a see-through emissive cone)
        self.heads = []
        self.m_beam, self.s_beam = omni_pbr(stage, f"{L}/Beam", color=(0, 0, 0), emissive=(1, 1, 1), intensity=40,
                                            opacity=0.06)
        for i, (x, z) in enumerate([(-3.0, -2.0), (-1.0, -2.0), (1.0, -2.0), (3.0, -2.0), (-2.0, 1.2), (2.0, 1.2)]):
            hp = f"{root}/Head{i}"
            hx = UsdGeom.Xform.Define(stage, hp)
            hx.AddTranslateOp().Set(Gf.Vec3d(x, 3.6, z))
            rot = hx.AddRotateXYZOp()
            rot.Set(Gf.Vec3f(-90, 0, 0))
            cube(stage, f"{hp}/body", (0, 0, 0.05), (0.18, 0.18, 0.22), mat=self.m_dark)
            lt = UsdLux.SphereLight.Define(stage, f"{hp}/light")
            lt.CreateRadiusAttr(0.05)
            lt.CreateIntensityAttr(60000.0)
            lt.CreateColorAttr(Gf.Vec3f(1, 1, 1))
            sh = UsdLux.ShapingAPI.Apply(lt.GetPrim())
            sh.CreateShapingConeAngleAttr(12.0)
            sh.CreateShapingConeSoftnessAttr(0.25)
            cone = UsdGeom.Cone.Define(stage, f"{hp}/beam")
            cone.CreateRadiusAttr(0.75)
            cone.CreateHeightAttr(4.2)
            cone.CreateAxisAttr("Z")
            cone.AddTranslateOp().Set(Gf.Vec3d(0, 0, -2.1))
            bind(cone.GetPrim(), self.m_beam)
            self.heads.append({"rot": rot, "light": lt, "x": x, "z": z, "i": i})
        # key, fill and rim lights; dome for reflections
        key = UsdLux.RectLight.Define(stage, f"{root}/Key")
        key.CreateWidthAttr(2.5)
        key.CreateHeightAttr(1.5)
        key.CreateIntensityAttr(9000.0)
        key.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.94))
        kx = UsdGeom.Xformable(key.GetPrim())
        kx.AddTransformOp().Set(look_at_matrix((1.5, 2.8, 4.0), (0, 1.0, 0)))
        fill = UsdLux.RectLight.Define(stage, f"{root}/Fill")
        fill.CreateWidthAttr(2.0)
        fill.CreateHeightAttr(1.2)
        fill.CreateIntensityAttr(3500.0)
        fill.CreateColorAttr(Gf.Vec3f(0.85, 0.9, 1.0))
        UsdGeom.Xformable(fill.GetPrim()).AddTransformOp().Set(look_at_matrix((-2.5, 1.8, 3.2), (0, 1.0, 0)))
        self.rims = []
        for i, x in enumerate((-2.2, 2.2)):
            rim = UsdLux.RectLight.Define(stage, f"{root}/Rim{i}")
            rim.CreateWidthAttr(1.0)
            rim.CreateHeightAttr(2.0)
            rim.CreateIntensityAttr(12000.0)
            UsdGeom.Xformable(rim.GetPrim()).AddTransformOp().Set(look_at_matrix((x, 2.2, -2.2), (0, 1.1, 0)))
            self.rims.append(rim)
        dome = UsdLux.DomeLight.Define(stage, f"{root}/Dome")
        dome.CreateIntensityAttr(120.0)
        hdr = sorted(glob.glob("/isaac-sim/extscache/omni.kit.widget.material_preview-*/data/domeLight/photo_studio_01_4k.hdr"))
        self.studio_hdr = hdr[0] if hdr else ""
        if hdr:
            dome.CreateTextureFileAttr(hdr[0])
        self.dome = dome
        dx = UsdGeom.Xformable(dome.GetPrim())
        self.dome_rot = dx.AddRotateYOp()                 # the venue's turn about the vertical
        self.dome_rot.Set(0.0)
        dx.AddRotateXOp().Set(-90.0)                      # RTX maps dome textures Z-up; this stage is Y-up
        self.keys = [(key, 9000.0), (fill, 3500.0)] + [(r, 12000.0) for r in self.rims]
        # the concert set's parts, hidden in the photographed venues (the podium and its ring stay)
        self.set_parts = [p for p in stage.GetPrimAtPath(root).GetChildren()
                          if p.GetName() in ("Floor", "Wall") or p.GetName().startswith(("Spk", "TrussBar", "Post", "Head"))]
        self.venue = "concert"
        # camera
        cam = UsdGeom.Camera.Define(stage, "/World/GrooveCam")
        cam.CreateFocalLengthAttr(22.0)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(11.787)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
        self.cam = cam
        self.cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()
        self.cam_path = "/World/GrooveCam"
        self.eye = (0.0, 1.5, 6.4)
        self.target = (0.0, 1.25, 0.0)
        self.cam_op.Set(look_at_matrix(self.eye, self.target))
        self.tier = 1
        self.flash = 0.0

    def set_tier(self, tier):
        self.tier = max(1, min(4, int(tier)))

    def set_venue(self, name):
        """Switch to a venue of VENUES (unknown names: the concert stage). Returns the venue now shown."""
        import carb
        v = VENUES.get(name) or VENUES["concert"]
        name = name if name in VENUES else "concert"
        if name == self.venue:
            return name
        photo = "hdri" in v
        for p in self.set_parts:
            (UsdGeom.Imageable(p).MakeInvisible if photo else UsdGeom.Imageable(p).MakeVisible)()
        if photo:
            self.dome.GetTextureFileAttr().Set(f"{HDRI_DIR}/{v['hdri']}")
            self.dome.GetIntensityAttr().Set(float(v.get("dome", 1000.0)))
            self.dome_rot.Set(float(v.get("rot", 0.0)))
        else:
            self.dome.GetTextureFileAttr().Set(self.studio_hdr)
            self.dome.GetIntensityAttr().Set(120.0)
            self.dome_rot.Set(0.0)
        f = v.get("keys", 1.0)
        for light, base in self.keys:
            light.GetIntensityAttr().Set(float(base * f))
        st = carb.settings.get_settings()
        st.set("/rtx/fog/enabled", not photo)
        self.venue = name
        return name

    def kick(self, amount=1.0):
        """A flash of light (a PERFECT, a level up)."""
        self.flash = max(self.flash, amount)

    def update(self, t, beat, energy, match=-1.0, layout="ghost", materials=True):
        """materials=False: only lights and the camera (MDL parameter changes cost more; call them less often)."""
        pal = PALETTES[self.tier]
        ph = beat % 1.0
        pulse = (1 - ph) ** 3                                       # 1 on the beat
        e = max(0.0, min(1.0, energy))
        self.flash *= 0.85
        heavy = self.tier == 4
        # LED wall: a diagonal colour wave, faster and brighter with energy
        for g, (_, sh) in enumerate(self.wall if materials else []):
            w = 0.5 + 0.5 * math.sin(2 * math.pi * (beat / 4 + g / len(self.wall)))
            col = _mix(pal[0], pal[1], w)
            if heavy and int(beat * 2) % 2 == 0 and g % 2 == 0:
                col = pal[1]
            inten = 60 + (140 + 600 * e) * (0.25 + 0.75 * pulse * w * w) + 1500 * self.flash
            sh.GetInput("emissive_color").Set(Gf.Vec3f(*col))
            sh.GetInput("emissive_intensity").Set(float(inten))
        # podium ring: the match colour when playing, else the palette
        ring = pal[2]
        if match >= 0:
            ring = (0.35, 1.0, 0.55) if match >= 0.68 else (1.0, 0.88, 0.3) if match >= 0.52 else (1.0, 0.4, 0.65)
        if materials:
            self.s_ring.GetInput("emissive_color").Set(Gf.Vec3f(*ring))
            self.s_ring.GetInput("emissive_intensity").Set(float(800 + 2200 * pulse + 3000 * self.flash))
        # moving heads: sweep in pairs, colour from the palette; beams follow (off in the photographed venues)
        for h in (self.heads if self.venue == "concert" else []):
            i = h["i"]
            speed = 0.25 + 0.5 * e + (0.4 if heavy else 0)
            pan = 28 * math.sin(2 * math.pi * (beat * speed / 4) + i * 1.3)
            base = -62 if h["z"] > 0 else -118                 # front truss aims back, back truss aims forward
            tilt = base + 18 * math.sin(2 * math.pi * (beat * speed / 8) + i * 0.7)
            h["rot"].Set(Gf.Vec3f(float(tilt), float(pan), 0.0))
            col = pal[i % 2] if not (heavy and int(beat) % 2 == 1) else pal[2]
            h["light"].GetColorAttr().Set(Gf.Vec3f(*col))
            h["light"].GetIntensityAttr().Set(float(30000 + 90000 * (0.4 + 0.6 * pulse) * (0.4 + 0.6 * e) + 150000 * self.flash))
        if materials:
            self.s_beam.GetInput("emissive_color").Set(Gf.Vec3f(*pal[0]))
            self.s_beam.GetInput("emissive_intensity").Set(float(25 + 60 * e * pulse + 80 * self.flash))
        for k, rim in enumerate(self.rims):
            rim.GetColorAttr().Set(Gf.Vec3f(*pal[k % 2]))
        # camera: a slow drift, closer for two side-by-side dancers
        photo = self.venue != "concert"            # a photographed venue has no parallax: keep the camera nearly still
        sway = (0.04 if photo else 0.25) * math.sin(t * 0.21)
        lift = (0.01 if photo else 0.05) * math.sin(t * 0.13)
        dist = 6.9 if layout == "side" else 6.4
        eye = (self.eye[0] + sway, self.eye[1] + lift, dist - 0.08 * self.flash)
        self.cam_op.Set(look_at_matrix(eye, self.target))
