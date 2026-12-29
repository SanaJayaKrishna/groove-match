"""
Hook steps for the dance game, written as key poses (see tools/author_moves.py for the pose values).

These are our own simplified versions of famous hook steps and social dances, made for the game: one short repeating
step each, not the original choreography. `ref` says what inspired each one. Recorded versions (Step Studio) can
replace them.

tier: 1 easy, 2 medium, 3 hard, 4 heavy.   cats: bollywood, south (Telugu/Tamil/Malayalam), global, reels.
style: the music style the game plays under the step.
"""

# hand targets (out, up, forward) from the shoulder, and elbow hints
HIP, HIP_P = (0.02, -0.34, -0.02), (1.0, 0.1, -0.3)            # hand on the hip, elbow out
COLLAR, COLLAR_P = (-0.10, -0.05, 0.12), (1.0, -0.5, 0.0)        # holding the shirt collar
V, V_P = (0.27, 0.44, 0.06), (1.0, 0.0, -0.3)                    # arms up in a V
HEAD_TOP, HEAD_P = (-0.13, 0.30, 0.03), (1.0, 0.5, 0.1)          # hands on top of the head
BEHIND_HEAD, BEHIND_P = (-0.10, 0.20, -0.07), (1.0, 0.3, 0.0)
OPP_SHOULDER, OPP_P = (-0.33, -0.03, 0.10), (0.0, -0.6, 1.0)     # hand on the other shoulder
FRONT, FRONT_P = (0.02, -0.04, 0.52), (1.0, -0.5, 0.0)


def accum(poses):
    """Each pose adds to the one before (moves that build up, like the Macarena)."""
    out, cur = [], {}
    for p in poses:
        cur = {**cur, **p}
        out.append(dict(cur))
    return out


def held(poses, hold=0.55, start=0.0, every=1.0):
    """Reach each pose on its beat and hold it for `hold` beats."""
    keys = []
    for i, p in enumerate(poses):
        keys.append((start + i * every, p))
        keys.append((start + i * every + hold, p))
    return keys


Y = dict(lh=V, lp=V_P, rh=V, rp=V_P)
M = dict(lh=HEAD_TOP, lp=HEAD_P, rh=HEAD_TOP, rp=HEAD_P)
C = dict(rh=(0.25, 0.32, 0.08), rp=(1, 0.6, 0), lh=(-0.38, 0.02, 0.24), lp=(0, -1, 0.3), side=-10, hx=0.03)
A = dict(lh=(-0.13, 0.47, 0.08), lp=(1, 0.2, 0), rh=(-0.13, 0.47, 0.08), rp=(1, 0.2, 0))

MAC = accum([
    dict(rh=FRONT, rp=FRONT_P), dict(lh=FRONT, lp=FRONT_P),
    dict(rh=(0.02, -0.09, 0.51)), dict(lh=(0.02, -0.09, 0.51)),
    dict(rh=OPP_SHOULDER, rp=OPP_P), dict(lh=OPP_SHOULDER, lp=OPP_P),
    dict(rh=BEHIND_HEAD, rp=BEHIND_P), dict(lh=BEHIND_HEAD, lp=BEHIND_P),
    dict(rh=(-0.22, -0.42, 0.16), rp=(0.5, -0.3, 0.3)), dict(lh=(-0.22, -0.42, 0.16), lp=(0.5, -0.3, 0.3)),
    dict(rh=(0.0, -0.38, -0.12), rp=(1, 0, -0.2)), dict(lh=(0.0, -0.38, -0.12), lp=(1, 0, -0.2)),
])
BACK = MAC[-1]

WHIP_A = dict(lf=(0.05, 0.15, 0.22), rh=(0.10, 0.00, 0.46), rp=(0.6, -0.4, -0.3), lh=(0.28, -0.10, 0.20),
              lp=(0.5, -0.6, -0.3), lean=-6)
WHIP_B = dict(lf=(0.05, 0.0, 0.0), rh=(0.05, 0.10, 0.15), rp=(1, -0.6, 0), lh=(0.20, -0.30, 0.10), lean=-2)
NAE = dict(lh=(-0.12, -0.30, 0.14), lp=(1, -0.2, -0.2), lean=-8, dy=-0.06, lf=(0.08, 0, 0), rf=(0.08, 0, 0))
NAE_L = dict(NAE, rh=(0.18, 0.48, 0.08), rp=(1, 0, 0), hx=0.06, side=8)
NAE_R = dict(NAE, rh=(-0.05, 0.50, 0.08), rp=(1, 0, 0), hx=-0.06, side=-8)

CLAW = dict(lh=(0.28, 0.12, 0.26), lp=(1, -0.6, 0), rh=(-0.20, 0.12, 0.30), rp=(1, -0.6, 0), side=10, lean=12, yaw=15,
            htilt=10, hx=0.05, lf=(0.12, 0.05, 0), dy=-0.06)
CLAW_HIT = dict(CLAW, lh=(0.28, 0.17, 0.28), rh=(-0.20, 0.17, 0.32), side=14, lean=14, htilt=14, hx=0.06, lsh=0.06,
                rsh=0.06, dy=-0.08)

KUTHU = dict(lh=(-0.10, 0.44, 0.08), lp=(1, 0.3, 0), rh=(-0.12, 0.42, 0.10), rp=(1, 0.3, 0))
KUTHU_OPEN = dict(lh=(0.30, 0.30, 0.12), rh=(0.30, 0.30, 0.12), lp=(1, 0, -0.2), rp=(1, 0, -0.2))

STEPS = [
    # ------------------------------------------------------------ tier 1: easy
    dict(id="bhangra_shoulders", label="Bhangra shoulders", tier=1, cats=["bollywood"], bpm=100, beats=2,
         style="bhangra", impact="medium",
         ref="Punjabi bhangra, as in “Tunak Tunak Tun” (Daler Mehndi, 1998)",
         cues="One hand up pointing, the other low; bounce the shoulders and swap hands every beat.",
         alt=True, bounce=0.035, nodbeat=4,
         base=dict(lf=(0.04, 0, 0), rf=(0.04, 0, 0)),
         keys=[(0, dict(rh=(0.18, 0.47, 0.12), rp=(1, 0, -0.2), lh=(0.30, -0.18, 0.18), lp=(0.6, -0.6, -0.3),
                        lf=(0.06, 0.06, 0.07), lpoint=0.3, hx=-0.03)),
               (0.5, dict(rh=(0.18, 0.52, 0.12), rp=(1, 0, -0.2), lh=(0.30, -0.10, 0.18), lp=(0.6, -0.6, -0.3),
                          lsh=0.05, rsh=0.05, hx=-0.02))]),
    dict(id="thumka", label="Thumka hip pop", tier=1, cats=["bollywood"], bpm=108, beats=4, style="bollywood",
         impact="low", ref="the Bollywood thumka, as in “London Thumakda” (Queen, 2014)",
         cues="Hand on the hip, the other up by your head; pop the hip out to the side on the beat.",
         alt=True, snap=0.45, bounce=0.015,
         base=dict(lh=HIP, lp=HIP_P, rh=(0.16, 0.30, 0.08), rp=(1, -0.3, 0), lf=(0.05, 0, 0), rf=(0.05, 0.05, 0)),
         keys=[(0, dict(hx=0.075, tilt=9, side=-7, htilt=-5, rh=(0.12, 0.34, 0.10))),
               (1, dict())]),
    dict(id="nagin", label="Nagin snake hood", tier=1, cats=["bollywood"], bpm=100, beats=4, style="bollywood",
         impact="low", ref="the Nagin dance, a baraat favourite (tune from “Nagin”, 1954)",
         cues="Hands together above your head like a cobra’s hood; sway and dip from side to side.",
         base=dict(lh=(-0.15, 0.40, 0.16), lp=(1, 0.3, 0), rh=(-0.15, 0.40, 0.16), rp=(1, 0.3, 0), lean=8,
                   lf=(0.08, 0, 0), rf=(0.08, 0, 0)),
         keys=[(0, dict(side=14, hx=0.06, dy=-0.04, turn=8)),
               (1, dict(dy=-0.13, lean=16)),
               (2, dict(side=-14, hx=-0.06, dy=-0.04, turn=-8)),
               (3, dict(lean=6))]),
    dict(id="disco_point", label="Disco point", tier=1, cats=["global"], bpm=112, beats=2, style="disco",
         impact="low", ref="the disco point of “Saturday Night Fever” (1977)",
         cues="Hand on the hip; point up and out to the corner, then down across your body.",
         snap=0.55, bounce=0.02,
         base=dict(lh=HIP, lp=HIP_P, rf=(0.03, 0.08, 0), lf=(0.03, 0, 0)),
         keys=[(0, dict(rh=(0.33, 0.42, 0.12), rp=(0.2, 0, -1), hx=0.05, tilt=5, htilt=6, turn=-15)),
               (1, dict(rh=(-0.24, -0.40, 0.22), rp=(0.6, -0.4, 0.3), hx=-0.03, tilt=-3, turn=10, nod=10))]),
    dict(id="macarena", label="Macarena", tier=1, cats=["global"], bpm=102, beats=16, style="latin", impact="low",
         ref="“Macarena” (Los del Río, 1993; the 1996 remix made the dance famous)",
         cues="Right arm out, left arm out; turn the palms; hands to the shoulders, behind the head, to the hips, "
              "to the back pockets; roll the hips and hop.",
         snap=0.3, bounce=0.015,
         keys=held(MAC) + [(12, dict(BACK, hx=0.06)), (13, dict(BACK, hz=0.05)), (14, dict(BACK, hx=-0.06)),
                           (14.6, dict(BACK)), (15.1, dict(BACK, jump=0.07)), (15.5, dict(BACK, dy=-0.05))]),
    dict(id="ymca", label="Y.M.C.A.", tier=1, cats=["global"], bpm=126, beats=8, style="disco", impact="low",
         ref="“Y.M.C.A.” (Village People, 1978)",
         cues="Spell it with your arms: Y (arms up in a V), M (hands on your head), C (both arms curved to the side), "
              "A (hands together above your head).",
         snap=0.35, bounce=0.02, keys=held([Y, M, C, A], hold=1.4, every=2.0)),
    dict(id="jamal_kudu", label="Jamal Kudu arms", tier=1, cats=["bollywood", "reels"], bpm=100, beats=4,
         style="arabic", impact="low", ref="the “Jamal Kudu” entry in Animal (2023), a viral reel",
         cues="Arms out wide at shoulder height, head steady (imagine a glass on it), sway slowly side to side.",
         alt=True, bounce=0.02,
         base=dict(lh=(0.50, 0.06, 0.10), lp=(0, -0.4, -1), rh=(0.50, 0.06, 0.10), rp=(0, -0.4, -1),
                   lf=(0.06, 0, 0), rf=(0.06, 0, 0)),
         keys=[(0, dict(hx=0.05, side=7, htilt=-7, yaw=8, lh=(0.48, 0.14, 0.10), rh=(0.50, 0.0, 0.10))),
               (1, dict())]),
    dict(id="chaiyya", label="Chaiyya train sway", tier=1, cats=["bollywood"], bpm=104, beats=4, style="bollywood",
         impact="low", ref="“Chaiyya Chaiyya” on the train roof (Dil Se.., 1998)",
         cues="Both arms up, swaying overhead as if the train is moving; shift your weight side to side.",
         alt=True, bounce=0.03, base=dict(lf=(0.10, 0, 0), rf=(0.10, 0, 0)),
         keys=[(0, dict(lh=(0.34, 0.36, 0.06), lp=(1, 0, -0.2), rh=(-0.05, 0.50, 0.06), rp=(1, 0.2, 0), side=12,
                        hx=0.05)),
               (1, dict(lh=(0.15, 0.48, 0.06), lp=(1, 0, -0.2), rh=(0.15, 0.48, 0.06), rp=(1, 0, -0.2)))]),
    dict(id="thaggede_le", label="Thaggede Le chin swipe", tier=1, cats=["south", "reels"], bpm=96, beats=4,
         style="tollywood", impact="low", ref="the “Thaggede Le” gesture of Pushpa: The Rise (2021), a reel favourite",
         cues="Back of the hand under the chin, swipe it out along the jaw and tilt the head up; step, and reset.",
         snap=0.4, bounce=0.02, base=dict(lh=HIP, lp=HIP_P, lf=(0.05, 0, 0), rf=(0.05, 0, 0)),
         keys=[(0, dict(rh=(-0.17, 0.12, 0.18), rp=(0.6, -0.8, 0.2), nod=-5, rsh=0.03)),
               (1, dict(rh=(0.22, 0.14, 0.26), rp=(0.6, -0.8, 0.0), nod=-18, htilt=-8, rsh=0.05, lean=-4)),
               (2, dict(rh=(0.22, 0.10, 0.26), rp=(0.6, -0.8, 0.0), nod=-12, rf=(0.16, 0.05, 0), hx=-0.05)),
               (3, dict(rh=(0.05, -0.40, 0.10)))]),
    # ------------------------------------------------------------ tier 2: medium
    dict(id="lungi", label="Lungi lift & point", tier=2, cats=["bollywood"], bpm=110, beats=4, style="kuthu",
         impact="medium", ref="“Lungi Dance” (Chennai Express, 2013)",
         cues="One hand grips the lungi at your waist; point forward, then up, with the other while stepping side "
              "to side.",
         snap=0.3, bounce=0.035, nodbeat=3,
         base=dict(lh=(-0.04, -0.33, 0.13), lp=(1, 0, -0.2), lf=(0.05, 0, 0), rf=(0.05, 0, 0)),
         keys=[(0, dict(rh=(0.10, -0.18, 0.46), rp=(0.5, -0.5, -0.2), rf=(0.20, 0, 0), hx=-0.06, turn=-10)),
               (1, dict(rh=(0.18, 0.28, 0.40), rp=(0.5, -0.5, -0.2))),
               (2, dict(rh=(0.10, -0.18, 0.46), rp=(0.5, -0.5, -0.2), lf=(0.20, 0, 0), hx=0.06, turn=10)),
               (3, dict(rh=(0.18, 0.28, 0.40), rp=(0.5, -0.5, -0.2), lh=(-0.04, -0.22, 0.15)))]),
    dict(id="srivalli", label="Srivalli slipper drag", tier=2, cats=["south", "reels"], bpm=98, beats=4,
         style="tollywood", impact="medium", ref="the hook step of “Srivalli” (Pushpa: The Rise, 2021)",
         cues="Knees bent, one shoulder up: step wide, then drag the other foot along the floor as if the slipper is "
              "slipping off, the loose arm swinging back.",
         alt=True, bounce=0.03,
         base=dict(dy=-0.07, lean=10),
         keys=[(0, dict(lf=(0.32, 0.06, 0), rf=(0.02, 0.0, 0.0), hx=0.10, lsh=0.08, side=-9, htilt=9, turn=14,
                        lh=(-0.06, -0.08, 0.17), lp=(1, 0.35, -0.2), rh=(0.10, -0.36, -0.31), rp=(0.3, 0, -1),
                        rpoint=0.2)),
               (0.7, dict(lf=(0.32, 0.06, 0), rf=(-0.10, 0.04, 0.01), hx=0.13, lsh=0.08, side=-9, htilt=9, turn=14,
                          lh=(-0.06, -0.08, 0.17), lp=(1, 0.35, -0.2), rh=(0.08, -0.45, 0.02), rp=(0.3, 0, -1),
                          rpoint=0.5, rturn=-12)),
               (1.5, dict(lf=(0.30, 0.06, 0), rf=(-0.20, 0.04, 0.0), hx=0.15, lsh=0.07, side=-6, htilt=6, turn=10,
                          lh=(-0.06, -0.10, 0.17), lp=(1, 0.35, -0.2), rh=(0.08, -0.34, 0.30), rp=(0.3, -0.3, -1),
                          rpoint=0.6, rturn=-18))]),
    dict(id="kala_chashma", label="Kala Chashma goggles & drop", tier=3, cats=["bollywood", "reels"], bpm=106,
         beats=4, style="bhangra", impact="high",
         ref="“Kala Chashma” (Baar Baar Dekho, 2016) and its viral wedding reel",
         cues="Make goggles with your hands, then drop into a squat with the arms flung out; come up again.",
         snap=0.45, bounce=0.02, base=dict(lf=(0.10, 0, 0), rf=(0.10, 0, 0)),
         keys=[(0, dict(lh=(-0.13, 0.19, 0.17), lp=(1, -0.5, 0), rh=(-0.13, 0.19, 0.17), rp=(1, -0.5, 0), nod=-5)),
               (1, dict(lh=(0.38, -0.30, 0.18), lp=(0, -0.5, -1), rh=(0.38, -0.30, 0.18), rp=(0, -0.5, -1), dy=-0.24,
                        lean=18, lf=(0.16, 0, 0), rf=(0.16, 0, 0))),
               (2, dict(lh=(-0.13, 0.19, 0.17), lp=(1, -0.5, 0), rh=(-0.13, 0.19, 0.17), rp=(1, -0.5, 0), nod=-5,
                        turn=15)),
               (3, dict(lh=(0.38, -0.25, 0.18), lp=(0, -0.5, -1), rh=(0.38, -0.25, 0.18), rp=(0, -0.5, -1), dy=-0.24,
                        lean=18, lsh=0.05, lf=(0.16, 0, 0), rf=(0.16, 0, 0)))]),
    dict(id="twist", label="The Twist", tier=2, cats=["global"], bpm=138, beats=2, style="disco", impact="medium",
         ref="“The Twist” (Chubby Checker, 1960)",
         cues="Knees soft; twist the hips one way and the chest the other, arms swinging as if drying your back with "
              "a towel.",
         alt=True,
         base=dict(dy=-0.07, lf=(0.06, 0, 0), rf=(0.06, 0, 0), lh=(0.10, -0.22, 0.22), lp=(0.5, -0.6, -0.4),
                   rh=(0.10, -0.22, 0.22), rp=(0.5, -0.6, -0.4)),
         keys=[(0, dict(yaw=28, twist=-42, lh=(0.16, -0.18, 0.10), rh=(-0.10, -0.20, 0.30), dy=-0.10)),
               (0.5, dict(dy=-0.06))]),
    dict(id="floss", label="The Floss", tier=2, cats=["global", "reels"], bpm=104, beats=2, style="pop",
         impact="medium", ref="the Floss, viral from 2017",
         cues="Arms straight, swing them side to side, one in front and one behind, while the hips swing the "
              "other way.",
         alt=True, base=dict(lf=(0.03, 0, 0), rf=(0.03, 0, 0)),
         keys=[(0, dict(lh=(-0.37, -0.37, 0.22), lp=(0, 0, 1), rh=(0.17, -0.44, -0.23), rp=(0, 0, -1), hx=0.08,
                        tilt=6)),
               (0.5, dict(lh=(0.12, -0.48, 0.02), rh=(0.12, -0.48, -0.02)))]),
    dict(id="saami", label="Saami Saami waist step", tier=2, cats=["south"], bpm=104, beats=2, style="tollywood",
         impact="medium", ref="“Saami Saami” (Pushpa: The Rise, 2021)",
         cues="Hands at the front of your waist, knees well bent; step wide side to side, swinging the hip out and "
              "lifting the shoulder on every step.",
         alt=True, bounce=0.04,
         base=dict(dy=-0.12, lh=(-0.07, -0.30, 0.16), lp=(1, 0, -0.2), rh=(-0.07, -0.30, 0.16), rp=(1, 0, -0.2),
                   lean=12),
         keys=[(0, dict(lf=(0.26, 0.04, 0), rf=(0.02, 0, 0), hx=0.11, tilt=11, lsh=0.07, side=-9, turn=16, yaw=10,
                        lh=(-0.02, -0.26, 0.20), rh=(-0.10, -0.33, 0.12))),
               (0.5, dict(lf=(0.16, 0.02, 0), rf=(0.03, 0.02, 0.08), rpoint=0.4, hx=0.04, tilt=3, yaw=4))]),
    dict(id="jimikki", label="Jimikki Kammal step", tier=2, cats=["south", "reels"], bpm=116, beats=4,
         style="kuthu", impact="medium",
         ref="“Jimikki Kammal” (Velipadinte Pusthakam, 2017) and its viral college dance",
         cues="Step out and swing both arms low to that side; tap the other foot in and clap; then the other side.",
         alt=True, bounce=0.03,
         keys=[(0, dict(rf=(0.20, 0, 0), lf=(0.02, 0, 0.0), hx=-0.07, rh=(0.30, -0.38, 0.10), rp=(0.3, -0.3, -1),
                        lh=(-0.26, -0.38, 0.16), lp=(0.3, -0.3, 0.5), yaw=-10)),
               (1, dict(rf=(0.20, 0, 0), lf=(-0.08, 0.02, 0.03), lpoint=0.4, hx=-0.05, rh=(-0.13, -0.08, 0.28),
                        rp=(0.8, -0.6, 0), lh=(-0.13, -0.08, 0.28), lp=(0.8, -0.6, 0)))]),
    dict(id="garba", label="Garba clap", tier=2, cats=["bollywood"], bpm=112, beats=4, style="garba",
         impact="medium", ref="Gujarati garba, as in “Dholi Taro Dhol Baaje” (Hum Dil De Chuke Sanam, 1999)",
         cues="Step forward and clap high to one side, step back and open the arms; then the other side.",
         alt=True, bounce=0.03, snap=0.3,
         keys=[(0, dict(rf=(0.02, 0.20, 0), hz=0.06, yaw=-20, twist=-10, rh=(0.24, 0.12, 0.26), rp=(1, -0.4, 0),
                        lh=(-0.30, 0.12, 0.26), lp=(1, -0.4, 0), lean=8)),
               (1, dict(lf=(0.0, 0, 0.03), yaw=-10, rh=(0.25, -0.30, 0.10), rp=(0.5, -0.5, -0.5),
                        lh=(0.25, -0.30, 0.10), lp=(0.5, -0.5, -0.5)))]),
    dict(id="whip_nae", label="Whip & Nae Nae", tier=2, cats=["global", "reels"], bpm=100, beats=8, style="hiphop",
         impact="medium", ref="“Watch Me (Whip/Nae Nae)” (Silentó, 2015)",
         cues="Whip: lift a knee and snap the arm forward, then back. Nae Nae: one hand up waving, the other at your "
              "belly; rock side to side.",
         snap=0.35, bounce=0.03,
         keys=[(0, WHIP_A), (1, WHIP_B), (2, WHIP_A), (3, WHIP_B), (4, NAE_L), (5, NAE_R), (6, NAE_L), (7, NAE_R)]),
    # ------------------------------------------------------------ tier 3: hard
    dict(id="naatu_naatu", label="Naatu Naatu hook", tier=3, cats=["south", "reels"], bpm=132, beats=2,
         style="teenmaar", impact="high",
         ref="the hook step of “Naatu Naatu” (RRR, 2022; choreography Prem Rakshith)",
         cues="Hands at your collar, chest up; flick one foot out and back fast, then the other, bouncing on every "
              "count.",
         alt=True, bounce=0.03, bounce_every=0.5, snap=0.2,
         base=dict(lh=COLLAR, lp=COLLAR_P, rh=COLLAR, rp=COLLAR_P, lean=-3, dy=-0.03),
         keys=[(0, dict(lf=(0.28, 0.12, 0.19), lpoint=0.7, lturn=-12, hx=-0.03)),
               (0.5, dict(lf=(-0.06, 0.03, 0.03), lpoint=0.3, lturn=0, hx=-0.01))]),
    dict(id="gangnam", label="Gangnam horse ride", tier=2, cats=["global", "reels"], bpm=132, beats=2, style="edm",
         impact="high", ref="the horse-riding dance of “Gangnam Style” (PSY, 2012)",
         cues="Wrists crossed in front as if holding the reins; skip from foot to foot with bent knees.",
         alt=True, bounce=0.04, bounce_every=0.5,
         base=dict(dy=-0.09, lh=(-0.12, -0.16, 0.30), lp=(0.8, -0.6, 0), rh=(-0.08, -0.12, 0.33), rp=(0.8, -0.6, 0),
                   lf=(0.10, 0, 0), rf=(0.10, 0, 0), lean=6),
         keys=[(0, dict(rf=(0.18, 0.05, 0.08), hx=0.04, lh=(-0.12, -0.10, 0.30), rh=(-0.08, -0.06, 0.33))),
               (0.25, dict(rf=(0.12, 0.0, 0.0), jump=0.05, lh=(-0.12, -0.20, 0.30), rh=(-0.08, -0.16, 0.33))),
               (0.5, dict())]),
    dict(id="running_man", label="Running man", tier=3, cats=["global"], bpm=104, beats=2, style="hiphop",
         impact="high", ref="the Running Man, a late-1980s hip-hop classic",
         cues="Lift one knee while the other foot slides back; step down and switch. Arms pump like jogging.",
         alt=True,
         keys=[(0, dict(lf=(0.0, 0.14, 0.30), lkx=0.1, rf=(0.0, -0.22, 0.0), rpoint=0.3, lh=(0.04, -0.30, -0.12),
                        lp=(0.2, -0.2, -1), rh=(0.02, -0.22, 0.24), rp=(0.3, -0.8, -0.3), lean=8, dy=-0.04)),
               (0.5, dict(lf=(0.0, 0.10, 0.0), rf=(0.0, -0.10, 0.03), lh=(0.06, -0.45, 0.02), rh=(0.06, -0.45, 0.02),
                          lean=6, dy=-0.07))]),
    dict(id="vaathi", label="Vaathi shoulder shrug", tier=2, cats=["south", "reels"], bpm=118, beats=2,
         style="kuthu", impact="medium", ref="“Vaathi Coming” (Master, 2021)",
         cues="Fists loose in front; shrug one shoulder, then the other, fast, with small bouncing side steps.",
         alt=True, bounce=0.035, bounce_every=0.5, snap=0.35,
         base=dict(lh=(-0.05, -0.22, 0.25), lp=(0.6, -0.8, -0.2), rh=(-0.05, -0.22, 0.25), rp=(0.6, -0.8, -0.2),
                   dy=-0.04),
         keys=[(0, dict(lsh=0.09, lh=(0.04, -0.04, 0.27), rh=(-0.08, -0.26, 0.24), lf=(0.13, 0, 0), hx=0.05, side=-7, htilt=-8)),
               (0.5, dict(lf=(0.06, 0, 0.0), hx=0.01))]),
    dict(id="arabic_kuthu", label="Arabic Kuthu hands", tier=3, cats=["south", "reels"], bpm=128, beats=4,
         style="arabic", impact="medium", ref="“Arabic Kuthu” (Beast, 2022)",
         cues="Hands up over your head, wrists crossed and rolling; shake the hips side to side on every half count, "
              "then open the arms.",
         bounce=0.02, bounce_every=0.5, base=dict(dy=-0.06, lf=(0.08, 0, 0), rf=(0.08, 0, 0)),
         keys=[(0, dict(KUTHU, hx=0.06, tilt=7)), (0.5, dict(KUTHU, hx=-0.06, tilt=-7)),
               (1, dict(KUTHU, hx=0.06, tilt=7)), (1.5, dict(KUTHU, hx=-0.06, tilt=-7)),
               (2, dict(KUTHU_OPEN, hx=0.06, tilt=7)), (2.5, dict(KUTHU_OPEN, hx=-0.06, tilt=-7)),
               (3, dict(KUTHU_OPEN, hx=0.06, tilt=7)), (3.5, dict(KUTHU, hx=-0.06, tilt=-7))]),
    dict(id="thriller", label="Zombie claws", tier=3, cats=["global"], bpm=118, beats=4, style="funk",
         impact="medium", ref="the zombie dance of “Thriller” (Michael Jackson, 1983)",
         cues="Hands up like claws to one side, lean in, shoulders jerk on the beat; then switch sides.",
         alt=True, snap=0.6, keys=[(0, CLAW), (0.5, CLAW_HIT), (1, CLAW), (1.5, CLAW_HIT)]),
    # ------------------------------------------------------------ tier 4: heavy
    dict(id="malhari", label="Malhari warrior stomp", tier=4, cats=["bollywood"], bpm=120, beats=2, style="dhol",
         impact="high", ref="“Malhari” (Bajirao Mastani, 2015)",
         cues="Wide, low stance; jump and land on every count, one fist punching up and the other down, head down "
              "hard.",
         alt=True, snap=0.3,
         base=dict(lf=(0.20, 0, 0), rf=(0.20, 0, 0), lturn=25, rturn=25, lkx=0.6, rkx=0.6),
         keys=[(0, dict(dy=-0.22, rh=(0.10, 0.50, 0.12), rp=(1, 0, -0.2), lh=(0.14, -0.28, 0.10), lp=(1, -0.2, -0.6),
                        nod=18, lean=14)),
               (0.5, dict(dy=-0.02, jump=0.12, lf=(0.12, 0, 0), rf=(0.12, 0, 0), rh=(0.20, 0.30, 0.20),
                          lh=(0.20, 0.0, 0.20), lp=(1, -0.3, 0), rp=(1, -0.3, 0), nod=-5, lean=4))]),
    dict(id="bhangra_jump", label="Bhangra jumps", tier=4, cats=["bollywood"], bpm=104, beats=2, style="bhangra",
         impact="high", ref="high-energy Punjabi bhangra",
         cues="Hop on one foot with the other knee high, both arms up and shaking; switch legs every beat.",
         alt=True,
         keys=[(0, dict(jump=0.10, lf=(0.0, 0.14, 0.42), lkx=0.4, lh=(0.28, 0.46, 0.10), rh=(0.28, 0.46, 0.10),
                        lp=(1, 0, -0.2), rp=(1, 0, -0.2), lsh=0.05, rsh=0.05, lean=-4)),
               (0.5, dict(lf=(0.04, 0.03, 0.0), dy=-0.10, lh=(0.30, 0.36, 0.12), rh=(0.30, 0.36, 0.12), lp=(1, 0, -0.2),
                          rp=(1, 0, -0.2)))]),
    dict(id="shuffle", label="Shuffle T-step", tier=4, cats=["global", "reels"], bpm=124, beats=2, style="edm",
         impact="high", ref="the Melbourne shuffle T-step, viral on reels",
         cues="Swivel the standing foot in and out while the other leg kicks out to the side; switch every beat.",
         alt=True, bounce=0.03, bounce_every=0.5,
         base=dict(lh=(0.10, -0.22, 0.20), lp=(0.6, -0.8, -0.2), rh=(0.10, -0.22, 0.20), rp=(0.6, -0.8, -0.2),
                   dy=-0.05),
         keys=[(0, dict(rf=(0.30, 0.0, 0.12), rpoint=0.4, lturn=-30, hx=0.03, lh=(0.20, -0.15, 0.22),
                        rh=(-0.05, -0.25, 0.25))),
               (0.5, dict(rf=(0.05, 0.0, 0.03), lturn=35, lh=(0.05, -0.25, 0.25), rh=(0.20, -0.15, 0.22)))]),
    dict(id="bhangra_pump", label="Bhangra pump", tier=2, cats=["bollywood"], bpm=104, beats=2, style="bhangra",
         impact="high", ref="Punjabi bhangra: the “balle balle” arm pump",
         cues="Both arms up; pump them on every beat while you hop from foot to foot, the free heel kicking back.",
         alt=True, bounce=0.04,
         keys=[(0, dict(lh=(0.22, 0.50, 0.08), rh=(0.22, 0.50, 0.08), lp=V_P, rp=V_P, lf=(0.04, -0.10, 0.14), lpoint=0.5,
                        jump=0.03, lsh=0.04, rsh=0.04)),
               (0.5, dict(lh=(0.26, 0.30, 0.14), rh=(0.26, 0.30, 0.14), lp=(1, -0.3, 0), rp=(1, -0.3, 0), lf=(0.04, 0, 0),
                          dy=-0.06))]),
    dict(id="dandiya", label="Dandiya strike", tier=3, cats=["bollywood"], bpm=118, beats=4, style="garba",
         impact="high", ref="Gujarati dandiya raas",
         cues="Imagine sticks in your hands: strike high to one side, low to the other, step and stamp; then switch.",
         alt=True, snap=0.4, bounce=0.03,
         keys=[(0, dict(rh=(0.20, 0.25, 0.30), lh=(-0.28, 0.20, 0.30), rp=(1, -0.5, 0), lp=(1, -0.5, 0), yaw=-25,
                        twist=-10, rf=(0.10, 0.18, 0), lean=6)),
               (1, dict(rh=(-0.20, -0.25, 0.30), lh=(0.25, -0.28, 0.25), rp=(0.5, -0.6, 0.3), lp=(0.5, -0.6, 0.3), yaw=15,
                        lf=(0.08, 0.10, 0), dy=-0.12, lean=14)),
               (1.5, dict(rh=(0.10, -0.10, 0.30), lh=(0.10, -0.10, 0.30), lf=(0.02, 0, 0.12), lpoint=0.4))]),
    dict(id="teenmaar_jump", label="Teenmaar jump", tier=4, cats=["south"], bpm=124, beats=2, style="teenmaar",
         impact="high", ref="Telangana teenmaar street dancing to the dappu",
         cues="Jump from foot to foot with the knees high, arms wide and shoulders shaking. Let loose!",
         alt=True,
         keys=[(0, dict(jump=0.09, lf=(0.10, 0.08, 0.30), lkx=0.5, lh=(0.40, 0.20, 0.10), rh=(0.40, 0.30, 0.10),
                        lp=(0, -0.5, -1), rp=(0, -0.5, -1), lsh=0.06, lean=6, side=6)),
               (0.5, dict(dy=-0.12, lf=(0.12, 0, 0), rf=(0.10, 0, 0), lh=(0.42, 0.0, 0.15), rh=(0.42, 0.10, 0.15),
                          rsh=0.06, lean=12, nod=10))]),
]
