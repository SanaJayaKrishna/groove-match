"""
Merge the dance game's step library: hand-made hook steps (tools/author_moves.py) and AIST++ moves
(tools/aist_moves.py) -> web/game/hooks.json.

    python tools/make_hooks.py authored_moves.json aist_moves.json --out web/game/hooks.json

Prints a difficulty measure per step (how far hands and feet travel per second at the step's tempo, plus jumps) next
to its tier, to check the tiers.
"""
import argparse
import json
import os

import numpy as np

TIERS = [
    {"n": 1, "name": "EASY", "mult": 1.0, "color": "#5ef2a0"},
    {"n": 2, "name": "MEDIUM", "mult": 1.5, "color": "#3fe8ff"},
    {"n": 3, "name": "HARD", "mult": 2.0, "color": "#ffb02e"},
    {"n": 4, "name": "HEAVY", "mult": 3.0, "color": "#ff3f7a"},
]
CATEGORIES = [
    {"id": "mix", "label": "Mix", "about": "Everything: Bollywood, South, global hits and street dance"},
    {"id": "bollywood", "label": "Bollywood", "about": "Hindi film hooks, bhangra and garba"},
    {"id": "south", "label": "Tollywood & South", "about": "Telugu, Tamil and Malayalam hook steps"},
    {"id": "global", "label": "Global hits", "about": "Hollywood and worldwide dance crazes"},
    {"id": "reels", "label": "Viral reels", "about": "Steps that blew up on reels and shorts"},
    {"id": "street", "label": "Street heavy", "about": "Krump, toprock, locking and hip-hop from real dancers",
     "unlock_tier": 3},
]
SOURCES = {
    "authored": {"title": "Hook steps made for this game",
                 "note": "Our own simplified loops of famous hook steps and social dances (key poses on a standard "
                         "skeleton); 'inspired by' names the original. Not the original choreography."},
    "aist": {"title": "AIST++ Dance Motion Dataset", "author": "Google LLC (Li, Yang, Ross, Kanazawa, ICCV 2021), "
             "from the AIST Dance Video Database (Tsuchida et al., ISMIR 2019)", "licence": "CC BY 4.0",
             "url": "https://google.github.io/aistplusplus_dataset/"},
}


def difficulty(m):
    F = np.array(m["frames"])
    sec_per_cycle = m["beats"] * 60 / m["natural_bpm"]
    step = np.linalg.norm(np.diff(np.concatenate([F, F[:1]]), axis=0), axis=-1)
    hands = step[:, [15, 16]].sum(axis=0).mean() / sec_per_cycle
    feet = step[:, [27, 28]].sum(axis=0).mean() / sec_per_cycle
    return hands, feet, max(m["lift"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    moves = []
    for path in args.inputs:
        moves += json.load(open(path, encoding="utf-8"))["moves"]
    ids = [m["id"] for m in moves]
    assert len(ids) == len(set(ids)), "duplicate ids"
    print(f"{'id':18s} tier  cats                 bpm beats  hands  feet m/s  jump")
    for m in sorted(moves, key=lambda m: (m["tier"], m["id"])):
        h, f, j = difficulty(m)
        m["difficulty"] = round(float(h + 1.5 * f + 4 * j), 2)
        print(f"{m['id']:18s} {m['tier']}   {','.join(m['cats']):20s} {m['natural_bpm']:4} {m['beats']:4}  "
              f"{h:5.2f} {f:5.2f}     {j:.2f}   -> {m['difficulty']}")
    doc = {"version": 2, "axes": "metres; x = the dancer's left (image right when facing you), y up, z towards the "
                                 "viewer; origin between the hips; MediaPipe's 33 landmarks; frames span one cycle "
                                 "of `beats` beats",
           "made_with": "tools/author_moves.py + tools/hook_steps.py, tools/aist_moves.py, tools/make_hooks.py",
           "tiers": TIERS, "categories": CATEGORIES, "sources": SOURCES, "moves": moves}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
    for c in CATEGORIES:
        pool = [m for m in moves if c["id"] == "mix" or c["id"] in m["cats"]]
        print(f"{c['id']:10s} " + "  ".join(f"T{t}:{sum(1 for m in pool if m['tier'] == t)}" for t in (1, 2, 3, 4)))
    print(f"{len(moves)} steps -> {args.out} ({os.path.getsize(args.out) // 1024} KB)")


if __name__ == "__main__":
    main()
