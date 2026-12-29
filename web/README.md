# Web assets served by the pose server (read-only port 8522, under /static/)

## three.js

| Path | Source | Licence |
|---|---|---|
| vendor/three/three.module.js | three.js 0.160.0 build (npm, via cdn.jsdelivr.net) | MIT |
| vendor/three/addons/ | three.js 0.160.0 examples/jsm: loaders/GLTFLoader.js, loaders/DRACOLoader.js, loaders/FBXLoader.js, utils/BufferGeometryUtils.js, controls/OrbitControls.js, environments/RoomEnvironment.js, libs/fflate.module.js, curves/NURBSCurve.js, curves/NURBSUtils.js, libs/draco/draco_wasm_wrapper.js + draco_decoder.wasm | MIT (Draco decoder: Apache 2.0) |

## Avatars (avatars/, listed in avatars/catalog.json)

Not in the repository: `python tools/fetch_assets.py --avatars` downloads them from their original
publishers (the container does this on start); sources and licenses are in THIRD_PARTY.md. Rigs: the .glb
files use Mixamo bone names; the .vrm files are mapped through their VRM humanoid table, and their node
constraints are solved in avatar.js. Any other .glb, .vrm or .fbx file put in avatars/ is offered too.

## Multi-camera 3D view (rig/)

rig/view3d.html and rig/view3d.js: the live 3D view of the 3D setup page (floor, calibrated cameras, triangulated
skeleton coloured by how many cameras see each joint, the path of the hips). Written for this POC; no third-party
files beyond three.js. `?preview=1` shows a solved but not yet saved room calibration.


## Scenes (avatar/scenes.js)

Eight surroundings for the avatar, built in code from three.js primitives and canvas textures (no downloaded
assets): sunny studio, neon grid, sunset beach, space station, rooftop city, green park, disco club, snow peak. They
pulse with the music beat in the game. Used by the avatar page (avatar-only and side-by-side views; a scene can
change every 10 to 60 s) and by the game. The retargeting shared by both lives in avatar/puppet.js.

## Dance game (game/)

game/index.html, game.css, game.js (screens, rounds, results, progress), score.js (pose matching), music.js (music
and sounds made with Web Audio, a tempo map with one style per step), confetti.js; hooks.json (49 dance steps:
AIST++ street dance, CC BY 4.0, and hand-made hook steps; credited inside the file; tools/make_hooks.py) and
moves.json (the v0.7 aerobics loops from CC BY workout videos). Written for this POC.
