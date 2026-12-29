# Cow anatomy model

A cow in real size (metres): bones, cartilage, muscles, tendons, organs, vessels, nerves and skin as separate named parts, with Latin, English and German names. Built from real bone scans, an anatomical atlas of 1898 and published muscle weights, with scripts written together with Claude Code.

Used in [Steak's Anatomy](https://max-jesch.github.io/steaks-anatomy/) ([code](https://github.com/Max-Jesch/steaks-anatomy)), which shows where every beef cut sits, and in [Butcher Sim](https://butcher-sim.pages.dev) ([code](https://github.com/Max-Jesch/butcher-sim)), where you can cut the animal up.

![Muscles, seen from the left](docs/2_muscles.jpg)

| | |
|---|---|
| ![Skin](docs/1_skin.jpg) | ![Skeleton](docs/6_skeleton.jpg) |
| ![Organs from the left](docs/4_organs_left.jpg) | ![Cut in half](docs/7_cut_half.jpg) |

## What is where

This repo holds the scripts, the muscle definitions, the part list and the light version. The large files are attached to the [latest release](../../releases/latest). `setup.sh` fetches them into the right folders:

| Command | Gets | Size |
|---|---|---|
| `./setup.sh model` | the full model to look at: Blender file, GLB, browser viewer, images | 300 MB |
| `./setup.sh parts` | every finished part as a separate mesh, enough to make a light version | 120 MB |
| `./setup.sh build` | the aligned scans, enough to rebuild everything | 115 MB |

No account needed. The raw downloads (about 10 GB) are not kept. [CREDITS.md](CREDITS.md) lists where they came from.

## Open the full model

- `model/viewer/index.html`: double-click, runs in the browser without internet. Switch layers, cut through the body, click a part to see its name, volume and source.
- `model/cow_anatomy.blend`: the full model for Blender 4.5, sorted into collections, with materials and lights.
- `model/cow_anatomy.glb`: the full model for other 3D software and game engines.
- `model/catalogue.json`: every part with names, volume, source and, for muscles, the reference weight.

## Light version

![Light version in the browser](docs/light.jpg)

`light/` is the version for websites and games: all 584 parts in 1.5 MB, with names in three languages. Surfaces are typically within about 1 mm of the full model. The website Steak's Anatomy is built from the same data: its `src/cow.py` imports `pipeline/export_light.py`, splits the muscles along the butcher's lines and packs them for the page.

```sh
./setup.sh parts
tools/venv/bin/python pipeline/export_light.py                                  # the version in light/
tools/venv/bin/python pipeline/export_light.py --faces 120000 --systems bone,muscle --out light-small
```

`preview.html` opens by double-click. In a web page:

```js
// <script src="cow_light.js"></script>
const parts = await loadCow('cow_light.json', 'cow_light.bin.gz');
// each part: id, en, de, la, sys, position, index, for muscles also uv (metres along and across the fibres) and tendon
// mirror: 1 means the part exists on both sides; draw it a second time with Z negated
```

Metres, X towards the head, Y up, Z towards the animal's right. Changes always go one way: edit the model here, export, copy the files into the site or game. Never edit the light files by hand.

## What is scanned and what is modelled

| | Shape comes from |
|---|---|
| Skull, jaw with all teeth, thigh bone, humerus, radius and ulna, lumbar vertebrae, heart | scans of real cattle |
| Shoulder blade, hip bone, shin, cannon bones, heel, toe bones | scans of water buffalo, scaled to cattle lengths |
| Neck and chest vertebrae, sacrum, talus | scans of deer, warped to cattle proportions, cattle-type spines added |
| Ribs, sternum, tail vertebrae, wrist bones, small bones of the foot | modelled from the 1898 plates |
| Muscles | computed: each runs from its real origin to its real insertion, all compete for the same space, and each grows until it reaches its reference weight |
| Lungs, diaphragm, rumen, reticulum, omasum, abomasum, liver, caecum | computed: positions from Sisson 1914, grown against each other and the body wall to their reference volumes |
| Small intestine | simulated as a tube that folds as it grows |
| Vessels, brain, nerves, tongue, larynx, kidneys, uterus, bladder | Google Body cow, warped to this skeleton |

## Accuracy check

| Measure | Model | Reference |
|---|---|---|
| Withers height (cm) | 135.3 | about 135, scale of the 1898 plate |
| Skull length (cm) | 49.2 | real scan, not rescaled |
| Femur length (cm) | 42.1 | 37.8 to 39.7, four complete Smithsonian cattle femora |
| Humerus length (cm) | 32.7 | follows the 1898 plate |
| Tibia length (cm) | 40.8 | follows the 1898 plate |
| Metacarpus length (cm) | 21.2 | follows the 1898 plate |
| Metatarsus length (cm) | 25.3 | follows the 1898 plate |
| Neck, C1 to C7 (cm) | 40.4 | 50 (Sisson, medium shorthorn cow) |
| Chest, T1 to T13 (cm) | 80 | 80 (Sisson) |
| Loin, L1 to L6 (cm) | 35.2 | 40 (Sisson) |
| Muscle per side (kg) | 114.5 | about 114, boneless yield of a 151.5 kg side (AHDB) |
| Body volume (litres) | 615.7 | about 600, the reference animal weighed 600 kg |
| Ribeye area, 12th/13th rib (cm2) | 89.8 | 70 to 90 expected for a 300 kg carcass (check not used for fitting) |

Of 117 muscles with a target, 111 are within 10% of it. The back muscles (longissimus, spinalis, complexus, multifidus) and the psoas were laid out against labelled cross-sections of real steaks from Texas A&M. 39 of the targets come from published weights, the rest are estimates. The neck and loin are shorter than in Sisson's cow because the animal on the plate is.

## Known limits

- It is one plausible cow, not a scan of one individual. Muscle outlines follow textbook courses and correct volumes, but have not been checked by a veterinary anatomist or against CT.
- Where no published weight exists, the muscle's target is an estimate from group totals. `catalogue.json` marks these.
- Thin vessels cross organs and muscles in places, because the organs were rebuilt after the vessel tree was drawn.
- The small intestine is about 23 m long, a real one about 40 m.
- No fat, lymph nodes, glands, joint capsules or limb nerves yet. Muscle ends are simplified, especially in the face.

## Rebuild

The Blender step needs Blender 4.5 LTS at `tools/Blender.app`. The rest runs on Python alone.

```sh
./setup.sh build
./build.sh                 # bones, muscles, organs, skin, accuracy report (about 45 min)
tools/Blender.app/Contents/MacOS/Blender -b -P pipeline/to_blend.py -- save glb render skin,muscles,muscles_q,organs_l,organs_r,skeleton,half
tools/venv/bin/python pipeline/viewer_pack.py
tools/venv/bin/python pipeline/export_light.py
```

The other scripts in `pipeline/` were used once to align the raw scans. They need the raw downloads and are kept as a record.

`pipeline/muscle_defs.py` holds every muscle: origin, course, insertion, thickness and target weight. Coordinates are pixels of the 1898 plate (1.444 mm each), so a position can be read straight off the drawing.

## Licence

- **Scripts:** [MIT](LICENSE).
- **The model** (`light/`, `model/`, pictures and release files): [CC BY 4.0](LICENSE-MODEL.txt), because it is built from other people's scans. Keep the credits from [CREDITS.md](CREDITS.md) with it.
- **three.js** in `vendor/` keeps its own [MIT licence](vendor/three-LICENSE.txt).

Found a mistake in the anatomy? Please open an issue.
