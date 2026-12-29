# Sources and licences

The scripts are under the [MIT licence](LICENSE). The model (`light/`, `model/`, the pictures in `docs/` and the release files) is under [CC BY 4.0](LICENSE-MODEL.txt), because it is built from other people's scans. Copy it, change it, use it commercially, but keep the credits below with it and say what you changed.

Everything was changed here: repaired, scaled and bent to fit one animal, and remeshed. The authors have not reviewed or endorsed this model.

## Scans used in the model

| Part | Source | Licence |
|---|---|---|
| Skull with horns, lower jaw (*Bos taurus*, no. 146091) | [Mammal Research Institute PAS, Open Forest Data](https://doi.org/10.48370/OFD/CR4JZV) | CC BY 4.0 |
| Thigh bone (*Bos taurus*, USNM PAL 710293) | [Smithsonian 3D](https://3d.si.edu/object/3d/bos-taurus%3A185df298-ab1e-4f4b-887f-6b51c40edac2) | CC0 |
| Humerus (cattle) | [Cow Bone .::RAWscan::.](https://sketchfab.com/3d-models/675694971dcb44e09f32353604a7a01d) by Andrea Spognetta (Spogna) | CC BY 4.0 |
| Radius and ulna (cattle) | [F3_Cow](https://sketchfab.com/3d-models/fca9ac4d612d43ba8cb2534974a2d2f2) by Ravi Teja VFX | CC BY 4.0 |
| Lumbar vertebrae (catalogued as "possibly cow") | [Unknown vertebra](https://sketchfab.com/3d-models/6438949e18864e919f6401bd521437bd) by RISD Nature Lab | CC BY 4.0 |
| Heart (cattle) | [Whole Cow Heart Fixed](https://sketchfab.com/3d-models/c49f873ba4be4193b880bdf624957dc4) by Visible Heart Laboratories | CC BY 4.0 |
| Shoulder blade, hip bone, shin bone, cannon bones, heel bone, tarsal, toe bones; repair patches on humerus and thigh bone (water buffalo, fitted to cattle proportions) | Piotr Osypiński, *Bubalus bubalis*: [scapula](https://doi.org/10.5281/zenodo.10294842), [pelvis](https://doi.org/10.5281/zenodo.10356987), [tibia](https://doi.org/10.5281/zenodo.10274086), [metacarpus](https://doi.org/10.5281/zenodo.10305822), [metatarsus](https://doi.org/10.5281/zenodo.10422384), [calcaneus](https://doi.org/10.5281/zenodo.10317670), [centrotarsale](https://doi.org/10.5281/zenodo.10349068), phalanx [I](https://doi.org/10.5281/zenodo.10330278), [II](https://doi.org/10.5281/zenodo.10256023), [III](https://doi.org/10.5281/zenodo.10381499), [humerus](https://doi.org/10.5281/zenodo.10363932), [femur](https://doi.org/10.5281/zenodo.10312575) | CC BY 4.0, see note |
| Vertebrae C1, C2, T9 to T13, sacrum, talus (deer, warped to cattle proportions) | [Atlas](https://sketchfab.com/3d-models/f7f138a96d6c4331ad639ca56c917960), [Deer Axis](https://sketchfab.com/3d-models/205b820f41aa4ca698165f262bcca115), [Deer Thoracic Vertebra](https://sketchfab.com/3d-models/4e2ba876605f4e4caf9af438ce4af6d9), [Deer Sacrum](https://sketchfab.com/3d-models/0ac4bef0096d427eb9fb33cfe2001e13), [Deer Astragalus](https://sketchfab.com/3d-models/a27bede1985f4c128a19756e78411ddb) by msorrel | CC BY 4.0 |
| Vertebrae C3 to C5, T1 to T8 (deer, warped) | Whitetail Deer [C3](https://sketchfab.com/3d-models/2f7a98d1434c4f44b7a66d29da230bf5), [C4](https://sketchfab.com/3d-models/f6152995b6c64417944564a1fcfeaae7), [C5](https://sketchfab.com/3d-models/4b2430886c304d0388cba77c4dcecd20), [Thoracic Vertebra](https://sketchfab.com/3d-models/f3b6b9d7a883476e8dbb44c76af62296) by Eric Bauer | CC BY 4.0 |
| Vertebrae C6, C7 (deer, warped) | [Vertebrae](https://sketchfab.com/3d-models/89622c14bea94d3480da514ecea4c4fe) by khiggins | CC BY 4.0 |
| Vessels, brain, cranial nerves, tongue, larynx, hyoid, kidneys, ureters, bladder, uterus, ovaries, gall bladder, kneecap; layout checks | Leo White, "Bessie", from Google's [open-3d-viewer](https://code.google.com/archive/p/open-3d-viewer/) | Apache 2.0, text in [LICENSE-MODEL.txt](LICENSE-MODEL.txt) |

`build-inputs.zip` also holds one scan that did not make it into the model: [Deer Lumbar Vertebra](https://sketchfab.com/3d-models/91815d0d30414ba1b43356c142df4ce7) by msorrel, CC BY 4.0.

**Note on the water buffalo scans.** The copies used here are the ones published on Zenodo under CC BY 4.0 (checked on 29 December 2026). On Sketchfab their author now offers the same series under CC BY-NC-ND. A CC BY licence cannot be withdrawn from copies already released under it, so these copies stay usable, with credit. If you are the author and would rather not see them here, please open an issue.

## Measurements and plates

- Layout, outline and muscle courses: Ellenberger, Baum, Dittrich, *Handbuch der Anatomie der Tiere für Künstler, Lfg. 1: Rind*, 1898, [TU Wien](https://doi.org/10.34726/dig.17763586), public domain
- Attachments, organ positions, vertebral lengths: Sisson, *The Anatomy of the Domestic Animals*, 1914, [Internet Archive](https://archive.org/details/anatomyofdomesti00siss), public domain
- Muscle and organ weights: [AHDB Beef Yield Guide](https://www.superiormeats.co.uk/wp-content/uploads/2019/04/beef-yield-guide.pdf) (303 kg carcass, 600 kg steer)
- Share of 15 large muscles: Brackebusch et al., *J Anim Sci* 69:625 (1991), [doi:10.2527/1991.692625x](https://doi.org/10.2527/1991.692625x)

## Software

Blender 4.5 LTS (GPL), NumPy, SciPy, scikit-image, Numba, trimesh, edt, three.js (viewer, MIT)

## Better scans for a next version

These are real cattle scans under CC BY, but Sketchfab only lets signed-in accounts download them (free account, API token):

- Hip bone: [FU Berlin Veterinary Anatomy, "Becken Rind"](https://sketchfab.com/3d-models/3b9fd01589b34855be90da07e5f95ec1), 4.4 million faces
- Shoulder blade: [prabhakar.vet, "Bovine scapula"](https://sketchfab.com/3d-models/aa22f197211241578b326d8564e6c6f9)
- Foreleg: [FU Berlin, "Rind Vordergliedmaße"](https://sketchfab.com/3d-models/12e2bc7b98d04f9e91ccfc89b0bc4937)
- Rumen: [Ontario Veterinary College, "Bovine Rumen"](https://sketchfab.com/3d-models/ec58bb93101448349c4551c89a41429c)

With the first three, most of the water buffalo parts could be replaced by cattle.
