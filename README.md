# JiggleKit Free - Bone Jiggle Physics for Blender (8 bones)

Website: https://mendboxstudio.com · Manual: https://mendboxstudio.com/docs/jigglekit · Updates: https://mendboxstudio.com/updates

[![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-orange)](https://github.com/mendbox/jigglekit-free/releases/latest)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/mendbox/jigglekit-free)](https://github.com/mendbox/jigglekit-free/releases/latest)

> **Get the full version: unlimited bones and bake length, colliders, Squash & Stretch, your own presets. [JiggleKit on Superhive](https://superhivemarket.com/products/jigglekit-jiggle-bone-physics) - $12.**
> Site: [mendboxstudio.com](https://mendboxstudio.com) · Free updates: [mendboxstudio.com/updates](https://mendboxstudio.com/updates)

JiggleKit Free is a free, open-source Blender add-on for jiggle physics on bones. Select an area of your character mesh, press **Create Jiggle from Selection**, and it places the bone or bone chain, blends the weights into your existing weights and turns on live spring physics. Hair, tails, ears, cloth flaps, accessories. The free edition has live simulation, the basic presets and Bake to Keyframes, with two limits: **8 simulated bones** per file and **Bake to Keyframes up to 250 frames** per bake.

What you can jiggle: chest, hips and glutes, thighs, belly, hair, ears, tail, cloth flaps, accessories, and any other part with the Generic preset.

**Works on Windows, macOS and Linux (Blender 4.2+).**

[Download the latest release](https://github.com/mendbox/jigglekit-free/releases/latest) · [Trailer on YouTube](https://youtu.be/LmtkcGdCiQA)

[Manual and step-by-step tutorial](https://mendboxstudio.com/docs/jigglekit)

[![JiggleKit trailer](https://img.youtube.com/vi/LmtkcGdCiQA/hqdefault.jpg)](https://youtu.be/LmtkcGdCiQA)

![One click from a selected area to jiggle bones](docs/img/one_click.webp)
*Hair, tail and cloth on a character, set up from a selected area of the mesh.*

## Features

### One click from a selected area
Select an area in Edit Mode (an ear, a tail, a hair strand, a cloth flap, an accessory), pick the Region and press **Create Jiggle from Selection**. JiggleKit places the bones, builds the weights and turns on the physics. Weights are blended into your existing weights: every vertex keeps the same total, so the rig does not get holes. It works with concave polygons, n-gons and triangles because it uses vertices, not a proxy mesh.

![Create Jiggle from Selection](docs/img/one_click.webp)

### Already rigged hair or tail
Select the bones in Pose Mode and press **Chains from Selected Bones**. Your weights are not touched.

![Chains from Selected Bones](docs/img/add_chains_from_bones.webp)

### Presets
Presets for ears, hair strand, tail, cloth flap and accessory, then tune Stiffness, Damping, Inertia, Gravity and Angle Limit per chain while the animation plays.

![Presets](docs/img/presets.webp)

### Live preview and the cost per frame
Physics runs live during playback, and scrubbing back over frames you have already played is instant. The panel shows how many milliseconds the simulation takes per frame, so you see what your rig costs.

![Status line with ms per frame](docs/img/status_line.webp)

### Buckle and tip damping
Per-chain **Buckle** lets a strand bend and bounce on vertical motion, and **Tip Damping** settles the end of a chain, so a ponytail does not swing as a stiff stick.

![Buckle](docs/img/buckle.webp)

### Real characters
A ponytail and a scarf, a ponytail with accessories: the same add-on on rigged characters.

![Ponytail and scarf](docs/img/rain_ponytail_scarf.webp)

![Ponytail](docs/img/ellie_ponytail.webp)

![Accessories](docs/img/ellie_accessories.webp)

### Switch it off and on
The simulation can be turned off and on for the whole rig, so you can compare with and without jiggle.

![Off and on](docs/img/off_on.webp)

### Bake to keyframes
**Bake to Keyframes** writes ordinary keys on the jiggle bones (rotation; location with Shift), on a new NLA track or into the active action. Baking is repeatable: the same input gives the same keys. Export the baked action with FBX or glTF like any other bone animation. JiggleKit Free bakes up to 250 frames per bake.

![Bake to keyframes](docs/img/bake.webp)

## New in 1.3

- **Loop** bake: the last frame leads into the first without a jump (needs a range of at most 250 frames).
- **Chains from Selected Bones** uses Hair Strand for a strand, Generic for one bone.
- Bones are counted correctly against the 8 bone limit.

## New in 1.1

- **Weight, Shift, Size and Spread** controls for soft parts.
- **Add Size Slider** for chains made on existing bones.
- **Same on Other Side**, click a bone to select its chain, **Split Selected Bones**.
- The Chest preset swings further; Spread no longer turns chest bones too far sideways.

## Install

1. Download `jigglekit_demo-1.3.1.zip` from the [latest release](https://github.com/mendbox/jigglekit-free/releases/latest). Do not unzip it.
2. In Blender: **Edit > Preferences > Get Extensions**, open the menu in the top right corner (the arrow), choose **Install from Disk...** and pick the zip. (You can also drag the zip into the Blender window.)
3. Make sure the add-on is switched on. The panel is in the 3D Viewport sidebar (press **N**), tab **JiggleKit**.

Works on Windows, macOS and Linux (Blender 4.2+). Pure Python with the numpy that ships inside Blender: no compiled modules, no internet access, no extra libraries.

## The limits of JiggleKit Free

- **Up to 8 simulated bones per file.** If a file has more, the first 8 by chain order are simulated, the panel shows a note, and a 9th bone is refused by the create operators.
- **Bake to Keyframes writes up to 250 frames per bake** (since 1.0.1). A range of up to 250 frames is baked as in the full version. With a longer range, the first 250 frames of the range are baked: the bake is finished and valid, and the panel says "Free version: bake up to 250 frames (you asked for N), so the first 250 were baked."

The panel shows locked buttons for Unlimited Bones, Unlimited Bake Length, Colliders, Squash and Stretch, My Presets and Extra Presets; they open a window about the full version.

Not limited: the live simulation (any scene length), all regions and basic presets, Buckle and Tip Damping.

Colliders, Squash & Stretch, My Presets and the extra presets are in the full version only.

**The full version has no bone limit and no bake limit.** Files made in Free open in the full version without conversion. Get it here: [JiggleKit on Superhive](https://superhivemarket.com/products/jigglekit-jiggle-bone-physics) ($12).

## Limits

- Bone physics only: no soft-body mesh.
- No mesh collision and no self collision.
- One-way: the tip does not pull the root, and the body does not react to the jiggle.
- Live speed depends on your rig; the panel shows it. On heavy characters, bake.
- Weights from one click are a strong starting point; on complex areas check them and touch up with the brush.
- Bones with Copy Rotation, Damped Track, IK and similar constraints override the jiggle; the panel names the constraint. On Rigify, jiggle the controller bones.
- Blender 5 does not save add-on changes made on a library override: set up the jiggle in the library file.

## Credits

The characters in the demo animations are CC-BY rigs from Blender Studio:

- Rain Rig (CC-BY) Blender Foundation | studio.blender.org, https://studio.blender.org/characters/rain/v3/
- Ellie Rig (CC-BY) Blender Foundation | studio.blender.org, https://studio.blender.org/characters/ellie/

The characters are not included in this repository.

## Get the full version

JiggleKit Free simulates up to 8 bones and bakes up to 250 frames. For characters with more hair, tails, ears and cloth, and for longer bakes:

**[Get JiggleKit (unlimited bones, unlimited bake) on Superhive - $12](https://superhivemarket.com/products/jigglekit-jiggle-bone-physics)**

Site: https://mendboxstudio.com · Updates: https://mendboxstudio.com/updates · Support: support@mendboxstudio.com

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). The add-on source is in [`jigglekit_demo/`](jigglekit_demo).

---
*Keywords: Blender add-on, Blender extension, jiggle physics, jiggle bones, bone physics, spring bones, secondary motion, hair physics, tail physics, ear physics, cloth flap, character animation, rigging, bake to keyframes.*
