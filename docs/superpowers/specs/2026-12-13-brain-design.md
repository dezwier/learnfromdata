# The Brain: a rotatable brain you can read

## Why

A page you read and play with once, and come away with a basic but solid and surprisingly complete model of the brain: where things are, what each part does, and how sensing, thinking, awareness and action run through it. For curious non-specialists, like the other explainers on the site.

## Goals

- A real, rotatable 3D brain, beautiful and true to anatomy. Parts light up; each has its proper name, a plain-words name, what it does, what happens when it is damaged, and things worth knowing (e.g. the suprachiasmatic nucleus keeps a day slightly longer than 24 hours and is reset by light).
- Journeys: signals animated step by step through the same brain (see and catch, touch something hot, hear and answer, fear, memory, body clock, sleep, reward).
- The granular level: neuron, spike, synapse, neurotransmitters, plasticity, the numbers.
- Consciousness: what is known, the main theories labelled as theories, what nobody knows. Common myths.
- Easy words, accurate names. Anything uncertain in the science is marked as uncertain.

## Non-goals

- A clinical or student atlas (hundreds of structures, cranial nerves, vasculature).
- Quizzes, accounts, saved state.

## Anti-goals

- A brain that looks schematic or puts parts in the wrong place.
- Confident statements about what is unsettled (consciousness, exact counts, tidy "X does Y" stories).

## Approaches considered

1. **Real meshes from an open atlas (picked).** Cortex from FreeSurfer's `fsaverage` surface with the Desikan-Killiany parcellation; deep structures, cerebellum, brainstem and ventricles from its `aseg` segmentation, turned into meshes by a build script. Positions are true. Costs a model file of a few MB beside the page, so the page is not a single self-contained file.
2. **Drawn shapes.** One file, loads at once, but schematic and only roughly placed. Rejected: works against "true".
3. **A third-party embedded viewer.** No control over highlighting, journeys or look. Rejected.

## How it works

- `artifacts/brain/`: `index.html` (page, styles, prose), `content.js` (parts, journeys), `brain.js` (the 3D view, three.js from a CDN), `meshes.bin` + `meshes.json` (the model), `build_meshes.py` (rebuilds the model from fsaverage; run by hand, like `budget/fetch_data.py`).
- Layout like From Conception to Birth: the brain pinned on one side, the text scrolling beside it; at 900px and below a pinned strip above the text. Sections are `.band > .wrap`; light and dark theme.
- The brain: drag to rotate, scroll or pinch to zoom. The cortex can turn to glass, and either half can be hidden, to see inside. Colour by lobe or by area. Click a part on the brain or its card.
- Structures too small for the atlas (suprachiasmatic nucleus, pineal, pituitary, substantia nigra, locus coeruleus and others) are glowing markers at their true position.
- Listed on the homepage (`website/src/lib/artifacts.ts`, sync script, thumbnail script) under the topic Neuroscience.

## Left to the builder

The exact list of parts and journeys, the wording, the palette, the camera moves.
