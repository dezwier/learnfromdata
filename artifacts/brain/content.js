// What the page says about the brain: the parts, the journeys through them, the messenger chemicals.
// Positions are fsaverage surface millimetres (x right, y front, z up); parts too small for the atlas
// carry a marker position. Left (L) is the default side for paths: it moves and feels the right hand.

export const LOBES = {
  frontal: { name: "Frontal lobe", color: "#5b8def" },
  parietal: { name: "Parietal lobe", color: "#f0bd45" },
  temporal: { name: "Temporal lobe", color: "#4fbf7c" },
  occipital: { name: "Occipital lobe", color: "#e0709f" },
  insula: { name: "Insula", color: "#9b73c9" },
  limbic: { name: "Cingulate cortex", color: "#45b5c9" },
};

export const GROUPS = [
  { id: "frontal", title: "Frontal lobe", note: "Behind the forehead. Plans, decides, speaks and moves." },
  { id: "parietal", title: "Parietal lobe", note: "Top and back. Feels the body and maps the space around it." },
  { id: "occipital", title: "Occipital lobe", note: "At the very back. Almost all of it is for seeing." },
  { id: "temporal", title: "Temporal lobe", note: "Behind the temples. Hearing, meaning, faces, and the gateway to memory." },
  { id: "hidden", title: "Folded away", note: "Cortex you cannot see from outside: inside the side fold, and on the inner face of each half." },
  { id: "deep", title: "Deep inside", note: "Clusters of neurons (nuclei) under the cortex. Relay, emotion, memory, and choosing what to do." },
  { id: "control", title: "Clock, hormones and drives", note: "A few grams of tissue at the base of the brain that keep the body alive and on time." },
  { id: "stem", title: "Brainstem and cerebellum", note: "The oldest parts. Without the brainstem nothing else runs." },
  { id: "wiring", title: "Wiring and plumbing", note: "Cables in and out, the bridge between the halves, and the fluid the brain floats in." },
];

export const NODES = {
  eyeL: [-31, 53, -37],
  eyeR: [31, 53, -37],
  ear: [-52, -20, -46],
  cochlearN: [-9, -39, -45],
  mgn: [-15, -27, -7],
  capsule: [-22, -14, 16],
  cordEnd: [0.5, -47.5, -118],
  neck: [14, -34, -92],
  arcuate1: [-40, -34, 26],
  arcuate2: [-40, -4, 26],
  face: [-52, -6, 26],
};

export const PARTS = [
  // ───────────── frontal lobe
  {
    id: "prefrontal", group: "frontal", lobe: "frontal", color: "#5b8def", view: "frontLeft",
    labels: ["superiorfrontal", "rostralmiddlefrontal", "frontalpole", "parsorbitalis"],
    name: "Prefrontal cortex", plain: "the planner",
    does: "Holds goals in mind and steers the rest of the brain toward them: planning, weighing options, holding back an impulse, keeping a phone number in your head for a few seconds (working memory).",
    damage: "People stay intelligent on paper but lose foresight and self-control: they become impulsive, disorganised or flat.",
    facts: [
      "It is the last part to finish developing, well into the mid-twenties. That is one reason teenagers take risks adults would not.",
      "In 1848 an iron rod shot through railway foreman Phineas Gage's frontal lobe. He survived, walked and talked, but friends said he was 'no longer Gage'.",
      "It is far larger in humans than in other primates relative to body size, but it does not work alone: it mostly sets the priorities for other areas.",
    ],
  },
  {
    id: "orbitofrontal", group: "frontal", lobe: "frontal", color: "#8274ea", view: [-0.35, 0.6, -0.72],
    labels: ["lateralorbitofrontal", "medialorbitofrontal"],
    name: "Orbitofrontal cortex", plain: "the value judge",
    does: "Sits just above the eye sockets (the orbits) and works out what things are worth to you right now: how good this food, this offer, this risk is, and updates that when the world changes.",
    damage: "Poor choices in real life despite normal test scores, tactless behaviour, trouble learning from punishment.",
    facts: [
      "The same chocolate activates it less and less as you eat your fill: it tracks value, not the taste itself.",
      "Together with the neighbouring ventromedial prefrontal cortex it calms the amygdala once a threat turns out to be harmless.",
    ],
  },
  {
    id: "premotor", group: "frontal", lobe: "frontal", color: "#3ba3d9", view: "topLeft",
    labels: ["caudalmiddlefrontal"],
    name: "Premotor cortex", plain: "the movement planner",
    does: "Prepares movements before they happen: which muscles, in what order, guided by what you see. The frontal eye fields here aim your eyes.",
    damage: "Movements are possible but clumsy and badly sequenced; skilled actions such as using a tool fall apart (apraxia).",
    facts: [
      "Activity here builds up to a second before you move, and it also fires when you only imagine the movement.",
      "In monkeys, 'mirror neurons' in this region fire both when doing an action and when watching it. What they mean for human empathy or language is still argued over.",
    ],
  },
  {
    id: "broca", group: "frontal", lobe: "frontal", color: "#22b8a7", view: "left",
    labels: ["parsopercularis", "parstriangularis"],
    name: "Inferior frontal gyrus: Broca's area", plain: "the speech builder (on the left)",
    does: "On the left side in most people, it assembles speech: picking words, ordering them into grammar, and programming the mouth movements. The same spot on the right handles the melody and tone of speech.",
    damage: "Broca's aphasia: you understand, and know what you want to say, but speech comes out slow and telegraphic ('walk ... dog').",
    facts: [
      "Paul Broca found it in 1861 in a patient nicknamed 'Tan', because 'tan' was the only syllable he could say.",
      "Language sits mainly in the left half in about 95% of right-handers and about 70% of left-handers.",
      "It is active for sign language too: it handles language, not sound.",
    ],
  },
  {
    id: "motor", group: "frontal", lobe: "frontal", color: "#e8573a", view: "topLeft",
    labels: ["precentral", "paracentral"],
    name: "Primary motor cortex", plain: "the movement strip",
    does: "The strip of cortex just in front of the central groove (precentral gyrus). Its large neurons send the final command for voluntary movement down to the spinal cord.",
    damage: "Weakness or paralysis on the opposite side of the body, as in many strokes.",
    facts: [
      "It holds a map of the body, upside down: toes at the top, face at the bottom. Hands and lips get far more space than the back or legs, because fine control needs more neurons.",
      "Each half controls the opposite side of the body: the fibres cross over at the bottom of the brainstem.",
      "Its longest axons run about a metre, from the top of your head to the base of your spine, as a single cell.",
    ],
  },
  // ───────────── parietal lobe
  {
    id: "somato", group: "parietal", lobe: "parietal", color: "#f08a3c", view: "topLeft",
    labels: ["postcentral"],
    name: "Primary somatosensory cortex", plain: "the touch strip",
    does: "The strip just behind the central groove (postcentral gyrus). Touch, pressure, temperature, pain and the position of your limbs arrive here, laid out as a map of the body.",
    damage: "Numbness on the opposite side; you may be unable to recognise a key in your hand without looking.",
    facts: [
      "Like the motor strip it is a distorted body map: fingertips, lips and tongue take up most of it.",
      "The map redraws itself. In people who read Braille the reading finger's area grows; after an amputation, neighbouring areas move in, which is one explanation for phantom limb sensations.",
    ],
  },
  {
    id: "parietal", group: "parietal", lobe: "parietal", color: "#f0bd45", view: [-0.68, -0.5, 0.52],
    labels: ["superiorparietal", "inferiorparietal", "supramarginal"],
    name: "Posterior parietal cortex", plain: "the space mapper",
    does: "Merges sight, sound and touch into one map of where things are relative to your body, and turns it into guidance for reaching, grasping and looking. Also handles attention, numbers and, on the left, reading and calculation.",
    damage: "Right-side damage can cause neglect: the left half of the world simply stops existing for the person. They eat from half the plate and shave half the face, without noticing anything is missing.",
    facts: [
      "This is the 'where and how' pathway of vision: it does not need to know what an object is to guide your hand to it.",
      "Neglect shows that attention is something the brain builds. The eyes still see the left side; awareness never receives it.",
    ],
  },
  {
    id: "precuneus", group: "parietal", lobe: "parietal", color: "#cf9a2a", view: "medial", hide: "R",
    labels: ["precuneus"],
    name: "Precuneus", plain: "the inner viewpoint",
    does: "On the inner face of the parietal lobe. Busy when you picture a scene, recall your own past, or think about yourself; a hub of the default mode network.",
    damage: "Rarely damaged alone. It is one of the first regions to slow down in Alzheimer's disease.",
    facts: [
      "It is among the most energy-hungry patches of cortex, and one of the regions whose activity drops most under anaesthesia and in deep sleep.",
    ],
  },
  // ───────────── occipital lobe
  {
    id: "v1", group: "occipital", lobe: "occipital", color: "#c53d8f", view: "medial", hide: "R",
    labels: ["pericalcarine"],
    name: "Primary visual cortex (V1)", plain: "where seeing starts",
    does: "Lies along the calcarine groove on the inner face of the occipital lobe. The first cortex to receive signals from the eyes; its neurons pick out small edges, their orientation, and movement.",
    damage: "A blind patch in the opposite half of the visual field in both eyes. Some people can still point at or dodge things they insist they cannot see ('blindsight'), using older pathways through the midbrain.",
    facts: [
      "It is a map of the retina, heavily distorted: the central 2° of your view, about a thumbnail at arm's length, takes up roughly a quarter of it.",
      "Each half of the brain sees the opposite half of the world, not the opposite eye.",
      "Hubel and Wiesel won a Nobel Prize in 1981 for finding that single cells here respond to lines at one particular angle.",
    ],
  },
  {
    id: "visual", group: "occipital", lobe: "occipital", color: "#e585b5", view: "backLeft",
    labels: ["cuneus", "lingual", "lateraloccipital"],
    name: "Visual association cortex", plain: "the image builders",
    does: "A patchwork of areas (V2, V3, V4, V5 and more) that build on V1's edges: contours, colour, depth, motion, then whole shapes.",
    damage: "Oddly specific losses: seeing the world in grey (damage to colour areas), or seeing a moving car as a series of still frames (damage to the motion area V5).",
    facts: [
      "Roughly a quarter to a third of the human cortex takes part in vision, more than for all other senses combined.",
      "From here vision splits in two: a lower 'what' route into the temporal lobe, and an upper 'where and how' route into the parietal lobe.",
    ],
  },
  // ───────────── temporal lobe
  {
    id: "auditory", group: "temporal", lobe: "temporal", color: "#16935a", view: "left", xray: true,
    labels: ["transversetemporal"],
    name: "Primary auditory cortex", plain: "where hearing arrives",
    does: "A small ridge (Heschl's gyrus) tucked inside the side fold, on top of the temporal lobe. Sound arrives here sorted by pitch, like a piano keyboard laid out on the cortex.",
    damage: "One-sided damage barely affects hearing, because each ear reports to both halves. Damage on both sides causes cortical deafness.",
    facts: [
      "It is hidden from the outside: you have to pull the temporal lobe down to see it. The brain view turns to glass to show it.",
      "Musicians who started young tend to have more grey matter here.",
    ],
  },
  {
    id: "sts", group: "temporal", lobe: "temporal", color: "#4fbf7c", view: "left",
    labels: ["superiortemporal", "bankssts"],
    name: "Superior temporal gyrus: Wernicke's area", plain: "the speech decoder (rear left)",
    does: "Turns the raw sound from the auditory cortex into speech sounds and words. The rear part on the left is Wernicke's area, classically the seat of understanding language. The groove below it reads voices, gaze and body movement.",
    damage: "Wernicke's aphasia: speech stays fluent and grammatical-sounding but makes no sense, and the person does not understand others or notice their own errors.",
    facts: [
      "Described by Carl Wernicke in 1874, when he was 26.",
      "Today understanding language is seen as the work of a wider network across the temporal, parietal and frontal lobes; 'Wernicke's area' is a useful label, not a sharply bordered organ.",
    ],
  },
  {
    id: "temporal", group: "temporal", lobe: "temporal", color: "#93cf63", view: [-1, 0.1, -0.2],
    labels: ["middletemporal", "inferiortemporal", "temporalpole"],
    name: "Middle and inferior temporal cortex", plain: "the meaning store",
    does: "The end of vision's 'what' route and a store of knowledge about the world: what things are, what words mean, who people are. The tip (temporal pole) ties facts to people and feelings.",
    damage: "Semantic dementia: words and objects slowly lose their meaning ('What is a sheep?'), while memory for yesterday stays intact.",
    facts: [
      "Recognising an object takes about 100 to 150 thousandths of a second from the moment light hits the eye.",
      "Stimulating this lobe during surgery, Wilder Penfield's patients sometimes reported vivid dreamlike scenes or snatches of music.",
    ],
  },
  {
    id: "fusiform", group: "temporal", lobe: "temporal", color: "#5e9a4a", view: "underLeft",
    labels: ["fusiform"],
    name: "Fusiform gyrus", plain: "the face and word expert",
    does: "On the underside of the temporal lobe. One patch, mostly on the right, specialises in faces; a patch on the left learns to recognise written words when you learn to read.",
    damage: "Prosopagnosia (face blindness): you see eyes, nose and mouth perfectly but cannot tell whose face it is, sometimes not even your own in a mirror.",
    facts: [
      "About 2% of people are born with some degree of face blindness.",
      "The 'visual word form area' cannot have evolved for reading, which is only about 5,000 years old. Learning to read recycles cortex that would otherwise serve object and face recognition.",
    ],
  },
  {
    id: "mtl", group: "temporal", lobe: "temporal", color: "#2f8f7a", view: "medialUnder", hide: "R",
    labels: ["entorhinal", "parahippocampal"],
    name: "Entorhinal and parahippocampal cortex", plain: "the gateway to memory",
    does: "The cortex wrapped around the hippocampus. Nearly everything the hippocampus learns arrives through here, and returns through here to the rest of the cortex. The parahippocampal part responds to places and scenes.",
    damage: "Together with the hippocampus: loss of the ability to form new memories.",
    facts: [
      "The entorhinal cortex contains 'grid cells' that fire in a hexagonal pattern as you move around, a built-in coordinate system (Nobel Prize 2014).",
      "Alzheimer's disease usually starts here, which is why getting lost and forgetting recent events are its first signs.",
    ],
  },
  // ───────────── folded away
  {
    id: "insula", group: "hidden", lobe: "insula", color: "#9b73c9", view: "left", xray: true,
    labels: ["insula"],
    name: "Insula", plain: "the body's inner sense",
    does: "An island of cortex buried inside the side fold, covered by the frontal, parietal and temporal lobes. It reads the state of your body: heartbeat, breath, hunger, temperature, pain, taste, and turns it into feelings.",
    damage: "Changes in taste and pain; strikingly, some smokers with insula damage lose the urge to smoke overnight.",
    facts: [
      "It lights up for physical disgust (rotten food) and for moral disgust (unfairness) alike.",
      "People who are better at counting their own heartbeats without touching their pulse tend to have more activity and grey matter in the right front insula.",
    ],
  },
  {
    id: "acc", group: "hidden", lobe: "limbic", color: "#45b5c9", view: "medial", hide: "R",
    labels: ["rostralanteriorcingulate", "caudalanteriorcingulate"],
    name: "Anterior cingulate cortex", plain: "the conflict and error alarm",
    does: "A belt of cortex on the inner face, curving around the front of the corpus callosum. It notices when something is off: an error, two urges pulling in different directions, pain, effort. It then calls in the prefrontal cortex to pay attention.",
    damage: "Apathy; in extreme cases a person lies awake and aware but does not move or speak (akinetic mutism).",
    facts: [
      "It handles how much pain bothers you, separate from where it is and how strong. People with damage here say the pain is still there but they no longer mind.",
      "A characteristic electrical blip comes from here less than a tenth of a second after you make a mistake, often before you consciously know.",
    ],
  },
  {
    id: "pcc", group: "hidden", lobe: "limbic", color: "#3f83c4", view: "medial", hide: "R",
    labels: ["posteriorcingulate", "isthmuscingulate"],
    name: "Posterior cingulate cortex", plain: "the daydream hub",
    does: "The rear of the cingulate belt. The core of the default mode network: the regions that become more active when you are not focused on the outside world, and are remembering, imagining the future, or thinking about yourself and others.",
    damage: "Rarely isolated; an early site of reduced activity in Alzheimer's disease.",
    facts: [
      "The default mode network was found by accident around 2001: these areas were consistently busier during the 'rest' breaks of brain scans than during the tasks.",
      "A resting brain uses only about 5% less energy than one working hard on a task.",
    ],
  },
  // ───────────── deep inside
  {
    id: "thalamus", group: "deep", color: "#f29b4b", view: "frontLeft", glass: 0.86,
    meshes: ["thalamus"],
    name: "Thalamus", plain: "the switchboard",
    does: "Two egg-shaped clusters in the very middle. Every sense except smell passes through here on the way to the cortex, and so do the loops that plan movement. It decides what gets through, and keeps distant parts of the cortex in step.",
    damage: "Loss of sensation, burning 'thalamic pain', memory problems; damage to its central parts on both sides causes coma.",
    facts: [
      "It is not a passive relay: it receives about ten times more fibres coming back from the cortex than it sends up.",
      "During deep sleep it largely closes the gate, which is why ordinary sounds do not wake you.",
      "It consists of around 50 separate nuclei, each paired with its own piece of cortex.",
    ],
  },
  {
    id: "lgn", group: "deep", color: "#ffd23f", marker: [[-23, -27, -6], [23, -27, -6]], view: "backLeft", glass: 0.86,
    name: "Lateral geniculate nucleus", plain: "the thalamus's vision desk",
    does: "A small layered knob at the back of the thalamus. Fibres from the eyes end here, and its neurons carry the picture on to the primary visual cortex.",
    damage: "Blindness in the opposite half of the visual field.",
    facts: [
      "It has six neat layers, three per eye. The two eyes' pictures are only combined later, in the cortex.",
      "Only about 10% of its input comes from the eyes. Most comes back down from the visual cortex, which tells it what to pass on.",
    ],
  },
  {
    id: "hippocampus", group: "deep", color: "#2fcf95", view: [-0.8, 0.25, -0.4], glass: 0.86,
    meshes: ["hippocampus"],
    name: "Hippocampus", plain: "the memory maker",
    does: "A curled ridge deep in each temporal lobe, named after the seahorse it resembles. It binds what, where and when into a new memory of an event, and holds the brain's map of space.",
    damage: "You keep your old memories, skills and intelligence but cannot store anything new: every few minutes the world starts afresh.",
    facts: [
      "Henry Molaison ('patient H.M.') had both removed in 1953 to treat epilepsy. Until his death in 2008 he could not form new conscious memories, yet he still learned new motor skills without remembering the practice.",
      "It holds 'place cells' that each fire at one spot in a room. London taxi drivers, who memorise 25,000 streets, have a larger rear hippocampus.",
      "Memories do not stay here. Over weeks to years, largely during sleep, they are taught to the cortex.",
      "It is one of the very few places where new neurons may still be born in adults. How much this happens in humans is disputed.",
    ],
  },
  {
    id: "amygdala", group: "deep", color: "#ef476f", view: [-0.7, 0.55, -0.3], glass: 0.86,
    meshes: ["amygdala"],
    name: "Amygdala", plain: "the alarm and importance tagger",
    does: "An almond-sized cluster just in front of the hippocampus. It learns what matters, above all what is dangerous, and sets off the body's response before you have thought about it. It also stamps emotional events as worth remembering.",
    damage: "Patient S.M., whose amygdalae were destroyed by a rare disease, feels no fear of snakes, horror films or real attackers, and cannot recognise fear in other faces.",
    facts: [
      "It is not only a 'fear centre': it responds to anything important, including rewards and friendly faces.",
      "It is why you remember where you were at shocking news, and not what you ate two Tuesdays ago.",
      "It reacts to a fearful face shown too briefly to be consciously seen.",
    ],
  },
  {
    id: "striatum", group: "deep", color: "#7c9cff", view: "frontLeft", glass: 0.86,
    meshes: ["caudate", "putamen"],
    name: "Striatum: caudate nucleus and putamen", plain: "the action selector",
    does: "The entrance to the basal ganglia. The whole cortex sends it proposals for what to do next; it lets one through and holds the rest back. With repetition it turns deliberate actions into habits.",
    damage: "In Huntington's disease its neurons die, causing uncontrolled dance-like movements. In Parkinson's disease it loses its dopamine supply and movement becomes slow and hard to start.",
    facts: [
      "Tying your shoelaces, typing, driving a familiar route: once automatic, these are run largely from here, which frees the cortex for other things.",
      "The caudate is the long curved tail arching over the thalamus; the putamen is the rounder mass to the side. Together with the nucleus accumbens they form one structure.",
    ],
  },
  {
    id: "pallidum", group: "deep", color: "#b78df0", view: "frontLeft", glass: 0.86,
    meshes: ["pallidum"],
    name: "Globus pallidus", plain: "the brake",
    does: "The exit of the basal ganglia. It keeps a constant brake on the thalamus; the striatum releases that brake for the one movement or thought that is chosen.",
    damage: "Too much brake: movement freezes (Parkinson's). Too little: movements escape on their own (tics, flinging movements).",
    facts: [
      "The brain's default is 'everything held back'. Acting means lifting an inhibition, not pressing an accelerator.",
      "Its name means 'pale globe': it is paler than its neighbours because so many insulated fibres run through it.",
    ],
  },
  {
    id: "accumbens", group: "deep", color: "#ffc43d", view: "frontLeft", glass: 0.86,
    meshes: ["accumbens"],
    name: "Nucleus accumbens", plain: "the wanting engine",
    does: "The lower front tip of the striatum. Dopamine arriving here marks things as worth going after and powers the effort to get them.",
    damage: "Loss of drive. Hijacked by addictive drugs, which all raise dopamine here, directly or indirectly.",
    facts: [
      "Dopamine here signals wanting, not pleasure. Animals without it still enjoy sugar on the tongue but will not walk across the cage to get it.",
      "It responds most to rewards that are better than expected, and to the cues that predict them, which is what makes slot machines and notifications so sticky.",
    ],
  },
  {
    id: "stn", group: "deep", color: "#59d8e6", marker: [[-11, -13, -7], [11, -13, -7]], view: "frontLeft", glass: 0.86,
    name: "Subthalamic nucleus", plain: "the emergency stop",
    does: "A lens-shaped nucleus under the thalamus, the size of a lentil. It can halt an action that is already on its way, for instance when a traffic light turns red as you start to cross.",
    damage: "Damage on one side causes violent flinging movements of the opposite arm and leg (hemiballism).",
    facts: [
      "It is the main target of deep brain stimulation for Parkinson's disease: a thin electrode delivering pulses about 130 times a second can restore smooth movement within seconds.",
    ],
  },
  {
    id: "basalforebrain", group: "deep", color: "#9be564", marker: [[-17, -2, -11], [17, -2, -11]], view: "frontLeft", glass: 0.86,
    name: "Basal forebrain: nucleus basalis", plain: "the attention sprinkler",
    does: "A thin sheet of neurons under the front of the basal ganglia that sprays acetylcholine over the whole cortex. That sharpens attention and tells the cortex 'this is worth learning'.",
    damage: "These cells are among the first to die in Alzheimer's disease. The most used Alzheimer's drugs work by slowing the breakdown of acetylcholine.",
    facts: ["It also helps switch the cortex between sleep and waking."],
  },
  // ───────────── clock, hormones and drives
  {
    id: "hypothalamus", group: "control", color: "#ff7b54", marker: [[-4.5, -5, -11], [4.5, -5, -11]], r: 2.6, view: "medial", hide: "R", glass: 0.6,
    name: "Hypothalamus", plain: "the body's thermostat",
    does: "About four grams of tissue under the thalamus that keep the body in balance. It senses temperature, salt, sugar and hormones in the blood and answers with hunger, thirst, shivering, sweating, sleepiness, sex drive and the stress response.",
    damage: "Depending on the spot: uncontrolled eating or refusal to eat, runaway body temperature, constant thirst, or sleeping most of the day.",
    facts: [
      "A fever is not a failure of temperature control. The hypothalamus deliberately raises its set point, and you shiver to reach it.",
      "It controls the body in two ways: through nerves (the automatic 'fight or flight' and 'rest and digest' systems) and through hormones, via the pituitary gland hanging below it.",
      "A few thousand of its neurons make orexin, which keeps you awake. In narcolepsy those cells are lost, and people fall asleep mid-sentence.",
    ],
  },
  {
    id: "scn", group: "control", color: "#ffd23f", marker: [[-2.6, 1.2, -14.2], [2.6, 1.2, -14.2]], r: 1.3, view: "medial", hide: "R", glass: 0.6,
    name: "Suprachiasmatic nucleus", plain: "the body clock",
    does: "Two clusters of about 10,000 neurons each, smaller than a grain of rice, sitting right on top of the crossing of the optic nerves (hence 'supra-chiasmatic'). They are the master clock that times sleep, body temperature, hormones and alertness.",
    damage: "The daily rhythm falls apart: sleep and waking scatter in short bouts across day and night.",
    facts: [
      "Left to itself the clock runs slow. People living in constant dim light, without watches, settle into a day of about 24.2 hours on average, and drift a little later every day.",
      "Light resets it every morning. A special set of cells in the retina that take no part in seeing images, and react most to blue light, report brightness straight to the clock. That is why morning daylight anchors your rhythm and bright screens late at night push it later.",
      "Each cell keeps time on its own, with a loop of genes whose proteins slowly build up and then switch their own genes off, about once a day (Nobel Prize 2017). Nearly every cell in your body has such a clock; this nucleus is the conductor.",
      "It can only shift by roughly an hour a day, which is why crossing six time zones costs you most of a week.",
      "Some totally blind people still have these light-sensing cells, and their clocks stay set by daylight they cannot see.",
    ],
  },
  {
    id: "pituitary", group: "control", color: "#ff9bb3", marker: [[0.8, 1.5, -30]], r: 3, view: "medial", hide: "R", glass: 0.6,
    name: "Pituitary gland", plain: "the hormone dispatcher",
    does: "A pea-sized gland hanging from the hypothalamus on a thin stalk, in its own bony cup. On the hypothalamus's orders it releases hormones into the blood that steer growth, the thyroid, the stress hormone cortisol, fertility, milk and water balance.",
    damage: "Too little or too much of one or several hormones: stunted or giant growth, infertility, exhaustion, constant urination.",
    facts: [
      "The rear half is really brain tissue: hypothalamus neurons reach down into it and release oxytocin and vasopressin directly into the blood.",
      "Often called the 'master gland', but it is middle management. The hypothalamus gives the orders.",
    ],
  },
  {
    id: "pineal", group: "control", color: "#b9a6ff", marker: [[0.6, -32, 1.5]], r: 2.4, view: "medial", hide: "R", glass: 0.6,
    name: "Pineal gland", plain: "the night signal",
    does: "A pine-cone-shaped gland the size of a grain of rice, at the back of the third ventricle. In darkness, on a signal from the body clock, it releases melatonin, which tells every organ it is night.",
    damage: "Disturbed sleep timing. The body clock itself keeps running.",
    facts: [
      "Melatonin is a time signal, not a sleeping pill: nocturnal animals release it at night too, and are wide awake.",
      "Descartes thought it was where the soul meets the body, because it is one of the few brain parts that is not doubled.",
      "It often hardens with calcium as we age, and shows up as a bright dot on head X-rays.",
    ],
  },
  {
    id: "mammillary", group: "control", color: "#7ee0c3", marker: [[-2.6, -9.5, -15.5], [2.6, -9.5, -15.5]], r: 1.4, view: "medial", hide: "R", glass: 0.6,
    name: "Mammillary bodies", plain: "a memory relay",
    does: "Two small bumps at the back of the hypothalamus, a station on the loop that links the hippocampus to the thalamus and cingulate cortex.",
    damage: "Severe loss of memory for new events, with gaps filled in by invented stories told in good faith (Korsakoff syndrome).",
    facts: ["They are destroyed by a lack of vitamin B1 (thiamine), most often after years of heavy drinking."],
  },
  // ───────────── brainstem and cerebellum
  {
    id: "midbrain", group: "stem", color: "#e9c46a", view: "medial", hide: "R", glass: 0.55,
    meshes: ["midbrain"],
    name: "Midbrain", plain: "top of the brainstem",
    does: "The short top segment of the brainstem. It turns your eyes and head toward sudden sights and sounds, dials pain up or down, and houses the cells that make the brain's dopamine.",
    damage: "Trouble moving the eyes, loss of consciousness, or the signs of Parkinson's disease.",
    facts: [
      "A ring of cells around its central canal (the periaqueductal grey) can switch off pain using the body's own opioids. It is why a soldier or athlete may not feel an injury until later.",
    ],
  },
  {
    id: "sc", group: "stem", color: "#ffe066", marker: [[-5.5, -34, -5], [5.5, -34, -5]], view: "back", glass: 0.86,
    name: "Superior colliculus", plain: "the look-there reflex",
    does: "Two bumps on the back of the midbrain. They hold a map of the space around you and snap your eyes and head toward anything that suddenly moves, flashes or bangs.",
    damage: "Slower, less accurate eye jumps; less pull toward sudden events.",
    facts: [
      "In fish, frogs and birds this is the main visual centre. In us it kept the fast, unconscious job, and is thought to carry the 'blindsight' of people whose visual cortex is damaged.",
      "Your eyes jump about three times a second. The brain blanks out the blur during each jump, so you never see it.",
    ],
  },
  {
    id: "ic", group: "stem", color: "#8be9b0", marker: [[-6, -36, -13], [6, -36, -13]], view: "back", glass: 0.86,
    name: "Inferior colliculus", plain: "the sound hub",
    does: "Two bumps just below the superior colliculi. Nearly all sound information meets here on its way up, and it works out where a sound comes from.",
    damage: "Trouble locating sounds and following speech in noise.",
    facts: ["It locates sounds from tiny differences between the ears: an arrival time difference as short as 10 millionths of a second is enough."],
  },
  {
    id: "sn", group: "stem", color: "#9aa5b1", marker: [[-11, -19, -12.5], [11, -19, -12.5]], r: 2, view: "frontLeft", glass: 0.86,
    name: "Substantia nigra", plain: "dopamine for movement",
    does: "'Black substance': a dark band in the midbrain whose neurons supply the striatum with dopamine. Without it the basal ganglia cannot release movements.",
    damage: "Parkinson's disease: these cells die. Tremor, stiffness and slowness appear only once more than half of them are gone.",
    facts: [
      "It is black to the naked eye because its cells accumulate neuromelanin, a relative of skin pigment.",
      "The drug L-dopa works because the surviving cells turn it into dopamine.",
    ],
  },
  {
    id: "vta", group: "stem", color: "#ffb347", marker: [[-3, -19.5, -14.5], [3, -19.5, -14.5]], view: "frontLeft", glass: 0.86,
    name: "Ventral tegmental area", plain: "dopamine for motivation",
    does: "A small group of dopamine neurons next to the substantia nigra, projecting to the nucleus accumbens and the prefrontal cortex. They fire when something turns out better than expected.",
    damage: "Loss of motivation. Overdriven by addictive drugs.",
    facts: [
      "These cells signal a 'prediction error': a burst for a surprise reward, nothing for an expected one, and a dip when an expected reward fails to arrive. The same learning rule is used to train game-playing AI.",
    ],
  },
  {
    id: "pons", group: "stem", color: "#e0a458", view: "medial", hide: "R", glass: 0.55,
    meshes: ["pons"],
    name: "Pons", plain: "the bridge",
    does: "The bulge in the middle of the brainstem. Its front is a huge relay carrying the cortex's plans to the cerebellum; its back holds nuclei for the face, chewing, hearing, balance and eye movements, and for dreaming sleep.",
    damage: "A stroke in the front of the pons can cause locked-in syndrome: fully conscious, able to feel everything, but able to move only the eyes.",
    facts: [
      "'Pons' is Latin for bridge.",
      "During dream (REM) sleep it paralyses your body so you do not act out your dreams. If you wake before the paralysis lifts, that is sleep paralysis.",
    ],
  },
  {
    id: "lc", group: "stem", color: "#5aa9ff", marker: [[-5, -37.5, -24], [5, -37.5, -24]], view: "back", glass: 0.86,
    name: "Locus coeruleus", plain: "the wake-up call",
    does: "The 'blue spot': a few tens of thousands of neurons in the back of the pons whose fibres reach almost the entire brain. They release noradrenaline whenever something surprising or important happens, raising alertness everywhere at once.",
    damage: "One of the first places affected in both Alzheimer's and Parkinson's disease, long before symptoms.",
    facts: [
      "It is nearly silent during dream sleep, one of the few times your brain is free of noradrenaline.",
      "Your pupils widen with its activity: pupil size is a readout of mental effort and surprise.",
    ],
  },
  {
    id: "raphe", group: "stem", color: "#f78fb3", marker: [[0.8, -30.5, -16], [0.8, -34, -30]], view: "medial", hide: "R", glass: 0.6,
    name: "Raphe nuclei", plain: "the serotonin source",
    does: "A thin seam of nuclei along the midline of the brainstem ('raphe' means seam). Their fibres deliver serotonin to nearly the whole brain and spinal cord, adjusting mood, patience, appetite, sleep and pain.",
    damage: "Linked to depression and anxiety, though the old idea that depression is simply 'low serotonin' has not held up.",
    facts: [
      "The brain's serotonin comes from only a few hundred thousand neurons.",
      "About 90% of the body's serotonin is not in the brain at all but in the gut, where it controls bowel movement.",
    ],
  },
  {
    id: "reticular", group: "stem", color: "#c7f464", marker: [[-3.5, -31, -11], [3.5, -31, -11], [-4, -35, -30], [4, -35, -30], [-3.5, -41, -53], [3.5, -41, -53]], view: "medial", hide: "R", glass: 0.6,
    name: "Reticular formation", plain: "the on switch",
    does: "A net of neurons running through the core of the whole brainstem ('reticulum' means net). Its upper part, the ascending arousal system, keeps the cortex awake; its lower part sets muscle tone, breathing and heart rhythms.",
    damage: "Even small damage to its upper part causes coma. No amount of intact cortex can be conscious without it.",
    facts: [
      "It is the reason a blow to the chin can knock out a boxer: the twist of the head briefly disturbs the brainstem.",
      "General anaesthetics act partly here and on the thalamus.",
    ],
  },
  {
    id: "medulla", group: "stem", color: "#d58a5f", view: "medial", hide: "R", glass: 0.55,
    meshes: ["medulla"],
    name: "Medulla oblongata", plain: "the life support",
    does: "The lowest part of the brainstem, continuous with the spinal cord. It generates the rhythm of breathing and adjusts heart rate and blood pressure, and runs swallowing, coughing, sneezing and vomiting.",
    damage: "Often quickly fatal: breathing stops.",
    facts: [
      "Here the motor fibres cross: about 85 to 90% of them switch sides in the 'pyramids', which is why the left brain moves the right hand.",
      "It measures carbon dioxide in the blood. The desperate urge to breathe comes from rising CO₂, not from lack of oxygen.",
    ],
  },
  {
    id: "cerebellum", group: "stem", color: "#c98f6b", pale: "#cfa58a", view: "backLeft",
    meshes: ["cerebellum"],
    name: "Cerebellum", plain: "the fine-tuner",
    does: "The 'little brain' under the back of the cerebrum. It compares what you intended with what is actually happening, many times a second, and corrects the difference. It makes movement smooth, accurate and well-timed, and learns skills by trial and error.",
    damage: "No paralysis, but movement becomes clumsy and drunken: overshooting when reaching, a wide staggering walk, slurred speech. Alcohol affects it early, which is what a roadside coordination test checks.",
    facts: [
      "It is 10% of the brain's volume but holds about 80% of its neurons: roughly 69 of the 86 billion.",
      "It is why you cannot tickle yourself: it predicts the feeling of your own movements and cancels it.",
      "Each half serves the same side of the body, unlike the cerebrum.",
      "It also connects to the thinking and feeling parts of the cortex, and seems to smooth thought the way it smooths movement. Yet people born without one can live fairly normal lives.",
    ],
  },
  // ───────────── wiring and plumbing
  {
    id: "callosum", group: "wiring", color: "#f4efe4", pale: "#f4efe4", view: "medial", hide: "R",
    meshes: ["callosum"],
    name: "Corpus callosum", plain: "the bridge between the halves",
    does: "A thick band of about 200 million nerve fibres joining the left and right halves of the cerebrum, so that each side knows what the other is doing.",
    damage: "Cut to stop severe epilepsy, it leaves people surprisingly normal, until the halves are tested separately.",
    facts: [
      "In 'split-brain' patients, an object shown only to the right half can be picked out by the left hand, while the person, speaking from the left half, says they saw nothing. Asked why the hand chose it, the speaking half instantly invents a reason.",
      "It is white matter: bundles of fibres wrapped in fatty insulation, which is what makes them white.",
    ],
  },
  {
    id: "ventricles", group: "wiring", color: "#6ec6ff", view: "frontLeft", glass: 0.86,
    meshes: ["ventricle", "ventricle3", "ventricle4"],
    name: "Ventricles", plain: "the fluid chambers",
    does: "Four connected chambers inside the brain where cerebrospinal fluid is made. The fluid flows out around the brain and spinal cord, cushions them, and carries away waste.",
    damage: "If the flow is blocked, pressure rises and the chambers swell (hydrocephalus). It is treated with a thin drainage tube.",
    facts: [
      "The brain weighs about 1.4 kg, but floating in fluid it presses down with the weight of only about 50 grams.",
      "You hold about 150 ml of this fluid, and make about half a litre a day, so it is replaced three to four times daily.",
      "During deep sleep the fluid washes through brain tissue more strongly, which seems to help clear waste. This is well shown in mice; in people the evidence is still being gathered.",
    ],
  },
  {
    id: "chiasm", group: "wiring", color: "#ffe066", view: "bottom", glass: 0.6,
    meshes: ["chiasm"],
    name: "Optic chiasm", plain: "where the eyes' cables cross",
    does: "The X-shaped crossing of the two optic nerves under the brain. Half of each nerve's fibres cross here, so that everything to your right, from both eyes, goes to the left half of the brain, and the other way round.",
    damage: "A pituitary tumour pressing on it from below takes away the outer half of vision on both sides (tunnel vision).",
    facts: ["'Chiasm' comes from the Greek letter chi, χ."],
  },
  {
    id: "retina", group: "wiring", color: "#8fd3ff", pale: "#f1eee8", view: "front", glass: 0.5,
    name: "Retina and optic nerve", plain: "brain tissue in the eye",
    does: "The light-sensitive layer at the back of the eye. It grows out of the brain in the embryo and is truly part of it. It does the first processing: sharpening edges and compressing the picture before sending it on.",
    damage: "Blindness in that eye. As central nervous tissue, a cut optic nerve does not regrow.",
    facts: [
      "About 126 million light-sensing cells feed just over a million fibres in each optic nerve: the picture is compressed a hundredfold before it leaves the eye.",
      "Where the nerve leaves there are no sensors: a blind spot in each eye, about 15° to the side. You never notice, because the brain fills it in.",
      "Only the central spot (the fovea) sees sharply and in full colour. The detailed world you seem to see all at once is stitched together from many glances.",
    ],
  },
  {
    id: "olfactory", group: "wiring", color: "#f6a6ff", marker: [[-7, 36, -23], [7, 36, -23]], r: 2, view: "bottom", glass: 0.6,
    name: "Olfactory bulb", plain: "the smell inlet",
    does: "A small bulb on the underside of each frontal lobe, right above the nose. Smell receptor cells in the nose send their fibres up through the skull into it.",
    damage: "Loss of smell, and with it most of flavour, after a head injury or viral infection.",
    facts: [
      "Smell is the only sense that skips the thalamus on its way in: it goes straight to the cortex and to the amygdala and hippocampus region. That may be why a smell can bring back a memory with such force.",
      "Humans have about 400 kinds of smell receptor. Each smell is a pattern across them.",
    ],
  },
  {
    id: "spinal", group: "wiring", color: "#e8d7c8", pale: "#e3d2c4", view: "medial", hide: "R", glass: 0.5,
    name: "Spinal cord", plain: "the main cable",
    does: "About 45 cm of nervous tissue running down inside the spine, as thick as a finger. It carries commands down and sensations up through 31 pairs of nerves, and runs reflexes and walking rhythms on its own. (Only its top is drawn here.)",
    damage: "Paralysis and loss of feeling below the injury. Unlike nerves in the arm or leg, it does not heal itself.",
    facts: [
      "When you touch something hot, the spinal cord pulls your hand away before the signal has even reached the brain.",
      "It is shorter than the spine: it ends around the waist, which is why a lumbar puncture lower down is safe.",
    ],
  },
];

// ───────────── journeys: signals followed step by step
export const JOURNEYS = [
  {
    id: "catch", title: "See a ball, catch it", time: "about a quarter of a second",
    intro: "A ball flies toward your right side. Follow the signal from the eye to the hand.",
    view: "left", glass: 0.84, color: "#ffd76a",
    steps: [
      { t: "<b>Light becomes signal.</b> The lens throws an upside-down image on the retina. Light-sensing cells turn it into electrical signals, and the retina's own network already sharpens edges. The ball is on your right, so it lands on the left half of each retina.", on: ["retina"], paths: [], view: "front" },
      { t: "<b>Sorted by side.</b> At the optic chiasm the fibres are re-sorted: everything from the right half of the world, from both eyes, goes to the left brain. First stop: the lateral geniculate nucleus in the thalamus.", on: ["retina", "chiasm", "lgn"], paths: [["eyeL", "chiasm", "lgn:L"], ["eyeR", "chiasm", "lgn:L"]], view: "frontLeft" },
      { t: "<b>Edges.</b> A broad fan of fibres carries the picture to the primary visual cortex at the very back. Neurons there each respond to a small edge at one angle, in one spot. About 50 thousandths of a second have passed.", on: ["lgn", "v1"], paths: [["lgn:L", [-34, -55, -2], "v1:L"]], view: "backLeft" },
      { t: "<b>What, and where.</b> The picture splits. A lower route into the temporal lobe works out what it is: round, a ball, your ball. An upper route into the parietal lobe works out where it is and how fast it is coming. Neither waits for the other.", on: ["visual", "temporal", "fusiform", "parietal"], paths: [["v1:L", "visual:L", "fusiform:L", "temporal:L"], ["v1:L", "visual:L", "parietal:L"]], view: "left" },
      { t: "<b>Decide and plan.</b> The prefrontal cortex holds the goal (catch it). The parietal map of where the ball will be goes to the premotor cortex, which drafts the reach: which arm, what path, how wide to open the hand.", on: ["prefrontal", "parietal", "premotor"], paths: [["parietal:L", "premotor:L"], ["prefrontal:L", "premotor:L"]], view: "topLeft" },
      { t: "<b>Two advisers.</b> Before anything moves, the draft loops through two side circuits. The basal ganglia release this one action and hold back all others. The cerebellum, on the opposite side, predicts how the arm will actually fly and corrects the plan. Both answer through the thalamus.", on: ["striatum", "pallidum", "thalamus", "cerebellum", "motor", "pons"], paths: [["premotor:L", "striatum:L", "pallidum:L", "thalamus:L", "motor:L"], ["premotor:L", "capsule", "pons", "cerebellum:R", "thalamus:L", "motor:L"]], view: "frontLeft" },
      { t: "<b>Go.</b> Large neurons in the hand area of the primary motor cortex fire. Their fibres run down through the brainstem, cross to the other side in the medulla, and continue down the spinal cord, where they switch on the motor neurons that make your right arm's muscles contract.", on: ["motor", "medulla", "spinal"], paths: [["motor:L", "capsule", "midbrain", "pons", "medulla", "spinal:M", "cordEnd"]], view: "left" },
      { t: "<b>Feel and correct.</b> Sensors in muscles and skin report back up the cord: where the arm is, the smack of the ball in the palm. The touch strip and the cerebellum use it to adjust the grip, and to do it a bit better next time.", on: ["spinal", "thalamus", "somato", "cerebellum"], paths: [["cordEnd", "spinal:M", "medulla", "thalamus:L", "somato:L"], ["spinal:M", "cerebellum:R"]], view: "left" },
    ],
  },
  {
    id: "hot", title: "Touch something hot", time: "reflex in about a tenth of a second",
    intro: "Your right hand brushes a hot pan. Two things happen, at very different speeds.",
    view: "left", glass: 0.84, color: "#ff8a5c",
    steps: [
      { t: "<b>Alarm from the skin.</b> Bare nerve endings in the skin respond to damaging heat. Fast, insulated fibres carry the first sharp sting at up to 30 metres a second; thin slow ones follow with the dull burn at about 1 metre a second. That is why pain comes in two waves.", on: ["spinal"], paths: [["cordEnd", "spinal:M"]] },
      { t: "<b>The cord answers by itself.</b> Inside the spinal cord the pain fibre excites a short chain of neurons that fire the arm's flexor muscles. Your hand is already pulling back. The brain has not been told yet.", on: ["spinal"], paths: [["spinal:M", "cordEnd"]] },
      { t: "<b>News travels up.</b> At the same time the signal crosses to the other side of the cord and climbs through the brainstem to the thalamus.", on: ["spinal", "medulla", "thalamus"], paths: [["spinal:M", "medulla", "pons", "midbrain", "thalamus:L"]] },
      { t: "<b>Pain is assembled.</b> No single place 'feels' pain. The touch strip says where and how strong. The insula adds the bodily feeling. The anterior cingulate adds how much it matters: the 'ouch'. Only now are you aware of it, after your hand has moved.", on: ["thalamus", "somato", "insula", "acc"], paths: [["thalamus:L", "somato:L"], ["thalamus:L", "insula:L"], ["thalamus:L", "acc:L"]], xray: true },
      { t: "<b>A volume knob.</b> The brain can turn pain down at the source. From the prefrontal cortex and the midbrain's periaqueductal grey, fibres run down to the spinal cord and release the body's own opioids there. Expectation alone can do this, which is part of how placebos relieve real pain.", on: ["prefrontal", "midbrain", "spinal"], paths: [["prefrontal:L", "capsule", "midbrain", "medulla", "spinal:M"]] },
      { t: "<b>Never again.</b> The amygdala tags the moment as important and the hippocampus stores the scene. Next time, the sight of that pan will make you careful before you touch it.", on: ["amygdala", "hippocampus"], paths: [["insula:L", "amygdala:L", "hippocampus:L"]] },
    ],
  },
  {
    id: "speak", title: "Hear a question, answer it", time: "about half a second to start speaking",
    intro: "Someone asks: 'What's your name?' Sound comes in, meaning is found, and a sentence goes out.",
    view: "left", glass: 0.84, color: "#7fe3b0",
    steps: [
      { t: "<b>Air to signal.</b> In the inner ear, about 3,500 hair cells along a spiral membrane each respond to their own pitch. The signal passes through several brainstem stations, where the two ears are compared to locate the voice, then the inferior colliculus and the thalamus.", on: ["ic", "thalamus", "auditory"], paths: [["ear", "cochlearN", "ic:L", "mgn", "auditory:L"]], xray: true },
      { t: "<b>Sound to words.</b> The primary auditory cortex sorts the sound by pitch and timing. The surrounding superior temporal gyrus finds speech sounds in it, then syllables, then words, in both halves of the brain.", on: ["auditory", "sts"], paths: [["auditory:L", "sts:L"]] },
      { t: "<b>Words to meaning.</b> Mostly on the left, the rear temporal lobe (Wernicke's area) and its neighbours look the words up: what they mean and how they relate. Understanding spreads over the temporal and lower parietal lobes.", on: ["sts", "temporal", "parietal"], paths: [["sts:L", "temporal:L"], ["sts:L", "parietal:L"]] },
      { t: "<b>Finding the answer.</b> Your name comes from long-term memory; the prefrontal cortex holds the question and the intended answer in mind.", on: ["prefrontal", "temporal"], paths: [["temporal:L", "prefrontal:L"]] },
      { t: "<b>Building the sentence.</b> A thick bundle of fibres, the arcuate fasciculus, arcs from the temporal lobe to Broca's area in the frontal lobe. There the words get their order, grammar and sound pattern.", on: ["sts", "broca"], paths: [["sts:L", "arcuate1", "arcuate2", "broca:L"]] },
      { t: "<b>Saying it.</b> The face area of the motor cortex sends commands to brainstem nuclei that drive about a hundred muscles of the chest, voice box, tongue and lips, with the cerebellum keeping the timing to the hundredth of a second.", on: ["broca", "motor", "pons", "medulla", "cerebellum"], paths: [["broca:L", "face", "capsule", "pons", "medulla"], ["face", "pons", "cerebellum:R"]] },
      { t: "<b>Listening to yourself.</b> Your own voice comes back through the ears, and the auditory cortex checks it against what you meant to say. That is how you catch a slip of the tongue mid-word.", on: ["auditory", "sts"], paths: [["ear", "cochlearN", "ic:L", "mgn", "auditory:L", "sts:L"]], xray: true },
    ],
  },
  {
    id: "fear", title: "A snake on the path", time: "body reacts within a quarter of a second",
    intro: "Something long and curved lies in the grass. Your body reacts before you know what it is.",
    view: "frontLeft", glass: 0.86, color: "#ff6b8b",
    steps: [
      { t: "<b>Quick and rough.</b> A coarse version of the image takes a shortcut: from the retina via the superior colliculus and thalamus straight to the amygdala, skipping the cortex. It can tell 'snake-like shape' but not 'snake'. (Well shown in rodents for sounds; how much this route does in humans is debated.)", on: ["retina", "sc", "thalamus", "amygdala"], paths: [["eyeL", "chiasm", "sc:L", "thalamus:L", "amygdala:L"]] },
      { t: "<b>Alarm.</b> The amygdala alerts the hypothalamus and brainstem. Within a second or two: you freeze, your heart speeds up, pupils widen, blood moves to the muscles, and adrenaline is released. A slower hormone chain through the pituitary raises cortisol over the next minutes.", on: ["amygdala", "hypothalamus", "pituitary", "midbrain", "lc"], paths: [["amygdala:L", "hypothalamus", "pituitary"], ["amygdala:L", "midbrain", "lc:L", "medulla", "spinal:M"]] },
      { t: "<b>Slow and sharp.</b> Meanwhile the full picture has gone the long way: thalamus, visual cortex, and the temporal lobe, which actually recognises objects. Its verdict reaches the amygdala a moment later.", on: ["lgn", "v1", "visual", "temporal", "amygdala"], paths: [["lgn:L", "v1:L", "visual:L", "temporal:L", "amygdala:L"]], view: "left" },
      { t: "<b>It's a stick.</b> The lower-middle prefrontal cortex and its orbitofrontal neighbour send the all-clear and quiet the amygdala. The feeling of fear fades, though the adrenaline takes a minute to wear off.", on: ["orbitofrontal", "prefrontal", "amygdala"], paths: [["orbitofrontal:L", "amygdala:L"]], view: "frontLeft" },
      { t: "<b>Filed with its context.</b> The hippocampus stores where and when; the amygdala makes the memory stronger. In anxiety disorders and after trauma, this alarm fires too easily and the all-clear is too weak.", on: ["amygdala", "hippocampus"], paths: [["amygdala:L", "hippocampus:L"]] },
    ],
  },
  {
    id: "memory", title: "Make a memory", time: "seconds to store, years to settle",
    intro: "A dinner with friends becomes something you can recall next year. Where does it go?",
    view: [-0.8, 0.2, -0.3], glass: 0.86, color: "#63e6be",
    steps: [
      { t: "<b>The experience is spread out.</b> The faces are in the visual and temporal cortex, the voices in the auditory areas, the place in the parietal lobe, the taste in the insula. Nothing yet ties them together.", on: ["visual", "temporal", "sts", "parietal", "insula"], paths: [], view: "left" },
      { t: "<b>Funnelled inward.</b> Summaries from all these areas converge on the cortex around the hippocampus, the entorhinal cortex.", on: ["mtl", "visual", "temporal", "sts", "parietal"], paths: [["visual:L", "fusiform:L", "mtl:L"], ["sts:L", "mtl:L"], ["parietal:L", "pcc:L", "mtl:L"]] },
      { t: "<b>Bound together.</b> The hippocampus links the pieces into one event: this place, these people, this evening. It does not copy the content. It stores an index, a pattern that can later switch the same cortical areas back on.", on: ["mtl", "hippocampus"], paths: [["mtl:L", "hippocampus:L"]] },
      { t: "<b>How storing works.</b> Synapses between neurons that fired together are strengthened within minutes, and can stay that way: long-term potentiation. 'Cells that fire together wire together.' If the amygdala flags the moment as emotional, the strengthening is boosted.", on: ["hippocampus", "amygdala"], paths: [["amygdala:L", "hippocampus:L"]] },
      { t: "<b>Replayed in sleep.</b> That night, during deep sleep, the hippocampus replays the day's patterns at high speed, in step with slow waves in the cortex. Bit by bit the cortex learns the memory itself.", on: ["hippocampus", "prefrontal", "temporal", "parietal"], paths: [["hippocampus:L", "mtl:L", "temporal:L"], ["hippocampus:L", "pcc:L", "parietal:L"], ["hippocampus:L", "prefrontal:L"]], view: "left" },
      { t: "<b>Recalled, and rebuilt.</b> A cue, such as a song from that night, reaches the hippocampus, which reactivates the whole pattern. Remembering is reconstruction, not playback: each recall can change the memory a little, which is why vivid memories can be confidently wrong.", on: ["prefrontal", "hippocampus", "temporal", "visual"], paths: [["prefrontal:L", "hippocampus:L"], ["hippocampus:L", "temporal:L"], ["hippocampus:L", "visual:L"]] },
      { t: "<b>Other kinds of memory live elsewhere.</b> Skills and habits (riding a bike) are learned by the striatum and cerebellum. Holding something in mind for a few seconds is the prefrontal cortex's job. That is why someone without a hippocampus can still learn to ride a bike, and not remember the lessons.", on: ["striatum", "cerebellum", "prefrontal"], paths: [], view: "frontLeft" },
    ],
  },
  {
    id: "clock", title: "The body clock", time: "one turn takes about 24.2 hours",
    intro: "Why you get sleepy at night, wake before the alarm, and feel wrecked after a long flight.",
    view: "medial", hide: "R", glass: 0.6, color: "#ffd23f",
    steps: [
      { t: "<b>A clock made of genes.</b> In each cell of the suprachiasmatic nucleus, a handful of genes switch on, their proteins build up through the day, and those proteins then switch the genes off again. One round takes about a day, with no input at all.", on: ["scn"], paths: [] },
      { t: "<b>It runs slow.</b> On its own the human clock takes a little over 24 hours: about 24.2 on average, a bit shorter or longer from person to person. Left alone it would drift later each day. That personal setting is part of why some people are larks and others owls.", on: ["scn", "hypothalamus"], paths: [] },
      { t: "<b>Light sets it right.</b> Special cells in the retina measure plain brightness, especially blue light, and wire straight to the clock. Morning light pulls the clock earlier, evening light pushes it later. Daily sunlight keeps it locked to the Earth's 24 hours.", on: ["retina", "chiasm", "scn"], paths: [["eyeL", "chiasm", "scn:L"], ["eyeR", "chiasm", "scn:R"]], view: "frontLeft", hide: null, glass: 0.84 },
      { t: "<b>The clock runs the day.</b> Through the rest of the hypothalamus it schedules the body: cortisol peaks around waking, body temperature is lowest about two hours before, alertness peaks in the late morning and again in the early evening.", on: ["scn", "hypothalamus", "pituitary"], paths: [["scn:L", "hypothalamus", "pituitary"]] },
      { t: "<b>The night signal.</b> When the clock says evening and it is dark, a surprisingly long route (down to the spinal cord, out to a nerve knot in the neck, and back up) tells the pineal gland to release melatonin. Bright light at night shuts it off within minutes.", on: ["scn", "hypothalamus", "spinal", "pineal"], paths: [["scn:L", "hypothalamus", "midbrain", "pons", "medulla", "spinal:M", "neck", [12, -36, -40], "pineal"]] },
      { t: "<b>Jet lag.</b> Fly six time zones and the light changes at once, but the clock can only shift about an hour a day, and the clocks in your liver and gut follow even more slowly. For days your organs disagree about what time it is. Shift work does the same thing permanently.", on: ["scn", "pineal", "hypothalamus"], paths: [] },
    ],
  },
  {
    id: "sleep", title: "Falling asleep, and dreaming", time: "a cycle of about 90 minutes",
    intro: "Sleep is not the brain switching off. It is a different, actively produced state.",
    view: "medial", hide: "R", glass: 0.6, color: "#a5b4ff",
    steps: [
      { t: "<b>Awake.</b> Small groups of neurons in the brainstem, hypothalamus and basal forebrain constantly shower the thalamus and cortex with wake-up chemicals: noradrenaline, serotonin, histamine, acetylcholine, orexin. This is the ascending arousal system.", on: ["reticular", "lc", "raphe", "hypothalamus", "thalamus", "basalforebrain"], paths: [["pons", "midbrain", "thalamus:L", "prefrontal:L"], ["pons", "midbrain", "thalamus:L", "parietal:L"], ["midbrain", "hypothalamus", "basalforebrain:L", "prefrontal:L"]] },
      { t: "<b>Pressure builds.</b> Every waking hour, the by-product adenosine accumulates in the brain and makes you sleepier. Sleep clears it. Caffeine works by blocking the receptors that detect adenosine: the tiredness is still there, you just cannot feel it.", on: ["basalforebrain", "hypothalamus"], paths: [] },
      { t: "<b>The switch flips.</b> When sleep pressure is high and the body clock says night, a small sleep-promoting group in the front of the hypothalamus silences the arousal centres. They in turn stop inhibiting it, so the change is quick and stable, like a light switch.", on: ["hypothalamus", "reticular", "lc", "raphe"], paths: [["hypothalamus", "midbrain", "pons"]] },
      { t: "<b>Deep sleep.</b> The thalamus stops passing the senses on. Across the cortex, millions of neurons fall silent and fire together about once a second: slow waves. Memories are replayed, synapses are trimmed back, growth hormone is released.", on: ["thalamus", "hippocampus", "prefrontal", "parietal"], paths: [["hippocampus:L", "thalamus:L", "prefrontal:L"]] },
      { t: "<b>Dream sleep (REM).</b> About 90 minutes in, the pons switches the cortex back on from the inside. Brain activity looks almost awake, the eyes dart about, and dreams are vivid. The same pons circuits paralyse the body's muscles, so you lie still.", on: ["pons", "thalamus", "visual", "amygdala", "medulla", "spinal"], paths: [["pons", "thalamus:L", "visual:L"], ["pons", "medulla", "spinal:M", "cordEnd"]] },
      { t: "<b>Why dreams are strange.</b> In REM the visual and emotional areas are highly active while the prefrontal cortex, which checks logic, stays quiet, and noradrenaline is absent. A night holds four or five cycles, with deep sleep mostly early and dreams mostly toward morning.", on: ["visual", "amygdala", "prefrontal"], paths: [] },
    ],
  },
  {
    id: "reward", title: "Wanting, liking, habit", time: "dopamine bursts last a fifth of a second",
    intro: "How the brain learns what is worth doing, and how that learning can be hijacked.",
    view: "frontLeft", glass: 0.86, color: "#ffb347",
    steps: [
      { t: "<b>Better than expected.</b> You try a new bakery and the croissant is unexpectedly superb. Dopamine neurons in the ventral tegmental area fire a short burst. The signal means: this went better than predicted, remember what led here.", on: ["vta", "accumbens", "prefrontal"], paths: [["vta:L", "accumbens:L"], ["vta:L", "accumbens:L", "prefrontal:L"]] },
      { t: "<b>Wanting is not liking.</b> The pleasure itself comes from small 'hot spots' that use the body's own opioids. Dopamine creates the pull toward it. The two can come apart: in addiction the wanting grows while the liking shrinks.", on: ["accumbens", "orbitofrontal", "insula"], paths: [["accumbens:L", "orbitofrontal:L"]] },
      { t: "<b>The signal moves to the cue.</b> After a few visits the croissant no longer triggers a burst: it is expected. Now the dopamine fires when you see the bakery sign. And if the shop is unexpectedly closed, dopamine dips below normal: disappointment, as a teaching signal.", on: ["vta", "amygdala", "hippocampus", "accumbens"], paths: [["hippocampus:L", "accumbens:L"], ["amygdala:L", "accumbens:L"], ["vta:L", "accumbens:L"]] },
      { t: "<b>From choice to habit.</b> Repeat it enough and control shifts from the nucleus accumbens to the upper striatum, fed by dopamine from the substantia nigra. Your feet turn toward the bakery without any decision being made.", on: ["sn", "striatum", "pallidum", "thalamus", "premotor"], paths: [["sn:L", "striatum:L"], ["premotor:L", "striatum:L", "pallidum:L", "thalamus:L", "premotor:L"]] },
      { t: "<b>The brake.</b> The prefrontal cortex can overrule the pull: 'not today'. It is weaker when you are tired, stressed or young. Addictive drugs force dopamine far above any natural reward, so the 'better than expected' signal never fades, and the habit system is trained harder than anything else in life.", on: ["prefrontal", "orbitofrontal", "striatum", "accumbens"], paths: [["prefrontal:L", "striatum:L"], ["orbitofrontal:L", "accumbens:L"]] },
    ],
  },
];

// ───────────── messenger chemicals
export const TRANSMITTERS = [
  { name: "Glutamate", role: "The main 'go' signal. Used at most of the brain's synapses to excite the next neuron; essential for learning.", note: "Too much of it, as after a stroke, excites neurons to death.", on: [] },
  { name: "GABA", role: "The main 'stop' signal. About one neuron in five uses it to quieten its neighbours and keep activity from running away.", note: "Alcohol, sleeping pills and anti-anxiety drugs strengthen it. Too little inhibition and you get a seizure.", on: [] },
  { name: "Dopamine", role: "'Better than expected, do that again', and the release of movement.", note: "Lost in Parkinson's; raised by every addictive drug; blocked by antipsychotic drugs.", on: ["vta", "sn", "accumbens", "striatum"], view: "frontLeft" },
  { name: "Serotonin", role: "Adjusts mood, patience, appetite, sleep and pain.", note: "Most antidepressants raise it; psychedelics such as LSD and psilocybin mimic it at one receptor type.", on: ["raphe"], view: "medial", hide: "R" },
  { name: "Noradrenaline", role: "Alertness. 'Something important is happening, pay attention now.'", note: "The brain's version of adrenaline.", on: ["lc"], view: "back" },
  { name: "Acetylcholine", role: "Focus and learning in the cortex. Also the signal every nerve uses to make a muscle contract.", note: "Nicotine mimics it. Botox and curare block it at the muscle.", on: ["basalforebrain"], view: "frontLeft" },
  { name: "Orexin", role: "Holds you steadily awake.", note: "Missing in narcolepsy. A newer class of sleeping pills blocks it.", on: ["hypothalamus"], view: "medial", hide: "R" },
  { name: "Endorphins", role: "The body's own opioids: turn pain down and take part in pleasure.", note: "Morphine and heroin act on the same receptors.", on: ["midbrain"], view: "medial", hide: "R" },
  { name: "Melatonin", role: "A hormone, not a transmitter: tells the whole body it is night.", note: "Released by the pineal gland in darkness.", on: ["pineal", "scn"], view: "medial", hide: "R" },
];
