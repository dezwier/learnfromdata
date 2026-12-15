# Sounds

The sounds an app plays when it checks an answer: the Flutter package [`lfd_sounds`](flutter/). One gentle sound for right and one for wrong (`assets/sounds/correct.wav`, `incorrect.wav`, half a second each), with a light haptic, so every app's quizzes sound alike.

| What | Apps |
| --- | --- |
| `AnswerSounds.play(correct: bool)`: the right or the wrong sound, cutting off one still playing. Never throws. | Encyclopia (learn cards), Talivo (card lessons, grammar quizzes) |

## When to play

Once, when the app checks what the learner answered: a choice tapped, a typed answer submitted, a pair matched, words put in order. Not when they skip, reveal the answer or rate themselves (Talivo's swipe cards): those are not answers. Several steps in one question (pairs, words) sound at each step: a wrong one at once, the right one when the question is solved.

## Audio

- The media stream, so the volume buttons set it; it plays with the silent switch on (iOS category `playback`).
- It mixes with other audio. iOS ducks other apps for the moment (`mixWithOthers`, `duckOthers`; this sets the app's one audio session). Android takes no audio focus: an app clip that starts right after it (Talivo's word pronunciation) would otherwise pause it.
- One `AudioPlayer`, made on the first play; after an error the next play makes it again.

## In an app

```yaml
  # Answer sounds; see learnfromdata/shared/sounds/SPEC.md.
  lfd_sounds:
    git:
      url: https://github.com/dezwier/learnfromdata.git
      path: shared/sounds/flutter
```

```dart
import 'package:lfd_sounds/lfd_sounds.dart';

unawaited(AnswerSounds.play(correct: isCorrect));
```

The sounds come with the package; the app declares no assets. In widget tests set `AnswerSounds.debugOnPlay` to see what played (without it, `play` logs the missing plugin and goes on).
