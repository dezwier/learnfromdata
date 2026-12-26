# UI widgets

Small widgets more than one app had copied: the Flutter package [`lfd_ui`](flutter/). Each is generic; the app gives its own look through parameters or its theme.

| Widget | What | Apps |
| --- | --- | --- |
| `DraggableSheetWrapper` | A bottom sheet's content in a `DraggableScrollableSheet`: drag down from anywhere while the content is at the top, it snaps open or closed and closes the route at `minChildSize`. `snapSizes` for a half-open stop, `expand: true` to fill the modal (height known on the first frame). | Talivo, Mesozoica, Cycle Travels |
| `PulsePlaceholder` | A full-size pulsing stand-in for content still loading; never a spinner. `.image` and `.map` take their colours from a `PulseTheme` in the app's theme (one for light, one for dark); without one, the colour scheme's surface containers. | Mesozoica, Encyclopia, Cycle Travels |
| `TurnableCard` | A two-faced card that turns around its vertical axis: tap a half to turn that way, drag to turn with the finger, springs to a face. `decoration` (colour and shadow by angle) and `faceOverlay` (e.g. a moving gloss) give it the app's look; `initialBackFaceVisible`, `interactionEnabled`, `onBackFaceVisibleChanged`, `dismissKeyboardOnInteraction` for exercises. It has `thickness` (3.5 px; 0 is flat): an edge shows along the side while it turns. `onTap` gives a tap to the app (a drag still turns it); `sharesDrag` lets one drag turn every such card the finger passes over (a grid of small cards). | Talivo, Encyclopia |
| `CardSlab` | The turned body of such a card at an angle: the face, the edge and the shadow, lit by one light (up right, in front): a faint sheen at rest, a gloss that slides across while it turns, a face that dims away from the light, a lit edge with a bevel and a glint. `TurnableCard` draws with it; an app's own turning card can too, so every card has the same depth and shine. Apps add no moving glare of their own: two lights fight. `shine` 0 turns the light off. | Talivo, Encyclopia, Mesozoica |
| `TurningCardLift`, `AboveTurningCards` | A turning card in a scroll view is drawn in front of the cards above and below it, and behind what is outside the scroll view (top and bottom bars, a sheet's header) and floating buttons. While `lifted` (mid-turn), `TurningCardLift` paints its child on the route's overlay at its own place, clipped to its scroll view; its place keeps its size and the child its state, and it ignores pointers there so taps and drags reach the card's own gesture detector. Outside a scroll view it stays in place. Floating buttons over the list wrap themselves in `AboveTurningCards`: they lift after the card and stay on top. `TurnableCard` lifts itself; an app's own turning card wraps its `CardSlab`. | Talivo |

## In an app

```yaml
  # Shared widgets; see learnfromdata/shared/ui/SPEC.md.
  lfd_ui:
    git:
      url: https://github.com/dezwier/learnfromdata.git
      path: shared/ui/flutter
```

```dart
import 'package:lfd_ui/lfd_ui.dart';

ThemeData(extensions: const [PulseTheme(color: ..., highlight: ..., mapColor: ..., mapHighlight: ...)]);
```

## Not here

- Mesozoica's dino card (`TurnableYAxisCard` in the app) turns the same way but is the game's own card: card aspect ratio, auto-flip, long-press actions, a back face mounted only once needed. It draws its body with `CardSlab`.
- Token storage: Talivo and Mesozoica keep the token in shared preferences, Encyclopia in the keychain, under different keys; sharing it would sign users out for little code.
