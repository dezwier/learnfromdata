import 'package:flutter/rendering.dart';
import 'package:flutter/scheduler.dart';
import 'package:flutter/widgets.dart';

/// How many cards are lifted right now; [AboveTurningCards] follows it.
final ValueNotifier<int> _liftedCardCount = ValueNotifier<int>(0);

/// A turning card in a scroll view is drawn in front of the cards above and
/// below it, and stays behind what is outside the scroll view (the top and
/// bottom bars, a drawer's header) and behind floating buttons.
///
/// While [lifted], [child] leaves its place and is painted on the route's
/// [Overlay] at the same spot, clipped to its scroll view; its place keeps
/// its size. It ignores pointers there, so taps and drags still reach the
/// widgets around its place (the card's own gesture detector). [child] keeps
/// its state when it moves. Outside a scroll view it stays in place.
///
/// Floating buttons wrap themselves in [AboveTurningCards] to stay on top.
/// Under a hidden [Visibility] (a tab of an [IndexedStack] not shown) nothing
/// is lifted.
class TurningCardLift extends StatefulWidget {
  const TurningCardLift({
    super.key,
    required this.lifted,
    required this.child,
  });

  final bool lifted;
  final Widget child;

  @override
  State<TurningCardLift> createState() => _TurningCardLiftState();
}

class _TurningCardLiftState extends State<TurningCardLift> {
  final OverlayPortalController _portal =
      OverlayPortalController(debugLabel: 'TurningCardLift');
  final GlobalKey _childKey = GlobalKey(debugLabel: 'TurningCardLift.child');
  bool _isLifted = false;
  bool _syncScheduled = false;
  Size? _size;

  @override
  void initState() {
    super.initState();
    if (widget.lifted) _scheduleSync();
  }

  @override
  void didUpdateWidget(covariant TurningCardLift oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.lifted != _isLifted) _scheduleSync();
  }

  // The overlay can only be shown or hidden outside of build.
  void _scheduleSync() {
    if (_syncScheduled) return;
    _syncScheduled = true;
    SchedulerBinding.instance.addPostFrameCallback((_) {
      _syncScheduled = false;
      if (!mounted) return;
      final lift =
          widget.lifted && _size != null && Scrollable.maybeOf(context) != null;
      if (lift == _isLifted) return;
      setState(() => _isLifted = lift);
      if (lift) {
        _portal.show();
        _liftedCardCount.value++;
      } else {
        _portal.hide();
        _liftedCardCount.value--;
      }
    });
  }

  @override
  void dispose() {
    if (_isLifted) {
      // Listeners show and hide overlays, which they cannot do mid-frame.
      SchedulerBinding.instance.addPostFrameCallback((_) {
        _liftedCardCount.value--;
      });
    }
    super.dispose();
  }

  void _onSize(Size size) {
    if (size == _size) return;
    final wasUnknown = _size == null;
    _size = size;
    if (_isLifted) {
      // The lifted card changed size: let its place follow next frame.
      SchedulerBinding.instance.addPostFrameCallback((_) {
        if (mounted) setState(() {});
      });
    } else if (wasUnknown && widget.lifted) {
      _scheduleSync();
    }
  }

  @override
  Widget build(BuildContext context) {
    final child = _LayoutReporter(
      onLayout: (_, size) => _onSize(size),
      child: KeyedSubtree(key: _childKey, child: widget.child),
    );
    return _Lift(
      controller: _portal,
      lifted: _isLifted && Visibility.of(context),
      size: _size,
      ignorePointer: true,
      clipToScrollView: true,
      child: child,
    );
  }
}

/// Keeps floating buttons on top of turning cards ([TurningCardLift]).
///
/// While a card is lifted, [child] is lifted too, after the card, so it stays
/// in front of it and keeps taking taps.
class AboveTurningCards extends StatefulWidget {
  const AboveTurningCards({super.key, required this.child});

  final Widget child;

  @override
  State<AboveTurningCards> createState() => _AboveTurningCardsState();
}

class _AboveTurningCardsState extends State<AboveTurningCards> {
  final OverlayPortalController _portal =
      OverlayPortalController(debugLabel: 'AboveTurningCards');
  final GlobalKey _childKey = GlobalKey(debugLabel: 'AboveTurningCards.child');
  bool _isLifted = false;
  int _lastCount = 0;
  Size? _size;

  @override
  void initState() {
    super.initState();
    _liftedCardCount.addListener(_onLiftedCardCount);
    if (_liftedCardCount.value > 0) {
      SchedulerBinding.instance.addPostFrameCallback((_) {
        if (mounted) _onLiftedCardCount();
      });
    }
  }

  @override
  void dispose() {
    _liftedCardCount.removeListener(_onLiftedCardCount);
    super.dispose();
  }

  void _onLiftedCardCount() {
    final count = _liftedCardCount.value;
    final cardLiftedNow = count > _lastCount;
    _lastCount = count;
    if (count > 0 && _size != null) {
      // show() again brings it on top of the card that was just lifted.
      if (!_isLifted || cardLiftedNow) _portal.show();
      if (!_isLifted) setState(() => _isLifted = true);
    } else if (_isLifted) {
      _portal.hide();
      setState(() => _isLifted = false);
    }
  }

  void _onSize(Size size) {
    if (size == _size) return;
    _size = size;
    if (_isLifted) {
      SchedulerBinding.instance.addPostFrameCallback((_) {
        if (mounted) setState(() {});
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return _Lift(
      controller: _portal,
      // A hidden tab's buttons (IndexedStack) stay hidden, whoever's card turns.
      lifted: _isLifted && Visibility.of(context),
      size: _size,
      ignorePointer: false,
      clipToScrollView: false,
      child: _LayoutReporter(
        onLayout: (_, size) => _onSize(size),
        child: KeyedSubtree(key: _childKey, child: widget.child),
      ),
    );
  }
}

/// [child] in place, or, while [lifted], on the overlay over a [size] box
/// that holds its place. On the overlay [child] gets the constraints its
/// place gets, so it lays out the same. With [clipToScrollView] it is clipped
/// to the nearest [Scrollable], as it was in place.
class _Lift extends StatefulWidget {
  const _Lift({
    required this.controller,
    required this.lifted,
    required this.size,
    required this.ignorePointer,
    required this.clipToScrollView,
    required this.child,
  });

  final OverlayPortalController controller;
  final bool lifted;
  final Size? size;
  final bool ignorePointer;
  final bool clipToScrollView;
  final Widget child;

  @override
  State<_Lift> createState() => _LiftState();
}

class _LiftState extends State<_Lift> {
  BoxConstraints? _slotConstraints;

  /// The nearest scroll view's box, in the overlay's coordinates.
  Rect? _scrollViewRect() {
    final scroll = Scrollable.maybeOf(context)?.context.findRenderObject();
    final overlay = Overlay.maybeOf(context)?.context.findRenderObject();
    if (scroll is! RenderBox || overlay == null || !scroll.hasSize) {
      return null;
    }
    return MatrixUtils.transformRect(
      scroll.getTransformTo(overlay),
      Offset.zero & scroll.size,
    );
  }

  @override
  Widget build(BuildContext context) {
    return OverlayPortal.overlayChildLayoutBuilder(
      controller: widget.controller,
      // Built during layout, after the place below was laid out.
      overlayChildBuilder: (context, info) {
        if (!widget.lifted) return const SizedBox.shrink();
        final lifted = Positioned(
          left: 0,
          top: 0,
          child: Transform(
            transform: info.childPaintTransform,
            child: ConstrainedBox(
              constraints: _slotConstraints ??
                  BoxConstraints.tightFor(width: info.childSize.width),
              child: IgnorePointer(
                ignoring: widget.ignorePointer,
                child: widget.child,
              ),
            ),
          ),
        );
        final clip = widget.clipToScrollView ? _scrollViewRect() : null;
        if (clip == null) return lifted;
        return Positioned.fill(
          child: ClipRect(
            clipper: _RectClipper(clip),
            child: Stack(children: [lifted]),
          ),
        );
      },
      child: _LayoutReporter(
        onLayout: (constraints, _) => _slotConstraints = constraints,
        child:
            widget.lifted ? SizedBox.fromSize(size: widget.size) : widget.child,
      ),
    );
  }
}

class _RectClipper extends CustomClipper<Rect> {
  const _RectClipper(this.rect);

  final Rect rect;

  @override
  Rect getClip(Size size) => rect;

  @override
  bool shouldReclip(_RectClipper oldClipper) => oldClipper.rect != rect;
}

typedef _OnLayout = void Function(BoxConstraints constraints, Size size);

/// Reports [child]'s constraints and size after each layout.
class _LayoutReporter extends SingleChildRenderObjectWidget {
  const _LayoutReporter({required this.onLayout, required super.child});

  final _OnLayout onLayout;

  @override
  RenderObject createRenderObject(BuildContext context) =>
      _RenderLayoutReporter(onLayout);

  @override
  void updateRenderObject(
    BuildContext context,
    _RenderLayoutReporter renderObject,
  ) {
    renderObject.onLayout = onLayout;
  }
}

class _RenderLayoutReporter extends RenderProxyBox {
  _RenderLayoutReporter(this.onLayout);

  _OnLayout onLayout;

  @override
  void performLayout() {
    super.performLayout();
    onLayout(constraints, size);
  }
}
