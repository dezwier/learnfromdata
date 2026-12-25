import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/physics.dart';
import 'package:flutter/services.dart';

import 'card_slab.dart';
import 'turning_card_lift.dart';

/// A card with two faces that turns around its vertical axis.
///
/// Tap the left or right half to turn it that way (or, with [onTap], a tap is
/// the app's and only a drag turns it); a horizontal drag turns it with the
/// finger and springs to the nearest face. The app gives the faces
/// and, when it wants its own look, [decoration] and [faceOverlay]. While it
/// turns in a scroll view it is drawn in front of the cards beside it
/// ([TurningCardLift]).
class TurnableCard extends StatefulWidget {
  const TurnableCard({
    super.key,
    required this.front,
    required this.back,
    this.borderRadius = 16,
    this.outerPadding = const EdgeInsets.symmetric(vertical: 8.0),
    this.resetIdentity,
    this.fixedFaceHeight,
    this.dismissKeyboardOnInteraction = false,
    this.prelayoutFacesForHeight = true,
    this.onBackFaceVisibleChanged,
    this.initialBackFaceVisible = false,
    this.interactionEnabled = true,
    this.liftWhileTurning = true,
    this.decoration,
    this.faceOverlay,
    this.thickness = CardSlab.defaultThickness,
    this.edgeColor,
    this.onTap,
  });

  /// When given, a tap calls this instead of turning the card (a small card
  /// that opens on a tap); a horizontal drag still turns it.
  final VoidCallback? onTap;

  final Widget front;
  final Widget back;
  final double borderRadius;
  final EdgeInsets outerPadding;

  /// When this value changes, the flip angle resets (e.g. pack id).
  final Object? resetIdentity;

  /// When set, both faces use this tight height; skips dynamic height equalization.
  final double? fixedFaceHeight;

  /// Hide the keyboard when the back comes into view (a typed answer on the
  /// front, checked on the back).
  final bool dismissKeyboardOnInteraction;

  /// Lay out both faces (invisibly) so the card is as tall as the taller one.
  /// When false and no [fixedFaceHeight] is given, the visible face sets it.
  final bool prelayoutFacesForHeight;

  /// Called after a frame whenever the back comes into or leaves view.
  final ValueChanged<bool>? onBackFaceVisibleChanged;

  /// Start showing the back face (π radians) instead of the front.
  final bool initialBackFaceVisible;

  /// When false, tap/drag flips are ignored (child interactions still work).
  final bool interactionEnabled;

  /// Mid-turn the card is drawn in front of the cards beside it ([TurningCardLift]), and so in
  /// front of anything else on the route. False keeps it in its place: for a small card that a
  /// screen may open over while it still turns.
  final bool liftWhileTurning;

  /// The card's box at [angle] (radians, -π..π, 0 = front): colour, border,
  /// a shadow that deepens as it turns. Its corners should match
  /// [borderRadius]. Default: the surface container with a soft shadow.
  final BoxDecoration Function(BuildContext context, double angle)? decoration;

  /// Drawn over each face (e.g. a moving gloss), filling it; [rotation] is the
  /// unbounded turn in radians, for effects that move with every turn.
  final Widget Function(BuildContext context, double rotation)? faceOverlay;

  /// The card's depth: an edge of this width shows along the side while it
  /// turns. 0 draws a flat card.
  final double thickness;

  /// The edge's colour; defaults to the [decoration]'s colour, shaded.
  final Color? edgeColor;

  @override
  State<TurnableCard> createState() => _TurnableCardState();
}

class _TurnableCardState extends State<TurnableCard>
    with SingleTickerProviderStateMixin {
  late final AnimationController _flipController;
  double _cardWidth = 1;
  double _lastTapTargetAngle = 0;
  bool _reportedPhysicalBackFaceVisible = false;

  static const double _halfTurnRadians = math.pi;
  static const double _fullTurnRadians = 2 * math.pi;
  static const double _swipeSensitivity = 2;
  static const SpringDescription _flipSpring = SpringDescription(
    mass: 1.5,
    stiffness: 100,
    damping: 12,
  );

  double get _rotationAngle => _flipController.value;

  void _tearDownKeyboardConnection() {
    if (!mounted) return;
    FocusManager.instance.primaryFocus?.unfocus();
    SystemChannels.textInput.invokeMethod('TextInput.hide');
  }

  void _reportPhysicalBackFaceVisibleEdges() {
    final angle = _normalizedSignedAngle(_rotationAngle);
    final normalized = _normalizedAngle(angle);
    final visibleNow =
        normalized > (math.pi / 2) && normalized < (3 * math.pi / 2);
    if (visibleNow == _reportedPhysicalBackFaceVisible) return;
    final wasVisible = _reportedPhysicalBackFaceVisible;
    _reportedPhysicalBackFaceVisible = visibleNow;

    if (widget.dismissKeyboardOnInteraction && visibleNow && !wasVisible) {
      _tearDownKeyboardConnection();
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted) return;
        SystemChannels.textInput.invokeMethod('TextInput.hide');
      });
    }

    final cb = widget.onBackFaceVisibleChanged;
    if (cb != null) {
      final arg = visibleNow;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted) return;
        cb(arg);
      });
    }
  }

  double get _restAngle => widget.initialBackFaceVisible ? _halfTurnRadians : 0;

  @override
  void initState() {
    super.initState();
    _flipController = AnimationController.unbounded(
      vsync: this,
      value: _restAngle,
      duration: const Duration(milliseconds: 260),
    )..addListener(() {
        if (!mounted) return;
        _reportPhysicalBackFaceVisibleEdges();
        setState(() {});
      });
    _lastTapTargetAngle = _restAngle;
    _reportedPhysicalBackFaceVisible = widget.initialBackFaceVisible;
  }

  @override
  void didUpdateWidget(covariant TurnableCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.resetIdentity != oldWidget.resetIdentity ||
        widget.initialBackFaceVisible != oldWidget.initialBackFaceVisible) {
      _flipController.value = _restAngle;
      _lastTapTargetAngle = _restAngle;
      _reportedPhysicalBackFaceVisible = widget.initialBackFaceVisible;
      final cb = widget.onBackFaceVisibleChanged;
      if (cb != null) {
        final arg = widget.initialBackFaceVisible;
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (!mounted) return;
          cb(arg);
        });
      }
    }
  }

  @override
  void dispose() {
    _flipController.dispose();
    super.dispose();
  }

  void _springSnapTo(double targetAngle, {double initialAngularVelocity = 0}) {
    final simulation = SpringSimulation(
      _flipSpring,
      _rotationAngle,
      targetAngle,
      initialAngularVelocity,
    );
    _flipController.animateWith(simulation);
  }

  void _onHorizontalDragStart(DragStartDetails details) {
    if (!widget.interactionEnabled) return;
    _flipController.stop();
    _lastTapTargetAngle =
        (_rotationAngle / _halfTurnRadians).roundToDouble() * _halfTurnRadians;
  }

  void _onHorizontalDragUpdate(DragUpdateDetails details) {
    if (!widget.interactionEnabled) return;
    final width = _cardWidth <= 0 ? 1 : _cardWidth;
    final dx = details.primaryDelta ?? 0;
    if (dx == 0) return;
    final deltaAngle = -((dx / width) * _swipeSensitivity) * _halfTurnRadians;
    _flipController.value = _rotationAngle + deltaAngle;
  }

  void _onHorizontalDragEnd(DragEndDetails details) {
    if (!widget.interactionEnabled) return;
    final width = _cardWidth <= 0 ? 1 : _cardWidth;
    final vx = details.velocity.pixelsPerSecond.dx;
    final flingAngleOffset = vx.abs() > 700 ? (-(vx / width) * 0.18) : 0.0;
    final projected = _rotationAngle + flingAngleOffset;
    final target =
        (projected / _halfTurnRadians).roundToDouble() * _halfTurnRadians;
    _lastTapTargetAngle = target;
    const flingScale = 0.52;
    final initialAngularVelocity =
        -((vx / width) * _swipeSensitivity) * _halfTurnRadians * flingScale;
    _springSnapTo(target, initialAngularVelocity: initialAngularVelocity);
  }

  void _onHorizontalDragCancel() {
    if (!widget.interactionEnabled) return;
    final target =
        (_rotationAngle / _halfTurnRadians).roundToDouble() * _halfTurnRadians;
    _lastTapTargetAngle = target;
    _springSnapTo(target);
  }

  double _normalizedAngle(double angle) {
    final normalized = angle % _fullTurnRadians;
    return normalized < 0 ? normalized + _fullTurnRadians : normalized;
  }

  double _normalizedSignedAngle(double angle) {
    final normalized = _normalizedAngle(angle);
    if (normalized > math.pi) return normalized - _fullTurnRadians;
    return normalized;
  }

  void _flipByOneFace({required bool turnLeft}) {
    if (!widget.interactionEnabled) return;
    final baseAngle =
        _flipController.isAnimating ? _lastTapTargetAngle : _rotationAngle;
    final snappedBase =
        (baseAngle / _halfTurnRadians).roundToDouble() * _halfTurnRadians;
    final target = turnLeft
        ? (snappedBase + _halfTurnRadians)
        : (snappedBase - _halfTurnRadians);
    _lastTapTargetAngle = target;
    _springSnapTo(target);
  }

  BoxDecoration _defaultDecoration(BuildContext context, double angle) {
    final dark = Theme.of(context).brightness == Brightness.dark;
    return BoxDecoration(
      color: Theme.of(context).colorScheme.surfaceContainerHigh,
      borderRadius: BorderRadius.circular(widget.borderRadius),
      border:
          dark ? Border.all(color: Colors.white.withValues(alpha: 0.07)) : null,
      boxShadow: _cardShadow(angle),
    );
  }

  List<BoxShadow> _cardShadow(double angle) {
    final depth = 0.35 + 0.35 * math.sin(angle).abs().clamp(0.0, 1.0);
    final dark = Theme.of(context).brightness == Brightness.dark;
    final base = dark ? 0.38 : 0.12;
    return [
      BoxShadow(
        color: Colors.black.withValues(alpha: base + 0.12 * depth),
        blurRadius: (dark ? 16 : 12) + 8 * depth,
        offset: Offset(0, 4 + 4 * depth),
      ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final r = widget.borderRadius;
    final cardContent = LayoutBuilder(
      builder: (context, constraints) {
        if (constraints.maxWidth.isFinite && constraints.maxWidth > 0) {
          _cardWidth = constraints.maxWidth;
        }
        final measurementWidth =
            constraints.maxWidth.isFinite && constraints.maxWidth > 0
                ? constraints.maxWidth
                : _cardWidth;
        final fixedH = widget.fixedFaceHeight;
        final angle = _normalizedSignedAngle(_rotationAngle);
        final normalizedAngle = _normalizedAngle(angle);
        final sideTilt = 0.01 * math.sin(angle);
        final isBackVisible = normalizedAngle > (math.pi / 2) &&
            normalizedAngle < (3 * math.pi / 2);

        Widget withOverlay(Widget face) {
          final overlay = widget.faceOverlay;
          if (overlay == null) return face;
          return Stack(
            fit: StackFit.expand,
            children: [face, overlay(context, _rotationAngle)],
          );
        }

        Widget faceLayer() {
          return isBackVisible
              ? Transform(
                  alignment: Alignment.center,
                  transform: Matrix4.identity()..rotateY(math.pi),
                  transformHitTests: false,
                  child: withOverlay(widget.back),
                )
              : withOverlay(widget.front);
        }

        // Mid-turn it is drawn in front of the cards beside it.
        return TurningCardLift(
          lifted: widget.liftWhileTurning &&
              (_flipController.isAnimating || sideTilt.abs() > 1e-4),
          child: CardSlab(
            angle: angle,
            tilt: sideTilt,
            thickness: widget.thickness,
            edgeColor: widget.edgeColor,
            borderRadius: r,
            decoration:
                (widget.decoration ?? _defaultDecoration)(context, angle),
            child: fixedH != null && fixedH > 0 && measurementWidth > 0
                ? SizedBox(
                    width: measurementWidth,
                    height: fixedH,
                    child: faceLayer(),
                  )
                : !widget.prelayoutFacesForHeight
                    // Intrinsic height from the visible face (ListView-safe).
                    ? faceLayer()
                    : Stack(
                        alignment: Alignment.topCenter,
                        children: [
                          ExcludeSemantics(
                            child: IgnorePointer(
                              child: Opacity(opacity: 0, child: widget.front),
                            ),
                          ),
                          ExcludeSemantics(
                            child: IgnorePointer(
                              child: Opacity(opacity: 0, child: widget.back),
                            ),
                          ),
                          Positioned.fill(child: faceLayer()),
                        ],
                      ),
          ),
        );
      },
    );

    // Always keep the same widget tree shape so enabling interaction after
    // reveal does not remount faces (which would reshuffle MC choices).
    return Padding(
      padding: widget.outerPadding,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: widget.onTap,
        onTapUp: widget.interactionEnabled && widget.onTap == null
            ? (details) {
                final tapX = details.localPosition.dx;
                final isLeftHalf = tapX <= (_cardWidth / 2);
                _flipByOneFace(turnLeft: isLeftHalf);
              }
            : null,
        onHorizontalDragStart:
            widget.interactionEnabled ? _onHorizontalDragStart : null,
        onHorizontalDragUpdate:
            widget.interactionEnabled ? _onHorizontalDragUpdate : null,
        onHorizontalDragEnd:
            widget.interactionEnabled ? _onHorizontalDragEnd : null,
        onHorizontalDragCancel:
            widget.interactionEnabled ? _onHorizontalDragCancel : null,
        child: cardContent,
      ),
    );
  }
}
