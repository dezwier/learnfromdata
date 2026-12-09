import 'dart:math' as math;

import 'package:flutter/material.dart';

/// The body of a card turned [angle] radians around its vertical axis, with
/// [thickness]: an edge shows along the side while it turns.
///
/// The face the viewer sees ([child], inside [decoration], clipped to
/// [borderRadius]) sits where a flat card would at rest, so a card lying still
/// looks and lays out exactly as before. Behind it, thin copies of the card's
/// outline in [edgeColor] make the edge; the farthest one carries the
/// decoration's shadow, so the shadow never darkens the edge.
/// A [thickness] of 0 draws the flat card.
class CardSlab extends StatelessWidget {
  const CardSlab({
    super.key,
    required this.angle,
    required this.decoration,
    required this.borderRadius,
    required this.child,
    this.thickness = defaultThickness,
    this.tilt,
    this.scale = 1,
    this.edgeColor,
    this.transformHitTests = false,
  });

  /// The edge's default width, in logical pixels.
  static const double defaultThickness = 6;

  /// The perspective used for every turned card.
  static const double perspective = 0.0017;

  /// Radians, any value; 0 shows the front, π the back.
  final double angle;
  final BoxDecoration decoration;
  final double borderRadius;
  final Widget child;
  final double thickness;

  /// A small turn in the card's plane; defaults to one that follows [angle].
  final double? tilt;
  final double scale;

  /// The edge's colour; defaults to the decoration's colour, shaded.
  final Color? edgeColor;
  final bool transformHitTests;

  /// Whether the back half faces the viewer at [angle].
  static bool backVisible(double angle) {
    final n = angle % (2 * math.pi);
    final a = n < 0 ? n + 2 * math.pi : n;
    return a > math.pi / 2 && a < 3 * math.pi / 2;
  }

  Matrix4 _matrix(double z) {
    final t = thickness > 0 ? thickness : 0.0;
    return Matrix4.identity()
      ..setEntry(3, 2, perspective)
      // Brings the visible face, at z = ∓t/2, back to the flat card's plane.
      // ignore: deprecated_member_use
      ..translate(0.0, 0.0, t / 2)
      ..rotateY(angle)
      ..rotateZ(tilt ?? 0.01 * math.sin(angle))
      // ignore: deprecated_member_use
      ..scale(scale, scale, 1.0)
      // ignore: deprecated_member_use
      ..translate(0.0, 0.0, z);
  }

  Color _edgeBase(BuildContext context) {
    return edgeColor ??
        decoration.color ??
        decoration.gradient?.colors.first ??
        Theme.of(context).colorScheme.surfaceContainerHigh;
  }

  @override
  Widget build(BuildContext context) {
    final radius =
        decoration.borderRadius ?? BorderRadius.circular(borderRadius);
    final face = DecoratedBox(
      decoration: thickness > 0
          ? BoxDecoration(
              color: decoration.color,
              image: decoration.image,
              border: decoration.border,
              borderRadius: decoration.borderRadius,
              gradient: decoration.gradient,
              backgroundBlendMode: decoration.backgroundBlendMode,
              shape: decoration.shape,
            )
          : decoration,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(borderRadius),
        clipBehavior: Clip.antiAlias,
        child: child,
      ),
    );
    if (thickness <= 0) {
      return Transform(
        alignment: Alignment.center,
        transform: _matrix(0),
        transformHitTests: transformHitTests,
        child: face,
      );
    }

    final near = backVisible(angle) ? thickness / 2 : -thickness / 2;
    final far = -near;
    final layers = math.max(2, (thickness / 0.75).ceil());
    final base = _edgeBase(context);
    final dark = Theme.of(context).brightness == Brightness.dark;
    return Stack(
      fit: StackFit.passthrough,
      clipBehavior: Clip.none,
      children: [
        for (var i = 0; i < layers; i++)
          Positioned.fill(
            child: IgnorePointer(
              child: ExcludeSemantics(
                child: Transform(
                  alignment: Alignment.center,
                  transform: _matrix(far + (near - far) * i / layers),
                  child: DecoratedBox(
                    decoration: BoxDecoration(
                      // Shaded toward the back, so the edge reads as depth;
                      // on a dark card a lit rim, which a dark page would
                      // otherwise swallow.
                      color: dark
                          ? Color.lerp(
                              base,
                              Colors.white,
                              0.06 + 0.10 * i / layers,
                            )
                          : Color.lerp(
                              base,
                              Colors.black,
                              0.16 + 0.14 * (1 - i / layers),
                            ),
                      borderRadius: decoration.shape == BoxShape.rectangle
                          ? radius
                          : null,
                      shape: decoration.shape,
                      boxShadow: i == 0 ? decoration.boxShadow : null,
                    ),
                  ),
                ),
              ),
            ),
          ),
        Transform(
          alignment: Alignment.center,
          transform: _matrix(near),
          transformHitTests: transformHitTests,
          child: face,
        ),
      ],
    );
  }
}
