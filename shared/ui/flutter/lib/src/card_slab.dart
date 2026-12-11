import 'dart:math' as math;

import 'package:flutter/material.dart';

/// The body of a card turned [angle] radians around its vertical axis: a
/// solid, slightly glossy slab of [thickness], lit by one light.
///
/// The light sits up and to the right, in front of the screen. The face has a
/// faint sheen at rest; as the card turns, it dims away from the light (and
/// brightens a touch toward it), a brighter gloss slides across it, and the edge along the side takes the
/// same light: one even colour, a bright bevel where it meets the face, and a
/// glint as it catches the light. A card lying still lays out exactly as a
/// flat one. Apps should not add a moving glare of their own: two lights
/// would fight.
///
/// The face is [child] inside [decoration], clipped to [borderRadius]. The
/// decoration's shadow is cast by the back of the slab, so it never darkens
/// the edge. A [thickness] of 0 draws the flat card; a [shine] of 0 turns the
/// lighting off.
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
    this.shine = 1,
    this.transformHitTests = false,
  });

  /// The edge's default width, in logical pixels.
  static const double defaultThickness = 3.5;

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

  /// The edge's colour before lighting; defaults to the decoration's colour.
  final Color? edgeColor;

  /// How strongly the light plays on the card: 1 is the house look, 0 none.
  final double shine;
  final bool transformHitTests;

  /// Whether the back half faces the viewer at [angle].
  static bool backVisible(double angle) {
    final n = angle % (2 * math.pi);
    final a = n < 0 ? n + 2 * math.pi : n;
    return a > math.pi / 2 && a < 3 * math.pi / 2;
  }

  // The light, pointing from the card toward it (x right, z away from the
  // viewer): up-right and in front. Normalised; y plays no part in a turn
  // around the vertical axis.
  static const double _lx = 0.304, _lz = -0.868;
  // Halfway between the light and the viewer, for highlights.
  static const double _hx = 0.157, _hz = -0.967;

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

  Color _baseColor(BuildContext context) {
    return edgeColor ??
        decoration.color ??
        decoration.gradient?.colors.first ??
        Theme.of(context).colorScheme.surfaceContainerHigh;
  }

  @override
  Widget build(BuildContext context) {
    final s = math.sin(angle);
    final c = math.cos(angle);
    final back = backVisible(angle);
    final shine = this.shine.clamp(0.0, 2.0).toDouble();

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
        child: Stack(
          fit: StackFit.passthrough,
          children: [
            child,
            Positioned.fill(
              child: IgnorePointer(
                child: CustomPaint(
                  painter: _FaceLightPainter(
                    _FaceLight.at(s: s, c: c, back: back, shine: shine),
                  ),
                ),
              ),
            ),
          ],
        ),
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

    final near = back ? thickness / 2 : -thickness / 2;
    final far = -near;
    // Half-pixel steps keep the rounded corners of the edge smooth.
    final layers = math.max(3, (thickness / 0.5).ceil());
    final edgeShows = s.abs() > 0.004;
    final radius = decoration.shape == BoxShape.rectangle
        ? (decoration.borderRadius ?? BorderRadius.circular(borderRadius))
        : null;
    final edge = _edgeColors(_baseColor(context), s, c, shine);

    Widget layer(int i, {Color? color, List<BoxShadow>? shadow}) {
      return Positioned.fill(
        child: IgnorePointer(
          child: ExcludeSemantics(
            child: Transform(
              alignment: Alignment.center,
              transform: _matrix(far + (near - far) * i / layers),
              child: DecoratedBox(
                decoration: BoxDecoration(
                  color: color,
                  borderRadius: radius,
                  shape: decoration.shape,
                  boxShadow: shadow,
                ),
              ),
            ),
          ),
        ),
      );
    }

    return Stack(
      fit: StackFit.passthrough,
      clipBehavior: Clip.none,
      children: [
        // The back of the slab casts the shadow, whatever the angle.
        layer(0, color: edge.body, shadow: decoration.boxShadow),
        // The body of the edge in one colour, and a bright bevel by the face.
        // Empty slots at rest, so the face keeps its place in the tree.
        for (var i = 1; i < layers; i++)
          edgeShows
              ? layer(i, color: i == layers - 1 ? edge.bevel : edge.body)
              : const Positioned.fill(child: SizedBox.shrink()),
        Transform(
          alignment: Alignment.center,
          transform: _matrix(near),
          transformHitTests: transformHitTests,
          child: face,
        ),
      ],
    );
  }

  /// The edge's colours at this angle: the side that shows is lit like the
  /// face, a little darker, with a glint when it catches the light.
  static ({Color body, Color bevel}) _edgeColors(
    Color base,
    double s,
    double c,
    double shine,
  ) {
    // The edge that shows faces right (s > 0) or left.
    final ex = s > 0 ? c : -c;
    final ez = s > 0 ? -s : s;
    final lambert = math.max(0.0, ex * _lx + ez * _lz);
    final glint = math.pow(math.max(0.0, ex * _hx + ez * _hz), 24).toDouble();
    final darkCard = base.computeLuminance() < 0.2;
    // A light card's edge is a shade of its colour; a dark card's a little
    // lighter, so a dark page does not swallow it.
    final shadow = darkCard
        ? Color.lerp(base, Colors.white, 0.04)!
        : Color.lerp(base, Colors.black, 0.28)!;
    final lit = darkCard
        ? Color.lerp(base, Colors.white, 0.22)!
        : Color.lerp(base, Colors.black, 0.04)!;
    final k = shine <= 0 ? 0.5 : math.pow(lambert, 1.3).toDouble();
    var body = Color.lerp(shadow, lit, k.clamp(0.0, 1.0))!;
    body = Color.lerp(body, Colors.white, (0.55 * glint * shine).clamp(0, 1))!;
    final bevel = Color.lerp(
      body,
      Colors.white,
      ((darkCard ? 0.22 : 0.45) + 0.3 * glint) * shine.clamp(0.0, 1.0),
    )!;
    return (body: body, bevel: bevel);
  }
}

/// How the light falls on the face that shows.
class _FaceLight {
  const _FaceLight({
    required this.shade,
    required this.gloss,
    required this.glossAt,
    required this.mirrored,
  });

  factory _FaceLight.at({
    required double s,
    required double c,
    required bool back,
    required double shine,
  }) {
    // The turn away from the nearest face, -π/2..π/2; 0 at rest.
    final turn = math.atan(s / (c.abs() < 1e-9 ? 1e-9 : c));
    // Diffuse light relative to rest: 0 at rest, below 0 turned away.
    final nx = back ? s : -s;
    final nz = -c.abs();
    final diffuse =
        math.max(0.0, nx * CardSlab._lx + nz * CardSlab._lz) + CardSlab._lz;
    // A faint sheen at rest, brightest mid-turn, gone edge-on.
    final cos = math.cos(turn);
    final gloss =
        (0.05 * cos * cos + 0.2 * math.pow(math.sin(2 * turn.abs()), 1.5)) *
            shine;
    // Across the middle at rest; it slides toward either side as the card
    // turns, staying on the face, the same way on screen for either face.
    final at = 0.5 - 0.48 * turn / (math.pi / 2);
    return _FaceLight(
      shade: diffuse * shine,
      gloss: gloss.toDouble(),
      glossAt: at,
      mirrored: back,
    );
  }

  /// Below 0 the face dims, above it brightens; 0 at rest.
  final double shade;
  final double gloss;

  /// Where the gloss band crosses the face, 0..1 across the screen.
  final double glossAt;

  /// The face is drawn mirrored (the back): flip the band to match.
  final bool mirrored;

  bool get isOff => shade.abs() < 0.002 && gloss < 0.002;

  @override
  bool operator ==(Object other) =>
      other is _FaceLight &&
      other.shade == shade &&
      other.gloss == gloss &&
      other.glossAt == glossAt &&
      other.mirrored == mirrored;

  @override
  int get hashCode => Object.hash(shade, gloss, glossAt, mirrored);
}

class _FaceLightPainter extends CustomPainter {
  _FaceLightPainter(this.light);

  final _FaceLight light;

  @override
  void paint(Canvas canvas, Size size) {
    if (light.isOff || size.isEmpty) return;
    final rect = Offset.zero & size;
    if (light.shade < -0.002) {
      canvas.drawRect(
        rect,
        Paint()
          ..color = Colors.black.withValues(
            alpha: (-light.shade * 0.34).clamp(0.0, 0.3),
          ),
      );
    } else if (light.shade > 0.002) {
      canvas.drawRect(
        rect,
        Paint()
          ..color = Colors.white.withValues(
            alpha: (light.shade * 1.2).clamp(0.0, 0.12),
          ),
      );
    }
    if (light.gloss > 0.002) {
      // A soft diagonal band, brightest in its middle.
      const half = 0.3;
      final at = light.glossAt;
      final a = light.gloss.clamp(0.0, 0.4);
      Color white(double alpha) => Colors.white.withValues(alpha: alpha);
      canvas.drawRect(
        rect,
        Paint()
          ..shader = LinearGradient(
            begin: Alignment(light.mirrored ? 1 : -1, -0.55),
            end: Alignment(light.mirrored ? -1 : 1, 0.55),
            colors: [
              white(0),
              white(a * 0.35),
              white(a),
              white(a * 0.35),
              white(0)
            ],
            stops: [
              (at - half).clamp(0.0, 1.0),
              (at - half * 0.45).clamp(0.0, 1.0),
              at.clamp(0.0, 1.0),
              (at + half * 0.45).clamp(0.0, 1.0),
              (at + half).clamp(0.0, 1.0),
            ],
          ).createShader(rect),
      );
    }
  }

  @override
  bool shouldRepaint(_FaceLightPainter old) => old.light != light;
}
