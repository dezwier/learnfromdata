import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/material.dart';

/// The profile pictures every app offers instead of an upload (../../SPEC.md,
/// Avatars): abstract shapes in muted colours, drawn in code, so nobody posts
/// an image that needs moderating.
///
/// An avatar is stored as its id (`a01` … `a24`). The ids, their order and
/// [Avatars.fallbackFor] match `lfd_account.avatars` on the API.
class Avatars {
  Avatars._();

  /// Every avatar id, in picker order.
  static final List<String> ids = [for (var i = 1; i <= _count; i++) 'a${i.toString().padLeft(2, '0')}'];

  static const _count = _motifs * _palettes;
  static const _motifs = 8;
  static const _palettes = 3;

  static bool isValid(String? id) => id != null && ids.contains(id);

  /// [id] when it is one of [ids], else the avatar [seed] (the user's id or
  /// username) always gets: FNV-1a over its UTF-8 bytes, as on the API.
  static String resolve(String? id, {required Object seed}) => isValid(id) ? id! : fallbackFor(seed);

  static String fallbackFor(Object seed) {
    var hash = 0x811c9dc5;
    for (final byte in utf8.encode('$seed')) {
      hash = ((hash ^ byte) * 0x01000193) & 0xffffffff;
    }
    return ids[hash % ids.length];
  }
}

class _Palette {
  const _Palette(this.background, this.primary, this.secondary);

  final Color background;
  final Color primary;
  final Color secondary;
}

// Three palettes per motif, so the 24 read as a set without two alike.
const _palettes = <_Palette>[
  _Palette(Color(0xFF2F4858), Color(0xFFF2E8CF), Color(0xFF86BBD8)), // slate
  _Palette(Color(0xFFC8553D), Color(0xFFF6E7CB), Color(0xFF2D3047)), // terracotta
  _Palette(Color(0xFF8AA899), Color(0xFFF4F1DE), Color(0xFF3D405B)), // sage
  _Palette(Color(0xFFE0A458), Color(0xFF2B2D42), Color(0xFFFFF8E8)), // ochre
  _Palette(Color(0xFF1D3557), Color(0xFFE9C46A), Color(0xFFA8DADC)), // navy
  _Palette(Color(0xFF5E3A5B), Color(0xFFF2CC8F), Color(0xFFE07A5F)), // plum
  _Palette(Color(0xFFE9DCC9), Color(0xFF264653), Color(0xFFD17A54)), // sand
  _Palette(Color(0xFF2A4D3E), Color(0xFFD9C5A0), Color(0xFF7FB685)), // forest
];

/// One avatar, round, [size] across. An unknown or null [id] shows the
/// fallback for [seed] (see [Avatars.resolve]).
class LfdAvatar extends StatelessWidget {
  const LfdAvatar({super.key, required this.id, this.seed = '', this.size = 40});

  final String? id;
  final Object seed;
  final double size;

  @override
  Widget build(BuildContext context) {
    final resolved = Avatars.resolve(id, seed: seed);
    return Semantics(
      image: true,
      label: 'Avatar',
      child: ClipOval(
        child: SizedBox.square(
          dimension: size,
          child: CustomPaint(painter: AvatarPainter(Avatars.ids.indexOf(resolved))),
        ),
      ),
    );
  }
}

/// Draws avatar number [index] (0-based in [Avatars.ids]) into a square.
class AvatarPainter extends CustomPainter {
  AvatarPainter(this.index);

  final int index;

  @override
  void paint(Canvas canvas, Size size) {
    final motif = index % Avatars._motifs;
    final palette = _palettes[(motif + 3 * (index ~/ Avatars._motifs)) % _palettes.length];
    final s = size.shortestSide;
    canvas.save();
    canvas.scale(s);
    _draw(canvas, motif, palette);
    canvas.restore();
  }

  static Paint _fill(Color color) => Paint()
    ..color = color
    ..isAntiAlias = true;

  // Each motif in a unit square.
  static void _draw(Canvas canvas, int motif, _Palette p) {
    canvas.drawRect(const Rect.fromLTWH(0, 0, 1, 1), _fill(p.background));
    final a = _fill(p.primary);
    final b = _fill(p.secondary);
    switch (motif) {
      case 0: // sun over a horizon
        canvas.drawCircle(const Offset(0.5, 0.56), 0.26, a);
        canvas.drawRect(const Rect.fromLTWH(0, 0.62, 1, 0.38), b);
      case 1: // an arch with a smaller one inside
        canvas.drawPath(_arch(0.22, 0.78, 0.30), a);
        canvas.drawPath(_arch(0.36, 0.64, 0.50), b);
      case 2: // two half discs
        const disc = Rect.fromLTWH(0.2, 0.2, 0.6, 0.6);
        canvas.drawArc(disc, math.pi / 2, math.pi, true, a);
        canvas.drawArc(disc.shift(const Offset(0.06, 0)), -math.pi / 2, math.pi, true, b);
      case 3: // quarter disc from a corner, a small moon
        canvas.drawCircle(const Offset(0, 1), 0.68, a);
        canvas.drawCircle(const Offset(0.7, 0.3), 0.13, b);
      case 4: // two peaks
        canvas.drawPath(_triangle(const Offset(0.02, 0.86), const Offset(0.42, 0.30), const Offset(0.82, 0.86)), a);
        canvas.drawPath(_triangle(const Offset(0.38, 0.86), const Offset(0.66, 0.46), const Offset(0.98, 0.86)), b);
        canvas.drawRect(const Rect.fromLTWH(0, 0.86, 1, 0.14), a);
      case 5: // rings
        canvas.drawCircle(const Offset(0.5, 0.5), 0.34, a);
        canvas.drawCircle(const Offset(0.5, 0.5), 0.23, _fill(p.background));
        canvas.drawCircle(const Offset(0.5, 0.5), 0.12, b);
      case 6: // diagonal bands
        canvas.drawPath(_band(0.15, 0.22), a);
        canvas.drawPath(_band(0.50, 0.14), b);
        canvas.drawPath(_band(0.78, 0.08), a);
      case 7: // two circles and where they meet
        final left = Path()..addOval(Rect.fromCircle(center: const Offset(0.4, 0.5), radius: 0.24));
        final right = Path()..addOval(Rect.fromCircle(center: const Offset(0.6, 0.5), radius: 0.24));
        canvas.drawPath(left, a);
        canvas.drawPath(right, b);
        canvas.drawPath(Path.combine(PathOperation.intersect, left, right), _fill(p.background));
    }
  }

  static Path _arch(double left, double right, double top) {
    final r = (right - left) / 2;
    return Path()
      ..moveTo(left, 1)
      ..lineTo(left, top + r)
      ..arcToPoint(Offset(right, top + r), radius: Radius.circular(r))
      ..lineTo(right, 1)
      ..close();
  }

  static Path _triangle(Offset a, Offset b, Offset c) => Path()
    ..moveTo(a.dx, a.dy)
    ..lineTo(b.dx, b.dy)
    ..lineTo(c.dx, c.dy)
    ..close();

  // A band from the bottom-left to the top-right, [width] wide, starting at [at].
  static Path _band(double at, double width) => Path()
    ..moveTo(at - 0.5, 1.2)
    ..lineTo(at + width - 0.5, 1.2)
    ..lineTo(at + width + 0.7, -0.2)
    ..lineTo(at + 0.7, -0.2)
    ..close();

  @override
  bool shouldRepaint(AvatarPainter oldDelegate) => oldDelegate.index != index;
}

/// The grid to pick an avatar from; [selected] is ringed.
class AvatarPicker extends StatelessWidget {
  const AvatarPicker({super.key, required this.selected, required this.onSelected, this.size = 52});

  final String? selected;
  final ValueChanged<String> onSelected;
  final double size;

  @override
  Widget build(BuildContext context) {
    final ring = Theme.of(context).colorScheme.primary;
    return Wrap(
      alignment: WrapAlignment.center,
      spacing: 10,
      runSpacing: 10,
      children: [
        for (final id in Avatars.ids)
          Semantics(
            button: true,
            selected: id == selected,
            child: GestureDetector(
              key: ValueKey('avatar-$id'),
              onTap: () => onSelected(id),
              child: Container(
                padding: const EdgeInsets.all(3),
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  border: Border.all(color: id == selected ? ring : Colors.transparent, width: 2.5),
                ),
                child: LfdAvatar(id: id, size: size),
              ),
            ),
          ),
      ],
    );
  }
}
