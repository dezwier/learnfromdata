import 'package:flutter/material.dart';

/// The colours of [PulsePlaceholder], set once in the app's theme:
/// `ThemeData(extensions: [PulseTheme(...)])`, one for light and one for dark.
///
/// Without it, pulses use the colour scheme's surface containers.
@immutable
class PulseTheme extends ThemeExtension<PulseTheme> {
  const PulseTheme({
    this.color,
    this.highlight,
    this.mapColor,
    this.mapHighlight,
    this.borderRadius = const BorderRadius.all(Radius.circular(12)),
  });

  /// Images, cards and other content (the default pulse).
  final Color? color;
  final Color? highlight;

  /// Map tiles and map-sized slots ([PulsePlaceholder.map]); falls back to
  /// [color] and [highlight].
  final Color? mapColor;
  final Color? mapHighlight;

  /// Corner radius when a pulse gives none ([BorderRadius.zero] for square).
  final BorderRadius borderRadius;

  @override
  PulseTheme copyWith({
    Color? color,
    Color? highlight,
    Color? mapColor,
    Color? mapHighlight,
    BorderRadius? borderRadius,
  }) {
    return PulseTheme(
      color: color ?? this.color,
      highlight: highlight ?? this.highlight,
      mapColor: mapColor ?? this.mapColor,
      mapHighlight: mapHighlight ?? this.mapHighlight,
      borderRadius: borderRadius ?? this.borderRadius,
    );
  }

  @override
  PulseTheme lerp(covariant PulseTheme? other, double t) {
    if (other == null) return this;
    return PulseTheme(
      color: Color.lerp(color, other.color, t),
      highlight: Color.lerp(highlight, other.highlight, t),
      mapColor: Color.lerp(mapColor, other.mapColor, t),
      mapHighlight: Color.lerp(mapHighlight, other.mapHighlight, t),
      borderRadius: BorderRadius.lerp(borderRadius, other.borderRadius, t)!,
    );
  }
}

/// A full-size pulsing stand-in for content that has not arrived yet; never a
/// spinner. Its size comes from the parent.
class PulsePlaceholder extends StatefulWidget {
  /// The default pulse; [color] and [highlight] override the theme's.
  const PulsePlaceholder({
    super.key,
    this.color,
    this.highlight,
    this.borderRadius,
  }) : _forMap = false;

  /// For images and cards (the same as the default pulse).
  const PulsePlaceholder.image({super.key, this.borderRadius})
      : color = null,
        highlight = null,
        _forMap = false;

  /// For map tiles and map-sized slots ([PulseTheme.mapColor]).
  const PulsePlaceholder.map({super.key, this.borderRadius})
      : color = null,
        highlight = null,
        _forMap = true;

  final Color? color;
  final Color? highlight;

  /// Corners; [PulseTheme.borderRadius] (12) when null.
  final BorderRadius? borderRadius;
  final bool _forMap;

  @override
  State<PulsePlaceholder> createState() => _PulsePlaceholderState();
}

class _PulsePlaceholderState extends State<PulsePlaceholder>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 1100),
  )..repeat(reverse: true);

  late final Animation<double> _t = CurvedAnimation(
    parent: _controller,
    curve: Curves.easeInOut,
  );

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final pulse = theme.extension<PulseTheme>() ?? const PulseTheme();
    final scheme = theme.colorScheme;
    final themeBase = widget._forMap
        ? (pulse.mapColor ?? pulse.color)
        : pulse.color;
    final themeHighlight = widget._forMap
        ? (pulse.mapHighlight ?? pulse.highlight)
        : pulse.highlight;
    final base = widget.color ?? themeBase ?? scheme.surfaceContainerHighest;
    final highlight = widget.highlight ??
        (widget.color != null
            ? Color.lerp(base, Colors.white, 0.14)!
            : themeHighlight ?? scheme.surfaceContainerHigh);
    final radius = widget.borderRadius ?? pulse.borderRadius;
    return AnimatedBuilder(
      animation: _t,
      builder: (context, _) => DecoratedBox(
        decoration: BoxDecoration(
          color: Color.lerp(base, highlight, _t.value),
          borderRadius: radius,
        ),
      ),
    );
  }
}
