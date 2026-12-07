import 'package:flutter/material.dart';

/// Wraps bottom sheet content in a [DraggableScrollableSheet] so that when the
/// user scrolls from anywhere and the content is at the top, dragging down
/// shrinks the sheet. On release, the sheet snaps either fully open or fully
/// closed; when it settles at [minChildSize] the route is popped.
class DraggableSheetWrapper extends StatefulWidget {
  /// Builds the sheet content. The [ScrollController] must be attached to
  /// the primary scroll view so that when content is at top, drag-down shrinks
  /// the sheet.
  final Widget Function(ScrollController scrollController) childBuilder;

  final double initialChildSize;
  final double minChildSize;
  final double maxChildSize;

  /// Sizes between [minChildSize] and [maxChildSize] the sheet may rest at
  /// besides those two (e.g. `[initialChildSize]` for a half-open sheet).
  final List<double>? snapSizes;

  /// True: the sheet fills the modal, so its height is known on the first
  /// frame (no header jump). False: it sizes to its child.
  final bool expand;

  /// Defaults: open at 0.9; snap back to 0.9 when released; dismiss when settled at 0.25.
  const DraggableSheetWrapper({
    super.key,
    required this.childBuilder,
    this.initialChildSize = 0.9,
    this.minChildSize = 0.25,
    this.maxChildSize = 0.9,
    this.snapSizes,
    this.expand = false,
  });

  @override
  State<DraggableSheetWrapper> createState() => _DraggableSheetWrapperState();
}

class _DraggableSheetWrapperState extends State<DraggableSheetWrapper> {
  late final DraggableScrollableController _sheetController;

  @override
  void initState() {
    super.initState();
    _sheetController = DraggableScrollableController();
    _sheetController.addListener(_onSheetSizeChanged);
  }

  void _onSheetSizeChanged() {
    if (!mounted) return;
    final route = ModalRoute.of(context);
    if (route == null || !route.isActive) return;
    // Only pop when the sheet has settled at the bottom (after user released),
    // not while they are still dragging. With snap: true, on release the sheet
    // animates to either min or max, so we only reach min when it has settled.
    if (_sheetController.size <= widget.minChildSize) {
      _sheetController.removeListener(_onSheetSizeChanged);
      if (route.isActive) {
        Navigator.of(context).pop();
      }
    }
  }

  @override
  void dispose() {
    _sheetController.removeListener(_onSheetSizeChanged);
    _sheetController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      controller: _sheetController,
      initialChildSize: widget.initialChildSize,
      minChildSize: widget.minChildSize,
      maxChildSize: widget.maxChildSize,
      expand: widget.expand,
      snap: true,
      snapSizes: widget.snapSizes,
      builder: (context, scrollController) =>
          widget.childBuilder(scrollController),
    );
  }
}
