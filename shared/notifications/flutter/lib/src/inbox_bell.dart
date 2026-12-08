import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import 'inbox.dart';

/// What the app says about one item in the bell's panel.
class InboxTile {
  const InboxTile({
    required this.icon,
    required this.title,
    required this.time,
    this.subtitle,
    this.titleMaxLines,
    this.subtitleMaxLines,
  });

  /// Primary colour while unread, muted once read.
  final IconData icon;
  final String title;
  final String? subtitle;

  /// Shown as `HH:mm` (local time) under the icon.
  final DateTime time;

  /// Null: no limit. Otherwise cut off with an ellipsis.
  final int? titleMaxLines;
  final int? subtitleMaxLines;
}

/// Text styles for the panel. Each falls back to the app's [TextTheme]; the
/// panel sets colours (and the title's weight: bold while unread).
class InboxPanelStyle {
  const InboxPanelStyle({this.title, this.subtitle, this.time, this.action, this.empty});

  /// Default [TextTheme.bodyMedium].
  final TextStyle? title;

  /// Default [TextTheme.bodySmall].
  final TextStyle? subtitle;

  /// Default [TextTheme.labelSmall].
  final TextStyle? time;

  /// "Mark all as read". Default [TextTheme.labelMedium].
  final TextStyle? action;

  /// "No notifications yet". Default [TextTheme.bodyMedium].
  final TextStyle? empty;
}

/// The bell: the unread count on the icon, and a tap opens the inbox panel
/// below it (mark all read, the items newest first, an empty state).
///
/// Tapping an item marks it read (unless [markReadOnTap] says no), closes the
/// panel and then calls [onTap], where the app opens the right screen.
/// Opening the panel refreshes the inbox and clears the bell
/// ([InboxController.markCurrentAsSeenForBadge]).
class InboxBell<T extends InboxEntry> extends StatelessWidget {
  const InboxBell({
    super.key,
    required this.inbox,
    required this.tile,
    required this.onTap,
    this.userId,
    this.markReadOnTap,
    this.sort,
    this.style = const InboxPanelStyle(),
    this.markAllReadLabel = 'Mark all as read',
    this.emptyLabel = 'No notifications yet',
    this.iconColor,
    this.badgeColor,
    this.badgeTextColor,
    this.button,
  });

  final InboxController<T> inbox;

  /// The row for an item; null leaves the item out of the panel.
  final InboxTile? Function(BuildContext context, T item) tile;
  final void Function(T item) onTap;

  /// The signed-in user, passed to the refresh when the panel opens.
  final int? Function()? userId;

  /// Default: every tapped item is marked read.
  final bool Function(T item)? markReadOnTap;

  /// Order of the panel. Default: the inbox's (newest first from the server).
  final int Function(T a, T b)? sort;

  final InboxPanelStyle style;
  final String markAllReadLabel;
  final String emptyLabel;

  /// The default button: an [IconButton] with a [Badge] count.
  final Color? iconColor;
  final Color? badgeColor;
  final Color? badgeTextColor;

  /// A button of the app's own (e.g. with an [InboxUnreadDot]); the bell adds the tap.
  final Widget Function(BuildContext context, int unread)? button;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: inbox,
      builder: (context, _) {
        final unread = inbox.unreadCountForBadge;
        final custom = button;
        if (custom != null) {
          return GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTap: () => _open(context),
            child: custom(context, unread),
          );
        }
        return IconButton(
          visualDensity: VisualDensity.compact,
          icon: Badge(
            isLabelVisible: unread > 0,
            label: Text(
              unread > 99 ? '99+' : '$unread',
              style: TextStyle(fontSize: 10, color: badgeTextColor),
            ),
            backgroundColor: badgeColor,
            textColor: badgeTextColor,
            child: Icon(Icons.notifications_outlined, color: iconColor),
          ),
          onPressed: () => _open(context),
        );
      },
    );
  }

  void _open(BuildContext context) {
    inbox.refreshInBackground(authenticatedUserId: userId?.call());
    inbox.markCurrentAsSeenForBadge();
    if (!context.mounted) return;
    final box = context.findRenderObject() as RenderBox?;
    if (box == null) return;
    final position = box.localToGlobal(Offset.zero);
    final size = box.size;
    final media = MediaQuery.sizeOf(context);
    const padding = 8.0;
    const width = 320.0;
    const maxHeight = 400.0;
    final top = position.dy + size.height + 4;
    final left = (position.dx + size.width / 2 - width / 2).clamp(padding, media.width - width - padding);

    late final OverlayEntry entry;
    void close() {
      if (entry.mounted) entry.remove();
    }

    var tapping = false;
    Future<void> tapItem(T item) async {
      if (tapping) return;
      tapping = true;
      if (markReadOnTap?.call(item) ?? true) await inbox.markRead(item.id);
      if (!entry.mounted) return;
      entry.remove();
      WidgetsBinding.instance.addPostFrameCallback((_) => onTap(item));
    }

    entry = OverlayEntry(
      builder: (context) => Stack(
        children: [
          GestureDetector(behavior: HitTestBehavior.opaque, onTap: close),
          Positioned(
            left: left,
            top: top,
            width: width,
            child: Material(
              elevation: 8,
              borderRadius: BorderRadius.circular(12),
              child: Align(
                alignment: Alignment.topCenter,
                child: ConstrainedBox(
                  constraints: BoxConstraints(
                    maxHeight: (media.height - top - padding).clamp(200.0, maxHeight),
                  ),
                  child: ListenableBuilder(
                    listenable: inbox,
                    builder: (context, _) => _InboxPanel<T>(bell: this, onTapItem: tapItem),
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
    Overlay.of(context).insert(entry);
  }
}

class _InboxPanel<T extends InboxEntry> extends StatelessWidget {
  const _InboxPanel({required this.bell, required this.onTapItem});

  final InboxBell<T> bell;
  final void Function(T item) onTapItem;

  static const double _listMaxHeight = 320.0;

  @override
  Widget build(BuildContext context) {
    final inbox = bell.inbox;
    final items = inbox.items.toList();
    final sort = bell.sort;
    if (sort != null) items.sort(sort);
    final rows = [
      for (final item in items)
        if (bell.tile(context, item) case final tile?) (item, tile),
    ];
    final hasUnread = rows.any((r) => !r.$1.read);
    final colors = Theme.of(context).colorScheme;
    final text = Theme.of(context).textTheme;
    final muted = colors.onSurfaceVariant.withValues(alpha: 0.8);

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        const SizedBox(height: 12),
        if (rows.isNotEmpty && hasUnread)
          Padding(
            padding: const EdgeInsets.only(left: 16, right: 8, bottom: 4),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.end,
              children: [
                TextButton(
                  onPressed: inbox.markAllRead,
                  style: TextButton.styleFrom(
                    minimumSize: Size.zero,
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    foregroundColor: muted,
                  ),
                  child: Text(
                    bell.markAllReadLabel,
                    style: (bell.style.action ?? text.labelMedium)?.copyWith(fontWeight: FontWeight.w500, color: muted),
                  ),
                ),
              ],
            ),
          ),
        if (rows.isEmpty && inbox.isRefreshingInBackground)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(strokeWidth: 2, color: colors.primary),
                ),
              ],
            ),
          )
        else if (rows.isEmpty)
          Padding(
            padding: const EdgeInsets.all(24),
            child: Text(
              bell.emptyLabel,
              style: (bell.style.empty ?? text.bodyMedium)?.copyWith(color: colors.onSurfaceVariant),
            ),
          )
        else
          ConstrainedBox(
            constraints: const BoxConstraints(maxHeight: _listMaxHeight),
            child: ListView.separated(
              shrinkWrap: true,
              padding: EdgeInsets.zero,
              itemCount: rows.length,
              separatorBuilder: (context, index) => Divider(
                height: 1,
                thickness: 1,
                color: colors.outline.withValues(alpha: 0.15),
                indent: 56,
                endIndent: 16,
              ),
              itemBuilder: (context, index) {
                final (item, tile) = rows[index];
                return _row(context, item, tile);
              },
            ),
          ),
        const SizedBox(height: 12),
      ],
    );
  }

  Widget _row(BuildContext context, T item, InboxTile tile) {
    final colors = Theme.of(context).colorScheme;
    final text = Theme.of(context).textTheme;
    final style = bell.style;
    final subtitle = tile.subtitle;
    return ListTile(
      contentPadding: const EdgeInsets.symmetric(horizontal: 16),
      leading: Column(
        mainAxisSize: MainAxisSize.min,
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Icon(tile.icon, color: item.read ? colors.onSurfaceVariant : colors.primary),
          const SizedBox(height: 2),
          Text(
            DateFormat.Hm().format(tile.time.toLocal()),
            style: (style.time ?? text.labelSmall)?.copyWith(color: colors.onSurfaceVariant),
          ),
        ],
      ),
      title: Text(
        tile.title,
        maxLines: tile.titleMaxLines,
        overflow: tile.titleMaxLines == null ? null : TextOverflow.ellipsis,
        style: (style.title ?? text.bodyMedium)?.copyWith(
          fontWeight: item.read ? FontWeight.normal : FontWeight.w600,
          color: colors.onSurface,
        ),
      ),
      subtitle: subtitle == null
          ? null
          : Text(
              subtitle,
              maxLines: tile.subtitleMaxLines,
              overflow: tile.subtitleMaxLines == null ? null : TextOverflow.ellipsis,
              style: (style.subtitle ?? text.bodySmall)?.copyWith(color: colors.onSurfaceVariant),
            ),
      onTap: () => onTapItem(item),
    );
  }
}

/// A small dot for an app's own bell button ([InboxBell.button]) while there is unread.
class InboxUnreadDot extends StatelessWidget {
  const InboxUnreadDot({super.key, this.color, this.borderColor, this.glow = false, this.size = 8});

  /// Default [ColorScheme.error].
  final Color? color;
  final Color? borderColor;

  /// A soft halo in [color].
  final bool glow;
  final double size;

  @override
  Widget build(BuildContext context) {
    final c = color ?? Theme.of(context).colorScheme.error;
    final border = borderColor;
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: c,
        border: border == null ? null : Border.all(color: border, width: 1),
        boxShadow: glow ? [BoxShadow(color: c.withValues(alpha: 0.55), blurRadius: 4)] : null,
      ),
    );
  }
}
