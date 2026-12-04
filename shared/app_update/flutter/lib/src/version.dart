/// Parts of `1.4.0`, `1.4` or `1.4.0+45`; the build number and any
/// pre-release suffix are ignored, and a part that is not a number counts as 0.
List<int> versionParts(String version) {
  final core = version.trim().split('+').first.split('-').first;
  if (core.isEmpty) return const [];
  return [for (final part in core.split('.')) int.tryParse(part) ?? 0];
}

/// Whether [installed] is older than [minimum]. An empty [minimum] blocks nothing.
bool isOlderThan(String installed, String minimum) {
  final a = versionParts(installed);
  final b = versionParts(minimum);
  if (b.isEmpty) return false;
  final length = a.length > b.length ? a.length : b.length;
  for (var i = 0; i < length; i++) {
    final x = i < a.length ? a[i] : 0;
    final y = i < b.length ? b[i] : 0;
    if (x != y) return x < y;
  }
  return false;
}
