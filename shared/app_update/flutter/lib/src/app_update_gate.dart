import 'package:flutter/material.dart';

import 'app_update.dart';

/// Shows [child], or a full-screen "Update required" page while
/// [AppUpdate.required]. Put it in `MaterialApp.builder` so it covers every
/// route. The texts default to English; pass translations to override them.
class AppUpdateGate extends StatelessWidget {
  const AppUpdateGate({
    super.key,
    required this.update,
    required this.child,
    this.title = 'Update required',
    this.body =
        'This version is no longer supported. Please update to continue.',
    this.button = 'Update',
  });

  final AppUpdate update;
  final Widget child;
  final String title;
  final String body;
  final String button;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: update,
      builder: (context, _) {
        if (!update.required) return child;
        final theme = Theme.of(context);
        return PopScope(
          canPop: false,
          child: Scaffold(
            body: SafeArea(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 32),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Icon(
                      Icons.system_update_alt,
                      size: 64,
                      color: theme.colorScheme.primary,
                    ),
                    const SizedBox(height: 24),
                    Text(
                      title,
                      textAlign: TextAlign.center,
                      style: theme.textTheme.headlineSmall,
                    ),
                    const SizedBox(height: 12),
                    Text(
                      body,
                      textAlign: TextAlign.center,
                      style: theme.textTheme.bodyLarge,
                    ),
                    const SizedBox(height: 32),
                    FilledButton(
                      onPressed: update.openStore,
                      child: Text(button),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}
