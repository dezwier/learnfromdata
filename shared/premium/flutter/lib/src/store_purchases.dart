import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:in_app_purchase/in_app_purchase.dart';
import 'package:in_app_purchase_storekit/store_kit_2_wrappers.dart';
import 'package:in_app_purchase_storekit/store_kit_wrappers.dart';
import 'package:intl/intl.dart';

import 'store_plugin_env_stub.dart'
    if (dart.library.io) 'store_plugin_env_io.dart'
    as store_plugin_env;

/// User dismissed the App Store / Play purchase sheet.
class PurchaseCanceledException implements Exception {
  const PurchaseCanceledException();

  @override
  String toString() => 'Purchase canceled';
}

/// Registers a verified store purchase with the backend. Returns true on success.
typedef SubscriptionRegisterCallback = Future<bool> Function({
  required String store,
  required String purchaseToken,
  required String productId,
  required bool isRestore,
});

/// Handles store subscription purchase, restore, and transaction completion.
///
/// Set [productIds] once at startup (the app's store product ids that unlock
/// premium); the backend verifies each purchase (POST /auth/subscription).
class SubscriptionPurchaseService {
  /// The app's subscription product ids, all unlocking the same premium.
  static Set<String> productIds = const {};

  static InAppPurchase get _inAppPurchase => InAppPurchase.instance;

  static StreamSubscription<List<PurchaseDetails>>? _purchaseSub;
  static SubscriptionRegisterCallback? _onVerifiedPurchase;
  static Completer<void>? _purchaseCompleter;
  static String? _pendingProductId;
  static Completer<bool>? _restoreCompleter;
  static Future<bool>? _restoreInFlight;
  static bool _handlingPurchases = false;

  static bool get _isApple =>
      defaultTargetPlatform == TargetPlatform.iOS ||
      defaultTargetPlatform == TargetPlatform.macOS;

  /// True when [error] is a user-dismissed purchase sheet.
  static bool isUserCanceled(Object error) {
    if (error is PurchaseCanceledException) return true;
    final text = error.toString().toLowerCase();
    return text.contains('cancel');
  }

  /// Store name sent to POST /auth/subscription.
  static String get storeName {
    if (defaultTargetPlatform == TargetPlatform.iOS ||
        defaultTargetPlatform == TargetPlatform.macOS) {
      return 'app_store';
    }
    return 'google_play';
  }

  /// Store plugin needs a real app process with Flutter bindings.
  /// `flutter test` constructs [AuthProvider] and would otherwise open
  /// BillingClient/StoreKit (often as Android, even on Linux CI).
  static bool get _canUseStorePlugin {
    if (kIsWeb) return false;
    if (store_plugin_env.isFlutterTestProcess()) return false;
    if (kDebugMode && BindingBase.debugBindingType() == null) {
      return false;
    }
    return true;
  }

  /// Check if in-app purchase is available on supported mobile platforms.
  static Future<bool> isAvailable() async {
    if (!_canUseStorePlugin) return false;
    if (defaultTargetPlatform != TargetPlatform.iOS &&
        defaultTargetPlatform != TargetPlatform.android &&
        defaultTargetPlatform != TargetPlatform.macOS) {
      return false;
    }
    return _inAppPurchase.isAvailable();
  }

  /// Attach a process-lifetime purchase listener. Safe to call more than once.
  static void startListening({
    required SubscriptionRegisterCallback onVerifiedPurchase,
  }) {
    _onVerifiedPurchase = onVerifiedPurchase;
    if (_purchaseSub != null) return;
    if (!_canUseStorePlugin) return;
    try {
      _purchaseSub = _inAppPurchase.purchaseStream.listen(
        _onPurchaseUpdates,
        onError: (Object error, StackTrace stack) {
          debugPrint('IAP purchaseStream error: $error');
          _failPending(error);
        },
      );
    } catch (error) {
      debugPrint('IAP purchaseStream listen failed: $error');
    }
  }

  /// Load monthly and yearly product details. Missing ids are omitted.
  ///
  /// On Apple this uses StoreKit 1 `SKProduct` so the amount and ISO currency
  /// come from the App Store Connect storefront (same source as the payment
  /// sheet). StoreKit 2's plugin `displayPrice` is formatted with the device
  /// locale and can show `$` / USD even when Connect bills another currency.
  static Future<Map<String, ProductDetails>> getProductDetails() async {
    final available = await isAvailable();
    if (!available) return {};
    if (_isApple) {
      final fromStorefront = await _queryAppleStorefrontProducts();
      if (fromStorefront.isNotEmpty) return fromStorefront;
    }
    return _queryPluginProductDetails();
  }

  /// App Store Connect prices for the signed-in storefront.
  static Future<Map<String, ProductDetails>> _queryAppleStorefrontProducts() async {
    try {
      final response = await SKRequestMaker().startProductRequest(
        productIds.toList(),
      );
      final byId = <String, ProductDetails>{};
      for (final product in response.products) {
        final mappedId = _canonicalProductId(product.productIdentifier);
        if (mappedId == null) continue;
        final details = _productDetailsFromSk1(product);
        byId[mappedId] = details;
        debugPrint(
          'IAP SK1 id=${details.id} country=${product.priceLocale.countryCode} '
          'currency=${details.currencyCode} raw=${details.rawPrice} '
          'display=${details.price}',
        );
      }
      if (response.invalidProductIdentifiers.isNotEmpty) {
        debugPrint('IAP not found: ${response.invalidProductIdentifiers}');
      }
      if (byId.isNotEmpty) return byId;
    } catch (error) {
      debugPrint('IAP SK1 product request failed: $error');
    }
    return {};
  }

  static ProductDetails _productDetailsFromSk1(SKProductWrapper product) {
    final code = product.priceLocale.currencyCode.trim();
    final raw = double.tryParse(product.price) ?? 0;
    final display = _formatRawPrice(code, raw) ??
        '${product.priceLocale.currencySymbol}${product.price}';
    return ProductDetails(
      id: product.productIdentifier,
      title: product.localizedTitle,
      description: product.localizedDescription,
      price: display,
      rawPrice: raw,
      currencyCode: code,
      currencySymbol: product.priceLocale.currencySymbol,
    );
  }

  static Future<Map<String, ProductDetails>> _queryPluginProductDetails() async {
    final byId = <String, ProductDetails>{};
    for (final productId in productIds) {
      final response = await _inAppPurchase.queryProductDetails({productId});
      for (final product in response.productDetails) {
        final mappedId = _canonicalProductId(product.id);
        if (mappedId != null) {
          byId[mappedId] = product;
        }
        debugPrint(
          'IAP product id=${product.id} currency=${product.currencyCode} '
          'raw=${product.rawPrice} display=${product.price}',
        );
      }
      if (response.notFoundIDs.isNotEmpty) {
        debugPrint('IAP not found: ${response.notFoundIDs}');
      }
    }
    return byId;
  }

  static String? _canonicalProductId(String id) {
    final normalized = id.trim();
    for (final known in productIds) {
      if (normalized == known) return known;
    }
    return null;
  }

  /// Localized store price from Apple/Google. Uses the store's ISO currency and
  /// amount. Does not invent list prices or guess a currency from the device.
  static String? formatStorePrice(ProductDetails? product) {
    if (product == null) return null;
    final display = product.price.trim();
    final code = product.currencyCode.trim().toUpperCase();
    if (display.isNotEmpty && !_displayConflictsWithCurrency(display, code)) {
      return display;
    }
    if (code.isNotEmpty) {
      return _formatRawPrice(code, product.rawPrice) ??
          (display.isEmpty ? null : display);
    }
    return display.isEmpty ? null : display;
  }

  /// SK1 used to concatenate `currencySymbol + price`, which can glue `$` onto
  /// a non-USD App Store Connect amount. Then the ISO code and [rawPrice] win.
  static bool _displayConflictsWithCurrency(String display, String code) {
    if (code.isEmpty || code == 'USD') return false;
    final looksUsd = display.contains(r'$') ||
        display.contains('USD') ||
        display.contains('US\$');
    return looksUsd;
  }

  static String? _formatRawPrice(String currencyCode, double rawPrice) {
    if (currencyCode.isEmpty) return null;
    try {
      return NumberFormat.simpleCurrency(
        name: currencyCode,
        locale: PlatformDispatcher.instance.locale.toString(),
      ).format(rawPrice);
    } catch (_) {
      return null;
    }
  }

  /// Start the purchase flow for [productId]. Completes after backend registration.
  static Future<void> purchase(String productId) async {
    if (!productIds.contains(productId)) {
      throw Exception('Unknown subscription product.');
    }
    final products = await getProductDetails();
    final product = products[productId];
    if (product == null) {
      throw Exception(
        'Subscription not available. Make sure the app is installed from the App Store or Play Store.',
      );
    }

    _purchaseCompleter = Completer<void>();
    _pendingProductId = productId;
    try {
      if (_isApple) {
        await _purchaseOnAppStore(productId);
      } else {
        await _inAppPurchase.buyNonConsumable(
          purchaseParam: PurchaseParam(productDetails: product),
        );
        await _purchaseCompleter!.future.timeout(
          const Duration(minutes: 5),
          onTimeout: () => throw Exception('Purchase timed out'),
        );
      }
    } finally {
      _pendingProductId = null;
      _purchaseCompleter = null;
    }
  }

  /// StoreKit 2 closes the sheet before `purchaseStream` runs. Cancel never
  /// emits an update, so [buyNonConsumable] returning is not enough — inspect
  /// the SK2 result or the button stays spinning.
  static Future<void> _purchaseOnAppStore(String productId) async {
    final SK2ProductPurchaseResult result;
    try {
      result = await SK2Product.purchase(productId);
    } catch (error) {
      if (isUserCanceled(error)) {
        throw const PurchaseCanceledException();
      }
      rethrow;
    }
    switch (result) {
      case SK2ProductPurchaseResult.userCancelled:
        throw const PurchaseCanceledException();
      case SK2ProductPurchaseResult.pending:
        return;
      case SK2ProductPurchaseResult.unverified:
        throw Exception('Could not verify the purchase.');
      case SK2ProductPurchaseResult.success:
        await _purchaseCompleter!.future.timeout(
          const Duration(minutes: 5),
          onTimeout: () => throw Exception('Purchase timed out'),
        );
    }
  }

  /// Ask the store to replay existing subscriptions. Returns true if one registered.
  static Future<bool> restorePurchases() async {
    if (_restoreInFlight != null) return _restoreInFlight!;
    final available = await isAvailable();
    if (_restoreInFlight != null) return _restoreInFlight!;
    if (!available) {
      throw Exception(
        'Subscriptions are available when the app is installed from the App Store or Play Store.',
      );
    }
    final completer = Completer<bool>();
    _restoreCompleter = completer;
    final future = () async {
      try {
        await _inAppPurchase.restorePurchases();
        return await completer.future.timeout(
          const Duration(seconds: 20),
          onTimeout: () => false,
        );
      } finally {
        if (identical(_restoreCompleter, completer)) {
          _restoreCompleter = null;
        }
        _restoreInFlight = null;
      }
    }();
    _restoreInFlight = future;
    return future;
  }

  static Future<void> _onPurchaseUpdates(List<PurchaseDetails> purchases) async {
    if (_handlingPurchases) {
      // Sequentialize overlapping batches so completePurchase stays ordered.
      await Future<void>.delayed(Duration.zero);
    }
    _handlingPurchases = true;
    try {
      for (final purchase in purchases) {
        await _handlePurchase(purchase);
      }
    } finally {
      _handlingPurchases = false;
    }
  }

  static Future<void> _handlePurchase(PurchaseDetails purchase) async {
    if (!productIds.contains(purchase.productID)) return;

    switch (purchase.status) {
      case PurchaseStatus.purchased:
      case PurchaseStatus.restored:
        final token = purchase.verificationData.serverVerificationData;
        if (token.isEmpty || _onVerifiedPurchase == null) {
          _failPending(Exception('Purchase verification data was empty.'));
          return;
        }
        final ok = await _onVerifiedPurchase!(
          store: storeName,
          purchaseToken: token,
          productId: purchase.productID,
          isRestore: purchase.status == PurchaseStatus.restored,
        );
        if (ok) {
          if (purchase.pendingCompletePurchase) {
            await _inAppPurchase.completePurchase(purchase);
          }
          _succeedPending(purchase);
        } else {
          _failPending(
            Exception('Could not register the subscription. Try Restore purchases.'),
            productId: purchase.productID,
          );
        }
        break;
      case PurchaseStatus.error:
        if (purchase.pendingCompletePurchase) {
          await _inAppPurchase.completePurchase(purchase);
        }
        _failPending(
          purchase.error != null
              ? Exception(purchase.error!.message)
              : Exception('Purchase failed'),
          productId: purchase.productID,
        );
        break;
      case PurchaseStatus.canceled:
        if (purchase.pendingCompletePurchase) {
          await _inAppPurchase.completePurchase(purchase);
        }
        _failPending(
          const PurchaseCanceledException(),
          productId: purchase.productID,
        );
        break;
      case PurchaseStatus.pending:
        break;
    }
  }

  static void _succeedPending(PurchaseDetails purchase) {
    if (_pendingProductId == purchase.productID &&
        _purchaseCompleter != null &&
        !_purchaseCompleter!.isCompleted) {
      _purchaseCompleter!.complete();
    }
    if (_restoreCompleter != null && !_restoreCompleter!.isCompleted) {
      _restoreCompleter!.complete(true);
    }
  }

  static void _failPending(Object error, {String? productId}) {
    if (_purchaseCompleter != null &&
        !_purchaseCompleter!.isCompleted &&
        (productId == null || productId == _pendingProductId)) {
      _purchaseCompleter!.completeError(error);
    }
  }
}
