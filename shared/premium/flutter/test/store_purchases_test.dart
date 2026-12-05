import 'package:flutter_test/flutter_test.dart';
import 'package:in_app_purchase/in_app_purchase.dart';
import 'package:lfd_premium/lfd_premium.dart';

ProductDetails _product(String price, String code, double raw) => ProductDetails(
      id: 'p',
      title: 'Premium',
      description: '',
      price: price,
      rawPrice: raw,
      currencyCode: code,
    );

void main() {
  test('store price is shown as the store formats it', () {
    expect(SubscriptionPurchaseService.formatStorePrice(_product('€4,99', 'EUR', 4.99)), '€4,99');
    expect(SubscriptionPurchaseService.formatStorePrice(null), isNull);
  });

  test('a dollar sign on a non-USD price falls back to the ISO currency', () {
    final shown = SubscriptionPurchaseService.formatStorePrice(_product(r'$4.99', 'EUR', 4.99))!;
    expect(shown.contains(r'$'), isFalse);
  });

  test('cancel errors are recognised', () {
    expect(SubscriptionPurchaseService.isUserCanceled(const PurchaseCanceledException()), isTrue);
    expect(SubscriptionPurchaseService.isUserCanceled(Exception('Purchase was cancelled')), isTrue);
    expect(SubscriptionPurchaseService.isUserCanceled(Exception('network')), isFalse);
  });

  test('purchase refuses a product the app did not configure', () async {
    SubscriptionPurchaseService.productIds = {'monthly'};
    expect(() => SubscriptionPurchaseService.purchase('other'), throwsException);
  });
}
