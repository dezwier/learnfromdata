import 'package:flutter_test/flutter_test.dart';
import 'package:in_app_purchase/in_app_purchase.dart';
import 'package:in_app_purchase_android/billing_client_wrappers.dart';
import 'package:in_app_purchase_android/in_app_purchase_android.dart';
import 'package:in_app_purchase_storekit/store_kit_wrappers.dart';
import 'package:lfd_premium/lfd_premium.dart';

ProductDetails _product(String price, String code, double raw) => ProductDetails(
      id: 'p',
      title: 'Premium',
      description: '',
      price: price,
      rawPrice: raw,
      currencyCode: code,
    );

PricingPhaseWrapper _phase(String price, int micros, String period, {int cycles = 0}) => PricingPhaseWrapper(
      billingCycleCount: cycles,
      billingPeriod: period,
      formattedPrice: price,
      priceAmountMicros: micros,
      priceCurrencyCode: 'EUR',
      recurrenceMode: RecurrenceMode.infiniteRecurring,
    );

List<GooglePlayProductDetails> _play(Map<String, List<PricingPhaseWrapper>> offers) =>
    GooglePlayProductDetails.fromProductDetails(ProductDetailsWrapper(
      description: '',
      name: 'Yearly',
      productId: 'yearly',
      productType: ProductType.subs,
      title: 'Yearly',
      subscriptionOfferDetails: [
        for (final MapEntry(key: token, value: phases) in offers.entries)
          SubscriptionOfferDetailsWrapper(
            basePlanId: 'base',
            offerTags: const [],
            offerIdToken: token,
            pricingPhases: phases,
          ),
      ],
    ));

SKProductDiscountWrapper _intro(SKProductDiscountPaymentMode mode, SKSubscriptionPeriodUnit unit, int units) =>
    SKProductDiscountWrapper(
      price: '0',
      priceLocale: SKPriceLocaleWrapper(currencySymbol: '€', currencyCode: 'EUR', countryCode: 'BE'),
      numberOfPeriods: 1,
      paymentMode: mode,
      subscriptionPeriod: SKProductSubscriptionPeriodWrapper(numberOfUnits: units, unit: unit),
      identifier: null,
      type: SKProductDiscountType.introductory,
    );

void main() {
  test('Play: the free trial is bought, the price it renews at is shown', () {
    final plain = [_phase('€39.99', 39990000, 'P1Y')];
    for (final offers in [
      {'plain': plain, 'trial': [_phase('Free', 0, 'P1W', cycles: 1), ...plain]},
      {'trial': [_phase('Free', 0, 'P1W', cycles: 1), ...plain], 'plain': plain},
    ]) {
      final picked = SubscriptionPurchaseService.pickPlayOffer(_play(offers));
      expect((picked.offer as GooglePlayProductDetails).offerToken, 'trial');
      expect(picked.shown.price, '€39.99');
      expect(picked.shown.rawPrice, 39.99);
      expect(picked.trialDays, 7);
    }
  });

  test('Play: without a trial (none set up, or used) the plain plan is bought', () {
    final plain = [_phase('€39.99', 39990000, 'P1Y')];
    final picked = SubscriptionPurchaseService.pickPlayOffer(_play({
      'discount': [_phase('€9.99', 9990000, 'P1M', cycles: 1), ...plain],
      'plain': plain,
    }));
    expect((picked.offer as GooglePlayProductDetails).offerToken, 'plain');
    expect(picked.trialDays, isNull);
  });

  test('App Store: only a free introductory offer is a trial', () {
    int? days(SKProductDiscountWrapper? offer) => SubscriptionPurchaseService.appleFreeTrialDays(offer);
    expect(days(_intro(SKProductDiscountPaymentMode.freeTrail, SKSubscriptionPeriodUnit.week, 1)), 7);
    expect(days(_intro(SKProductDiscountPaymentMode.freeTrail, SKSubscriptionPeriodUnit.day, 3)), 3);
    expect(days(_intro(SKProductDiscountPaymentMode.payUpFront, SKSubscriptionPeriodUnit.week, 1)), isNull);
    expect(days(null), isNull);
  });

  test('ISO periods in days', () {
    expect(SubscriptionPurchaseService.periodDays('P7D'), 7);
    expect(SubscriptionPurchaseService.periodDays('P2W'), 14);
    expect(SubscriptionPurchaseService.periodDays('P1M'), 30);
    expect(SubscriptionPurchaseService.periodDays('x'), isNull);
  });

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
