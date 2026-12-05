# lfd_premium

Flutter side of [`../SPEC.md`](../SPEC.md): App Store and Google Play subscriptions through `in_app_purchase`.

```dart
SubscriptionPurchaseService.productIds = {'app_premium_monthly', 'app_premium_yearly'};
SubscriptionPurchaseService.startListening(onVerifiedPurchase: registerWithBackend);
await SubscriptionPurchaseService.purchase('app_premium_monthly');
```
