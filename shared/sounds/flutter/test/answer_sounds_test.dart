import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lfd_sounds/lfd_sounds.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() => AnswerSounds.debugOnPlay = null);

  test('both sounds are bundled with the package', () async {
    for (final name in ['correct.wav', 'incorrect.wav']) {
      final data =
          await rootBundle.load('packages/lfd_sounds/assets/sounds/$name');
      expect(data.lengthInBytes, greaterThan(1000), reason: name);
    }
  });

  test('debugOnPlay receives whether the answer was right', () async {
    final played = <bool>[];
    AnswerSounds.debugOnPlay = played.add;
    await AnswerSounds.play(correct: true);
    await AnswerSounds.play(correct: false);
    expect(played, [true, false]);
  });

  test('play never throws without a platform player', () async {
    await AnswerSounds.play(correct: true);
  });
}
