import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// A short, gentle sound and a light haptic when an answer is checked.
///
/// One player for both sounds, made on the first [play]. The sounds are this
/// package's assets, played with [AssetSource] (`BytesSource` does not work
/// on iOS) on the media stream, so the volume buttons set their loudness.
class AnswerSounds {
  AnswerSounds._();

  static const _assetPrefix = 'packages/lfd_sounds/assets/sounds/';
  static const _correctAsset = 'correct.wav';
  static const _incorrectAsset = 'incorrect.wav';

  static Future<AudioPlayer>? _init;

  /// In tests: called instead of playing, with whether the answer was right.
  @visibleForTesting
  static void Function(bool correct)? debugOnPlay;

  /// Plays the right or the wrong sound, cutting off one still playing.
  /// Never throws: a failure is logged and the next call tries afresh.
  static Future<void> play({required bool correct}) async {
    final onPlay = debugOnPlay;
    if (onPlay != null) {
      onPlay(correct);
      return;
    }
    _haptic(correct: correct);
    try {
      final player = await (_init ??= _createPlayer());
      await player.stop();
      await player.play(
        AssetSource(correct ? _correctAsset : _incorrectAsset),
        volume: 1.0,
      );
    } catch (err, stack) {
      _init = null;
      debugPrint('AnswerSounds: $err\n$stack');
    }
  }

  static Future<AudioPlayer> _createPlayer() async {
    final player = AudioPlayer()
      ..audioCache = AudioCache(prefix: _assetPrefix);
    await player.setReleaseMode(ReleaseMode.stop);
    await player.setPlayerMode(PlayerMode.mediaPlayer);
    await player.setVolume(1.0);
    // On iOS this sets the app's one audio session (as `global` would).
    await player.setAudioContext(_audioContext());
    return player;
  }

  /// Media playback that mixes with other audio. iOS ducks the other apps'
  /// audio for the moment. Android takes no audio focus: a clip the app
  /// plays right after (a word's pronunciation) would otherwise pause it.
  static AudioContext _audioContext() => AudioContext(
        iOS: AudioContextIOS(
          category: AVAudioSessionCategory.playback,
          options: const {
            AVAudioSessionOptions.mixWithOthers,
            AVAudioSessionOptions.duckOthers,
          },
        ),
        android: const AudioContextAndroid(
          isSpeakerphoneOn: false,
          stayAwake: false,
          contentType: AndroidContentType.sonification,
          usageType: AndroidUsageType.media,
          audioFocus: AndroidAudioFocus.none,
        ),
      );

  /// Right: a soft tap. Wrong: a lighter tick.
  static void _haptic({required bool correct}) {
    if (correct) {
      HapticFeedback.lightImpact();
    } else {
      HapticFeedback.selectionClick();
    }
  }
}
