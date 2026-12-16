import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Compact per-language Ethiopian word lexicon for on-device CTC beam rescoring.
///
/// Words are stored in frequency order (most frequent first) so rank-based
/// log-prior bonuses require minimal memory and load in a few milliseconds.
class OfflineLexicon {
  final String language;
  final Map<String, double> _wordBonuses;

  const OfflineLexicon._(this.language, this._wordBonuses);

  bool get isEmpty => _wordBonuses.isEmpty;
  int get length => _wordBonuses.length;

  /// Returns a positive language-model bonus for known words in [language], or 0.0.
  double wordBonus(String word) {
    final normalized = word.trim().toLowerCase();
    if (normalized.isEmpty) return 0.0;
    return _wordBonuses[normalized] ?? 0.0;
  }

  static final Map<String, OfflineLexicon> _cache = {};

  /// Builds an in-memory lexicon from a frequency-ordered word list (unit-testable).
  static OfflineLexicon fromWordList(String language, List<String> words) {
    final map = <String, double>{};
    final total = math.max(1, words.length);
    for (var i = 0; i < words.length; i++) {
      final w = words[i].trim().toLowerCase();
      if (w.isEmpty || map.containsKey(w)) continue;
      // Smooth rank-weighted bonus in [0.5, 1.0]: frequent words get stronger pull
      map[w] = 1.0 - 0.5 * (i / total);
    }
    return OfflineLexicon._(language, map);
  }

  /// Loads `assets/models/ethio_stt/lexicons/<lang>.txt` if available.
  static Future<OfflineLexicon?> load(String? langKey) async {
    if (langKey == null || langKey.isEmpty) return null;
    if (_cache.containsKey(langKey)) return _cache[langKey];

    const supported = {'amh', 'orm', 'tir', 'som'};
    if (!supported.contains(langKey)) return null;

    try {
      final raw = await rootBundle.loadString(
        'assets/models/ethio_stt/lexicons/$langKey.txt',
      );
      final words = raw
          .split('\n')
          .map((line) => line.trim())
          .where((line) => line.isNotEmpty)
          .toList(growable: false);
      final lex = fromWordList(langKey, words);
      _cache[langKey] = lex;
      debugPrint('[Offline Lexicon] Loaded $langKey (${lex.length} words)');
      return lex;
    } catch (e) {
      debugPrint('[Offline Lexicon] No lexicon bundled for $langKey ($e)');
      return null;
    }
  }
}

class _BeamState {
  double pBlank;
  double pNonBlank;
  double lmScore;

  _BeamState({
    required this.pBlank,
    required this.pNonBlank,
    this.lmScore = 0.0,
  });

  double get acousticScore => _logAddExp(pBlank, pNonBlank);
  double get totalScore => acousticScore + lmScore;
}

double _logAddExp(double a, double b) {
  if (a == -double.infinity) return b;
  if (b == -double.infinity) return a;
  if (a > b) {
    return a + math.log(1.0 + math.exp(b - a));
  }
  return b + math.log(1.0 + math.exp(a - b));
}

/// Fast pure-Dart CTC Prefix Beam Search with optional Ethiopian lexicon rescoring.
///
/// Resolves close character-level acoustic ties (common in Ge'ez fidel and Afaan Oromo
/// vowel-length pairs) by rewarding hypotheses whose completed words exist in the
/// active language's lexicon.
class OfflineCtcBeamDecoder {
  static bool _isLanguageTag(String token) {
    if (!token.startsWith('[') || !token.endsWith(']')) return false;
    final upper = token.toUpperCase();
    return upper != '[UNK]' && upper != '[PAD]' && upper != '[BLANK]';
  }

  /// Decodes top-K per-frame `(id, logProb)` CTC predictions into text.
  static String decodeTopKFrames(
    List<List<({int id, double logProb})>> frames, {
    required List<String> vocabulary,
    required int blankId,
    OfflineLexicon? lexicon,
    int beamWidth = 10,
    double lmWeight = 1.35,
    List<String>? detectedLangsOut,
  }) {
    if (frames.isEmpty) return '';

    var beams = <String, _BeamState>{
      '': _BeamState(pBlank: 0.0, pNonBlank: -double.infinity),
    };

    for (final frame in frames) {
      if (frame.isEmpty) continue;

      // Record any valid language tag emitted as frame top-1
      final topId = frame.first.id;
      if (topId >= 0 && topId < vocabulary.length) {
        final topTok = vocabulary[topId];
        if (_isLanguageTag(topTok)) {
          detectedLangsOut?.add(topTok);
        }
      }

      final nextBeams = <String, _BeamState>{};

      void mergeState(String prefix, double pB, double pNb, double lm) {
        final existing = nextBeams[prefix];
        if (existing == null) {
          nextBeams[prefix] = _BeamState(pBlank: pB, pNonBlank: pNb, lmScore: lm);
        } else {
          existing.pBlank = _logAddExp(existing.pBlank, pB);
          existing.pNonBlank = _logAddExp(existing.pNonBlank, pNb);
          if (lm > existing.lmScore) existing.lmScore = lm;
        }
      }

      for (final entry in beams.entries) {
        final prefix = entry.key;
        final state = entry.value;

        for (final cand in frame) {
          final id = cand.id;
          final lp = cand.logProb;

          if (id == blankId) {
            mergeState(
              prefix,
              _logAddExp(state.pBlank + lp, state.pNonBlank + lp),
              -double.infinity,
              state.lmScore,
            );
            continue;
          }

          if (id < 0 || id >= vocabulary.length) continue;
          final rawToken = vocabulary[id];

          // Skip special/language tokens from text output (treat like blank transition)
          if (rawToken.isEmpty ||
              rawToken == '<s>' ||
              rawToken == '</s>' ||
              rawToken == '<unk>' ||
              (rawToken.startsWith('[') && rawToken.endsWith(']'))) {
            mergeState(
              prefix,
              _logAddExp(state.pBlank + lp, state.pNonBlank + lp),
              -double.infinity,
              state.lmScore,
            );
            continue;
          }

          final token = rawToken == '|' ? ' ' : rawToken;
          final lastChar = prefix.isNotEmpty ? prefix[prefix.length - 1] : '';

          if (token == lastChar) {
            // 1. Repeat without blank collapses into same prefix
            mergeState(prefix, -double.infinity, state.pNonBlank + lp, state.lmScore);
            // 2. Repeat after blank extends prefix (avoid double spaces)
            if (token != ' ') {
              final ext = '$prefix$token';
              mergeState(ext, -double.infinity, state.pBlank + lp, state.lmScore);
            }
          } else {
            // Avoid leading or consecutive spaces
            if (token == ' ' && (prefix.isEmpty || lastChar == ' ')) {
              mergeState(
                prefix,
                _logAddExp(state.pBlank + lp, state.pNonBlank + lp),
                -double.infinity,
                state.lmScore,
              );
              continue;
            }

            final ext = '$prefix$token';
            var nextLm = state.lmScore;
            if (token == ' ' && lexicon != null) {
              final lastSpace = prefix.lastIndexOf(' ');
              final completedWord =
                  lastSpace >= 0 ? prefix.substring(lastSpace + 1) : prefix;
              nextLm += lmWeight * lexicon.wordBonus(completedWord);
            }
            mergeState(
              ext,
              -double.infinity,
              _logAddExp(state.pBlank + lp, state.pNonBlank + lp),
              nextLm,
            );
          }
        }
      }

      // Prune to top [beamWidth] prefixes by combined acoustic + lexicon score
      final sorted = nextBeams.entries.toList()
        ..sort((a, b) => b.value.totalScore.compareTo(a.value.totalScore));
      beams = {
        for (final e in sorted.take(beamWidth)) e.key: e.value,
      };
    }

    if (beams.isEmpty) return '';

    // Finalize: score the trailing word of each surviving beam against the lexicon
    String bestText = '';
    double bestScore = -double.infinity;
    for (final entry in beams.entries) {
      final text = entry.key.trim();
      var score = entry.value.totalScore;
      if (lexicon != null && text.isNotEmpty && !entry.key.endsWith(' ')) {
        final lastSpace = text.lastIndexOf(' ');
        final lastWord = lastSpace >= 0 ? text.substring(lastSpace + 1) : text;
        score += lmWeight * lexicon.wordBonus(lastWord);
      }
      if (score > bestScore) {
        bestScore = score;
        bestText = text;
      }
    }

    return bestText.replaceAll(RegExp(r'\s+'), ' ').trim();
  }
}
