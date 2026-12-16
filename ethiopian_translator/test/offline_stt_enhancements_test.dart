import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:ethiopian_translator/offline_ctc_beam_decoder.dart';
import 'package:ethiopian_translator/offline_vad_service.dart';

void main() {
  group('OfflineCtcBeamDecoder', () {
    test('lexicon resolves close Amharic fidel tie over greedy typo', () {
      // Vocab: 0=blank, 1='ሰ', 2='ላ', 3='ለ', 4='ም', 5='|'
      const vocab = ['[PAD]', 'ሰ', 'ላ', 'ለ', 'ም', '|'];
      final lexicon = OfflineLexicon.fromWordList('amh', ['ሰላም', 'እንዴት']);

      // Frame 2 has a narrow acoustic tie: 'ለ' (0.52) slightly edges 'ላ' (0.48)
      final frames = [
        [(id: 1, logProb: math.log(0.95)), (id: 0, logProb: math.log(0.05))],
        [(id: 3, logProb: math.log(0.52)), (id: 2, logProb: math.log(0.48))],
        [(id: 4, logProb: math.log(0.95)), (id: 0, logProb: math.log(0.05))],
      ];

      final withLexicon = OfflineCtcBeamDecoder.decodeTopKFrames(
        frames,
        vocabulary: vocab,
        blankId: 0,
        lexicon: lexicon,
      );
      expect(withLexicon, 'ሰላም');

      final withoutLexicon = OfflineCtcBeamDecoder.decodeTopKFrames(
        frames,
        vocabulary: vocab,
        blankId: 0,
      );
      expect(withoutLexicon, 'ሰለም');
    });

    test('preserves Afaan Oromo long vowels separated by blank and ignores [UNK] tag', () {
      // Vocab: 0=[PAD], 1='n', 2='a', 3='g', 4='[UNK]', 5='[ORM]'
      const vocab = ['[PAD]', 'n', 'a', 'g', '[UNK]', '[ORM]'];
      final detectedLangs = <String>[];

      // 'n', 'a', 'g', 'a', [PAD], 'a' -> 'nagaa' (with [UNK] and [ORM] emitted)
      final frames = [
        [(id: 4, logProb: math.log(0.9))], // [UNK] must NOT count as a language tag
        [(id: 5, logProb: math.log(0.9))], // [ORM] MUST count as a language tag
        [(id: 1, logProb: math.log(0.95))],
        [(id: 2, logProb: math.log(0.95))],
        [(id: 3, logProb: math.log(0.95))],
        [(id: 2, logProb: math.log(0.95))],
        [(id: 0, logProb: math.log(0.95))], // blank separates repeated 'a'
        [(id: 2, logProb: math.log(0.95))],
      ];

      final decoded = OfflineCtcBeamDecoder.decodeTopKFrames(
        frames,
        vocabulary: vocab,
        blankId: 0,
        detectedLangsOut: detectedLangs,
      );
      expect(decoded, 'nagaa');
      expect(detectedLangs, ['[ORM]']);
    });
  });

  group('OfflineVadService.sliceSpeechChunks', () {
    test('returns empty list for pure background noise (all probs below threshold)', () {
      final samples = List<double>.filled(OfflineVadService.chunkSamples * 10, 0.02);
      final probs = List<double>.filled(10, 0.08);
      final sliced = OfflineVadService.sliceSpeechChunks(samples, probs);
      expect(sliced, isEmpty);
    });

    test('preserves lead and tail padding around active speech chunks', () {
      final samples = List<double>.generate(
        OfflineVadService.chunkSamples * 20,
        (i) => i.toDouble(),
      );
      final probs = List<double>.filled(20, 0.05);
      probs[8] = 0.85;
      probs[9] = 0.90;
      probs[10] = 0.72;

      final sliced = OfflineVadService.sliceSpeechChunks(
        samples,
        probs,
        leadPadChunks: 2,
        tailPadChunks: 3,
      );
      // Expect chunks 6..13 inclusive = 8 chunks
      expect(sliced.length, 8 * OfflineVadService.chunkSamples);
      expect(sliced.first, 6 * OfflineVadService.chunkSamples.toDouble());
    });
  });
}
