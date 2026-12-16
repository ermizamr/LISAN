import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:ethiopian_translator/offline_nllb_translator.dart';

void main() {
  group('NllbBeamSearch', () {
    test('beamWidth=2 beats greedy when step-1 runner-up leads to stronger continuation', () {
      // Prompt: [eos=2, targetLang=100]
      final start = [
        const NllbBeamHypothesis(tokens: [2, 100], logProbSum: 0.0),
      ];

      // Step 1: token 10 has 0.55 (greedy pick), token 20 has 0.45 (runner-up)
      final step1 = NllbBeamSearch.expandBeams(
        start,
        [
          [
            (id: 10, logProb: math.log(0.55)),
            (id: 20, logProb: math.log(0.45)),
          ],
        ],
        beamWidth: 2,
      );
      expect(step1.active.length, 2);
      expect(step1.finished, isEmpty);

      // Step 2:
      // - Beam 0 ([..., 10]) hits a poor continuation: token 11 at 0.20
      // - Beam 1 ([..., 20]) hits a strong continuation: token 21 at 0.90
      final step2 = NllbBeamSearch.expandBeams(
        step1.active,
        [
          [(id: 11, logProb: math.log(0.20)), (id: 2, logProb: math.log(0.10))],
          [(id: 21, logProb: math.log(0.90)), (id: 2, logProb: math.log(0.05))],
        ],
        beamWidth: 2,
      );

      // Step 3: finish best beam [2, 100, 20, 21] with EOS (2)
      final step3 = NllbBeamSearch.expandBeams(
        step2.active,
        [
          [(id: 2, logProb: math.log(0.95))],
          [(id: 2, logProb: math.log(0.50))],
        ],
        beamWidth: 2,
      );

      final allFinished = [...step2.finished, ...step3.finished];
      final best = NllbBeamSearch.selectBest(step3.active, allFinished);
      expect(best.tokens, [2, 100, 20, 21, 2]);
      expect(best.finished, isTrue);
    });

    test('GNMT length normalization prevents premature 1-token truncation', () {
      const shortBad = NllbBeamHypothesis(
        tokens: [2, 100, 10, 2],
        logProbSum: -2.0,
        finished: true,
      );
      const longerGood = NllbBeamHypothesis(
        tokens: [2, 100, 20, 21, 22, 23, 2],
        logProbSum: -2.5,
        finished: true,
      );

      expect(
        longerGood.normalizedScore() > shortBad.normalizedScore(),
        isTrue,
      );
    });
  });
}
