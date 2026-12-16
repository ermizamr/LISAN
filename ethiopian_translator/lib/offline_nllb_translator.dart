import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:onnxruntime/onnxruntime.dart';
import 'package:path_provider/path_provider.dart';
import 'offline_ort_config.dart';

import 'offline_nllb_tokenizer.dart';
import 'offline_translation_memory.dart';

/// NLLB language token → FLORES-200 language code mapping.
/// These are the language tokens used in the tokenizer vocabulary.
const Map<String, String> kNllbLangTokens = {
  'amh': 'amh_Ethi',
  'orm': 'gaz_Latn',
  'tir': 'tir_Ethi',
  'som': 'som_Latn',
  'eng': 'eng_Latn',
};

/// Single beam hypothesis during NLLB autoregressive decoding.
class NllbBeamHypothesis {
  final List<int> tokens;
  final double logProbSum;
  final bool finished;

  const NllbBeamHypothesis({
    required this.tokens,
    required this.logProbSum,
    this.finished = false,
  });

  /// Number of generated tokens excluding the 2-token prompt (`[</s>, targetLangId]`).
  int get generatedLength => tokens.length > 2 ? tokens.length - 2 : 0;

  /// GNMT length-normalized score so shorter/longer translations compare fairly.
  double normalizedScore({double lengthPenalty = 0.8}) {
    final denom = math.pow((5.0 + math.max(1, generatedLength)) / 6.0, lengthPenalty);
    return logProbSum / denom;
  }
}

/// Pure-Dart beam search expansion & selection logic for NLLB (unit-testable without ORT).
class NllbBeamSearch {
  static ({List<NllbBeamHypothesis> active, List<NllbBeamHypothesis> finished})
      expandBeams(
    List<NllbBeamHypothesis> active,
    List<List<({int id, double logProb})>> topKPerBeam, {
    int beamWidth = 2,
    int eosId = 2,
    int padId = 1,
    double lengthPenalty = 0.8,
  }) {
    final candidates = <NllbBeamHypothesis>[];
    for (var b = 0; b < active.length && b < topKPerBeam.length; b++) {
      final beam = active[b];
      for (final cand in topKPerBeam[b]) {
        final isEnd = cand.id == eosId || cand.id == padId;
        candidates.add(
          NllbBeamHypothesis(
            tokens: [...beam.tokens, cand.id],
            logProbSum: beam.logProbSum + cand.logProb,
            finished: isEnd,
          ),
        );
      }
    }

    candidates.sort(
      (a, b) => b
          .normalizedScore(lengthPenalty: lengthPenalty)
          .compareTo(a.normalizedScore(lengthPenalty: lengthPenalty)),
    );

    final nextActive = <NllbBeamHypothesis>[];
    final newlyFinished = <NllbBeamHypothesis>[];
    for (final c in candidates) {
      if (c.finished) {
        newlyFinished.add(c);
      } else if (nextActive.length < beamWidth) {
        nextActive.add(c);
      }
      if (nextActive.length >= beamWidth && newlyFinished.length >= beamWidth) {
        break;
      }
    }
    return (active: nextActive, finished: newlyFinished);
  }

  static NllbBeamHypothesis selectBest(
    List<NllbBeamHypothesis> active,
    List<NllbBeamHypothesis> finished, {
    double lengthPenalty = 0.8,
  }) {
    final pool = finished.isNotEmpty ? finished : active;
    pool.sort(
      (a, b) => b
          .normalizedScore(lengthPenalty: lengthPenalty)
          .compareTo(a.normalizedScore(lengthPenalty: lengthPenalty)),
    );
    return pool.first;
  }
}

/// Runs offline NLLB-200 translation using quantized ONNX models.
///
/// Supports:
/// - KV-cached decoding (`decoder_with_past_model_quantized.onnx`) when bundled on device
/// - Batched beam search (`beamWidth = 2` by default) with GNMT length normalization on
///   `decoder_model_quantized.onnx` for smoother Ethiopian-to-Ethiopian phrasing.
class OfflineNllbTranslator {
  static const _encoderAsset =
      'assets/models/nllb/encoder_model_quantized.onnx';
  static const _decoderAsset =
      'assets/models/nllb/decoder_model_quantized.onnx';
  static const _decoderWithPastAsset =
      'assets/models/nllb/decoder_with_past_model_quantized.onnx';

  static const int _bosTokenId = 0; // <s>
  static const int _eosTokenId = 2; // </s>
  static const int _padTokenId = 1; // <pad>
  static const int _maxNewTokens = 64;
  static const int _decoderLayers = 12;

  final OfflineNllbTokenizer _tokenizer = OfflineNllbTokenizer();

  bool get isInitialized => true;

  Future<void> initializeTokenizer() => _tokenizer.initialize();

  Future<void> initialize() async {
    final dir = await getApplicationSupportDirectory();
    await _ensureModel(dir, _encoderAsset, 'nllb_encoder.onnx');
    await _ensureModel(dir, _decoderAsset, 'nllb_decoder.onnx');
    await _tokenizer.initialize();
  }


  Future<File> _ensureModel(
    Directory dir,
    String asset,
    String filename,
  ) async {
    // 1. Check app support directory (fast ext4 internal flash storage)
    final file = File('${dir.path}/$filename');
    if (await file.exists() && await file.length() > 50000000) {
      debugPrint('[Offline NMT] Using fast internal flash model: ${file.path} (${await file.length()} bytes)');
      return file;
    }

    // 2. Check external sdcard candidates, copy to internal storage for high-speed I/O
    final externalCandidates = [
      File('/sdcard/lisan_models/nllb/$filename'),
      File('/sdcard/lisan_models/nllb/${filename.replaceAll('nllb_', '').replaceAll('.onnx', '_model_quantized.onnx')}'),
      File('/sdcard/lisan_models/nllb/${filename.replaceAll('nllb_', '')}'),
    ];
    for (final ext in externalCandidates) {
      if (await ext.exists()) {
        debugPrint('[Offline NMT] Migrating model from sdcard (${ext.path}) to internal storage (${file.path})...');
        await ext.copy(file.path);
        debugPrint('[Offline NMT] Migration complete: ${file.path} (${await file.length()} bytes) ✓');
        return file;
      }
    }

    // 3. Fallback: try loading from assets
    try {
      final bytes = await rootBundle.load(asset);
      await file.writeAsBytes(bytes.buffer.asUint8List(), flush: true);
      return file;
    } catch (e) {
      debugPrint('[Offline NMT] Asset note for $filename: $e');
      throw StateError('Model $filename not found on internal storage, /sdcard, or assets');
    }
  }

  Future<File?> _findOptionalModel(
    Directory dir,
    String asset,
    String filename,
  ) async {
    final file = File('${dir.path}/$filename');
    if (await file.exists() && await file.length() > 10000000) {
      return file;
    }
    final externalCandidates = [
      File('/sdcard/lisan_models/nllb/$filename'),
      File('/sdcard/lisan_models/nllb/${filename.replaceAll('nllb_', '').replaceAll('.onnx', '_model_quantized.onnx')}'),
      File('/sdcard/lisan_models/nllb/decoder_with_past_model_quantized.onnx'),
    ];
    for (final ext in externalCandidates) {
      if (await ext.exists()) {
        await ext.copy(file.path);
        return file;
      }
    }
    try {
      final bytes = await rootBundle.load(asset);
      await file.writeAsBytes(bytes.buffer.asUint8List(), flush: true);
      return file;
    } catch (_) {
      return null;
    }
  }

  /// Translate [text] from [sourceLang] to [targetLang].
  /// Lang codes are backend keys: 'amh', 'orm', 'tir', 'som', 'eng'.
  Future<String> translate(
    String text, {
    required String sourceLang,
    required String targetLang,
    int beamWidth = 2,
  }) async {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return '';

    // If source and target languages are identical, return unchanged text
    if (sourceLang == targetLang) {
      return trimmed;
    }

    final dir = await getApplicationSupportDirectory();
    final encoderFile = await _ensureModel(dir, _encoderAsset, 'nllb_encoder.onnx');
    final decoderFile = await _ensureModel(dir, _decoderAsset, 'nllb_decoder.onnx');
    final decoderWithPastFile = await _findOptionalModel(
      dir,
      _decoderWithPastAsset,
      'nllb_decoder_with_past.onnx',
    );

    final sourceToken =
        kNllbLangTokens[sourceLang] ??
        (throw ArgumentError('Unknown source lang: $sourceLang'));
    final targetToken =
        kNllbLangTokens[targetLang] ??
        (throw ArgumentError('Unknown target lang: $targetLang'));

    // Normalize source text before feeding into NLLB tokenizer
    final inputToEncode = OfflineTranslationMemory.normalizeForNmt(trimmed, sourceLang);
    if (inputToEncode != trimmed) {
      debugPrint('[Offline NMT] Pre-normalized ($sourceLang): "$trimmed" -> "$inputToEncode"');
    }

    // 1. Tokenize source
    final inputIds = await _tokenizer.encode(inputToEncode, sourceToken);
    final seqLen = inputIds.length;

    // 2. Sequential Step 1: Run Encoder Session (with 4 threads on big cores)
    final inputIdsTensor = _int64Tensor(inputIds, [1, seqLen]);
    final attentionMask = _int64Tensor(List.filled(seqLen, 1), [1, seqLen]);

    Float32List? encoderHiddenFloats;
    final encOptions = OfflineOrtConfig.createOptions(
      intraOpThreads: 4,
      interOpThreads: 1,
    );
    OrtSession? encoderSession;
    try {
      debugPrint('[Offline NMT] [Governor] Allocating encoder session (intra=4)...');
      encoderSession = OrtSession.fromFile(encoderFile, encOptions);
      final encRunOptions = OrtRunOptions();
      try {
        final encoderOutputs = encoderSession.run(
          encRunOptions,
          {
            'input_ids': inputIdsTensor,
            'attention_mask': attentionMask,
          },
        );
        if (encoderOutputs.isNotEmpty && encoderOutputs.first != null) {
          encoderHiddenFloats = OfflineOrtConfig.copyFloat32Data(
            encoderOutputs.first!,
            1 * seqLen * 1024,
          );
        }
        for (final out in encoderOutputs) {
          out?.release();
        }
      } finally {
        encRunOptions.release();
      }
    } finally {
      encoderSession?.release();
      encoderSession = null;
      encOptions.release();
      inputIdsTensor.release();
      OfflineOrtConfig.trimNativeMemory();
      debugPrint('[Offline NMT] [Governor] Encoder freed & native heap trimmed ✓');
    }

    if (encoderHiddenFloats == null) {
      attentionMask.release();
      throw StateError('Encoder produced null hidden states');
    }

    // 3. Sequential Step 2: Prepare Target Framing & Decode
    final targetLangId = _tokenizer.tokenToId(targetToken) ?? _bosTokenId;
    final excludePenaltyIds = {_bosTokenId, _padTokenId, _eosTokenId, targetLangId};
    final effectiveBeamWidth = beamWidth < 1 ? 1 : (beamWidth > 4 ? 4 : beamWidth);

    List<int> bestTokens;
    if (decoderWithPastFile != null && effectiveBeamWidth == 1) {
      bestTokens = _decodeWithKvCache(
        decoderFile: decoderFile,
        decoderWithPastFile: decoderWithPastFile,
        encoderHiddenFloats: encoderHiddenFloats,
        attentionMask: attentionMask,
        seqLen: seqLen,
        targetLangId: targetLangId,
        excludePenaltyIds: excludePenaltyIds,
      );
    } else {
      bestTokens = _decodeBatchedBeam(
        decoderFile: decoderFile,
        encoderHiddenFloats: encoderHiddenFloats,
        seqLen: seqLen,
        targetLangId: targetLangId,
        beamWidth: effectiveBeamWidth,
        excludePenaltyIds: excludePenaltyIds,
      );
    }

    attentionMask.release();
    OfflineOrtConfig.trimNativeMemory();

    // 5. Decode generated tokens (skip initial prompt [2, targetLangId])
    final resultTokens = bestTokens.length > 2 ? bestTokens.sublist(2) : bestTokens;
    final rawTranslated = await _tokenizer.decode(resultTokens);
    return OfflineTranslationMemory.postprocess(
      rawTranslated,
      sourceLang: sourceLang,
      targetLang: targetLang,
    );
  }

  /// Batched beam search (`beamWidth = 2` default) over `decoder_model_quantized.onnx`.
  /// Runs all active beams in a single ONNX session call per decoding step.
  List<int> _decodeBatchedBeam({
    required File decoderFile,
    required Float32List encoderHiddenFloats,
    required int seqLen,
    required int targetLangId,
    required int beamWidth,
    required Set<int> excludePenaltyIds,
  }) {
    final initialPrompt = <int>[_eosTokenId, targetLangId];
    var active = <NllbBeamHypothesis>[
      NllbBeamHypothesis(tokens: initialPrompt, logProbSum: 0.0),
    ];
    final finished = <NllbBeamHypothesis>[];

    final decOptions = OfflineOrtConfig.createOptions(
      intraOpThreads: 4,
      interOpThreads: 1,
    );
    OrtSession? decoderSession;
    try {
      debugPrint('[Offline NMT] [Governor] Allocating decoder session (beam=$beamWidth, intra=4)...');
      decoderSession = OrtSession.fromFile(decoderFile, decOptions);
      final decRunOptions = OrtRunOptions();
      try {
        for (var step = 0; step < _maxNewTokens && active.isNotEmpty; step++) {
          final b = active.length;
          final curLen = active.first.tokens.length;

          // Pack batched decoder_input_ids [B, curLen]
          final flatIds = Int64List(b * curLen);
          for (var i = 0; i < b; i++) {
            final toks = active[i].tokens;
            for (var j = 0; j < curLen; j++) {
              flatIds[i * curLen + j] = toks[j];
            }
          }

          // Tile encoder hidden states [B, seqLen, 1024] and mask [B, seqLen]
          final hiddenPerBeam = seqLen * 1024;
          final tiledHidden = Float32List(b * hiddenPerBeam);
          for (var i = 0; i < b; i++) {
            tiledHidden.setRange(i * hiddenPerBeam, (i + 1) * hiddenPerBeam, encoderHiddenFloats);
          }
          final tiledMask = Int64List(b * seqLen)..fillRange(0, b * seqLen, 1);

          final decoderInputIds = OrtValueTensor.createTensorWithDataList(flatIds, [b, curLen]);
          final batchMask = OrtValueTensor.createTensorWithDataList(tiledMask, [b, seqLen]);
          final batchHidden = OrtValueTensor.createTensorWithDataList(tiledHidden, [b, seqLen, 1024]);

          List<OrtValue?>? stepOutputs;
          try {
            stepOutputs = decoderSession.run(
              decRunOptions,
              {
                'input_ids': decoderInputIds,
                'encoder_attention_mask': batchMask,
                'encoder_hidden_states': batchHidden,
              },
            );
          } finally {
            decoderInputIds.release();
            batchMask.release();
            batchHidden.release();
          }

          if (stepOutputs.isEmpty || stepOutputs.first == null) {
            for (final out in stepOutputs) {
              out?.release();
            }
            break;
          }

          final logitsTensor = stepOutputs.first!;
          for (var i = 1; i < stepOutputs.length; i++) {
            stepOutputs[i]?.release();
          }

          final topKPerBeam = <List<({int id, double logProb})>>[];
          try {
            final topK = beamWidth == 1 ? 1 : beamWidth + 1;
            for (var i = 0; i < b; i++) {
              final toks = active[i].tokens;
              final genIds = toks.length > 2 ? toks.sublist(2) : const <int>[];
              topKPerBeam.add(
                OfflineOrtConfig.fastTopKLogProbs(
                  logitsTensor,
                  i,
                  curLen - 1,
                  topK: topK,
                  generatedIds: genIds,
                  excludePenaltyIds: excludePenaltyIds,
                ),
              );
            }
          } finally {
            logitsTensor.release();
          }

          final expanded = NllbBeamSearch.expandBeams(
            active,
            topKPerBeam,
            beamWidth: beamWidth,
            eosId: _eosTokenId,
            padId: _padTokenId,
          );
          active = expanded.active;
          finished.addAll(expanded.finished);

          if (finished.length >= beamWidth && active.isEmpty) {
            break;
          }
        }
      } finally {
        decRunOptions.release();
      }
    } finally {
      decoderSession?.release();
      decOptions.release();
      debugPrint('[Offline NMT] [Governor] Decoder freed ✓');
    }

    if (active.isEmpty && finished.isEmpty) return initialPrompt;
    return NllbBeamSearch.selectBest(active, finished).tokens;
  }

  /// KV-cached autoregressive decoding using `decoder_model` (step 0) +
  /// `decoder_with_past_model` (steps 1..N) to avoid O(T^2) prefix recomputation.
  List<int> _decodeWithKvCache({
    required File decoderFile,
    required File decoderWithPastFile,
    required Float32List encoderHiddenFloats,
    required OrtValueTensor attentionMask,
    required int seqLen,
    required int targetLangId,
    required Set<int> excludePenaltyIds,
  }) {
    final currIds = <int>[_eosTokenId, targetLangId];
    final hiddenTensor = OrtValueTensor.createTensorWithDataList(
      [encoderHiddenFloats],
      [1, seqLen, 1024],
    );

    final decOptions = OfflineOrtConfig.createOptions(intraOpThreads: 4, interOpThreads: 1);
    final pastOptions = OfflineOrtConfig.createOptions(intraOpThreads: 4, interOpThreads: 1);
    OrtSession? initSession;
    OrtSession? pastSession;
    final encoderKv = <String, OrtValue>{};
    var decoderKv = <String, OrtValue>{};

    try {
      initSession = OrtSession.fromFile(decoderFile, decOptions);
      final runOptions = OrtRunOptions();
      try {
        // Step 0: run full decoder on [</s>, targetLangId] to populate encoder + decoder KV caches
        final initIds = _int64Tensor(currIds, [1, currIds.length]);
        List<OrtValue?> step0;
        try {
          step0 = initSession.run(runOptions, {
            'input_ids': initIds,
            'encoder_attention_mask': attentionMask,
            'encoder_hidden_states': hiddenTensor,
          });
        } finally {
          initIds.release();
        }

        if (step0.isEmpty || step0.first == null) {
          for (final out in step0) {
            out?.release();
          }
          return currIds;
        }

        final firstToken = OfflineOrtConfig.fastArgmax(
          step0.first!,
          currIds.length - 1,
          generatedIds: const <int>[],
          excludePenaltyIds: excludePenaltyIds,
        );
        step0.first!.release();
        currIds.add(firstToken);

        // Optimum M2M100 decoder outputs: [logits, (dec.k, dec.v, enc.k, enc.v) * 12]
        if (firstToken == _eosTokenId ||
            firstToken == _padTokenId ||
            step0.length < 1 + _decoderLayers * 4) {
          for (var i = 1; i < step0.length; i++) {
            step0[i]?.release();
          }
          return currIds;
        }

        for (var l = 0; l < _decoderLayers; l++) {
          final base = 1 + l * 4;
          decoderKv['past_key_values.$l.decoder.key'] = step0[base]!;
          decoderKv['past_key_values.$l.decoder.value'] = step0[base + 1]!;
          encoderKv['past_key_values.$l.encoder.key'] = step0[base + 2]!;
          encoderKv['past_key_values.$l.encoder.value'] = step0[base + 3]!;
        }

        // Release initial decoder session & encoder hidden states before loading past session
        initSession.release();
        initSession = null;

        pastSession = OrtSession.fromFile(decoderWithPastFile, pastOptions);
        for (var step = 1; step < _maxNewTokens; step++) {
          final stepId = _int64Tensor([currIds.last], [1, 1]);
          final inputs = <String, OrtValue>{
            'input_ids': stepId,
            'encoder_attention_mask': attentionMask,
            ...decoderKv,
            ...encoderKv,
          };

          List<OrtValue?> stepOut;
          try {
            stepOut = pastSession.run(runOptions, inputs);
          } finally {
            stepId.release();
          }

          // Release previous step's decoder KV tensors
          for (final kv in decoderKv.values) {
            kv.release();
          }
          decoderKv = <String, OrtValue>{};

          if (stepOut.isEmpty || stepOut.first == null) {
            for (final out in stepOut) {
              out?.release();
            }
            break;
          }

          final nextToken = OfflineOrtConfig.fastArgmax(
            stepOut.first!,
            0,
            generatedIds: currIds.sublist(2),
            excludePenaltyIds: excludePenaltyIds,
          );
          stepOut.first!.release();
          currIds.add(nextToken);

          if (nextToken == _eosTokenId ||
              nextToken == _padTokenId ||
              stepOut.length < 1 + _decoderLayers * 2) {
            for (var i = 1; i < stepOut.length; i++) {
              stepOut[i]?.release();
            }
            break;
          }

          for (var l = 0; l < _decoderLayers; l++) {
            final base = 1 + l * 2;
            decoderKv['past_key_values.$l.decoder.key'] = stepOut[base]!;
            decoderKv['past_key_values.$l.decoder.value'] = stepOut[base + 1]!;
          }
        }
      } finally {
        runOptions.release();
      }
    } finally {
      for (final kv in decoderKv.values) {
        kv.release();
      }
      for (final kv in encoderKv.values) {
        kv.release();
      }
      hiddenTensor.release();
      initSession?.release();
      pastSession?.release();
      decOptions.release();
      pastOptions.release();
    }

    return currIds;
  }


  OrtValueTensor _int64Tensor(List<int> data, List<int> shape) {
    final typed = Int64List.fromList(data);
    return OrtValueTensor.createTensorWithDataList(typed, shape);
  }

  void dispose() {
    OfflineOrtConfig.trimNativeMemory();
  }

}
