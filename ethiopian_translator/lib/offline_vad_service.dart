import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:onnxruntime/onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

import 'offline_ort_config.dart';

/// On-device Silero VAD v5 (16 kHz) voice activity detector running via ONNX Runtime.
///
/// Looks for `silero_vad.onnx` in `/sdcard/lisan_models/ethio_stt/silero_vad.onnx`
/// first, then app support dir / bundled asset `assets/models/ethio_stt/silero_vad.onnx`.
/// If the model is not present, [extractSpeech] returns `null` so callers can fall back
/// cleanly to energy-based trimming.
class OfflineVadService {
  static const _modelAsset = 'assets/models/ethio_stt/silero_vad.onnx';
  static const _externalPath = '/sdcard/lisan_models/ethio_stt/silero_vad.onnx';
  static const int sampleRate = 16000;
  static const int chunkSamples = 512; // 32 ms frames at 16 kHz mono PCM
  static const int contextSamples = 64; // Silero VAD v5 context window
  static const int _stateLen = 2 * 1 * 128;

  OrtSession? _session;
  bool _attemptedLoad = false;

  bool get isAvailable => _session != null;

  Future<bool> initialize() async {
    if (_session != null) return true;
    if (_attemptedLoad) return false;
    _attemptedLoad = true;

    File? modelFile;
    final externalFile = File(_externalPath);
    if (await externalFile.exists()) {
      modelFile = externalFile;
    } else {
      try {
        final dir = await getApplicationSupportDirectory();
        final localFile = File('${dir.path}/silero_vad.onnx');
        if (await localFile.exists()) {
          modelFile = localFile;
        } else {
          final bytes = await rootBundle.load(_modelAsset);
          await localFile.writeAsBytes(bytes.buffer.asUint8List(), flush: true);
          modelFile = localFile;
        }
      } catch (e) {
        debugPrint('[Offline VAD] silero_vad.onnx not bundled yet ($e); using energy VAD fallback.');
        return false;
      }
    }

    final options = OfflineOrtConfig.createOptions(
      intraOpThreads: 1,
      interOpThreads: 1,
    );
    try {
      _session = OrtSession.fromFile(modelFile, options);
      debugPrint('[Offline VAD] Loaded Silero VAD v5 from ${modelFile.path}');
      return true;
    } catch (e) {
      debugPrint('[Offline VAD] Failed to initialize Silero VAD session: $e');
      _session = null;
      return false;
    } finally {
      options.release();
    }
  }

  /// Extracts active speech from 16 kHz mono PCM samples in [-1.0, 1.0].
  ///
  /// Returns:
  /// - `null` if Silero VAD model is unavailable (caller should use energy fallback).
  /// - Empty list `[]` if Silero VAD ran and detected no speech (prevents noise hallucinations).
  /// - Trimmed speech slice preserving lead/tail margins around detected speech.
  Future<List<double>?> extractSpeech(
    List<double> samples, {
    double speechThreshold = 0.35,
    int leadPadChunks = 5, // ~160 ms
    int tailPadChunks = 7, // ~224 ms
  }) async {
    if (samples.length < chunkSamples) return samples;
    final ready = await initialize();
    if (!ready || _session == null) return null;

    final numChunks = samples.length ~/ chunkSamples;
    final speechProbs = Float32List(numChunks);

    var state = Float32List(_stateLen);
    var context = Float32List(contextSamples);
    final srTensor = OrtValueTensor.createTensorWithDataList(
      Int64List.fromList([sampleRate]),
      [1],
    );
    final runOptions = OrtRunOptions();

    try {
      for (var c = 0; c < numChunks; c++) {
        final window = Float32List(contextSamples + chunkSamples);
        for (var i = 0; i < contextSamples; i++) {
          window[i] = context[i];
        }
        final base = c * chunkSamples;
        for (var i = 0; i < chunkSamples; i++) {
          window[contextSamples + i] = samples[base + i];
        }
        // Carry last 64 samples into next chunk context
        for (var i = 0; i < contextSamples; i++) {
          context[i] = window[window.length - contextSamples + i];
        }

        final inputTensor = OrtValueTensor.createTensorWithDataList(
          window,
          [1, window.length],
        );
        final stateTensor = OrtValueTensor.createTensorWithDataList(
          state,
          [2, 1, 128],
        );

        List<OrtValue?>? outputs;
        try {
          outputs = _session!.run(runOptions, {
            'input': inputTensor,
            'state': stateTensor,
            'sr': srTensor,
          });
          if (outputs.isNotEmpty && outputs[0] != null) {
            final probFloats = OfflineOrtConfig.copyFloat32Data(outputs[0]!, 1);
            speechProbs[c] = probFloats[0];
          }
          if (outputs.length > 1 && outputs[1] != null) {
            state = OfflineOrtConfig.copyFloat32Data(outputs[1]!, _stateLen);
          }
        } finally {
          inputTensor.release();
          stateTensor.release();
          if (outputs != null) {
            for (final out in outputs) {
              out?.release();
            }
          }
        }
      }
    } catch (e) {
      debugPrint('[Offline VAD] Inference error, falling back to energy VAD: $e');
      return null;
    } finally {
      runOptions.release();
      srTensor.release();
    }

    return sliceSpeechChunks(
      samples,
      speechProbs,
      speechThreshold: speechThreshold,
      leadPadChunks: leadPadChunks,
      tailPadChunks: tailPadChunks,
    );
  }

  /// Pure helper (unit-testable without ONNX Runtime) that slices the active speech span
  /// given per-chunk probabilities from Silero VAD.
  static List<double> sliceSpeechChunks(
    List<double> samples,
    List<double> speechProbs, {
    double speechThreshold = 0.35,
    int leadPadChunks = 5,
    int tailPadChunks = 7,
  }) {
    var firstSpeech = -1;
    var lastSpeech = -1;
    for (var c = 0; c < speechProbs.length; c++) {
      if (speechProbs[c] >= speechThreshold) {
        if (firstSpeech == -1) firstSpeech = c;
        lastSpeech = c;
      }
    }
    if (firstSpeech == -1 || lastSpeech == -1) {
      return const <double>[];
    }

    final startChunk = math.max(0, firstSpeech - leadPadChunks);
    final endChunk = math.min(speechProbs.length - 1, lastSpeech + tailPadChunks);
    final startSample = startChunk * chunkSamples;
    final endSample = math.min(samples.length, (endChunk + 1) * chunkSamples);
    return samples.sublist(startSample, endSample);
  }

  void dispose() {
    _session?.release();
    _session = null;
    _attemptedLoad = false;
  }
}
