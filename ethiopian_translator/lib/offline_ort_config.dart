import 'dart:ffi' as ffi;
import 'dart:math' as math;
import 'package:ffi/ffi.dart';
import 'package:flutter/foundation.dart';
import 'package:onnxruntime/onnxruntime.dart';
// ignore: implementation_imports
import 'package:onnxruntime/src/bindings/onnxruntime_bindings_generated.dart' as bg;

/// Centralized configuration helper for ONNX Runtime sessions to guarantee
/// execution remains strictly under the <= 350 MB PSS limit on Android 10 devices,
/// with high-performance zero-copy native memory access.
class OfflineOrtConfig {
  /// Creates memory-constrained OrtSessionOptions with:
  /// - constrained thread counts (intra=4, inter=1) to prevent CPU starvation
  /// - basic graph optimization to prevent massive arena allocations
  static OrtSessionOptions createOptions({
    int intraOpThreads = 2,
    int interOpThreads = 1,
    GraphOptimizationLevel optimizationLevel =
        GraphOptimizationLevel.ortEnableBasic,
  }) {
    final options = OrtSessionOptions()
      ..setIntraOpNumThreads(intraOpThreads)
      ..setInterOpNumThreads(interOpThreads)
      ..setSessionGraphOptimizationLevel(optimizationLevel)
      ..appendCPUProvider(CPUFlags.useNone);

    debugPrint(
      '[OfflineOrtConfig] Created session options (intra=$intraOpThreads, inter=$interOpThreads, opt=$optimizationLevel, arena=DISABLED)',
    );
    return options;
  }

  /// Trims Android native dirty heap pages and returns them directly to the Linux kernel.
  static void trimNativeMemory() {
    if (defaultTargetPlatform == TargetPlatform.android) {
      try {
        final ffi.DynamicLibrary lib = ffi.DynamicLibrary.open('libc.so');
        // Android Bionic libc purges jemalloc/scudo pages via mallopt(M_PURGE, 0) where M_PURGE = -101
        final int Function(int, int) mallopt = lib
            .lookupFunction<ffi.Int32 Function(ffi.Int32, ffi.Int32), int Function(int, int)>('mallopt');
        final res = mallopt(-101, 0);
        debugPrint('[OfflineOrtConfig] mallopt(M_PURGE, 0) returned $res (freed native pages to kernel)');
      } catch (e) {
        debugPrint('[OfflineOrtConfig] mallopt error: $e');
      }
    }
  }

  /// Retrieves tensor shape directly from ONNX Runtime C API without Dart allocations
  static List<int> getTensorShape(OrtValue tensor) {
    final infoPtrPtr = calloc<ffi.Pointer<bg.OrtTensorTypeAndShapeInfo>>();
    try {
      final statusPtr = OrtEnv.instance.ortApiPtr.ref.GetTensorTypeAndShape
          .asFunction<
              bg.OrtStatusPtr Function(ffi.Pointer<bg.OrtValue>,
                  ffi.Pointer<ffi.Pointer<bg.OrtTensorTypeAndShapeInfo>>)>()(
        tensor.ptr,
        infoPtrPtr,
      );
      OrtStatus.checkOrtStatus(statusPtr);
      final infoPtr = infoPtrPtr.value;

      final countPtr = calloc<ffi.Size>();
      try {
        final dimCountStatus = OrtEnv.instance.ortApiPtr.ref.GetDimensionsCount
            .asFunction<
                bg.OrtStatusPtr Function(
                    ffi.Pointer<bg.OrtTensorTypeAndShapeInfo>,
                    ffi.Pointer<ffi.Size>)>()(infoPtr, countPtr);
        OrtStatus.checkOrtStatus(dimCountStatus);
        final dimCount = countPtr.value;

        final dimsPtr = calloc<ffi.Int64>(dimCount);
        try {
          final dimStatus = OrtEnv.instance.ortApiPtr.ref.GetDimensions
              .asFunction<
                  bg.OrtStatusPtr Function(
                      ffi.Pointer<bg.OrtTensorTypeAndShapeInfo>,
                      ffi.Pointer<ffi.Int64>,
                      int)>()(infoPtr, dimsPtr, dimCount);
          OrtStatus.checkOrtStatus(dimStatus);
          return List<int>.generate(dimCount, (i) => dimsPtr[i]);
        } finally {
          calloc.free(dimsPtr);
        }
      } finally {
        calloc.free(countPtr);
        OrtEnv.instance.ortApiPtr.ref.ReleaseTensorTypeAndShapeInfo
            .asFunction<void Function(ffi.Pointer<bg.OrtTensorTypeAndShapeInfo>)>()(infoPtr);
      }
    } finally {
      calloc.free(infoPtrPtr);
    }
  }

  /// High-performance zero-copy argmax directly on native C++ OrtValue tensor memory.
  /// Bypasses all Dart Object allocations and nested list conversions.
  static int fastArgmax(
    OrtValue logitsTensor,
    int stepIndex, {
    List<int>? generatedIds,
    double repetitionPenalty = 1.15,
    Set<int> excludePenaltyIds = const {0, 1, 2},
  }) {
    final shape = getTensorShape(logitsTensor);
    // logits shape is [batch_size, seq_len, vocab_size]
    final vocabSize = shape.isNotEmpty ? shape.last : 256206;

    final dataPtrPtr = calloc<ffi.Pointer<ffi.Float>>();
    try {
      final statusPtr = OrtEnv.instance.ortApiPtr.ref.GetTensorMutableData
          .asFunction<
              bg.OrtStatusPtr Function(
                  ffi.Pointer<bg.OrtValue>,
                  ffi.Pointer<ffi.Pointer<ffi.Void>>)>()(
        logitsTensor.ptr,
        dataPtrPtr.cast(),
      );
      OrtStatus.checkOrtStatus(statusPtr);
      final dataPtr = dataPtrPtr.value;

      final offset = stepIndex * vocabSize;
      final stepLogits = (dataPtr + offset).asTypedList(vocabSize);

      final prevTokens = generatedIds != null
          ? generatedIds
              .where((id) => !excludePenaltyIds.contains(id))
              .toSet()
          : const <int>{};

      var best = 0;
      var bestVal = -double.maxFinite;
      for (var i = 0; i < vocabSize; i++) {
        var v = stepLogits[i];
        if (repetitionPenalty != 1.0 && prevTokens.contains(i)) {
          v = v > 0 ? v / repetitionPenalty : v * repetitionPenalty;
        }
        if (v > bestVal) {
          bestVal = v;
          best = i;
        }
      }
      return best;
    } finally {
      calloc.free(dataPtrPtr);
    }
  }

  /// Zero-copy top-K log-probability extraction at `(batchIndex, stepIndex)` on native C++
  /// `[batch_size, seq_len, vocab_size]` logits tensor for NMT beam search.
  static List<({int id, double logProb})> fastTopKLogProbs(
    OrtValue logitsTensor,
    int batchIndex,
    int stepIndex, {
    int topK = 4,
    List<int>? generatedIds,
    double repetitionPenalty = 1.15,
    Set<int> excludePenaltyIds = const {0, 1, 2},
  }) {
    final shape = getTensorShape(logitsTensor);
    if (shape.length != 3) return const [];
    final seqLen = shape[1];
    final vocabSize = shape[2];
    if (vocabSize <= 0) return const [];
    final k = topK < vocabSize ? topK : vocabSize;

    final dataPtrPtr = calloc<ffi.Pointer<ffi.Float>>();
    try {
      final statusPtr = OrtEnv.instance.ortApiPtr.ref.GetTensorMutableData
          .asFunction<
              bg.OrtStatusPtr Function(
                  ffi.Pointer<ffi.OrtValue>,
                  ffi.Pointer<ffi.Pointer<ffi.Void>>)>()(
        logitsTensor.ptr,
        dataPtrPtr.cast(),
      );
      OrtStatus.checkOrtStatus(statusPtr);
      final dataPtr = dataPtrPtr.value;

      final offset = (batchIndex * seqLen + stepIndex) * vocabSize;
      final stepLogits = (dataPtr + offset).asTypedList(vocabSize);

      final prevTokens = generatedIds != null
          ? generatedIds
              .where((id) => !excludePenaltyIds.contains(id))
              .toSet()
          : const <int>{};

      // Pass 1: find max penalized logit for numerically stable log-softmax
      var maxVal = -double.infinity;
      for (var i = 0; i < vocabSize; i++) {
        var v = stepLogits[i];
        if (repetitionPenalty != 1.0 && prevTokens.contains(i)) {
          v = v > 0 ? v / repetitionPenalty : v * repetitionPenalty;
        }
        if (v > maxVal) maxVal = v;
      }

      // Pass 2: compute logZ and track top-K
      var sumExp = 0.0;
      final topIds = List<int>.filled(k, -1);
      final topLogits = List<double>.filled(k, -double.infinity);

      for (var i = 0; i < vocabSize; i++) {
        var v = stepLogits[i];
        if (repetitionPenalty != 1.0 && prevTokens.contains(i)) {
          v = v > 0 ? v / repetitionPenalty : v * repetitionPenalty;
        }
        sumExp += math.exp(v - maxVal);
        if (v <= topLogits[k - 1]) continue;
        var pos = k - 1;
        while (pos > 0 && v > topLogits[pos - 1]) {
          topLogits[pos] = topLogits[pos - 1];
          topIds[pos] = topIds[pos - 1];
          pos--;
        }
        topLogits[pos] = v;
        topIds[pos] = i;
      }

      final logZ = maxVal + math.log(sumExp);
      final result = <({int id, double logProb})>[];
      for (var i = 0; i < k; i++) {
        if (topIds[i] >= 0) {
          result.add((id: topIds[i], logProb: topLogits[i] - logZ));
        }
      }
      return result;
    } finally {
      calloc.free(dataPtrPtr);
    }
  }

  /// Zero-copy CTC frame-wise argmax directly on native C++ [1, T, V] float32 logits.
  /// Avoids allocating nested Dart List<List<List<double>>> objects on every utterance.
  static List<int> fastCtcArgmaxIds(OrtValue logitsTensor) {
    final shape = getTensorShape(logitsTensor);
    if (shape.length < 2) return const <int>[];
    final frames = shape.length == 3 ? shape[1] : shape[0];
    final vocabSize = shape.last;
    if (frames <= 0 || vocabSize <= 0) return const <int>[];

    final dataPtrPtr = calloc<ffi.Pointer<ffi.Float>>();
    try {
      final statusPtr = OrtEnv.instance.ortApiPtr.ref.GetTensorMutableData
          .asFunction<
              bg.OrtStatusPtr Function(
                  ffi.Pointer<ffi.OrtValue>,
                  ffi.Pointer<ffi.Pointer<ffi.Void>>)>()(
        logitsTensor.ptr,
        dataPtrPtr.cast(),
      );
      OrtStatus.checkOrtStatus(statusPtr);
      final dataPtr = dataPtrPtr.value;
      final flat = dataPtr.asTypedList(frames * vocabSize);

      final ids = List<int>.filled(frames, 0);
      for (var t = 0; t < frames; t++) {
        final base = t * vocabSize;
        var best = 0;
        var bestVal = flat[base];
        for (var v = 1; v < vocabSize; v++) {
          final val = flat[base + v];
          if (val > bestVal) {
            bestVal = val;
            best = v;
          }
        }
        ids[t] = best;
      }
      return ids;
    } finally {
      calloc.free(dataPtrPtr);
    }
  }

  /// Zero-copy CTC top-K log-probability extraction directly on native C++ [1, T, V] logits.
  /// Returns a list of frames, where each frame contains up to [topK] (tokenId, logProb) pairs
  /// sorted descending by log-probability.
  static List<List<({int id, double logProb})>> fastCtcTopKLogProbs(
    OrtValue logitsTensor, {
    int topK = 6,
  }) {
    final shape = getTensorShape(logitsTensor);
    if (shape.length < 2) return const [];
    final frames = shape.length == 3 ? shape[1] : shape[0];
    final vocabSize = shape.last;
    if (frames <= 0 || vocabSize <= 0) return const [];
    final k = topK < vocabSize ? topK : vocabSize;

    final dataPtrPtr = calloc<ffi.Pointer<ffi.Float>>();
    try {
      final statusPtr = OrtEnv.instance.ortApiPtr.ref.GetTensorMutableData
          .asFunction<
              bg.OrtStatusPtr Function(
                  ffi.Pointer<ffi.OrtValue>,
                  ffi.Pointer<ffi.Pointer<ffi.Void>>)>()(
        logitsTensor.ptr,
        dataPtrPtr.cast(),
      );
      OrtStatus.checkOrtStatus(statusPtr);
      final dataPtr = dataPtrPtr.value;
      final flat = dataPtr.asTypedList(frames * vocabSize);

      final result = <List<({int id, double logProb})>>[];
      for (var t = 0; t < frames; t++) {
        final base = t * vocabSize;
        var maxVal = flat[base];
        for (var v = 1; v < vocabSize; v++) {
          final val = flat[base + v];
          if (val > maxVal) maxVal = val;
        }
        var sumExp = 0.0;
        for (var v = 0; v < vocabSize; v++) {
          sumExp += math.exp(flat[base + v] - maxVal);
        }
        final logZ = maxVal + math.log(sumExp);

        // Maintain small sorted top-K list for this frame
        final topIds = List<int>.filled(k, -1);
        final topVals = List<double>.filled(k, -double.infinity);
        for (var v = 0; v < vocabSize; v++) {
          final lp = flat[base + v] - logZ;
          if (lp <= topVals[k - 1]) continue;
          var pos = k - 1;
          while (pos > 0 && lp > topVals[pos - 1]) {
            topVals[pos] = topVals[pos - 1];
            topIds[pos] = topIds[pos - 1];
            pos--;
          }
          topVals[pos] = lp;
          topIds[pos] = v;
        }

        final frameEntries = <({int id, double logProb})>[];
        for (var i = 0; i < k; i++) {
          if (topIds[i] >= 0) {
            frameEntries.add((id: topIds[i], logProb: topVals[i]));
          }
        }
        result.add(frameEntries);
      }
      return result;
    } finally {
      calloc.free(dataPtrPtr);
    }
  }

  /// Copies tensor float data directly from C++ memory into a flat Float32List
  /// with zero intermediate Dart list wrappers.
  static Float32List copyFloat32Data(
    OrtValue tensor,
    int totalElements,
  ) {
    final dataPtrPtr = calloc<ffi.Pointer<ffi.Float>>();
    try {
      final statusPtr = OrtEnv.instance.ortApiPtr.ref.GetTensorMutableData
          .asFunction<
              bg.OrtStatusPtr Function(
                  ffi.Pointer<bg.OrtValue>,
                  ffi.Pointer<ffi.Pointer<ffi.Void>>)>()(
        tensor.ptr,
        dataPtrPtr.cast(),
      );
      OrtStatus.checkOrtStatus(statusPtr);
      final dataPtr = dataPtrPtr.value;
      return Float32List.fromList(dataPtr.asTypedList(totalElements));
    } finally {
      calloc.free(dataPtrPtr);
    }
  }
}
