/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include "dietgpu/learned/GpuLearnedTypes.cuh"

namespace dietgpu {

// Configuration for the learned / context compression mode. Everything is a
// runtime parameter so the kernels stay a single instantiation.
struct LearnedCodecConfig {
    inline LearnedCodecConfig()
        : probBits(kLearnedDefaultProbBits),
          maxAlphabet(256),
          useBypass(false),
          inverseCdfPrecision(-1),
          numInterleaves(32),
          bypassPrecision(kLearnedDefaultBypassPrecision) {}

    inline LearnedCodecConfig(
        uint32_t pb, uint32_t alphabet, bool bypass = false,
        uint32_t bypassPrec = kLearnedDefaultBypassPrecision)
        : probBits(pb),
          maxAlphabet(alphabet),
          useBypass(bypass),
          inverseCdfPrecision(-1),
          numInterleaves(32),
          bypassPrecision(bypassPrec) {}

    // Probability quantization bits, in [kLearnedMinProbBits,
    // kLearnedMaxProbBits]. Each distribution's pdf sums to 2^probBits.
    uint32_t probBits;

    // User symbol alphabet size. With useBypass the coding alphabet is
    // maxAlphabet + 1 (the extra slot is the bypass sentinel), and that total
    // must be <= 2^probBits since every present symbol owns >= 1 slot.
    // Symbols are int32.
    uint32_t maxAlphabet;

    // When true, symbols outside [0, maxAlphabet) or with zero probability in
    // their distribution are coded as the sentinel at index maxAlphabet and
    // their raw value follows in the bitstream as bypassPrecision bits. The
    // decoder recognizes the sentinel itself, so in-range symbols cost nothing
    // extra and no side arrays are needed.
    bool useBypass;

    // Decode inverse-CDF lookup precision (table log q). -1 = auto, tuned by
    // measurement: q ~= log2(alphabet) when several distributions are routed
    // (keeps the row L1-resident), growing toward probBits within a 16 KiB row
    // budget for a single distribution. A value >= probBits forces dense; a
    // smaller value forces a sparse 2^q table plus a bounded linear walk.
    int inverseCdfPrecision;

    // Interleaved states per row (lane-group width).
    //
    // tANS implements 1/2/4/8/32: G lanes share a row's payload cursor while
    // each owns its state and bit container. Measured at 2048 rows (n=1024,
    // dist=64, alphabet=256, pb=12), encode/decode Gsymbol/s: G=1 5.32/4.09,
    // G=8 16.72/17.03, G=32 50.82/40.59. The price is archive size (each lane
    // flushes its own tableLog state): ratio 0.2455 -> 0.2556 (G=8) -> 0.2900
    // (G=32). Default 1 keeps the smallest archive and is byte-identical to the
    // serial coder; G=2 is slower than G=1 (ballot overhead not yet amortized).
    //
    // rANS implements only 32 (one warp per row); other widths are rejected
    // rather than silently ignored. Sub-warp groups target GPU occupancy, but
    // amortized timing (50 calls per sample, no per-call sync) shows encode
    // costs a flat ~14.3 us/call from 8 rows to 2048 rows -- 256x the work for
    // the same time -- so the bottleneck is per-call dispatch, not occupancy,
    // and a sub-warp variant would buy nothing. Revisit if that floor is ever
    // removed.
    uint32_t numInterleaves;

    // Bits used to store a bypassed raw symbol value in the bitstream (16 or
    // 32). 32 round-trips any int32 with no distance limit.
    uint32_t bypassPrecision;
};

// Resolve the inverse-CDF lookup table log q from the requested precision.
uint32_t learnedLookupBits(uint32_t probBits, uint32_t numSlots,
                           uint32_t numDist, int inverseCdfPrecision);

// Build the encode table, per-distribution CDFs, and the decode inverse-CDF
// lookup table from integer frequency tables (the model's PMFs). Init-time
// only. See GpuLearnedTable.cuh for the exact buffer layouts.
void learnedBuildTables(const uint32_t* freqs_dev, uint32_t numDist,
                        uint32_t maxAlphabet, uint32_t probBits, bool useBypass,
                        int inverseCdfPrecision, LearnedEncTableT* encTable_dev,
                        uint32_t* cdf_dev, uint32_t* decTable_dev,
                        cudaStream_t stream);

// Encode a batch of numRows rows, each numSymbols int32 symbols, against
// numDist external distributions selected per symbol by indexes.
// offsets_dev is int32[numDist], subtracted from each symbol before coding
// (pass a zero-filled array for CompressAI's default offset of 0). Bypassed
// positions store the original unshifted symbol.
// rowStride is in uint16 words; use learnedRansRowStride() for the worst case.
void learnedEncode(const LearnedSymbolT* syms_dev, const int32_t* indexes_dev,
                   const int32_t* offsets_dev, uint32_t numRows,
                   uint32_t numSymbols, uint32_t numDist,
                   const LearnedCodecConfig& config,
                   const LearnedEncTableT* encTable_dev,
                   LearnedEncodedT* words_dev, uint32_t* states_dev,
                   uint32_t* numWords_dev, uint32_t rowStride,
                   cudaStream_t stream);

// Decode the bitstream produced by learnedEncode back to int32 symbols, using
// the CDFs + inverse-CDF lookup rebuilt from the same external PMFs.
void learnedDecode(const LearnedEncodedT* words_dev, const uint32_t* states_dev,
                   const uint32_t* numWords_dev, uint32_t rowStride,
                   uint32_t numRows, uint32_t numSymbols, uint32_t numDist,
                   const LearnedCodecConfig& config, const uint32_t* cdf_dev,
                   const uint32_t* decTable_dev, uint32_t lookupBits,
                   const int32_t* indexes_dev, const int32_t* offsets_dev,
                   LearnedSymbolT* outSyms_dev, cudaStream_t stream);

// ---- tANS (FSE-style table-driven ANS) ----
// probBits in the config is the table log (table size N = 2^probBits). Decode
// is a single table access per symbol; best for decode-heavy, small-alphabet,
// few-distribution workloads. numInterleaves lanes code one row (1 = one thread
// per row). The bitstream is
// byte-granular (uint8), so rowStride is a byte count; streamBits (8 or 16) is
// the reader's reload chunk width. numBits is [numRows * numInterleaves]: each
// lane's exact total appended bit count, from which the decoder derives the
// row's byte length and every flush width.
//
// impl="tans8" / "tans16" / "tans32" differ only in the table-log cap they
// enforce (7 / 15 / 15). The state width is not observable in this bitstream --
// the encoder flushes exactly tableLog bits -- so all three share one kernel
// rather than triplicating the instantiation.

void learnedBuildTansTables(const uint32_t* freqs_dev, uint32_t numDist,
                            uint32_t maxAlphabet, uint32_t probBits,
                            bool useBypass, uint32_t* stateTable_dev,
                            int32_t* symbolTT_dev, uint32_t* dtable_dev,
                            uint32_t* pdf_dev, cudaStream_t stream);

void learnedTansEncode(const LearnedSymbolT* syms_dev,
                       const int32_t* indexes_dev, const int32_t* offsets_dev,
                       uint32_t numRows, uint32_t numSymbols, uint32_t numDist,
                       const LearnedCodecConfig& config,
                       const uint32_t* stateTable_dev,
                       const int32_t* symbolTT_dev, const uint32_t* pdf_dev,
                       uint8_t* words_dev, uint32_t* numBits_dev,
                       uint32_t rowStride, cudaStream_t stream);

// Decode a tANS bitstream. The kernels clamp every stream-derived index, so a
// corrupt stream produces bounded garbage rather than an illegal memory
// access. When `errorCount_dev` is non-null it must point to a zeroed device
// uint32; the kernel atomically adds one per corrupt row, letting the caller
// detect corruption after synchronizing (the Python `validate=True` path).
void learnedTansDecode(const uint8_t* words_dev, const uint32_t* numBits_dev,
                       uint32_t rowStride, uint32_t numRows,
                       uint32_t numSymbols, uint32_t numDist,
                       const LearnedCodecConfig& config, uint32_t streamBits,
                       const uint32_t* dtable_dev, const int32_t* indexes_dev,
                       const int32_t* offsets_dev, LearnedSymbolT* outSyms_dev,
                       cudaStream_t stream, uint32_t* errorCount_dev = nullptr);

}  // namespace dietgpu
