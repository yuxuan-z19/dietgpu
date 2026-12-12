/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include "dietgpu/utils/DeviceDefs.cuh"
#include "dietgpu/utils/StaticUtils.h"

// Host-safe types and constants for the learned / context compression mode.
// This header carries no CUDA warp intrinsics, so host-only translation units
// (the torch bindings) can include it; the device coding primitives live in
// GpuLearnedUtils.cuh, included only by .cu files.

namespace dietgpu {

// The learned mode is a separate codec from the bulk byte/float fast path
// (dietgpu/ans, dietgpu/float). It codes symbols against externally supplied
// distributions (a model's PMFs), one distribution chosen per symbol by an
// index tensor, so the decoder reconstructs the same tables from the same PMFs
// and the bitstream carries no table. Everything is parameterized at runtime
// (precision, alphabet, distribution count) to keep a single kernel
// instantiation -- the project deliberately trimmed the bulk path's template
// matrix to control sdist build time, and this mode follows the same
// discipline.

using LearnedStateT = uint32_t;
// Stream word width. 16 bits renormalizes less often than 8 (rans32_16 in
// torch_ans terms); the bulk path uses the same width.
using LearnedEncodedT = uint16_t;
// Symbols are int32 so the alphabet is not capped at 256 by the symbol type;
// out-of-range values are handled by bypass coding.
using LearnedSymbolT = int32_t;

// State is held below 2^31 so the magic-division fixup (t + state) cannot
// overflow uint32, exactly as the bulk path's kANSStateBits.
constexpr int kLearnedStateBits = 31;
constexpr int kLearnedEncodedBits = sizeof(LearnedEncodedT) * 8;  // 16
constexpr LearnedStateT kLearnedEncodedMask =
    (LearnedStateT(1) << kLearnedEncodedBits) - LearnedStateT(1);
constexpr LearnedStateT kLearnedStartState =
    LearnedStateT(1) << (kLearnedStateBits - kLearnedEncodedBits);
constexpr LearnedStateT kLearnedMinState = kLearnedStartState;

// Probability precision range. The upper bound is the rANS32_16 ceiling: with a
// 31-bit state and 16-bit stream, freq precision up to 15 keeps the encoded
// state below 2^31 (validated by round-trip in LearnedTest). The lower bound 7
// matches the smallest useful table.
constexpr int kLearnedMinProbBits = 7;
constexpr int kLearnedMaxProbBits = 15;
constexpr int kLearnedDefaultProbBits = 12;

// Bypass stores the raw int32 symbol in the bitstream, so 32 bits round-trips
// any value with no zig-zag distance limit. 16 is available for callers that
// know their out-of-range values fit.
constexpr uint32_t kLearnedDefaultBypassPrecision = 32;

// Inverse-CDF lookup auto-tuning (see learnedLookupBits for the measurements).
// kLearnedLookupRowBudget caps one distribution's decode row so it stays
// L1-resident; kLearnedMultiDistLookupBits is the measured sweet spot when
// several distributions are routed per symbol.
constexpr size_t kLearnedLookupRowBudget = 16 * 1024;
constexpr uint32_t kLearnedMultiDistLookupBits = 8;

inline __host__ __device__ bool isValidLearnedProbBits(int pb) {
    return pb >= kLearnedMinProbBits && pb <= kLearnedMaxProbBits;
}

inline __host__ __device__ bool isValidLearnedBypassPrecision(uint32_t bp) {
    return bp == 16 || bp == 32;
}

// Bypass design (torch_ans style): when useBypass is on, the alphabet gains one
// reserved sentinel slot at index maxAlphabet. An out-of-range or
// zero-probability symbol is coded as the sentinel and its raw value follows in
// the bitstream as bypassPrecision bits. The decoder discovers the bypass from
// the decoded sentinel itself, so no per-position flag/value side arrays are
// needed and in-range symbols cost exactly zero extra bits.
inline __host__ __device__ uint32_t learnedNumSlots(uint32_t maxAlphabet,
                                                    bool useBypass) {
    return maxAlphabet + (useBypass ? 1u : 0u);
}

// The sentinel occupies the last slot, i.e. index maxAlphabet.
inline __host__ __device__ uint32_t learnedSentinel(uint32_t maxAlphabet) {
    return maxAlphabet;
}

inline __host__ __device__ uint32_t
learnedBypassWords(uint32_t bypassPrecision) {
    return bypassPrecision / kLearnedEncodedBits;
}

// A bypassed value is stored as its low bypassPrecision bits (two's
// complement), so recovering it requires sign extension. With 32 bits this is a
// no-op and any int32 round-trips; with 16 bits the value must fit in [-32768,
// 32767].
inline __host__ __device__ int32_t learnedSignExtend(uint32_t v,
                                                     uint32_t bits) {
    uint32_t shift = 32 - bits;
    return int32_t(v << shift) >> shift;
}

// Worst-case uint16 word capacity of one rANS row: each symbol emits at most
// one renormalization word, plus bypassWords raw words when it bypasses.
inline uint32_t learnedRansRowStride(uint32_t numSymbols, bool useBypass,
                                     uint32_t bypassPrecision) {
    return numSymbols *
           (1 + (useBypass ? learnedBypassWords(bypassPrecision) : 0));
}

// Worst-case byte capacity of one tANS row. Each symbol emits at most
// probBits + 1 bits (the state lives in [N, 2N)), plus bypassPrecision raw bits
// when it bypasses. Every one of the numInterleaves lanes also flushes its own
// probBits state at the end, and each lane's byte stream is padded up to a
// whole byte independently, so the bound carries G final states and G bytes of
// slack.
inline uint32_t learnedTansRowStrideBytes(uint32_t numSymbols,
                                          uint32_t probBits, bool useBypass,
                                          uint32_t bypassPrecision,
                                          uint32_t numInterleaves = 1) {
    uint32_t bitsPerSym = probBits + 1 + (useBypass ? bypassPrecision : 0);
    uint32_t totalBits = numSymbols * bitsPerSym + numInterleaves * probBits;
    return (totalBits + 7) / 8 + numInterleaves + 1;
}

// Encode table entry, identical layout to the bulk path: {pdf, cdf, div_m1,
// div_shift}. div_m1/div_shift implement division by pdf via multiply+shift.
// Indexed [distribution * numSlots + symbol], where numSlots includes the
// bypass sentinel when enabled.
using LearnedEncTableT = uint4;

// Compute the magic-division constants for dividing by pdf (pdf > 0). Mirrors
// normalizeProbabilitiesFromHistogram in the bulk path; host-side here because
// the learned tables are built at init time, not in the coding hot loop.
inline __host__ __device__ void learnedMagicDiv(uint32_t pdf, uint32_t& magic,
                                                uint32_t& shift) {
    if (pdf == 0) {
        magic = 0;
        shift = 0;
        return;
    }
    // shift = ceil(log2(pdf)) = 32 - clz(pdf - 1)
    uint32_t s = 0;
    uint32_t v = pdf - 1;
    while (v) {
        v >>= 1;
        ++s;
    }
    shift = s;
    uint64_t one = 1;
    uint64_t magic64 = ((one << 32) * ((one << shift) - pdf)) / pdf + 1;
    magic = uint32_t(magic64);
}

}  // namespace dietgpu
