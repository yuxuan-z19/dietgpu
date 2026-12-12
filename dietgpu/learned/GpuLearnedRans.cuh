/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include "dietgpu/learned/GpuLearnedUtils.cuh"
#include "dietgpu/utils/DeviceDefs.cuh"
#include "dietgpu/utils/PtxUtils.cuh"
#include "dietgpu/utils/StaticUtils.h"

namespace dietgpu {

// One warp codes one row (stream), 32-way interleaved with a shared stream
// cursor -- the same warp-ballot renormalization the bulk path uses, but the
// encode/decode table is selected per symbol by indexes[pos] (the context), and
// precision is runtime. Symbols are int32; the user alphabet is maxAlphabet.
//
// Bitstream layout (own format, not torch_ans-compatible):
//   words[row * rowStride + 0 .. numWords[row])  uint16 words
//   states[row * 32 + lane]                    uint32 final lane state
//   numWords[row]                              uint32 word count
// Each 32-symbol step contributes [renorm words, lane order][bypass words, lane
// order]; rowStride >= numSymbols * (1 + bypassWords) bounds the worst case.
// The PMFs live outside the bitstream (decoder rebuilds them), so no table is
// stored here.
//
// Bypass (useBypass): the coding alphabet gains one sentinel slot at index
// maxAlphabet. A symbol outside [0, maxAlphabet) or with zero probability in
// its distribution is coded as the sentinel and its raw int32 value follows in
// the stream as bypassPrecision bits. The decoder recognizes the sentinel
// itself, so there are no side arrays and in-range symbols cost zero extra
// bits. Storing the full raw value avoids the zig-zag distance limit a
// delta-based bypass imposes.
//
// The tables are read from global memory unless the whole CDF + inverse-CDF
// lookup fits kLearnedSmemBudget, in which case the decode kernel stages them
// in shared memory (~+8% measured). With per-symbol routing across many
// distributions they do not fit; there the inverse-CDF table log is instead
// chosen so one distribution's row stays L1-resident -- see learnedLookupBits,
// worth ~+60% decode throughput.

// Decide whether a position bypasses and which symbol to rANS-code instead.
// `sym` is already in the coded domain (the per-distribution offset
// subtracted).
__device__ __forceinline__ uint32_t
learnedPickCodedSym(bool useBypass, LearnedSymbolT sym, uint32_t idx,
                    const LearnedEncTableT* __restrict__ encTable,
                    uint32_t numSlots, uint32_t maxAlphabet, bool& bypass) {
    if (!useBypass) {
        bypass = false;
        return uint32_t(sym);
    }
    if (sym < 0 || uint32_t(sym) >= maxAlphabet ||
        encTable[idx * numSlots + uint32_t(sym)].x == 0) {
        bypass = true;
        return learnedSentinel(maxAlphabet);
    }
    bypass = false;
    return uint32_t(sym);
}

// Encode one row. Returns the number of stream words written.
// `offsets[idx]` is subtracted from each symbol before coding (CompressAI
// semantics). A bypassed position stores the ORIGINAL symbol, so decode returns
// it without adding the offset back -- that keeps any int32 exact and avoids
// overflow in the shifted domain.
__device__ __forceinline__ uint32_t learnedEncodeWarpRow(
    uint32_t laneId, const LearnedSymbolT* __restrict__ syms,
    const int32_t* __restrict__ indexes, const int32_t* __restrict__ offsets,
    uint32_t numSymbols, const LearnedEncTableT* __restrict__ encTable,
    uint32_t maxAlphabet, uint32_t probBits, bool useBypass,
    uint32_t bypassWords, LearnedEncodedT* __restrict__ wordsOut,
    uint32_t* __restrict__ statesOut) {
    const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    LearnedStateT state = kLearnedStartState;
    uint32_t inOffset = laneId;
    uint32_t outOffset = 0;

    uint32_t limit = roundDown(numSymbols, kWarpSize);
    for (; inOffset < limit; inOffset += kWarpSize) {
        LearnedSymbolT raw = syms[inOffset];
        uint32_t idx = uint32_t(indexes[inOffset]);
        LearnedSymbolT sym = raw - offsets[idx];
        bool bypass;
        uint32_t coded = learnedPickCodedSym(useBypass, sym, idx, encTable,
                                             numSlots, maxAlphabet, bypass);
        auto e = encTable[idx * numSlots + coded];
        outOffset +=
            learnedEncodeOneWarp(true, state, e, probBits, outOffset, wordsOut,
                                 useBypass, bypass, raw, bypassWords);
    }

    if (limit != numSymbols) {
        bool valid = inOffset < numSymbols;
        LearnedSymbolT raw = valid ? syms[inOffset] : 0;
        uint32_t idx = valid ? uint32_t(indexes[inOffset]) : 0;
        LearnedSymbolT sym = raw - offsets[idx];
        bool bypass;
        uint32_t coded = learnedPickCodedSym(useBypass, sym, idx, encTable,
                                             numSlots, maxAlphabet, bypass);
        auto e = encTable[idx * numSlots + coded];
        outOffset +=
            learnedEncodeOneWarp(valid, state, e, probBits, outOffset, wordsOut,
                                 useBypass, bypass, raw, bypassWords);
    }

    statesOut[laneId] = state;
    return outOffset;
}

// Decode one row via the inverse-CDF lookup. `wordsIn` points at the row's word
// region; reads start at wordsIn + numWords and count down. `decTable` /
// `lookupBits` select the dense or sparse decode table per distribution.
__device__ __forceinline__ void learnedDecodeWarpRow(
    uint32_t laneId, LearnedStateT state, uint32_t numSymbols,
    uint32_t numWords, const LearnedEncodedT* __restrict__ wordsIn,
    LearnedSymbolT* __restrict__ outSyms, const int32_t* __restrict__ indexes,
    const int32_t* __restrict__ offsets, const uint32_t* __restrict__ cdf,
    const uint32_t* __restrict__ decTable, uint32_t lookupBits,
    uint32_t maxAlphabet, uint32_t probBits, bool useBypass,
    uint32_t bypassWords) {
    const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    const uint32_t cdfStride = numSlots + 1;
    const size_t decStride = size_t(1u << lookupBits) * 3;
    const uint32_t sentinel = learnedSentinel(maxAlphabet);
    uint32_t remainder = numSymbols % kWarpSize;
    int32_t uncompressedOffset = int32_t(numSymbols - remainder);

    const LearnedEncodedT* in = wordsIn + numWords;

    if (remainder) {
        bool valid = laneId < remainder;
        uint32_t pos = uint32_t(uncompressedOffset) + laneId;
        uint32_t idx = valid ? uint32_t(indexes[pos]) : 0;
        LearnedSymbolT sym;
        bool wasBypass;
        uint32_t numRead = learnedDecodeOneWarpLookup(
            valid, state, probBits, lookupBits, decTable + idx * decStride,
            cdf + idx * cdfStride, in, sym, useBypass, sentinel, bypassWords,
            wasBypass, numSlots);
        if (valid) {
            outSyms[pos] = wasBypass ? sym : sym + offsets[idx];
        }
        in -= numRead;
    }

    while (uncompressedOffset > 0) {
        uncompressedOffset -= kWarpSize;
        uint32_t pos = uint32_t(uncompressedOffset) + laneId;
        uint32_t idx = uint32_t(indexes[pos]);
        LearnedSymbolT sym;
        bool wasBypass;
        uint32_t numRead = learnedDecodeOneWarpLookup(
            true, state, probBits, lookupBits, decTable + idx * decStride,
            cdf + idx * cdfStride, in, sym, useBypass, sentinel, bypassWords,
            wasBypass, numSlots);
        outSyms[pos] = wasBypass ? sym : sym + offsets[idx];
        in -= numRead;
    }
}

template <int Threads>
__global__ __launch_bounds__(Threads) void learnedEncodeKernel(
    const LearnedSymbolT* __restrict__ syms,
    const int32_t* __restrict__ indexes, const int32_t* __restrict__ offsets,
    uint32_t numRows, uint32_t numSymbols, uint32_t maxAlphabet,
    uint32_t probBits, const LearnedEncTableT* __restrict__ encTable,
    bool useBypass, uint32_t bypassWords, LearnedEncodedT* __restrict__ words,
    uint32_t* __restrict__ states, uint32_t* __restrict__ numWords,
    uint32_t rowStride) {
    uint32_t warpIdInBlock = threadIdx.x / kWarpSize;
    uint32_t row = blockIdx.x * (Threads / kWarpSize) + warpIdInBlock;
    if (row >= numRows) {
        return;
    }
    uint32_t laneId = getLaneId();
    size_t base = size_t(row) * numSymbols;

    uint32_t outOffset = learnedEncodeWarpRow(
        laneId, syms + base, indexes + base, offsets, numSymbols, encTable,
        maxAlphabet, probBits, useBypass, bypassWords,
        words + size_t(row) * rowStride, states + size_t(row) * kWarpSize);

    if (laneId == 0) {
        numWords[row] = outOffset;
    }
}

// Shared-memory staging budget for the decode tables. Only configurations whose
// whole CDF + inverse-CDF lookup fit are staged. Measured A/B on sm_89
// (rows=2048 n=1024 alpha=256, decode Gsym/s, staging on vs off): dist=1 pb=10
// q=10 151.95/140.45, pb=12 q=10 128.89/119.64, pb=15 q=10 128.10/117.82,
// dist=4 pb=10 q=8 118.57/109.92 -- a consistent ~+8% where it triggers.
// Configurations that do not fit (dist>=16, or a dense high-precision table)
// are unchanged (105.1/105.3 and 104.9/105.9), so the narrow regime is a pure
// win.
constexpr uint32_t kLearnedSmemBudget = 32 * 1024;

template <int Threads, bool Stage>
__global__ __launch_bounds__(Threads) void learnedDecodeKernel(
    const LearnedEncodedT* __restrict__ words,
    const uint32_t* __restrict__ states, const uint32_t* __restrict__ numWords,
    uint32_t rowStride, uint32_t numRows, uint32_t numSymbols,
    uint32_t maxAlphabet, uint32_t probBits, uint32_t numDist,
    const uint32_t* __restrict__ cdf, const uint32_t* __restrict__ decTable,
    uint32_t lookupBits, const int32_t* __restrict__ indexes,
    const int32_t* __restrict__ offsets, bool useBypass, uint32_t bypassWords,
    LearnedSymbolT* __restrict__ outSyms) {
    extern __shared__ uint32_t smem[];
    const uint32_t* cdfUse = cdf;
    const uint32_t* decUse = decTable;
    if (Stage) {
        const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
        const uint32_t cdfElems = numDist * (numSlots + 1);
        const uint32_t decElems = numDist * (1u << lookupBits) * 3;
        for (uint32_t i = threadIdx.x; i < cdfElems; i += Threads) {
            smem[i] = cdf[i];
        }
        for (uint32_t i = threadIdx.x; i < decElems; i += Threads) {
            smem[cdfElems + i] = decTable[i];
        }
        // Every thread must reach this barrier: the row early-out below is
        // per-warp, so it has to come AFTER the CTA-wide staging.
        __syncthreads();
        cdfUse = smem;
        decUse = smem + cdfElems;
    }
    uint32_t warpIdInBlock = threadIdx.x / kWarpSize;
    uint32_t row = blockIdx.x * (Threads / kWarpSize) + warpIdInBlock;
    if (row >= numRows) {
        return;
    }
    uint32_t laneId = getLaneId();
    size_t base = size_t(row) * numSymbols;

    LearnedStateT state = states[size_t(row) * kWarpSize + laneId];
    learnedDecodeWarpRow(laneId, state, numSymbols, numWords[row],
                         words + size_t(row) * rowStride, outSyms + base,
                         indexes + base, offsets, cdfUse, decUse, lookupBits,
                         maxAlphabet, probBits, useBypass, bypassWords);
}

}  // namespace dietgpu
