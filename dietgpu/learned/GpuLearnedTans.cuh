/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include "dietgpu/learned/GpuLearnedTypes.cuh"
#include "dietgpu/utils/DeviceDefs.cuh"
#include "dietgpu/utils/PtxUtils.cuh"
#include "dietgpu/utils/StaticUtils.h"

// tANS (FSE-style table-driven ANS) for the learned mode. Decode is a single
// table access per symbol (no search), which wins for decode-heavy workloads
// with a small alphabet / low precision / few distributions -- the niche where
// tANS beats rANS. Encode is the slower side (table-driven, bit-granular).
//
// impl="tans8" / "tans16" / "tans32" select a table-log cap (7 / 15 / 15); the
// state width is not observable in this bitstream because the encoder flushes
// exactly tableLog bits, so all three share one kernel. See LearnedCodec.h.
//
// The bitstream is byte-granular (uint8); `streamBits` (8 or 16) is the
// reader's reload chunk width. numInterleaves lanes code one row (1 = one
// thread per row, byte-identical to the serial coder); see the lane-group
// section below. Tables follow the canonical FSE construction (spread table,
// per-symbol deltaNbBits/deltaFindState, decode table {symbol, nbBits,
// newState}).
//
// Table layouts (per distribution k, tableLog L, N = 2^L, numSlots S):
//   stateTable[k*N + i]        uint32 next encode state (N + slot)
//   symbolTT[(k*S + s)*2 + 0]  int32  deltaNbBits
//   symbolTT[(k*S + s)*2 + 1]  int32  deltaFindState
//   dtable[(k*N + u)*3 + 0..2] uint32 {symbol, nbBits, newState}
//   pdf[k*S + s]               uint32 quantized probability (bypass decision)
// S = maxAlphabet + 1 when bypass is on; the extra slot is the bypass sentinel.

namespace dietgpu {

// Bit writer: accumulates bits LSB-first into a 64-bit container, flushing
// whole bytes to the row buffer (forward). `total` tracks the exact bit count,
// which the backward reader needs to skip the last byte's padding.
struct TansBitWriter {
    uint64_t container;
    int count;
    uint32_t total;
    uint8_t* out;
    uint32_t pos;

    __device__ __forceinline__ void init(uint8_t* out_) {
        container = 0;
        count = 0;
        total = 0;
        out = out_;
        pos = 0;
    }
    __device__ __forceinline__ void addBits(uint32_t value, int nb) {
        container |= (uint64_t(value) & ((1ull << nb) - 1)) << count;
        count += nb;
        total += uint32_t(nb);
        while (count >= 8) {
            out[pos++] = uint8_t(container);
            container >>= 8;
            count -= 8;
        }
    }
    __device__ __forceinline__ void finish() {
        if (count > 0) {
            out[pos++] = uint8_t(container);
            container = 0;
            count = 0;
        }
    }
};

// Backward bit reader: tANS is LIFO, so the decoder reads the stream from the
// end (the flushed final state first, then each symbol's bits in reverse).
// `buf` holds bits with the next-to-read at the top; reloading shifts in the
// next lower byte(s) at the bottom. `totalBits` excludes the last byte's
// padding. `streamBits` (8 or 16) is the reload chunk width.
//
// `err` latches a read past the stream's start (a truncated or corrupt
// stream): the reader then yields zero bits instead of reading out of bounds,
// and the caller reports the row as corrupt. Valid streams never set it.
struct TansBitReader {
    uint64_t buf;
    int avail;
    int nextByte;
    int chunk;  // bytes per reload (streamBits / 8)
    const uint8_t* in;
    bool err;

    __device__ __forceinline__ void init(const uint8_t* in_, uint32_t totalBits,
                                         uint32_t streamBits) {
        in = in_;
        chunk = int(streamBits / 8);
        err = false;
        uint32_t nbytes = (totalBits + 7) / 8;
        uint32_t lastBits = totalBits - 8 * (nbytes - 1);  // 1..8
        buf = uint64_t(in[nbytes - 1]) & ((1ull << lastBits) - 1);
        avail = int(lastBits);
        nextByte = int(nbytes) - 2;
    }
    __device__ __forceinline__ uint32_t readBits(int nb) {
        while (avail < nb) {
            // Reload `chunk` bytes (or whatever remains) below the current
            // bits.
            int take = chunk;
            if (nextByte + 1 < take) {
                take = nextByte + 1;
            }
            for (int i = 0; i < take; ++i) {
                buf = (buf << 8) | uint64_t(in[nextByte--]);
                avail += 8;
            }
            if (take == 0) {
                err = true;  // no more bytes; the stream is exhausted
                break;
            }
        }
        if (avail < nb) {
            // Exhausted mid-request: yield zeros, never shift by a negative
            // count or read below the buffer.
            err = true;
            avail = 0;
            return 0;
        }
        avail -= nb;
        // 64-bit shift: nb can be 32 (bypass_precision), where 1u << 32 is UB.
        return uint32_t(buf >> avail) & uint32_t((1ull << nb) - 1);
    }
};

// floor(log2(x)) for x > 0.
__device__ __forceinline__ uint32_t tansHighBit(uint32_t x) {
    return 31u - __clz(x);
}

// Pick the symbol to code: out-of-range / zero-probability positions become the
// bypass sentinel, whose raw value is appended to the bitstream.
__device__ __forceinline__ uint32_t
tansPickCodedSym(bool useBypass, LearnedSymbolT sym, uint32_t idx,
                 const uint32_t* __restrict__ pdf, uint32_t numSlots,
                 uint32_t maxAlphabet, bool& bypass) {
    if (!useBypass) {
        bypass = false;
        return uint32_t(sym);
    }
    if (sym < 0 || uint32_t(sym) >= maxAlphabet ||
        pdf[idx * numSlots + uint32_t(sym)] == 0) {
        bypass = true;
        return learnedSentinel(maxAlphabet);
    }
    bypass = false;
    return uint32_t(sym);
}

// One thread encodes one row in forward order, then flushes the final state.
// Returns the exact total bit count (the decoder reads the stream backward).
__device__ __forceinline__ uint32_t tansEncodeRow(
    const LearnedSymbolT* __restrict__ syms,
    const int32_t* __restrict__ indexes, const int32_t* __restrict__ offsets,
    uint32_t numSymbols, const uint32_t* __restrict__ stateTable,
    const int32_t* __restrict__ symbolTT, const uint32_t* __restrict__ pdf,
    uint32_t maxAlphabet, uint32_t tableLog, bool useBypass,
    uint32_t bypassPrecision, uint8_t* __restrict__ wordsOut) {
    const uint32_t N = 1u << tableLog;
    const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    uint32_t state = N;
    TansBitWriter bw;
    bw.init(wordsOut);

    for (uint32_t i = 0; i < numSymbols; ++i) {
        LearnedSymbolT raw = syms[i];
        uint32_t idx = uint32_t(indexes[i]);
        LearnedSymbolT sym = raw - offsets[idx];
        bool bypass;
        uint32_t s = tansPickCodedSym(useBypass, sym, idx, pdf, numSlots,
                                      maxAlphabet, bypass);
        const int32_t* tt = symbolTT + (size_t(idx) * numSlots + s) * 2;
        uint32_t deltaNbBits = uint32_t(tt[0]);
        int32_t deltaFindState = tt[1];
        uint32_t nbBitsOut = (state + deltaNbBits) >> 16;
        bw.addBits(state, int(nbBitsOut));
        state =
            stateTable[size_t(idx) * N + (state >> nbBitsOut) + deltaFindState];
        if (bypass) {
            // Appended after the sentinel's state bits, so the backward reader
            // meets the raw value first. Stored unshifted (original symbol).
            bw.addBits(uint32_t(raw), int(bypassPrecision));
        }
    }
    bw.addBits(state, int(tableLog));  // flushCState
    bw.finish();
    return bw.total;
}

// One thread decodes one row. The stream is read backward (LIFO), so symbols
// emerge in reverse and are written to out[numSymbols-1-i]. `totalBits` is the
// exact bit count stored by the encoder.
//
// Hardened against corrupt streams: every stream-derived index is clamped
// into its table/buffer range and a violation latches `err`, reported through
// `errorCount` (optional, device counter). A corrupt row decodes to bounded
// garbage instead of an illegal memory access; it is NOT silently correct --
// callers that need detection pass validate=True at the API level.
__device__ __forceinline__ void tansDecodeRow(
    const uint8_t* __restrict__ wordsIn, uint32_t totalBits,
    uint32_t numSymbols, const uint32_t* __restrict__ dtable,
    uint32_t maxAlphabet, uint32_t tableLog, uint32_t streamBits,
    const int32_t* __restrict__ indexes, const int32_t* __restrict__ offsets,
    bool useBypass, uint32_t bypassPrecision,
    LearnedSymbolT* __restrict__ outSyms, uint32_t rowStride, uint32_t numDist,
    uint32_t* __restrict__ errorCount) {
    const uint32_t N = 1u << tableLog;
    const uint32_t sentinel = learnedSentinel(maxAlphabet);

    // A row must carry at least the flushed final state and fit its buffer.
    if (totalBits < tableLog || totalBits > rowStride * 8) {
        for (uint32_t i = 0; i < numSymbols; ++i) {
            outSyms[i] = 0;
        }
        if (errorCount) {
            atomicAdd(errorCount, 1u);
        }
        return;
    }

    TansBitReader br;
    br.init(wordsIn, totalBits, streamBits);
    uint32_t state = br.readBits(int(tableLog));
    bool err = br.err;

    for (uint32_t i = 0; i < numSymbols; ++i) {
        uint32_t pos = numSymbols - 1 - i;
        uint32_t idx = uint32_t(indexes[pos]);
        if (idx >= numDist) {
            err = true;
            idx = 0;
        }
        if (state >= N) {
            // A corrupt stream can push newState + low past the table; clamp
            // so the access stays in bounds (the row is already flagged).
            err = true;
            state = N - 1;
        }
        const uint32_t* e = dtable + (size_t(idx) * N + state) * 3;
        uint32_t sym = e[0];
        uint32_t nbBits = e[1];
        uint32_t newState = e[2];
        LearnedSymbolT out;
        if (useBypass && sym == sentinel) {
            // Bypassed values are stored unshifted: no offset added back.
            out = learnedSignExtend(br.readBits(int(bypassPrecision)),
                                    bypassPrecision);
        } else {
            out = LearnedSymbolT(sym) + offsets[idx];
        }
        uint32_t low = br.readBits(int(nbBits));
        state = newState + low;
        outSyms[pos] = out;
        if (br.err) {
            err = true;
        }
    }

    if (err && errorCount) {
        atomicAdd(errorCount, 1u);
    }
}

// ---- lane-group interleaved coding (numInterleaves > 1) ----
// G lanes of a group code one row: each lane owns its tANS state and bit
// container, while the payload cursor is shared by the group. Per step the
// lanes append bits, flush whole bytes and commit them in lane order through a
// ballot prefix sum -- structurally the same warp-cooperative renormalization
// the rANS path uses, so the decoder can mirror it exactly. This multiplies the
// threads per row by G, which is what tANS needs: one thread per row leaves the
// GPU occupancy-starved (throughput measured strictly proportional to row
// count).
//
// Row layout (increasing address):
//   [step 0 bytes, lane order] ... [step T-1 bytes][final flush lane 0..G-1]
// numBits[row * G + j] is lane j's exact total appended bit count including its
// final tableLog state bits. From those G values the decoder derives the row's
// byte length (sum of ceil(bits/8)) and every flush width, so no extra length
// array is needed. With G == 1 the layout is byte-identical to the serial path.

struct TansGroup {
    uint32_t mask;    // this group's lanes within the warp
    uint32_t ltMask;  // group lanes strictly below self
    uint32_t j;       // index within the group
    uint32_t size;
};

// Exclusive prefix sum and total of a per-lane byte count within the group.
// `maxBytes` is a warp-uniform upper bound, so K ballots replace a shuffle
// scan.
__device__ __forceinline__ void tansGroupScan(const TansGroup& g,
                                              uint32_t nbytes,
                                              uint32_t maxBytes,
                                              uint32_t& prefix,
                                              uint32_t& total) {
    prefix = 0;
    total = 0;
    for (uint32_t k = 1; k <= maxBytes; ++k) {
        auto vote = __ballot_sync(g.mask, nbytes >= k);
        total += __popc(vote);
        prefix += __popc(vote & g.ltMask);
    }
}

// Take the top nb bits of a lane's own container (no reload: the group reader
// prepends whole bytes explicitly). A request wider than the held count means
// a corrupt stream: latch `err` and yield zero instead of underflowing.
__device__ __forceinline__ uint32_t tansTakeBits(uint64_t& buf, uint32_t& count,
                                                 uint32_t nb, bool& err) {
    if (count < nb) {
        err = true;
        count = 0;
        return 0;
    }
    count -= nb;
    return uint32_t(buf >> count) & uint32_t((1ull << nb) - 1);
}

// Upper bound on the bytes one lane commits in a single scan, covering BOTH the
// per-step flush and the final flush. The final flush can be wider than a step:
// it appends tableLog bits to a residual of up to 7 and emits everything, e.g.
// at tableLog=7 a step flushes at most 1 byte but the final flush needs 2.
// Under-counting here silently truncates the ballot prefix sum.
__device__ __forceinline__ uint32_t tansMaxStepBytes(uint32_t tableLog,
                                                     bool useBypass,
                                                     uint32_t bypassPrecision) {
    uint32_t bp = useBypass ? bypassPrecision : 0;
    uint32_t step = (7 + tableLog + 1 + bp) / 8;
    uint32_t final = (7 + tableLog + 7) / 8;
    return step > final ? step : final;
}

__device__ __forceinline__ void tansEncodeRowGroup(
    const TansGroup& g, const LearnedSymbolT* __restrict__ syms,
    const int32_t* __restrict__ indexes, const int32_t* __restrict__ offsets,
    uint32_t numSymbols, const uint32_t* __restrict__ stateTable,
    const int32_t* __restrict__ symbolTT, const uint32_t* __restrict__ pdf,
    uint32_t maxAlphabet, uint32_t tableLog, bool useBypass,
    uint32_t bypassPrecision, uint8_t* __restrict__ wordsOut,
    uint32_t* __restrict__ numBitsOut) {
    const uint32_t N = 1u << tableLog;
    const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    const uint32_t maxBytes =
        tansMaxStepBytes(tableLog, useBypass, bypassPrecision);
    uint32_t state = N;
    uint64_t container = 0;
    uint32_t count = 0;  // pending bits, < 8 after each flush
    uint32_t totalBits = 0;
    uint32_t cursor = 0;

    const uint32_t steps = divUp(numSymbols, g.size);
    for (uint32_t t = 0; t < steps; ++t) {
        uint32_t pos = t * g.size + g.j;
        uint32_t appended = 0;
        if (pos < numSymbols) {
            LearnedSymbolT raw = syms[pos];
            uint32_t idx = uint32_t(indexes[pos]);
            LearnedSymbolT sym = raw - offsets[idx];
            bool bypass;
            uint32_t s = tansPickCodedSym(useBypass, sym, idx, pdf, numSlots,
                                          maxAlphabet, bypass);
            const int32_t* tt = symbolTT + (size_t(idx) * numSlots + s) * 2;
            uint32_t deltaNbBits = uint32_t(tt[0]);
            int32_t deltaFindState = tt[1];
            uint32_t nbBitsOut = (state + deltaNbBits) >> 16;
            container |= (uint64_t(state) & ((1ull << nbBitsOut) - 1)) << count;
            count += nbBitsOut;
            appended += nbBitsOut;
            state = stateTable[size_t(idx) * N + (state >> nbBitsOut) +
                               deltaFindState];
            if (bypass) {
                container |=
                    (uint64_t(uint32_t(raw)) & ((1ull << bypassPrecision) - 1))
                    << count;
                count += bypassPrecision;
                appended += bypassPrecision;
            }
        }
        totalBits += appended;

        uint32_t nbytes = count >> 3;
        uint32_t prefix, groupTotal;
        tansGroupScan(g, nbytes, maxBytes, prefix, groupTotal);
        if (nbytes) {
            uint8_t* p = wordsOut + cursor + prefix;
            uint64_t v = container;
            for (uint32_t k = 0; k < nbytes; ++k) {
                p[k] = uint8_t(v);
                v >>= 8;
            }
        }
        container >>= (8 * nbytes);
        count -= 8 * nbytes;
        cursor += groupTotal;
    }

    // Final flush: append the state, then emit every remaining byte, lane
    // order.
    container |= (uint64_t(state) & ((1ull << tableLog) - 1)) << count;
    count += tableLog;
    totalBits += tableLog;
    uint32_t nbytes = (count + 7) >> 3;
    uint32_t prefix, groupTotal;
    tansGroupScan(g, nbytes, maxBytes, prefix, groupTotal);
    if (nbytes) {
        uint8_t* p = wordsOut + cursor + prefix;
        uint64_t v = container;
        for (uint32_t k = 0; k < nbytes; ++k) {
            p[k] = uint8_t(v);
            v >>= 8;
        }
    }
    numBitsOut[g.j] = totalBits;
}

__device__ __forceinline__ void tansDecodeRowGroup(
    const TansGroup& g, const uint8_t* __restrict__ wordsIn,
    const uint32_t* __restrict__ numBitsIn, uint32_t numSymbols,
    const uint32_t* __restrict__ dtable, uint32_t maxAlphabet,
    uint32_t tableLog, const int32_t* __restrict__ indexes,
    const int32_t* __restrict__ offsets, bool useBypass,
    uint32_t bypassPrecision, LearnedSymbolT* __restrict__ outSyms,
    uint32_t rowStride, uint32_t numDist, uint32_t* __restrict__ errorCount) {
    const uint32_t N = 1u << tableLog;
    const uint32_t sentinel = learnedSentinel(maxAlphabet);
    const uint32_t maxBytes =
        tansMaxStepBytes(tableLog, useBypass, bypassPrecision);
    const uint32_t steps = divUp(numSymbols, g.size);
    const uint32_t totalBits = numBitsIn[g.j];

    // Every bit a lane appended is eventually emitted, so the row's byte length
    // is the sum of ceil(bits/8) over the group.
    uint32_t rowBytes = 0;
    for (uint32_t k = 0; k < g.size; ++k) {
        rowBytes += (numBitsIn[k] + 7) >> 3;
    }

    // Row-level validity is group-uniform, so a corrupt row exits the whole
    // group together (the ballots below need every lane to participate).
    bool rowBad = rowBytes > rowStride;
    auto badVote = __ballot_sync(
        g.mask, totalBits < tableLog || totalBits > rowStride * 8);
    rowBad = rowBad || (badVote != 0);
    if (rowBad) {
        for (uint32_t t = 0; t < steps; ++t) {
            uint32_t pos = t * g.size + g.j;
            if (pos < numSymbols) {
                outSyms[pos] = 0;
            }
        }
        if (g.j == 0 && errorCount) {
            atomicAdd(errorCount, 1u);
        }
        return;
    }

    const uint8_t* p = wordsIn + rowBytes;  // one past the row's last byte
    uint32_t remaining = rowBytes;          // valid bytes between wordsIn and p
    bool err = false;

    uint64_t buf = 0;
    uint32_t count = 0;

    // Final flush region is at the very end, lanes in increasing order.
    uint32_t validBits = ((totalBits - tableLog) & 7u) + tableLog;
    uint32_t nbytes = (validBits + 7) >> 3;
    uint32_t prefix, groupTotal;
    tansGroupScan(g, nbytes, maxBytes, prefix, groupTotal);
    uint32_t suffix = groupTotal - prefix - nbytes;
    if (suffix + nbytes > remaining) {
        err = true;
    }
    for (uint32_t k = 1; k <= nbytes; ++k) {
        uint32_t off = suffix + k;
        uint8_t byte = off <= remaining ? p[-int(off)] : 0;
        buf = (buf << 8) | uint64_t(byte);
    }
    buf &= (1ull << validBits) - 1;  // drop the last byte's padding
    count = validBits;
    if (groupTotal > remaining) {
        err = true;
        p = wordsIn;
        remaining = 0;
    } else {
        p -= groupTotal;
        remaining -= groupTotal;
    }

    uint32_t state = tansTakeBits(buf, count, tableLog, err);

    for (uint32_t t = steps; t-- > 0;) {
        uint32_t pos = t * g.size + g.j;
        bool valid = pos < numSymbols;
        uint32_t idx = 0;
        uint32_t sym = 0, nbBits = 0, newState = 0;
        bool bypass = false;
        uint32_t appended = 0;
        if (valid) {
            idx = uint32_t(indexes[pos]);
            if (idx >= numDist) {
                err = true;
                idx = 0;
            }
            if (state >= N) {
                // Corrupt streams can push newState + low past the table;
                // clamp to keep the access in bounds (row already flagged).
                err = true;
                state = N - 1;
            }
            const uint32_t* e = dtable + (size_t(idx) * N + state) * 3;
            sym = e[0];
            nbBits = e[1];
            newState = e[2];
            bypass = useBypass && (sym == sentinel);
            appended = nbBits + (bypass ? bypassPrecision : 0);
        }
        // The encoder flushed (count_before + appended) >> 3 bytes;
        // count_before is in [0,7], so this recovers the width from the count
        // we hold now.
        uint32_t stepBytes =
            appended > count ? ((appended - count + 7) >> 3) : 0;
        tansGroupScan(g, stepBytes, maxBytes, prefix, groupTotal);
        suffix = groupTotal - prefix - stepBytes;
        if (suffix + stepBytes > remaining) {
            err = true;
        }
        for (uint32_t k = 1; k <= stepBytes; ++k) {
            uint32_t off = suffix + k;
            uint8_t byte = off <= remaining ? p[-int(off)] : 0;
            buf = (buf << 8) | uint64_t(byte);
        }
        count += 8 * stepBytes;
        if (groupTotal > remaining) {
            err = true;
            p = wordsIn;
            remaining = 0;
        } else {
            p -= groupTotal;
            remaining -= groupTotal;
        }

        if (valid) {
            LearnedSymbolT out;
            if (bypass) {
                // Raw bits were appended after the state bits: read them first.
                out = learnedSignExtend(
                    tansTakeBits(buf, count, bypassPrecision, err),
                    bypassPrecision);
            } else {
                out = LearnedSymbolT(sym) + offsets[idx];
            }
            uint32_t low = tansTakeBits(buf, count, nbBits, err);
            state = newState + low;
            outSyms[pos] = out;
        }
        // tansTakeBits already consumed `appended` bits from count, leaving the
        // encoder's pre-step pending count -- do not subtract it again.
    }

    // One count per corrupt row, not per lane.
    auto errVote = __ballot_sync(g.mask, err);
    if (g.j == 0 && errVote != 0 && errorCount) {
        atomicAdd(errorCount, 1u);
    }
}

template <int Threads>
__global__ __launch_bounds__(Threads) void tansEncodeKernel(
    const LearnedSymbolT* __restrict__ syms,
    const int32_t* __restrict__ indexes, const int32_t* __restrict__ offsets,
    uint32_t numRows, uint32_t numSymbols, uint32_t maxAlphabet,
    uint32_t tableLog, const uint32_t* __restrict__ stateTable,
    const int32_t* __restrict__ symbolTT, const uint32_t* __restrict__ pdf,
    bool useBypass, uint32_t bypassPrecision, uint32_t numInterleaves,
    uint8_t* __restrict__ words, uint32_t* __restrict__ numBits,
    uint32_t rowStride) {
    if (numInterleaves == 1) {
        uint32_t row = blockIdx.x * Threads + threadIdx.x;
        if (row >= numRows) {
            return;
        }
        size_t base = size_t(row) * numSymbols;
        numBits[row] = tansEncodeRow(
            syms + base, indexes + base, offsets, numSymbols, stateTable,
            symbolTT, pdf, maxAlphabet, tableLog, useBypass, bypassPrecision,
            words + size_t(row) * rowStride);
        return;
    }
    const uint32_t G = numInterleaves;
    uint32_t laneId = getLaneId();
    uint32_t groupInWarp = laneId / G;
    TansGroup g;
    g.size = G;
    g.j = laneId % G;
    g.mask =
        (G == kWarpSize) ? 0xffffffffu : (((1u << G) - 1) << (groupInWarp * G));
    g.ltMask = getLaneMaskLt() & g.mask;
    // Row index is group-uniform, so the early-out never splits a group (the
    // ballots below need every lane of the group to participate).
    uint32_t row = blockIdx.x * (Threads / G) + threadIdx.x / G;
    if (row >= numRows) {
        return;
    }
    size_t base = size_t(row) * numSymbols;
    tansEncodeRowGroup(
        g, syms + base, indexes + base, offsets, numSymbols, stateTable,
        symbolTT, pdf, maxAlphabet, tableLog, useBypass, bypassPrecision,
        words + size_t(row) * rowStride, numBits + size_t(row) * G);
}

template <int Threads>
__global__ __launch_bounds__(Threads) void tansDecodeKernel(
    const uint8_t* __restrict__ words, const uint32_t* __restrict__ numBits,
    uint32_t rowStride, uint32_t numRows, uint32_t numSymbols,
    uint32_t maxAlphabet, uint32_t tableLog, uint32_t streamBits,
    const uint32_t* __restrict__ dtable, const int32_t* __restrict__ indexes,
    const int32_t* __restrict__ offsets, bool useBypass,
    uint32_t bypassPrecision, uint32_t numInterleaves,
    LearnedSymbolT* __restrict__ outSyms, uint32_t numDist,
    uint32_t* __restrict__ errorCount) {
    if (numInterleaves == 1) {
        uint32_t row = blockIdx.x * Threads + threadIdx.x;
        if (row >= numRows) {
            return;
        }
        size_t base = size_t(row) * numSymbols;
        tansDecodeRow(words + size_t(row) * rowStride, numBits[row], numSymbols,
                      dtable, maxAlphabet, tableLog, streamBits, indexes + base,
                      offsets, useBypass, bypassPrecision, outSyms + base,
                      rowStride, numDist, errorCount);
        return;
    }
    const uint32_t G = numInterleaves;
    uint32_t laneId = getLaneId();
    uint32_t groupInWarp = laneId / G;
    TansGroup g;
    g.size = G;
    g.j = laneId % G;
    g.mask =
        (G == kWarpSize) ? 0xffffffffu : (((1u << G) - 1) << (groupInWarp * G));
    g.ltMask = getLaneMaskLt() & g.mask;
    uint32_t row = blockIdx.x * (Threads / G) + threadIdx.x / G;
    if (row >= numRows) {
        return;
    }
    size_t base = size_t(row) * numSymbols;
    tansDecodeRowGroup(g, words + size_t(row) * rowStride,
                       numBits + size_t(row) * G, numSymbols, dtable,
                       maxAlphabet, tableLog, indexes + base, offsets,
                       useBypass, bypassPrecision, outSyms + base, rowStride,
                       numDist, errorCount);
}

}  // namespace dietgpu
