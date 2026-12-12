/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include "dietgpu/learned/GpuLearnedTypes.cuh"
#include "dietgpu/utils/PtxUtils.cuh"

// Device coding primitives for the learned mode. These use warp intrinsics, so
// this header is included only by .cu translation units; host code includes
// GpuLearnedTypes.cuh / LearnedCodec.h instead.

namespace dietgpu {

// Encode one symbol for this lane, warp-cooperative renormalization. `e` is the
// already looked-up encode entry for (distribution, coded symbol); probBits is
// runtime. The caller must only pass entries with pdf > 0 (zero-probability
// symbols are coded as the bypass sentinel instead).
//
// Words written this step, in increasing address order:
//   [renormalization words, lane order][bypass raw words, lane order]
// so the decoder (which walks the stream backward) consumes the bypass group
// first and the renormalization group second. Both ballots are taken before any
// write, so the two groups never interleave.
//
// Returns the number of stream words the whole warp wrote this step.
__device__ __forceinline__ uint32_t learnedEncodeOneWarp(
    bool valid, LearnedStateT& state, const LearnedEncTableT& e,
    uint32_t probBits, uint32_t outOffset, LearnedEncodedT* __restrict__ out,
    bool useBypass, bool bypass, LearnedSymbolT rawSym, uint32_t bypassWords) {
    uint32_t pdf = e.x;
    uint32_t cdf = e.y;
    uint32_t div_m1 = e.z;
    uint32_t div_shift = e.w;

    LearnedStateT maxStateCheck =
        pdf * (LearnedStateT(1) << (kLearnedStateBits - probBits));
    bool write = valid && (state >= maxStateCheck);

    auto vote = __ballot_sync(0xffffffff, write);
    uint32_t totalRenorm = __popc(vote);
    auto prefix = __popc(vote & getLaneMaskLt());

    if (write) {
        out[outOffset + prefix] = LearnedEncodedT(state & kLearnedEncodedMask);
        state >>= kLearnedEncodedBits;
    }

    uint32_t totalBypass = 0;
    if (useBypass) {
        // One ballot decides the whole warp's bypass group; when no lane needs
        // it the group is empty and nothing is written (in-range symbols cost
        // zero extra bits).
        auto bvote = __ballot_sync(0xffffffff, valid && bypass);
        totalBypass = __popc(bvote) * bypassWords;
        if (valid && bypass) {
            uint32_t base = outOffset + totalRenorm +
                            __popc(bvote & getLaneMaskLt()) * bypassWords;
            uint32_t v = uint32_t(rawSym);
            for (uint32_t w = 0; w < bypassWords; ++w) {
                out[base + w] = LearnedEncodedT(v & 0xffffu);
                v >>= kLearnedEncodedBits;
            }
        }
    }

    uint32_t t = __umulhi(state, div_m1);
    uint32_t div = (t + state) >> div_shift;
    uint32_t mod = state - div * pdf;

    uint32_t next = div * (LearnedStateT(1) << probBits) + mod + cdf;
    state = valid ? next : state;

    return totalRenorm + totalBypass;
}

// Resolve the exact symbol from a sparse inverse-CDF bucket without a
// data-dependent walk. cdf is monotone, so "how many of the next W entries are
// <= s_bar" equals the number of increments the walk would take; counting them
// with predicated adds keeps the lanes in lockstep instead of diverging on a
// per-symbol loop. Reads are clamped to numSlots (whose cdf is 2^probBits,
// always > s_bar) so the unrolled window can never read out of bounds. The
// repeat is only taken when a bucket holds more than W symbols, which the auto
// table-log choice makes rare (~1 symbol per bucket).
constexpr uint32_t kLearnedLookupWindow = 8;

__device__ __forceinline__ uint32_t
learnedResolveSparse(uint32_t sym, uint32_t s_bar,
                     const uint32_t* __restrict__ cdf, uint32_t numSlots) {
    uint32_t adv;
    do {
        adv = 0;
#pragma unroll
        for (uint32_t k = 1; k <= kLearnedLookupWindow; ++k) {
            uint32_t i = min(sym + k, numSlots);
            adv += (cdf[i] <= s_bar) ? 1u : 0u;
        }
        sym += adv;
    } while (adv == kLearnedLookupWindow);
    return sym;
}

// Decode one symbol via the inverse-CDF lookup table (dense or sparse).
// `decTable` is this distribution's table, 3 uint32 per bucket {symbol, pdf,
// cdf}; `lookupBits` (q) is its table log. When q == probBits the table is
// dense and one bucket gives the answer directly; when q < probBits the bucket
// gives a starting symbol and a bounded walk over `cdf` resolves the exact
// symbol (at most 2^(probBits-q) steps).
//
// `in` points one past the last word this warp will read for this step; reads
// count down from there, bypass group first then renormalization group.
// `outSym` receives the final symbol: the raw bypassed value when the decoded
// symbol is the sentinel, otherwise the decoded symbol itself. `outBypass`
// reports which of the two happened, so the caller knows whether to add the
// per-distribution offset back (bypassed values are stored unshifted).
// Returns the number of stream words the whole warp read this step.
__device__ __forceinline__ uint32_t learnedDecodeOneWarpLookup(
    bool valid, LearnedStateT& state, uint32_t probBits, uint32_t lookupBits,
    const uint32_t* __restrict__ decTable, const uint32_t* __restrict__ cdf,
    const LearnedEncodedT* __restrict__ in, LearnedSymbolT& outSym,
    bool useBypass, uint32_t sentinel, uint32_t bypassWords, bool& outBypass,
    uint32_t numSlots) {
    uint32_t s_bar = state & ((LearnedStateT(1) << probBits) - 1);

    uint32_t sym;
    uint32_t pdf;
    uint32_t cdfVal;
    if (lookupBits == probBits) {
        const uint32_t* e = decTable + size_t(s_bar) * 3;
        sym = e[0];
        pdf = e[1];
        cdfVal = e[2];
    } else {
        uint32_t bucket = s_bar >> (probBits - lookupBits);
        sym = decTable[size_t(bucket) * 3];
        // Expected symbols per bucket decides the resolver. At ~1 symbol per
        // bucket (the auto table log) the data-dependent walk is a single load
        // and beats a fixed window: measured 73.9 vs 68.4 Gsym/s at q=8. Wide
        // buckets (an explicitly small q) are where the walk diverges across
        // lanes, and there the branch-free window wins: 67.5 vs 60.2 at q=6.
        // The predicate is warp-uniform, so this branch never diverges.
        if ((numSlots >> lookupBits) > 2) {
            sym = learnedResolveSparse(sym, s_bar, cdf, numSlots);
        } else {
            while (cdf[sym + 1] <= s_bar) {
                ++sym;
            }
        }
        pdf = cdf[sym + 1] - cdf[sym];
        cdfVal = cdf[sym];
    }

    uint32_t next = pdf * (state >> probBits) + (s_bar - cdfVal);
    state = valid ? next : state;

    // Bypass group (higher addresses): read it before the renormalization
    // group.
    uint32_t totalBypass = 0;
    bool bypass = false;
    uint32_t raw = 0;
    if (useBypass) {
        bypass = valid && (sym == sentinel);
        auto bvote = __ballot_sync(0xffffffff, bypass);
        totalBypass = __popc(bvote) * bypassWords;
        if (bypass) {
            // Lane L's words end at in - gt*bw - 1, where gt is the number of
            // strictly-higher bypassing lanes. getLaneMaskGe() includes self,
            // so popc(bvote & maskGe) == gt + 1 and the +bw-1 below cancels it.
            int cntGe = int(__popc(bvote & getLaneMaskGe())) * int(bypassWords);
            const LearnedEncodedT* p = in - cntGe + int(bypassWords) - 1;
            for (uint32_t w = 0; w < bypassWords; ++w) {
                raw = (raw << kLearnedEncodedBits) | uint32_t(*p);
                --p;
            }
        }
    }

    const LearnedEncodedT* rin = in - totalBypass;
    bool read = valid && (state < kLearnedMinState);
    auto vote = __ballot_sync(0xffffffff, read);
    auto prefix = __popc(vote & getLaneMaskGe());

    if (read) {
        auto v = rin[-prefix];
        state = (state << kLearnedEncodedBits) + LearnedStateT(v);
    }

    outSym = bypass ? learnedSignExtend(raw, bypassWords * kLearnedEncodedBits)
                    : LearnedSymbolT(sym);
    outBypass = bypass;
    return totalBypass + __popc(vote);
}

}  // namespace dietgpu
