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

// Build the encode table and per-distribution CDFs from integer frequency
// tables (the model's PMFs, scaled to integers). This runs at init time, not in
// the coding hot loop: frequencies are copied to host, quantized, and the
// resulting tables are uploaded. The decoder rebuilds the identical tables from
// the identical PMFs, so the bitstream itself carries no table.
//
// numSlots = maxAlphabet + (useBypass ? 1 : 0); the extra slot is the bypass
// sentinel at index maxAlphabet and owns exactly one probability slot (all of
// them for a degenerate all-zero distribution, so every symbol bypasses).
//
// freqs_dev: uint32 [numDist * maxAlphabet], row k is distribution k's counts.
// encTable_dev: uint4 [numDist * numSlots] output, {pdf, cdf, div_m1, shift}.
// cdf_dev: uint32 [numDist * (numSlots + 1)] output, cdf[0]=0,
// cdf[numSlots]=2^probBits. Zero-probability symbols have a zero-width interval
// and are routed to bypass, never coded.
// decTable_dev: uint32 [numDist * 2^q * 3] output inverse-CDF lookup, where
// q = learnedLookupBits(probBits, numSlots, inverseCdfPrecision).
void learnedBuildTables(const uint32_t* freqs_dev, uint32_t numDist,
                        uint32_t maxAlphabet, uint32_t probBits, bool useBypass,
                        int inverseCdfPrecision, LearnedEncTableT* encTable_dev,
                        uint32_t* cdf_dev, uint32_t* decTable_dev,
                        cudaStream_t stream);

// Resolve the inverse-CDF lookup table log q (see LearnedCodecConfig).
uint32_t learnedLookupBits(uint32_t probBits, uint32_t numSlots,
                           uint32_t numDist, int inverseCdfPrecision);

// Host-side quantization of one distribution's counts to a pdf/cdf summing to
// `target` (2^probBits, or 2^probBits - 1 when a bypass sentinel slot is
// reserved). Exposed for unit testing. pdf/cdf must have maxAlphabet and
// maxAlphabet+1 entries respectively. Symbols with zero count get pdf 0.
void learnedQuantizeHost(const uint32_t* freqs, uint32_t maxAlphabet,
                         uint32_t target, uint32_t* pdf, uint32_t* cdf);

}  // namespace dietgpu
