/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <stdexcept>

#include "dietgpu/learned/GpuLearnedRans.cuh"
#include "dietgpu/learned/LearnedCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

namespace {

void validateLearnedConfig(const LearnedCodecConfig& config,
                           uint32_t numSymbols, uint32_t rowStride) {
    if (!isValidLearnedProbBits(int(config.probBits))) {
        throw std::runtime_error("dietgpu learned: probBits out of range");
    }
    // The bypass sentinel owns one extra slot, so the coding alphabet is
    // maxAlphabet + 1 when bypass is on.
    if (config.maxAlphabet == 0 ||
        learnedNumSlots(config.maxAlphabet, config.useBypass) >
            (1u << config.probBits)) {
        throw std::runtime_error(
            "dietgpu learned: maxAlphabet (+1 for the bypass sentinel) must be "
            "in [1, 2^probBits]");
    }
    if (!isValidLearnedBypassPrecision(config.bypassPrecision)) {
        throw std::runtime_error(
            "dietgpu learned: bypassPrecision must be 16 or 32");
    }
    if (rowStride < learnedRansRowStride(numSymbols, config.useBypass,
                                         config.bypassPrecision)) {
        throw std::runtime_error(
            "dietgpu learned: rowStride is below the worst-case row capacity");
    }
}

constexpr int kLearnedThreads = 256;
constexpr int kWarpsPerBlock = kLearnedThreads / kWarpSize;

}  // namespace

void learnedEncode(const LearnedSymbolT* syms_dev, const int32_t* indexes_dev,
                   const int32_t* offsets_dev, uint32_t numRows,
                   uint32_t numSymbols, uint32_t numDist,
                   const LearnedCodecConfig& config,
                   const LearnedEncTableT* encTable_dev,
                   LearnedEncodedT* words_dev, uint32_t* states_dev,
                   uint32_t* numWords_dev, uint32_t rowStride,
                   cudaStream_t stream) {
    (void)numDist;
    validateLearnedConfig(config, numSymbols, rowStride);
    if (numRows == 0) {
        return;
    }

    auto grid = dim3(divUp(numRows, uint32_t(kWarpsPerBlock)));
    learnedEncodeKernel<kLearnedThreads><<<grid, kLearnedThreads, 0, stream>>>(
        syms_dev, indexes_dev, offsets_dev, numRows, numSymbols,
        config.maxAlphabet, config.probBits, encTable_dev, config.useBypass,
        learnedBypassWords(config.bypassPrecision), words_dev, states_dev,
        numWords_dev, rowStride);
    CUDA_TEST_ERROR();
}

void learnedDecode(const LearnedEncodedT* words_dev, const uint32_t* states_dev,
                   const uint32_t* numWords_dev, uint32_t rowStride,
                   uint32_t numRows, uint32_t numSymbols, uint32_t numDist,
                   const LearnedCodecConfig& config, const uint32_t* cdf_dev,
                   const uint32_t* decTable_dev, uint32_t lookupBits,
                   const int32_t* indexes_dev, const int32_t* offsets_dev,
                   LearnedSymbolT* outSyms_dev, cudaStream_t stream) {
    validateLearnedConfig(config, numSymbols, rowStride);
    if (numRows == 0) {
        return;
    }

    // Stage the decode tables in shared memory only when the whole CDF +
    // inverse-CDF lookup fits the budget; otherwise read them from global.
    const uint32_t numSlots =
        learnedNumSlots(config.maxAlphabet, config.useBypass);
    const size_t smemBytes = (size_t(numDist) * (numSlots + 1) +
                              size_t(numDist) * (size_t(1) << lookupBits) * 3) *
                             sizeof(uint32_t);
    const bool stage = smemBytes <= kLearnedSmemBudget;

    auto grid = dim3(divUp(numRows, uint32_t(kWarpsPerBlock)));
    if (stage) {
        learnedDecodeKernel<kLearnedThreads, true>
            <<<grid, kLearnedThreads, smemBytes, stream>>>(
                words_dev, states_dev, numWords_dev, rowStride, numRows,
                numSymbols, config.maxAlphabet, config.probBits, numDist,
                cdf_dev, decTable_dev, lookupBits, indexes_dev, offsets_dev,
                config.useBypass, learnedBypassWords(config.bypassPrecision),
                outSyms_dev);
    } else {
        learnedDecodeKernel<kLearnedThreads, false>
            <<<grid, kLearnedThreads, 0, stream>>>(
                words_dev, states_dev, numWords_dev, rowStride, numRows,
                numSymbols, config.maxAlphabet, config.probBits, numDist,
                cdf_dev, decTable_dev, lookupBits, indexes_dev, offsets_dev,
                config.useBypass, learnedBypassWords(config.bypassPrecision),
                outSyms_dev);
    }
    CUDA_TEST_ERROR();
}

}  // namespace dietgpu
