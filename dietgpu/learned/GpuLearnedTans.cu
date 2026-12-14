/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "dietgpu/learned/GpuLearnedTable.cuh"
#include "dietgpu/learned/GpuLearnedTans.cuh"
#include "dietgpu/learned/LearnedCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

namespace {

uint32_t hostHighBit(uint32_t x) {
    uint32_t r = 0;
    while (x >>= 1) {
        ++r;
    }
    return r;
}

// One thread codes one row at numInterleaves=1, so the CTA size decides how
// many SMs the same warps spread over. Measured on sm_89 (n=1024, dist=64,
// alphabet=256, pb=12), encode/decode Gsymbol/s at 2048 rows: 256 threads ->
// 2.76/2.52 (only 8 CTAs), 128 -> 4.01/2.99, 64 -> 4.77/3.53, 32 -> 5.34/4.10.
// 32 wins at small and medium batches and ties at large ones.
//
// Lane-group interleaving (numInterleaves > 1) is implemented and is the real
// fix for that occupancy starvation: G lanes share a row's payload cursor, so
// threads per row grow by G and the serial chain shrinks by G. Measured at 2048
// rows, encode/decode Gsymbol/s: G=1 5.32/4.09, G=4 8.85/8.82, G=8 16.72/17.03,
// G=32 50.82/40.59 (9.6x/9.9x). The price is archive size -- each lane flushes
// its own tableLog state, so the ratio goes 0.2455 -> 0.2556 (G=8) -> 0.2900
// (G=32). G=2 is slower than G=1 (ballot overhead not yet amortized). The
// default stays 1 (smallest archive, byte-identical to the serial coder);
// callers opt into a factor for throughput.
constexpr int kTansThreads = 32;

void validateTansConfig(const LearnedCodecConfig& config, uint32_t numSymbols,
                        uint32_t rowStride) {
    if (!isValidLearnedProbBits(int(config.probBits))) {
        throw std::runtime_error("dietgpu learned: probBits out of range");
    }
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
    const uint32_t G = config.numInterleaves;
    if (G != 1 && G != 2 && G != 4 && G != 8 && G != 32) {
        throw std::runtime_error(
            "dietgpu learned: tANS numInterleaves must be 1, 2, 4, 8 or 32");
    }
    if (rowStride < learnedTansRowStrideBytes(numSymbols, config.probBits,
                                              config.useBypass,
                                              config.bypassPrecision, G)) {
        throw std::runtime_error(
            "dietgpu learned: tANS rowStride (bytes) is below the worst-case "
            "row capacity");
    }
}

}  // namespace

void learnedBuildTansTables(const uint32_t* freqs_dev, uint32_t numDist,
                            uint32_t maxAlphabet, uint32_t probBits,
                            bool useBypass, uint32_t* stateTable_dev,
                            int32_t* symbolTT_dev, uint32_t* dtable_dev,
                            uint32_t* pdf_dev, cudaStream_t stream) {
    if (!isValidLearnedProbBits(int(probBits))) {
        throw std::runtime_error("dietgpu learned: probBits out of range");
    }
    const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    if (maxAlphabet == 0 || numSlots > (1u << probBits)) {
        throw std::runtime_error(
            "dietgpu learned: maxAlphabet (+1 for the bypass sentinel) must be "
            "in [1, 2^probBits]");
    }

    const uint32_t L = probBits;
    const uint32_t N = 1u << L;
    const uint32_t target = N - (useBypass ? 1u : 0u);
    const size_t nFreq = size_t(numDist) * maxAlphabet;

    std::vector<uint32_t> freqs(nFreq);
    CUDA_VERIFY(cudaMemcpyAsync(freqs.data(), freqs_dev,
                                nFreq * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream));
    CUDA_VERIFY(cudaStreamSynchronize(stream));

    std::vector<uint32_t> stateTable(size_t(numDist) * N);
    std::vector<int32_t> symbolTT(size_t(numDist) * numSlots * 2);
    std::vector<uint32_t> dtable(size_t(numDist) * N * 3);
    std::vector<uint32_t> pdfOut(size_t(numDist) * numSlots);

    std::vector<uint32_t> pdf(numSlots), cdf(numSlots + 1);
    std::vector<uint32_t> tableSymbol(N), symbolNext(numSlots);
    std::vector<uint32_t> cur(numSlots);

    const uint32_t step = (N >> 1) + (N >> 4) + 3;
    const uint32_t mask = N - 1;

    for (uint32_t k = 0; k < numDist; ++k) {
        learnedQuantizeHost(freqs.data() + size_t(k) * maxAlphabet, maxAlphabet,
                            target, pdf.data(), cdf.data());
        if (useBypass) {
            uint32_t sentinelPdf = N - cdf[maxAlphabet];
            pdf[maxAlphabet] = sentinelPdf;
            cdf[maxAlphabet + 1] = cdf[maxAlphabet] + sentinelPdf;
        }

        // Spread symbols: the odd step is coprime to N=2^L, so position visits
        // every slot exactly once over the N assignments (sum pdf == N).
        uint32_t position = 0;
        for (uint32_t s = 0; s < numSlots; ++s) {
            for (uint32_t i = 0; i < pdf[s]; ++i) {
                tableSymbol[position] = s;
                position = (position + step) & mask;
            }
        }

        // stateTable sorted by symbol: for each slot u (in spread order),
        // append (N + u) to symbol tableSymbol[u]'s region.
        uint32_t total = 0;
        for (uint32_t s = 0; s < numSlots; ++s) {
            cur[s] = total;
            total += pdf[s];
        }
        std::vector<uint32_t> writePos = cur;
        uint32_t* st = stateTable.data() + size_t(k) * N;
        for (uint32_t u = 0; u < N; ++u) {
            uint32_t s = tableSymbol[u];
            st[writePos[s]++] = N + u;
        }

        // symbolTT: deltaNbBits / deltaFindState (canonical FSE).
        total = 0;
        for (uint32_t s = 0; s < numSlots; ++s) {
            int32_t* tt = symbolTT.data() + (size_t(k) * numSlots + s) * 2;
            if (pdf[s] == 0) {
                tt[0] = int32_t(((L + 1) << 16) - N);
                tt[1] = 0;
            } else if (pdf[s] == 1) {
                tt[0] = int32_t((L << 16) - N);
                tt[1] = int32_t(total) - 1;
                total += 1;
            } else {
                uint32_t maxBitsOut = L - hostHighBit(pdf[s] - 1);
                uint32_t minStatePlus = pdf[s] << maxBitsOut;
                tt[0] = int32_t((maxBitsOut << 16) - minStatePlus);
                tt[1] = int32_t(total) - int32_t(pdf[s]);
                total += pdf[s];
            }
        }

        // dtable: {symbol, nbBits, newState} per decode slot.
        for (uint32_t s = 0; s < numSlots; ++s) {
            symbolNext[s] = pdf[s];
        }
        uint32_t* dt = dtable.data() + size_t(k) * N * 3;
        for (uint32_t u = 0; u < N; ++u) {
            uint32_t s = tableSymbol[u];
            uint32_t nextState = symbolNext[s]++;
            uint32_t nbBits = L - hostHighBit(nextState);
            uint32_t newState = (nextState << nbBits) - N;
            dt[u * 3 + 0] = s;
            dt[u * 3 + 1] = nbBits;
            dt[u * 3 + 2] = newState;
        }

        std::copy(pdf.begin(), pdf.end(),
                  pdfOut.begin() + size_t(k) * numSlots);
    }

    CUDA_VERIFY(cudaMemcpyAsync(stateTable_dev, stateTable.data(),
                                stateTable.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
    CUDA_VERIFY(cudaMemcpyAsync(symbolTT_dev, symbolTT.data(),
                                symbolTT.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
    CUDA_VERIFY(cudaMemcpyAsync(dtable_dev, dtable.data(),
                                dtable.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
    CUDA_VERIFY(cudaMemcpyAsync(pdf_dev, pdfOut.data(),
                                pdfOut.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
}

void learnedTansEncode(const LearnedSymbolT* syms_dev,
                       const int32_t* indexes_dev, const int32_t* offsets_dev,
                       uint32_t numRows, uint32_t numSymbols, uint32_t numDist,
                       const LearnedCodecConfig& config,
                       const uint32_t* stateTable_dev,
                       const int32_t* symbolTT_dev, const uint32_t* pdf_dev,
                       uint8_t* words_dev, uint32_t* numBits_dev,
                       uint32_t rowStride, cudaStream_t stream) {
    (void)numDist;
    validateTansConfig(config, numSymbols, rowStride);
    if (config.useBypass && !pdf_dev) {
        throw std::runtime_error(
            "dietgpu learned: useBypass requires the pdf table");
    }
    if (numRows == 0) {
        return;
    }
    const uint32_t G = config.numInterleaves;
    auto grid = dim3(divUp(numRows, uint32_t(kTansThreads / G)));
    tansEncodeKernel<kTansThreads><<<grid, kTansThreads, 0, stream>>>(
        syms_dev, indexes_dev, offsets_dev, numRows, numSymbols,
        config.maxAlphabet, config.probBits, stateTable_dev, symbolTT_dev,
        pdf_dev, config.useBypass, config.bypassPrecision, G, words_dev,
        numBits_dev, rowStride);
    CUDA_TEST_ERROR();
}

void learnedTansDecode(const uint8_t* words_dev, const uint32_t* numBits_dev,
                       uint32_t rowStride, uint32_t numRows,
                       uint32_t numSymbols, uint32_t numDist,
                       const LearnedCodecConfig& config, uint32_t streamBits,
                       const uint32_t* dtable_dev, const int32_t* indexes_dev,
                       const int32_t* offsets_dev, LearnedSymbolT* outSyms_dev,
                       cudaStream_t stream, uint32_t* errorCount_dev) {
    validateTansConfig(config, numSymbols, rowStride);
    if (streamBits != 8 && streamBits != 16) {
        throw std::runtime_error(
            "dietgpu learned: tANS streamBits must be 8 or 16");
    }
    if (numRows == 0) {
        return;
    }
    const uint32_t G = config.numInterleaves;
    auto grid = dim3(divUp(numRows, uint32_t(kTansThreads / G)));
    tansDecodeKernel<kTansThreads><<<grid, kTansThreads, 0, stream>>>(
        words_dev, numBits_dev, rowStride, numRows, numSymbols,
        config.maxAlphabet, config.probBits, streamBits, dtable_dev,
        indexes_dev, offsets_dev, config.useBypass, config.bypassPrecision, G,
        outSyms_dev, numDist, errorCount_dev);
    CUDA_TEST_ERROR();
}

}  // namespace dietgpu
