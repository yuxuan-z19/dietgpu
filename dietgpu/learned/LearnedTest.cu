/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "dietgpu/learned/GpuLearnedTable.cuh"
#include "dietgpu/learned/LearnedCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

namespace {

// Quantization must produce a valid probability table: pdf sums to the target,
// cdf is monotone with cdf[0]=0 and cdf[alphabet]=target, and every present
// symbol owns at least one slot. Both the full target and the bypass target
// (one slot reserved for the sentinel) are exercised.
TEST(LearnedTest, Quantize) {
    std::mt19937 rng(1234);
    for (uint32_t probBits : {7u, 10u, 12u, 15u}) {
        uint32_t alphabet = std::min(256u, (1u << probBits) - 1);
        for (uint32_t target : {1u << probBits, (1u << probBits) - 1}) {
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<uint32_t> freqs(alphabet);
                for (auto& f : freqs) {
                    f = (rng() % 4 == 0) ? 0 : (1 + rng() % 1000);
                }
                freqs[0] = 1 + rng() % 1000;

                std::vector<uint32_t> pdf(alphabet), cdf(alphabet + 1);
                learnedQuantizeHost(freqs.data(), alphabet, target, pdf.data(),
                                    cdf.data());

                uint64_t sum = 0;
                EXPECT_EQ(cdf[0], 0u);
                for (uint32_t s = 0; s < alphabet; ++s) {
                    sum += pdf[s];
                    EXPECT_EQ(cdf[s + 1], cdf[s] + pdf[s]);
                    if (freqs[s] > 0) {
                        EXPECT_GE(pdf[s], 1u);
                    } else {
                        EXPECT_EQ(pdf[s], 0u);
                    }
                }
                EXPECT_EQ(sum, target);
                EXPECT_EQ(cdf[alphabet], target);
            }
        }
    }
}

// Full round trip. With useBypass, the frequency tables have zero entries and
// the symbol stream mixes in-range, zero-probability and out-of-range values;
// every symbol (including raw out-of-range int32 values) must be recovered.
// Optionally reports the total number of stream words written, so callers can
// compare the cost of bypass against the same data coded without it.
void roundTrip(uint32_t probBits, uint32_t alphabet, uint32_t numDist,
               uint32_t numRows, uint32_t numSymbols, uint32_t seed,
               bool useBypass = false, int inverseCdfPrecision = -1,
               uint32_t bypassPrecision = kLearnedDefaultBypassPrecision,
               bool forceInRange = false, uint64_t* totalWordsOut = nullptr) {
    const uint32_t numSlots = learnedNumSlots(alphabet, useBypass);
    ASSERT_LE(numSlots, 1u << probBits);
    std::mt19937 rng(seed);
    const uint32_t q =
        learnedLookupBits(probBits, numSlots, numDist, inverseCdfPrecision);

    const size_t nFreq = size_t(numDist) * alphabet;
    const size_t nSym = size_t(numRows) * numSymbols;

    std::vector<uint32_t> freqs(nFreq);
    for (size_t i = 0; i < nFreq; ++i) {
        // With bypass, leave ~1/4 of symbols zero-probability; otherwise full
        // support so every in-range symbol is codable.
        freqs[i] = (useBypass && !forceInRange && (rng() % 4 == 0))
                       ? 0
                       : (1 + rng() % 1000);
    }
    // Guarantee each distribution has at least one present symbol.
    for (uint32_t k = 0; k < numDist; ++k) {
        freqs[size_t(k) * alphabet] = 1 + rng() % 1000;
    }

    std::vector<int32_t> syms(nSym), indexes(nSym);
    // bp=16 stores the two's-complement low bits, so out-of-range values must
    // fit in int16; bp=32 carries any int32.
    const uint32_t mag = (bypassPrecision == 16) ? 1000u : 100000u;
    for (size_t i = 0; i < nSym; ++i) {
        indexes[i] = int32_t(rng() % numDist);
        if (useBypass && !forceInRange && (rng() % 5 == 0)) {
            // Out-of-range raw value (negative or >= alphabet).
            syms[i] = (rng() % 2) ? -int32_t(1 + rng() % mag)
                                  : int32_t(alphabet + rng() % mag);
        } else {
            syms[i] = int32_t(rng() % alphabet);
        }
    }

    uint32_t *freqs_dev, *cdf_dev, *states_dev, *numWords_dev, *decTable_dev;
    int32_t *syms_dev, *indexes_dev, *out_dev, *offsets_dev;
    LearnedEncTableT* encTable_dev;
    LearnedEncodedT* words_dev;
    const uint32_t rowStride =
        learnedRansRowStride(numSymbols, useBypass, bypassPrecision);
    CUDA_VERIFY(cudaMalloc(&freqs_dev, nFreq * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&offsets_dev, numDist * sizeof(int32_t)));
    CUDA_VERIFY(cudaMemset(offsets_dev, 0, numDist * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(
        &encTable_dev, size_t(numDist) * numSlots * sizeof(LearnedEncTableT)));
    CUDA_VERIFY(cudaMalloc(
        &cdf_dev, size_t(numDist) * (numSlots + 1) * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&decTable_dev,
                           size_t(numDist) * (1u << q) * 3 * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&syms_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(&indexes_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(&out_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(
        &words_dev, size_t(numRows) * rowStride * sizeof(LearnedEncodedT)));
    CUDA_VERIFY(
        cudaMalloc(&states_dev, size_t(numRows) * 32 * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&numWords_dev, numRows * sizeof(uint32_t)));

    CUDA_VERIFY(cudaMemcpy(freqs_dev, freqs.data(), nFreq * sizeof(uint32_t),
                           cudaMemcpyHostToDevice));
    CUDA_VERIFY(cudaMemcpy(syms_dev, syms.data(), nSym * sizeof(int32_t),
                           cudaMemcpyHostToDevice));
    CUDA_VERIFY(cudaMemcpy(indexes_dev, indexes.data(), nSym * sizeof(int32_t),
                           cudaMemcpyHostToDevice));

    cudaStream_t stream = 0;
    LearnedCodecConfig config(probBits, alphabet, useBypass, bypassPrecision);

    learnedBuildTables(freqs_dev, numDist, alphabet, probBits, useBypass,
                       inverseCdfPrecision, encTable_dev, cdf_dev, decTable_dev,
                       stream);
    learnedEncode(syms_dev, indexes_dev, offsets_dev, numRows, numSymbols,
                  numDist, config, encTable_dev, words_dev, states_dev,
                  numWords_dev, rowStride, stream);
    learnedDecode(words_dev, states_dev, numWords_dev, rowStride, numRows,
                  numSymbols, numDist, config, cdf_dev, decTable_dev, q,
                  indexes_dev, offsets_dev, out_dev, stream);
    CUDA_VERIFY(cudaStreamSynchronize(stream));

    std::vector<int32_t> out(nSym);
    CUDA_VERIFY(cudaMemcpy(out.data(), out_dev, nSym * sizeof(int32_t),
                           cudaMemcpyDeviceToHost));
    std::vector<uint32_t> numWords(numRows);
    CUDA_VERIFY(cudaMemcpy(numWords.data(), numWords_dev,
                           numRows * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < nSym; ++i) {
        ASSERT_EQ(out[i], syms[i])
            << "mismatch at " << i << " (pb=" << probBits
            << " alpha=" << alphabet << " dist=" << numDist
            << " rows=" << numRows << " n=" << numSymbols
            << " bypass=" << useBypass << ")";
    }
    uint64_t totalWords = 0;
    for (uint32_t r = 0; r < numRows; ++r) {
        EXPECT_LE(numWords[r], rowStride);
        totalWords += numWords[r];
    }

    cudaFree(freqs_dev);
    cudaFree(encTable_dev);
    cudaFree(cdf_dev);
    cudaFree(decTable_dev);
    cudaFree(syms_dev);
    cudaFree(indexes_dev);
    cudaFree(out_dev);
    cudaFree(offsets_dev);
    cudaFree(words_dev);
    cudaFree(states_dev);
    cudaFree(numWords_dev);
    if (totalWordsOut) {
        *totalWordsOut = totalWords;
    }
}

TEST(LearnedTest, RoundTripPrecisionSweep) {
    for (uint32_t pb = kLearnedMinProbBits; pb <= kLearnedMaxProbBits; ++pb) {
        uint32_t alphabet = std::min(256u, (1u << pb) - 1);
        roundTrip(pb, alphabet, 8, 64, 1024, 100 + pb);
    }
}

TEST(LearnedTest, RoundTripShapes) {
    for (uint32_t rows : {1u, 3u, 33u, 256u}) {
        for (uint32_t n : {1u, 31u, 32u, 33u, 1024u, 4096u}) {
            roundTrip(12, 256, 16, rows, n, rows * 1000 + n);
        }
    }
}

TEST(LearnedTest, RoundTripManyDistributions) {
    roundTrip(12, 256, 256, 128, 2048, 7);
    roundTrip(15, 256, 64, 64, 4096, 11);
    roundTrip(10, 64, 32, 200, 3000, 13);
}

TEST(LearnedTest, RoundTripSingleDistribution) {
    roundTrip(12, 256, 1, 64, 4096, 17);
}

TEST(LearnedTest, RoundTripBypass) {
    // Zero-probability and out-of-range symbols, including raw int32 values far
    // outside the alphabet, across precision and warp-boundary shapes.
    roundTrip(12, 256, 16, 64, 4096, 23, /*useBypass=*/true);
    roundTrip(15, 256, 32, 33, 1024, 29, /*useBypass=*/true);
    roundTrip(10, 64, 8, 100, 3000, 31, /*useBypass=*/true);
    roundTrip(12, 256, 16, 3, 33, 37, /*useBypass=*/true);
    roundTrip(12, 256, 1, 64, 4096, 41, /*useBypass=*/true);
    // 16-bit bypass precision for callers that know their range fits.
    roundTrip(12, 256, 16, 64, 1024, 43, /*useBypass=*/true, -1, 16);
}

// The bypass sentinel must cost nothing when no symbol actually bypasses, and
// must carry the full int32 range when symbols do. The old design wrote a flag
// byte plus an int32 value for EVERY position (5 bytes/symbol); the in-stream
// design only pays for positions that bypass.
TEST(LearnedTest, BypassInStream) {
    // Same in-range data, same seed: bypass on reserves one probability slot,
    // so the quantization is very slightly coarser, but the word count must be
    // essentially unchanged -- not inflated by per-position side data.
    uint64_t off = 0, on = 0;
    roundTrip(12, 256, 16, 64, 1024, 101, false, -1, 32, true, &off);
    roundTrip(12, 256, 16, 64, 1024, 101, true, -1, 32, true, &on);
    EXPECT_LE(on, off + off / 100 + 64)
        << "bypass must be ~free when nothing bypasses (off=" << off
        << " on=" << on << ")";
    EXPECT_GT(on, 0u);

    // Extreme raw values must survive the 32-bit in-stream bypass.
    const uint32_t numRows = 4, numSymbols = 64, alphabet = 256, numDist = 4;
    const size_t nSym = size_t(numRows) * numSymbols;
    std::mt19937 rng(999);
    std::vector<uint32_t> freqs(size_t(numDist) * alphabet, 7);
    std::vector<int32_t> syms(nSym), indexes(nSym);
    const int32_t extremes[] = {std::numeric_limits<int32_t>::min(),
                                std::numeric_limits<int32_t>::max(),
                                -1,
                                0,
                                int32_t(alphabet),
                                int32_t(alphabet) + 1,
                                -1000000,
                                1000000};
    for (size_t i = 0; i < nSym; ++i) {
        indexes[i] = int32_t(rng() % numDist);
        syms[i] = (i % 3 == 0) ? extremes[i % 8] : int32_t(rng() % alphabet);
    }

    uint32_t *freqs_dev, *cdf_dev, *states_dev, *numWords_dev, *decTable_dev;
    int32_t *syms_dev, *indexes_dev, *out_dev, *offsets_dev;
    LearnedEncTableT* encTable_dev;
    LearnedEncodedT* words_dev;
    const uint32_t numSlots = learnedNumSlots(alphabet, true);
    const uint32_t q = learnedLookupBits(12, numSlots, numDist, -1);
    const uint32_t rowStride = learnedRansRowStride(numSymbols, true, 32);
    CUDA_VERIFY(cudaMalloc(&freqs_dev, freqs.size() * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&offsets_dev, numDist * sizeof(int32_t)));
    CUDA_VERIFY(cudaMemset(offsets_dev, 0, numDist * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(
        &encTable_dev, size_t(numDist) * numSlots * sizeof(LearnedEncTableT)));
    CUDA_VERIFY(cudaMalloc(
        &cdf_dev, size_t(numDist) * (numSlots + 1) * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&decTable_dev,
                           size_t(numDist) * (1u << q) * 3 * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&syms_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(&indexes_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(&out_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(
        &words_dev, size_t(numRows) * rowStride * sizeof(LearnedEncodedT)));
    CUDA_VERIFY(
        cudaMalloc(&states_dev, size_t(numRows) * 32 * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&numWords_dev, numRows * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMemcpy(freqs_dev, freqs.data(),
                           freqs.size() * sizeof(uint32_t),
                           cudaMemcpyHostToDevice));
    CUDA_VERIFY(cudaMemcpy(syms_dev, syms.data(), nSym * sizeof(int32_t),
                           cudaMemcpyHostToDevice));
    CUDA_VERIFY(cudaMemcpy(indexes_dev, indexes.data(), nSym * sizeof(int32_t),
                           cudaMemcpyHostToDevice));

    cudaStream_t stream = 0;
    LearnedCodecConfig config(12, alphabet, true, 32);
    learnedBuildTables(freqs_dev, numDist, alphabet, 12, true, -1, encTable_dev,
                       cdf_dev, decTable_dev, stream);
    learnedEncode(syms_dev, indexes_dev, offsets_dev, numRows, numSymbols,
                  numDist, config, encTable_dev, words_dev, states_dev,
                  numWords_dev, rowStride, stream);
    learnedDecode(words_dev, states_dev, numWords_dev, rowStride, numRows,
                  numSymbols, numDist, config, cdf_dev, decTable_dev, q,
                  indexes_dev, offsets_dev, out_dev, stream);
    CUDA_VERIFY(cudaStreamSynchronize(stream));
    std::vector<int32_t> out(nSym);
    CUDA_VERIFY(cudaMemcpy(out.data(), out_dev, nSym * sizeof(int32_t),
                           cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nSym; ++i) {
        ASSERT_EQ(out[i], syms[i]) << "extreme-value mismatch at " << i;
    }

    cudaFree(freqs_dev);
    cudaFree(encTable_dev);
    cudaFree(cdf_dev);
    cudaFree(decTable_dev);
    cudaFree(syms_dev);
    cudaFree(indexes_dev);
    cudaFree(out_dev);
    cudaFree(offsets_dev);
    cudaFree(words_dev);
    cudaFree(states_dev);
    cudaFree(numWords_dev);
}

TEST(LearnedTest, RoundTripInverseCdf) {
    // Dense (q == probBits) and sparse (q < probBits) inverse-CDF decode
    // lookups must both round-trip exactly, including high precision where
    // sparse is required to keep the table small.
    roundTrip(12, 256, 16, 64, 2048, 81, false, /*inverseCdfPrecision=*/12);
    roundTrip(12, 256, 16, 64, 2048, 83, false, /*inverseCdfPrecision=*/7);
    roundTrip(15, 256, 32, 64, 4096, 87, false, /*inverseCdfPrecision=*/-1);
    roundTrip(15, 256, 32, 64, 4096, 89, false, /*inverseCdfPrecision=*/6);
    roundTrip(14, 256, 16, 33, 1024, 91, true, /*inverseCdfPrecision=*/5);
    roundTrip(10, 64, 8, 100, 3000, 93, true, /*inverseCdfPrecision=*/4);
}

// tANS round trip (one thread per row, byte-granular bitstream).
void tansRoundTrip(uint32_t probBits, uint32_t alphabet, uint32_t numDist,
                   uint32_t numRows, uint32_t numSymbols, uint32_t seed,
                   bool useBypass = false,
                   uint32_t bypassPrecision = kLearnedDefaultBypassPrecision,
                   uint32_t streamBits = 16, uint32_t numInterleaves = 1) {
    const uint32_t numSlots = learnedNumSlots(alphabet, useBypass);
    ASSERT_LE(numSlots, 1u << probBits);
    std::mt19937 rng(seed);
    const uint32_t N = 1u << probBits;
    const size_t nFreq = size_t(numDist) * alphabet;
    const size_t nSym = size_t(numRows) * numSymbols;
    const uint32_t rowStride = learnedTansRowStrideBytes(
        numSymbols, probBits, useBypass, bypassPrecision, numInterleaves);

    std::vector<uint32_t> freqs(nFreq);
    for (size_t i = 0; i < nFreq; ++i) {
        freqs[i] = (useBypass && (rng() % 4 == 0)) ? 0 : (1 + rng() % 1000);
    }
    for (uint32_t k = 0; k < numDist; ++k) {
        freqs[size_t(k) * alphabet] = 1 + rng() % 1000;
    }
    std::vector<int32_t> syms(nSym), indexes(nSym);
    const uint32_t mag = (bypassPrecision == 16) ? 1000u : 100000u;
    for (size_t i = 0; i < nSym; ++i) {
        indexes[i] = int32_t(rng() % numDist);
        if (useBypass && (rng() % 5 == 0)) {
            syms[i] = (rng() % 2) ? -int32_t(1 + rng() % mag)
                                  : int32_t(alphabet + rng() % mag);
        } else {
            syms[i] = int32_t(rng() % alphabet);
        }
    }

    uint32_t *freqs_dev, *stateTable_dev, *dtable_dev, *pdf_dev, *numBits_dev;
    uint8_t* words_dev;
    int32_t *symbolTT_dev, *syms_dev, *indexes_dev, *out_dev, *offsets_dev;
    CUDA_VERIFY(cudaMalloc(&freqs_dev, nFreq * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&offsets_dev, numDist * sizeof(int32_t)));
    CUDA_VERIFY(cudaMemset(offsets_dev, 0, numDist * sizeof(int32_t)));
    CUDA_VERIFY(
        cudaMalloc(&stateTable_dev, size_t(numDist) * N * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&symbolTT_dev,
                           size_t(numDist) * numSlots * 2 * sizeof(int32_t)));
    CUDA_VERIFY(
        cudaMalloc(&dtable_dev, size_t(numDist) * N * 3 * sizeof(uint32_t)));
    CUDA_VERIFY(
        cudaMalloc(&pdf_dev, size_t(numDist) * numSlots * sizeof(uint32_t)));
    CUDA_VERIFY(cudaMalloc(&syms_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(&indexes_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(cudaMalloc(&out_dev, nSym * sizeof(int32_t)));
    CUDA_VERIFY(
        cudaMalloc(&words_dev, size_t(numRows) * rowStride * sizeof(uint8_t)));
    CUDA_VERIFY(cudaMalloc(
        &numBits_dev, size_t(numRows) * numInterleaves * sizeof(uint32_t)));

    CUDA_VERIFY(cudaMemcpy(freqs_dev, freqs.data(), nFreq * sizeof(uint32_t),
                           cudaMemcpyHostToDevice));
    CUDA_VERIFY(cudaMemcpy(syms_dev, syms.data(), nSym * sizeof(int32_t),
                           cudaMemcpyHostToDevice));
    CUDA_VERIFY(cudaMemcpy(indexes_dev, indexes.data(), nSym * sizeof(int32_t),
                           cudaMemcpyHostToDevice));

    cudaStream_t stream = 0;
    LearnedCodecConfig config(probBits, alphabet, useBypass, bypassPrecision);
    config.numInterleaves = numInterleaves;

    learnedBuildTansTables(freqs_dev, numDist, alphabet, probBits, useBypass,
                           stateTable_dev, symbolTT_dev, dtable_dev, pdf_dev,
                           stream);
    learnedTansEncode(syms_dev, indexes_dev, offsets_dev, numRows, numSymbols,
                      numDist, config, stateTable_dev, symbolTT_dev, pdf_dev,
                      words_dev, numBits_dev, rowStride, stream);
    learnedTansDecode(words_dev, numBits_dev, rowStride, numRows, numSymbols,
                      numDist, config, streamBits, dtable_dev, indexes_dev,
                      offsets_dev, out_dev, stream);
    CUDA_VERIFY(cudaStreamSynchronize(stream));

    std::vector<int32_t> out(nSym);
    CUDA_VERIFY(cudaMemcpy(out.data(), out_dev, nSym * sizeof(int32_t),
                           cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < nSym; ++i) {
        ASSERT_EQ(out[i], syms[i])
            << "tans mismatch at " << i << " (pb=" << probBits
            << " alpha=" << alphabet << " dist=" << numDist
            << " rows=" << numRows << " n=" << numSymbols
            << " bypass=" << useBypass << ")";
    }

    cudaFree(freqs_dev);
    cudaFree(stateTable_dev);
    cudaFree(symbolTT_dev);
    cudaFree(dtable_dev);
    cudaFree(pdf_dev);
    cudaFree(syms_dev);
    cudaFree(indexes_dev);
    cudaFree(out_dev);
    cudaFree(offsets_dev);
    cudaFree(words_dev);
    cudaFree(numBits_dev);
}

TEST(LearnedTest, TansRoundTrip) {
    tansRoundTrip(10, 256, 8, 64, 1024, 51);
    tansRoundTrip(12, 256, 16, 200, 2048, 53);
    tansRoundTrip(8, 64, 32, 128, 4096, 57);
    tansRoundTrip(12, 256, 1, 64, 4096, 59);
    tansRoundTrip(7, 127, 8, 33, 1000, 61);
    // 8-bit reload chunk width must decode the same stream.
    tansRoundTrip(12, 256, 8, 33, 1000, 63, false, 32, /*streamBits=*/8);
}

TEST(LearnedTest, TansRoundTripBypass) {
    tansRoundTrip(12, 256, 16, 64, 4096, 67, /*useBypass=*/true);
    tansRoundTrip(10, 64, 8, 100, 3000, 71, /*useBypass=*/true);
    tansRoundTrip(12, 256, 16, 3, 33, 73, /*useBypass=*/true);
    tansRoundTrip(12, 256, 16, 33, 1024, 75, /*useBypass=*/true, 16);
    tansRoundTrip(12, 256, 8, 33, 1000, 77, /*useBypass=*/true, 32, 8);
}

// Lane-group interleaving: G lanes share one row's payload cursor while each
// owns its state and bit container. Every factor must round-trip exactly,
// including rows that are not a multiple of G and rows shorter than G.
TEST(LearnedTest, TansInterleaved) {
    for (uint32_t G : {1u, 2u, 4u, 8u, 32u}) {
        tansRoundTrip(12, 256, 16, 64, 1024, 200 + G, false, 32, 16, G);
        tansRoundTrip(12, 256, 16, 33, 1000, 300 + G, true, 32, 16, G);
        tansRoundTrip(10, 64, 8, 7, 33, 400 + G, true, 32, 8, G);
        tansRoundTrip(15, 256, 4, 5, 4096, 500 + G, true, 32, 16, G);
        tansRoundTrip(7, 127, 3, 9, 64, 600 + G, true, 16, 16, G);
        // Fewer rows than lanes, and a single row.
        tansRoundTrip(12, 256, 2, 1, 1024, 700 + G, true, 32, 16, G);
        tansRoundTrip(12, 256, 2, 3, 17, 800 + G, false, 32, 16, G);
    }
}

// Corrupt-stream hardening: every stream-derived index is clamped, so a
// corrupt stream must decode to bounded garbage and report through the error
// counter -- never an illegal memory access (which would poison the CUDA
// context for every test that follows). Structural corruptions must be
// detected; random payload flips may or may not be structurally visible (tANS
// has no checksum), but must always complete cleanly.
TEST(LearnedTest, TansCorruptStream) {
    const uint32_t probBits = 10, alphabet = 64, numDist = 4;
    const uint32_t numRows = 16, numSymbols = 256;
    const uint32_t N = 1u << probBits;
    const size_t nFreq = size_t(numDist) * alphabet;
    const size_t nSym = size_t(numRows) * numSymbols;

    std::mt19937 rng(9001);
    std::vector<uint32_t> freqs(nFreq);
    for (auto& f : freqs) {
        f = 1 + rng() % 1000;
    }
    std::vector<int32_t> syms(nSym), indexes(nSym);
    for (size_t i = 0; i < nSym; ++i) {
        syms[i] = int32_t(rng() % alphabet);
        indexes[i] = int32_t(rng() % numDist);
    }

    for (uint32_t G : {1u, 8u}) {
        const uint32_t rowStride =
            learnedTansRowStrideBytes(numSymbols, probBits, false, 32, G);
        LearnedCodecConfig config(probBits, alphabet, false, 32);
        config.numInterleaves = G;
        cudaStream_t stream = 0;

        uint32_t *freqs_dev, *stateTable_dev, *dtable_dev, *pdf_dev,
            *numBits_dev, *error_dev;
        uint8_t* words_dev;
        int32_t *symbolTT_dev, *syms_dev, *indexes_dev, *out_dev, *offsets_dev;
        CUDA_VERIFY(cudaMalloc(&freqs_dev, nFreq * sizeof(uint32_t)));
        CUDA_VERIFY(cudaMalloc(&offsets_dev, numDist * sizeof(int32_t)));
        CUDA_VERIFY(cudaMemset(offsets_dev, 0, numDist * sizeof(int32_t)));
        CUDA_VERIFY(cudaMalloc(&stateTable_dev,
                               size_t(numDist) * N * sizeof(uint32_t)));
        CUDA_VERIFY(cudaMalloc(
            &symbolTT_dev, size_t(numDist) * alphabet * 2 * sizeof(int32_t)));
        CUDA_VERIFY(cudaMalloc(&dtable_dev,
                               size_t(numDist) * N * 3 * sizeof(uint32_t)));
        CUDA_VERIFY(cudaMalloc(&pdf_dev,
                               size_t(numDist) * alphabet * sizeof(uint32_t)));
        CUDA_VERIFY(cudaMalloc(&syms_dev, nSym * sizeof(int32_t)));
        CUDA_VERIFY(cudaMalloc(&indexes_dev, nSym * sizeof(int32_t)));
        CUDA_VERIFY(cudaMalloc(&out_dev, nSym * sizeof(int32_t)));
        CUDA_VERIFY(cudaMalloc(&words_dev, size_t(numRows) * rowStride));
        CUDA_VERIFY(
            cudaMalloc(&numBits_dev, size_t(numRows) * G * sizeof(uint32_t)));
        CUDA_VERIFY(cudaMalloc(&error_dev, sizeof(uint32_t)));
        CUDA_VERIFY(cudaMemcpy(freqs_dev, freqs.data(),
                               nFreq * sizeof(uint32_t),
                               cudaMemcpyHostToDevice));
        CUDA_VERIFY(cudaMemcpy(syms_dev, syms.data(), nSym * sizeof(int32_t),
                               cudaMemcpyHostToDevice));
        CUDA_VERIFY(cudaMemcpy(indexes_dev, indexes.data(),
                               nSym * sizeof(int32_t), cudaMemcpyHostToDevice));

        learnedBuildTansTables(freqs_dev, numDist, alphabet, probBits, false,
                               stateTable_dev, symbolTT_dev, dtable_dev,
                               pdf_dev, stream);
        learnedTansEncode(syms_dev, indexes_dev, offsets_dev, numRows,
                          numSymbols, numDist, config, stateTable_dev,
                          symbolTT_dev, pdf_dev, words_dev, numBits_dev,
                          rowStride, stream);
        CUDA_VERIFY(cudaStreamSynchronize(stream));

        // Save the pristine stream so each corruption starts from valid bytes.
        std::vector<uint8_t> wordsHost(size_t(numRows) * rowStride);
        std::vector<uint32_t> bitsHost(size_t(numRows) * G);
        CUDA_VERIFY(cudaMemcpy(wordsHost.data(), words_dev, wordsHost.size(),
                               cudaMemcpyDeviceToHost));
        CUDA_VERIFY(cudaMemcpy(bitsHost.data(), numBits_dev,
                               bitsHost.size() * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost));

        auto restore = [&]() {
            CUDA_VERIFY(cudaMemcpy(words_dev, wordsHost.data(),
                                   wordsHost.size(), cudaMemcpyHostToDevice));
            CUDA_VERIFY(cudaMemcpy(numBits_dev, bitsHost.data(),
                                   bitsHost.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice));
        };
        // Decode with the error counter; returns the count, and proves the
        // context is still alive afterwards.
        auto decodeCount = [&]() {
            CUDA_VERIFY(cudaMemset(error_dev, 0, sizeof(uint32_t)));
            learnedTansDecode(words_dev, numBits_dev, rowStride, numRows,
                              numSymbols, numDist, config, 16, dtable_dev,
                              indexes_dev, offsets_dev, out_dev, stream,
                              error_dev);
            CUDA_VERIFY(cudaStreamSynchronize(stream));
            uint32_t n = 0;
            CUDA_VERIFY(cudaMemcpy(&n, error_dev, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost));
            return n;
        };

        // Valid stream: zero false positives, exact round trip.
        EXPECT_EQ(decodeCount(), 0u) << "G=" << G;
        std::vector<int32_t> out(nSym);
        CUDA_VERIFY(cudaMemcpy(out.data(), out_dev, nSym * sizeof(int32_t),
                               cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < nSym; ++i) {
            ASSERT_EQ(out[i], syms[i]) << "G=" << G << " at " << i;
        }

        // Length corruptions must be detected, not crash.
        for (uint32_t bad :
             {0u, probBits - 1, rowStride * 8 + 1, 0xffffffffu}) {
            restore();
            CUDA_VERIFY(cudaMemcpy(numBits_dev, &bad, sizeof(uint32_t),
                                   cudaMemcpyHostToDevice));
            EXPECT_GT(decodeCount(), 0u) << "G=" << G << " bad bits " << bad;
        }

        // Out-of-range distribution index (side information) is clamped and
        // flagged.
        restore();
        int32_t badIdx = int32_t(numDist + 5);
        CUDA_VERIFY(cudaMemcpy(indexes_dev, &badIdx, sizeof(int32_t),
                               cudaMemcpyHostToDevice));
        EXPECT_GT(decodeCount(), 0u) << "G=" << G << " bad index";
        CUDA_VERIFY(cudaMemcpy(indexes_dev, indexes.data(),
                               nSym * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Random payload flips: must always complete cleanly (detection is
        // best-effort without a checksum).
        for (int trial = 0; trial < 8; ++trial) {
            restore();
            auto corrupt = wordsHost;
            for (int f = 0; f < 16; ++f) {
                corrupt[rng() % corrupt.size()] ^= uint8_t(1 + rng() % 255);
            }
            CUDA_VERIFY(cudaMemcpy(words_dev, corrupt.data(), corrupt.size(),
                                   cudaMemcpyHostToDevice));
            decodeCount();  // no assertion on the count; no crash is the gate
        }

        // The device must still be fully functional afterwards.
        restore();
        EXPECT_EQ(decodeCount(), 0u) << "G=" << G << " recovery";

        cudaFree(freqs_dev);
        cudaFree(stateTable_dev);
        cudaFree(symbolTT_dev);
        cudaFree(dtable_dev);
        cudaFree(pdf_dev);
        cudaFree(syms_dev);
        cudaFree(indexes_dev);
        cudaFree(out_dev);
        cudaFree(offsets_dev);
        cudaFree(words_dev);
        cudaFree(numBits_dev);
        cudaFree(error_dev);
    }
}

}  // namespace

}  // namespace dietgpu
