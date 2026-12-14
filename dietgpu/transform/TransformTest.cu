/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Round-trip property tests for the data transforms: empty / single element /
// all-zero / random / NaN-byte payloads / unaligned trailing bytes, plus host
// reference cross-checks of the derived stream layouts.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

#include "dietgpu/transform/TransformCodec.h"
#include "dietgpu/utils/StackDeviceMemory.h"

namespace dietgpu {
namespace {

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t n) {
        if (n) {
            CUDA_VERIFY(cudaMalloc(&p, n));
        }
    }
    ~DevBuf() {
        if (p) {
            cudaFree(p);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

std::vector<uint8_t> randomBytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> v(n);
    for (auto& b : v) {
        b = uint8_t(rng() % 256);
    }
    return v;
}

void toDev(const std::vector<uint8_t>& h, void* d) {
    if (!h.empty()) {
        CUDA_VERIFY(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    }
}

std::vector<uint8_t> toHost(const void* d, size_t n) {
    std::vector<uint8_t> h(n);
    if (n) {
        CUDA_VERIFY(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost));
    }
    return h;
}

StackDeviceMemory makeRes() { return StackDeviceMemory(0, 64 * 1024 * 1024); }

// ---- byte shuffle ----

TEST(TransformTest, ByteShuffleRoundTrip) {
    auto res = makeRes();
    for (uint32_t elem : std::vector<uint32_t>{1u, 2u, 4u, 8u}) {
        for (uint64_t n : std::vector<uint64_t>{0ull, 1ull, 3ull, 7ull, 4096ull,
                                                4097ull, 100003ull}) {
            auto in = randomBytes(n, uint32_t(n + elem));
            DevBuf dIn(n), dMid(n), dOut(n);
            toDev(in, dIn.p);
            byteShuffle(res, dIn.p, dMid.p, n, elem, false, 0);
            byteShuffle(res, dMid.p, dOut.p, n, elem, true, 0);
            CUDA_VERIFY(cudaDeviceSynchronize());
            EXPECT_EQ(toHost(dOut.p, n), in) << "elem=" << elem << " n=" << n;
        }
    }
}

TEST(TransformTest, ByteShuffleLayout) {
    // Host reference: out[j * nElems + i] == in[i * elem + j].
    auto res = makeRes();
    const uint32_t elem = 4;
    const uint64_t n = 40;
    auto in = randomBytes(n, 7);
    DevBuf dIn(n), dOut(n);
    toDev(in, dIn.p);
    byteShuffle(res, dIn.p, dOut.p, n, elem, false, 0);
    CUDA_VERIFY(cudaDeviceSynchronize());
    auto out = toHost(dOut.p, n);
    uint64_t nElems = n / elem;
    for (uint64_t i = 0; i < nElems; ++i) {
        for (uint32_t j = 0; j < elem; ++j) {
            EXPECT_EQ(out[j * nElems + i], in[i * elem + j]);
        }
    }
    for (uint64_t i = nElems * elem; i < n; ++i) {
        EXPECT_EQ(out[i], in[i]);  // tail passthrough
    }
}

// ---- bit shuffle ----

TEST(TransformTest, BitShuffleRoundTrip) {
    auto res = makeRes();
    for (uint32_t elem : std::vector<uint32_t>{1u, 2u, 4u, 8u}) {
        for (uint32_t mult : std::vector<uint32_t>{1u, 16u, 128u}) {
            uint32_t bs = elem * 8 * mult;
            for (uint64_t n : std::vector<uint64_t>{
                     0ull, 1ull, uint64_t(bs) - 1, uint64_t(bs),
                     uint64_t(bs) + 7, 3ull * bs + 13}) {
                auto in = randomBytes(n, uint32_t(n + bs));
                DevBuf dIn(n), dMid(n), dOut(n);
                toDev(in, dIn.p);
                bitShuffle(res, dIn.p, dMid.p, n, elem, bs, false, 0);
                bitShuffle(res, dMid.p, dOut.p, n, elem, bs, true, 0);
                CUDA_VERIFY(cudaDeviceSynchronize());
                EXPECT_EQ(toHost(dOut.p, n), in)
                    << "elem=" << elem << " bs=" << bs << " n=" << n;
            }
        }
    }
}

TEST(TransformTest, BitShuffleRejectsBadBlockSize) {
    auto res = makeRes();
    DevBuf d(64);
    EXPECT_THROW(bitShuffle(res, d.p, d.p, 64, 4, 100, false, 0),
                 std::runtime_error);
}

// ---- delta ----

TEST(TransformTest, DeltaRoundTrip) {
    auto res = makeRes();
    for (uint32_t elem : std::vector<uint32_t>{1u, 2u, 4u, 8u}) {
        for (uint64_t n : std::vector<uint64_t>{
                 0ull, 1ull, uint64_t(elem) - 1, uint64_t(elem),
                 uint64_t(elem) + 1, 100003ull}) {
            auto in = randomBytes(n, uint32_t(n * 3 + elem));
            DevBuf dIn(n), dMid(n), dOut(n);
            toDev(in, dIn.p);
            deltaForward(res, dIn.p, dMid.p, n, elem, 0);
            deltaInverse(res, dMid.p, dOut.p, n, elem, 0);
            CUDA_VERIFY(cudaDeviceSynchronize());
            EXPECT_EQ(toHost(dOut.p, n), in) << "elem=" << elem << " n=" << n;
        }
    }
}

TEST(TransformTest, DeltaForwardLayout) {
    // Host reference on a smooth ramp: deltas are constant.
    auto res = makeRes();
    const uint32_t elem = 4;
    const uint64_t nElems = 100;
    std::vector<uint8_t> in(nElems * elem);
    for (uint64_t i = 0; i < nElems; ++i) {
        uint32_t v = uint32_t(1000 + 7 * i);
        std::memcpy(in.data() + i * elem, &v, elem);
    }
    DevBuf dIn(in.size()), dOut(in.size());
    toDev(in, dIn.p);
    deltaForward(res, dIn.p, dOut.p, in.size(), elem, 0);
    CUDA_VERIFY(cudaDeviceSynchronize());
    auto out = toHost(dOut.p, in.size());
    for (uint64_t i = 0; i < nElems; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, out.data() + i * elem, elem);
        EXPECT_EQ(v, i == 0 ? 1000u : 7u);
    }
}

// ---- xor ----

TEST(TransformTest, XorSelfInverse) {
    auto res = makeRes();
    for (uint64_t n :
         std::vector<uint64_t>{0ull, 1ull, 15ull, 16ull, 17ull, 100003ull}) {
        auto in = randomBytes(n, uint32_t(n + 1));
        auto ref = randomBytes(n, uint32_t(n + 2));
        // +1 byte offset exercises the unaligned path.
        for (int off : std::vector<int>{0, 1}) {
            DevBuf dIn(n + off), dRef(n + off), dMid(n + off), dOut(n + off);
            toDev(in, (uint8_t*)dIn.p + off);
            toDev(ref, (uint8_t*)dRef.p + off);
            xorTransform(res, (uint8_t*)dIn.p + off, (uint8_t*)dRef.p + off,
                         (uint8_t*)dMid.p + off, n, 0);
            xorTransform(res, (uint8_t*)dMid.p + off, (uint8_t*)dRef.p + off,
                         (uint8_t*)dOut.p + off, n, 0);
            CUDA_VERIFY(cudaDeviceSynchronize());
            EXPECT_EQ(toHost((uint8_t*)dOut.p + off, n), in)
                << "n=" << n << " off=" << off;
        }
    }
}

// ---- RLE ----

TEST(TransformTest, RleRoundTrip) {
    auto res = makeRes();
    std::vector<std::vector<uint8_t>> cases;
    cases.push_back({});
    cases.push_back({42});
    cases.push_back(std::vector<uint8_t>(10000, 7));
    std::vector<uint8_t> alt(10000);
    for (size_t i = 0; i < alt.size(); ++i) {
        alt[i] = uint8_t(i % 2);
    }
    cases.push_back(alt);
    cases.push_back(randomBytes(100003, 11));
    // Long runs interleaved with noise.
    std::vector<uint8_t> runs;
    for (int r = 0; r < 50; ++r) {
        runs.insert(runs.end(), 1 + r * 37, uint8_t(r));
        runs.insert(runs.end(), 3, uint8_t(200 + r));
    }
    cases.push_back(runs);

    for (size_t c = 0; c < cases.size(); ++c) {
        const auto& in = cases[c];
        uint64_t n = in.size();
        DevBuf dIn(n), dValues(n ? n : 1), dRuns((n ? n : 1) * 4), dNum(4),
            dOut(n);
        toDev(in, dIn.p);
        rleEncode(res, (const uint8_t*)dIn.p, n, (uint8_t*)dValues.p,
                  (uint32_t*)dRuns.p, (uint32_t*)dNum.p, n ? n : 1, 0);
        uint32_t numRuns = 0;
        CUDA_VERIFY(cudaMemcpy(&numRuns, dNum.p, 4, cudaMemcpyDeviceToHost));
        rleDecode(res, (const uint8_t*)dValues.p, (const uint32_t*)dRuns.p,
                  numRuns, (uint8_t*)dOut.p, n, 0);
        CUDA_VERIFY(cudaDeviceSynchronize());
        EXPECT_EQ(toHost(dOut.p, n), in) << "case " << c;

        // Host reference run count.
        uint32_t wantRuns = 0;
        for (uint64_t i = 0; i < n; ++i) {
            if (i == 0 || in[i] != in[i - 1]) {
                ++wantRuns;
            }
        }
        EXPECT_EQ(numRuns, wantRuns) << "case " << c;
    }
}

// ---- 2:4 sparsity ----

std::vector<uint8_t> make2to4(uint64_t n, uint32_t seed) {
    static const int masks[6] = {3, 5, 6, 9, 10, 12};
    std::mt19937 rng(seed);
    std::vector<uint8_t> v(n, 0);
    for (uint64_t g = 0; g < n / 4; ++g) {
        int mask = masks[rng() % 6];
        for (int p = 0; p < 4; ++p) {
            if (mask & (1 << p)) {
                v[4 * g + p] = uint8_t(1 + rng() % 255);
            }
        }
    }
    return v;
}

TEST(TransformTest, Sparse2to4RoundTrip) {
    auto res = makeRes();
    for (uint64_t n :
         std::vector<uint64_t>{0ull, 4ull, 8ull, 4096ull, 100004ull}) {
        auto in = make2to4(n, uint32_t(n + 5));
        DevBuf dIn(n), dMeta(n / 4), dNz(n / 2), dErr(4), dOut(n);
        CUDA_VERIFY(cudaMemset(dErr.p, 0, 4));
        toDev(in, dIn.p);
        sparse2to4Pack(res, (const uint8_t*)dIn.p, n, (uint8_t*)dMeta.p,
                       (uint8_t*)dNz.p, (uint32_t*)dErr.p, 0);
        sparse2to4Unpack(res, (const uint8_t*)dMeta.p, (const uint8_t*)dNz.p, n,
                         (uint8_t*)dOut.p, 0);
        CUDA_VERIFY(cudaDeviceSynchronize());
        uint32_t errs = 0;
        CUDA_VERIFY(cudaMemcpy(&errs, dErr.p, 4, cudaMemcpyDeviceToHost));
        EXPECT_EQ(errs, 0u) << "n=" << n;
        EXPECT_EQ(toHost(dOut.p, n), in) << "n=" << n;
    }
}

TEST(TransformTest, Sparse2to4FlagsInvalid) {
    auto res = makeRes();
    std::vector<uint8_t> in(16, 0);
    in[0] = 1;                  // group 0 has 1 non-zero: invalid
    in[4] = in[5] = in[6] = 1;  // group 1 has 3: invalid
    in[8] = in[9] = 1;          // group 2 valid; group 3 all-zero: also invalid
    DevBuf dIn(16), dMeta(4), dNz(8), dErr(4);
    CUDA_VERIFY(cudaMemset(dErr.p, 0, 4));
    toDev(in, dIn.p);
    sparse2to4Pack(res, (const uint8_t*)dIn.p, 16, (uint8_t*)dMeta.p,
                   (uint8_t*)dNz.p, (uint32_t*)dErr.p, 0);
    CUDA_VERIFY(cudaDeviceSynchronize());
    uint32_t errs = 0;
    CUDA_VERIFY(cudaMemcpy(&errs, dErr.p, 4, cudaMemcpyDeviceToHost));
    EXPECT_EQ(errs, 3u);
}

// ---- zero-block skipping ----

TEST(TransformTest, ZeroBlockRoundTrip) {
    auto res = makeRes();
    for (uint32_t zbs : std::vector<uint32_t>{64u, 4096u}) {
        std::vector<std::vector<uint8_t>> cases;
        cases.push_back({});
        cases.push_back(std::vector<uint8_t>(1, 9));
        cases.push_back(std::vector<uint8_t>(zbs - 1, 0));
        cases.push_back(std::vector<uint8_t>(zbs, 0));
        cases.push_back(std::vector<uint8_t>(zbs + 1, 0));
        cases.push_back(std::vector<uint8_t>(10 * zbs + 7, 0));
        // Structured: every other block non-zero.
        std::vector<uint8_t> structured(10 * zbs + 7, 0);
        for (size_t i = 0; i < structured.size(); ++i) {
            if ((i / zbs) % 2 == 1) {
                structured[i] = uint8_t(1 + i % 251);
            }
        }
        cases.push_back(structured);
        cases.push_back(randomBytes(10 * zbs + 7, 13));

        for (size_t c = 0; c < cases.size(); ++c) {
            const auto& in = cases[c];
            uint64_t n = in.size();
            uint64_t numBlocks = (n + zbs - 1) / zbs;
            DevBuf dIn(n), dBitmap((numBlocks + 7) / 8), dNz(n), dNum(4),
                dOut(n);
            toDev(in, dIn.p);
            zeroBlockPack(res, (const uint8_t*)dIn.p, n, zbs,
                          (uint8_t*)dBitmap.p, (uint8_t*)dNz.p,
                          (uint32_t*)dNum.p, 0);
            uint32_t numNz = 0;
            CUDA_VERIFY(cudaMemcpy(&numNz, dNum.p, 4, cudaMemcpyDeviceToHost));
            zeroBlockUnpack(res, (const uint8_t*)dBitmap.p,
                            (const uint8_t*)dNz.p, n, zbs, (uint8_t*)dOut.p, 0);
            CUDA_VERIFY(cudaDeviceSynchronize());
            EXPECT_EQ(toHost(dOut.p, n), in) << "zbs=" << zbs << " case " << c;

            // Host reference: non-zero block count + bitmap.
            uint32_t wantNz = 0;
            std::vector<uint8_t> wantBitmap((numBlocks + 7) / 8, 0);
            for (uint64_t b = 0; b < numBlocks; ++b) {
                bool any = false;
                for (uint64_t i = b * zbs;
                     i < std::min<uint64_t>(n, (b + 1) * zbs); ++i) {
                    any |= in[i] != 0;
                }
                if (any) {
                    ++wantNz;
                } else {
                    wantBitmap[b / 8] |= uint8_t(1u << (b % 8));
                }
            }
            EXPECT_EQ(numNz, wantNz) << "zbs=" << zbs << " case " << c;
            EXPECT_EQ(toHost(dBitmap.p, wantBitmap.size()), wantBitmap)
                << "zbs=" << zbs << " case " << c;
        }
    }
}

// ---- bitpacking ----

TEST(TransformTest, BitpackRoundTrip) {
    auto res = makeRes();
    for (uint32_t elem : std::vector<uint32_t>{1u, 2u, 4u, 8u}) {
        std::vector<std::vector<uint8_t>> cases;
        cases.push_back({});
        cases.push_back(std::vector<uint8_t>(elem - 1, 0xAB));     // tail only
        cases.push_back(std::vector<uint8_t>(1000 * elem, 0x42));  // constant
        // Small range around a base.
        std::vector<uint8_t> small(1000 * elem + 3);
        std::mt19937 rng(elem);
        for (uint64_t i = 0; i < 1000; ++i) {
            uint64_t v = 100000 + rng() % 17;
            for (uint32_t j = 0; j < elem; ++j) {
                small[i * elem + j] = uint8_t(v >> (8 * j));
            }
        }
        for (size_t i = 1000 * elem; i < small.size(); ++i) {
            small[i] = uint8_t(rng() % 256);
        }
        cases.push_back(small);
        cases.push_back(randomBytes(100003, elem + 21));  // full range

        for (size_t c = 0; c < cases.size(); ++c) {
            const auto& in = cases[c];
            uint64_t n = in.size();
            uint64_t cap = bitpackMaxBytes(n, elem);
            DevBuf dIn(n), dBlob(cap), dBytes(8), dOut(n);
            toDev(in, dIn.p);
            // Poison the blob so uninitialized padding cannot pass unnoticed.
            CUDA_VERIFY(cudaMemset(dBlob.p, 0xFF, cap));
            bitpackEncode(res, (const uint8_t*)dIn.p, n, elem,
                          (uint8_t*)dBlob.p, cap, (uint64_t*)dBytes.p, 0);
            uint64_t blobBytes = 0;
            CUDA_VERIFY(
                cudaMemcpy(&blobBytes, dBytes.p, 8, cudaMemcpyDeviceToHost));
            EXPECT_LE(blobBytes, cap) << "elem=" << elem << " case " << c;
            // The header's alignment padding must be zero: archives stay
            // byte-reproducible and never leak allocator residue.
            uint64_t packedOff = (uint64_t(elem) + 4) & ~3ull;
            if (packedOff > elem + 1 && blobBytes >= packedOff) {
                auto hdr = toHost(dBlob.p, packedOff);
                for (uint64_t j = elem + 1; j < packedOff; ++j) {
                    EXPECT_EQ(hdr[j], 0u) << "elem=" << elem << " case " << c;
                }
            }
            bitpackDecode(res, (const uint8_t*)dBlob.p, (uint8_t*)dOut.p, n,
                          elem, 0);
            CUDA_VERIFY(cudaDeviceSynchronize());
            EXPECT_EQ(toHost(dOut.p, n), in)
                << "elem=" << elem << " case " << c;
        }
    }
}

TEST(TransformTest, BitpackConstantIsHeaderOnly) {
    auto res = makeRes();
    const uint32_t elem = 4;
    std::vector<uint8_t> in(4000, 0);
    uint32_t v = 0xDEADBEEF;
    for (size_t i = 0; i < 1000; ++i) {
        std::memcpy(in.data() + i * elem, &v, elem);
    }
    DevBuf dIn(in.size()), dBlob(bitpackMaxBytes(in.size(), elem)), dBytes(8);
    toDev(in, dIn.p);
    bitpackEncode(res, (const uint8_t*)dIn.p, in.size(), elem,
                  (uint8_t*)dBlob.p, bitpackMaxBytes(in.size(), elem),
                  (uint64_t*)dBytes.p, 0);
    uint64_t blobBytes = 0;
    CUDA_VERIFY(cudaMemcpy(&blobBytes, dBytes.p, 8, cudaMemcpyDeviceToHost));
    // bits = 0: header (rounded to 4) only.
    EXPECT_EQ(blobBytes, 8u);
}

}  // namespace
}  // namespace dietgpu