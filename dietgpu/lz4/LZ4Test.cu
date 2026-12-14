/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Round-trip and corrupt-stream tests for batched LZ4. CPU liblz4
// interoperability is exercised from Python (examples/lz4_test.py).

#include <gtest/gtest.h>

#include <cstring>
#include <random>
#include <vector>

#include "dietgpu/lz4/LZ4Codec.h"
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

std::vector<uint8_t> repetitive(size_t n) {
    // Text-like data with local repeats: LZ4's sweet spot.
    std::vector<uint8_t> v(n);
    const char* phrase = "the quick brown fox jumps over the lazy dog. ";
    size_t pl = std::strlen(phrase);
    for (size_t i = 0; i < n; ++i) {
        v[i] = uint8_t(phrase[i % pl]);
    }
    return v;
}

StackDeviceMemory makeRes() { return StackDeviceMemory(0, 256 * 1024 * 1024); }

// Compress one member, decompress, compare. Returns the archive size.
uint64_t roundTrip(const std::vector<uint8_t>& in, uint32_t chunkSize) {
    auto res = makeRes();
    uint64_t n = in.size();
    DevBuf dIn(n ? n : 1), dOut(lz4MaxCompressedSize(n, chunkSize)),
        dDec(n ? n : 1), dSize(8), dSuccess(1);
    if (n) {
        CUDA_VERIFY(cudaMemcpy(dIn.p, in.data(), n, cudaMemcpyHostToDevice));
    }
    const void* ins[1] = {dIn.p};
    void* outs[1] = {dOut.p};
    uint64_t sizes[1] = {n};
    lz4CompressBatch(res, ins, sizes, 1, chunkSize, outs, (uint64_t*)dSize.p,
                     0);
    uint64_t compSize = 0;
    CUDA_VERIFY(cudaMemcpy(&compSize, dSize.p, 8, cudaMemcpyDeviceToHost));
    EXPECT_LE(compSize, lz4MaxCompressedSize(n, chunkSize));

    const void* cins[1] = {dOut.p};
    void* decs[1] = {dDec.p};
    uint64_t caps[1] = {n};
    uint64_t archSizes[1] = {compSize};
    lz4DecompressBatch(res, cins, archSizes, 1, decs, caps,
                       (uint8_t*)dSuccess.p, nullptr, 0);
    CUDA_VERIFY(cudaDeviceSynchronize());
    uint8_t success = 0;
    CUDA_VERIFY(cudaMemcpy(&success, dSuccess.p, 1, cudaMemcpyDeviceToHost));
    EXPECT_EQ(success, 1) << "n=" << n << " chunk=" << chunkSize;
    if (n) {
        std::vector<uint8_t> out(n);
        CUDA_VERIFY(cudaMemcpy(out.data(), dDec.p, n, cudaMemcpyDeviceToHost));
        EXPECT_EQ(out, in) << "n=" << n << " chunk=" << chunkSize;
    }
    return compSize;
}

TEST(LZ4Test, RoundTripShapes) {
    for (uint32_t cs : std::vector<uint32_t>{32768, 65536, 1u << 20}) {
        roundTrip({}, cs);
        roundTrip(randomBytes(1, 1), cs);
        roundTrip(randomBytes(100, 2), cs);
        roundTrip(randomBytes(65536, 3), cs);
        roundTrip(randomBytes(65537, 4), cs);
        roundTrip(randomBytes(100003, 5), cs);
        roundTrip(repetitive(200000), cs);
        roundTrip(std::vector<uint8_t>(100000, 0), cs);
    }
}

TEST(LZ4Test, RepetitiveShrinks) {
    auto data = repetitive(1 << 20);
    uint64_t comp = roundTrip(data, 65536);
    EXPECT_LT(comp, data.size() / 4);
}

TEST(LZ4Test, BatchMixed) {
    auto res = makeRes();
    std::vector<std::vector<uint8_t>> members = {
        {}, randomBytes(1000, 7), repetitive(100000), randomBytes(65537, 8)};
    const uint32_t B = uint32_t(members.size());
    std::vector<DevBuf*> dIn, dOut, dDec;
    std::vector<const void*> ins;
    std::vector<void*> outs, decs;
    std::vector<uint64_t> sizes, caps, archSizes(B);
    for (uint32_t b = 0; b < B; ++b) {
        uint64_t n = members[b].size();
        dIn.push_back(new DevBuf(n ? n : 1));
        dOut.push_back(new DevBuf(lz4MaxCompressedSize(n, 65536)));
        dDec.push_back(new DevBuf(n ? n : 1));
        if (n) {
            CUDA_VERIFY(cudaMemcpy(dIn[b]->p, members[b].data(), n,
                                   cudaMemcpyHostToDevice));
        }
        ins.push_back(dIn[b]->p);
        outs.push_back(dOut[b]->p);
        decs.push_back(dDec[b]->p);
        sizes.push_back(n);
        caps.push_back(n);
    }
    DevBuf dSizes(B * 8), dSuccess(B);
    lz4CompressBatch(res, ins.data(), sizes.data(), B, 65536, outs.data(),
                     (uint64_t*)dSizes.p, 0);
    CUDA_VERIFY(
        cudaMemcpy(archSizes.data(), dSizes.p, B * 8, cudaMemcpyDeviceToHost));
    lz4DecompressBatch(res, outs.data(), archSizes.data(), B, decs.data(),
                       caps.data(), (uint8_t*)dSuccess.p, nullptr, 0);
    CUDA_VERIFY(cudaDeviceSynchronize());
    std::vector<uint8_t> success(B);
    CUDA_VERIFY(
        cudaMemcpy(success.data(), dSuccess.p, B, cudaMemcpyDeviceToHost));
    for (uint32_t b = 0; b < B; ++b) {
        EXPECT_EQ(success[b], 1) << "member " << b;
        uint64_t n = members[b].size();
        if (n) {
            std::vector<uint8_t> out(n);
            CUDA_VERIFY(
                cudaMemcpy(out.data(), dDec[b]->p, n, cudaMemcpyDeviceToHost));
            EXPECT_EQ(out, members[b]) << "member " << b;
        }
    }
    for (auto* p : dIn) delete p;
    for (auto* p : dOut) delete p;
    for (auto* p : dDec) delete p;
}

TEST(LZ4Test, CorruptStreamFailsCleanly) {
    auto res = makeRes();
    auto data = repetitive(200000);
    uint64_t n = data.size();
    DevBuf dIn(n), dOut(lz4MaxCompressedSize(n, 65536)), dDec(n), dSize(8),
        dSuccess(1);
    CUDA_VERIFY(cudaMemcpy(dIn.p, data.data(), n, cudaMemcpyHostToDevice));
    const void* ins[1] = {dIn.p};
    void* outs[1] = {dOut.p};
    uint64_t sizes[1] = {n};
    lz4CompressBatch(res, ins, sizes, 1, 65536, outs, (uint64_t*)dSize.p, 0);
    uint64_t compSize = 0;
    CUDA_VERIFY(cudaMemcpy(&compSize, dSize.p, 8, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> arch(compSize);
    CUDA_VERIFY(
        cudaMemcpy(arch.data(), dOut.p, compSize, cudaMemcpyDeviceToHost));

    auto tryDecompress = [&](const std::vector<uint8_t>& a, uint64_t cap) {
        DevBuf dA(a.size() ? a.size() : 1);
        if (!a.empty()) {
            CUDA_VERIFY(
                cudaMemcpy(dA.p, a.data(), a.size(), cudaMemcpyHostToDevice));
        }
        const void* cins[1] = {dA.p};
        void* decs[1] = {dDec.p};
        uint64_t caps[1] = {cap};
        uint64_t as[1] = {a.size()};
        lz4DecompressBatch(res, cins, as, 1, decs, caps, (uint8_t*)dSuccess.p,
                           nullptr, 0);
        CUDA_VERIFY(cudaDeviceSynchronize());
        uint8_t s = 0;
        CUDA_VERIFY(cudaMemcpy(&s, dSuccess.p, 1, cudaMemcpyDeviceToHost));
        return s;
    };

    // Flip a byte in the block data region.
    auto flipped = arch;
    flipped[flipped.size() - 10] ^= 0x40;
    EXPECT_EQ(tryDecompress(flipped, n), 0);
    // Truncated archive.
    auto trunc = arch;
    trunc.pop_back();
    EXPECT_EQ(tryDecompress(trunc, n), 0);
    // Corrupt the offsets table (chunk 1 start past the data).
    auto badOff = arch;
    uint32_t nc = uint32_t(badOff[0]) | (uint32_t(badOff[1]) << 8);
    ASSERT_GT(nc, 1u);
    size_t offPos = 16 + 4;  // offsets[1]
    badOff[offPos] = 0xff;
    badOff[offPos + 1] = 0xff;
    badOff[offPos + 2] = 0xff;
    badOff[offPos + 3] = 0x7f;
    EXPECT_EQ(tryDecompress(badOff, n), 0);
    // Insufficient output capacity.
    EXPECT_EQ(tryDecompress(arch, n - 1), 0);
    // The context must still be alive: the pristine archive decodes.
    EXPECT_EQ(tryDecompress(arch, n), 1);
}

TEST(LZ4Test, RejectsBadChunkSize) {
    auto res = makeRes();
    DevBuf d(100);
    const void* ins[1] = {d.p};
    void* outs[1] = {d.p};
    uint64_t sizes[1] = {100};
    EXPECT_THROW(lz4CompressBatch(res, ins, sizes, 1, 1024, outs, nullptr, 0),
                 std::runtime_error);
    EXPECT_THROW(
        lz4CompressBatch(res, ins, sizes, 1, 32u << 20, outs, nullptr, 0),
        std::runtime_error);
}

}  // namespace
}  // namespace dietgpu