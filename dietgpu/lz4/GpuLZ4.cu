/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Host wrappers for batched LZ4: validation, chunk bookkeeping, staging +
// hash-table scratch, CUB prefix sums, and the encode/finalize/place passes.

#include <algorithm>
#include <cub/cub.cuh>
#include <stdexcept>
#include <vector>

#include "dietgpu/lz4/GpuLZ4.cuh"
#include "dietgpu/lz4/LZ4Codec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

namespace {

size_t alignAlloc(size_t bytes) {
    return std::max(kSDMAlignment, roundUp(bytes, kSDMAlignment));
}

uint32_t htLogForChunk(uint32_t chunkSize) {
    // nvCOMP's sizing: round the chunk size up to a power of two, cap at
    // 2^14 entries (a smaller table than the chunk keeps cache utilization
    // high without losing ratio).
    uint32_t pow2 = 1;
    while (pow2 < chunkSize) {
        pow2 <<= 1;
    }
    uint32_t size = std::min(pow2, 16384u);
    uint32_t log = 0;
    while ((1u << log) < size) {
        ++log;
    }
    return log;
}

}  // namespace

bool isValidLZ4ChunkSize(uint32_t chunkSize) {
    return chunkSize >= kLZ4MinChunkSize && chunkSize <= kLZ4MaxChunkSize;
}

uint32_t lz4NumChunks(uint64_t uncompressedBytes, uint32_t chunkSize) {
    return uint32_t(divUp(uncompressedBytes, uint64_t(chunkSize)));
}

uint64_t lz4MaxCompressedSize(uint64_t uncompressedBytes, uint32_t chunkSize) {
    uint32_t nc = lz4NumChunks(uncompressedBytes, chunkSize);
    uint64_t header = kLZ4HeaderFixed + 4ull * (nc + 1);
    uint64_t data = 0;
    if (nc) {
        data = uint64_t(nc - 1) * lz4BlockBound(chunkSize) +
               lz4BlockBound(uncompressedBytes - uint64_t(nc - 1) * chunkSize);
    }
    return header + data;
}

size_t lz4CompressTempSize(uint32_t numInBatch, uint64_t maxUncompressedBytes,
                           uint32_t chunkSize) {
    uint64_t totalChunks =
        uint64_t(numInBatch) * divUp(maxUncompressedBytes, uint64_t(chunkSize));
    uint64_t maxChunkComp = lz4BlockBound(chunkSize);
    uint32_t htSize = 1u << htLogForChunk(chunkSize);
    size_t t = alignAlloc(totalChunks * maxChunkComp);         // staging
    t += alignAlloc(totalChunks * htSize * sizeof(uint32_t));  // hash tables
    t += alignAlloc(totalChunks * sizeof(uint32_t));           // sizes
    t += alignAlloc((totalChunks + 1) * sizeof(uint32_t));     // prefix
    t += alignAlloc((numInBatch + 1) * sizeof(uint32_t));      // chunkStart
    t += 2 * alignAlloc(numInBatch * sizeof(void*));           // ptr arrays
    t += alignAlloc(numInBatch * sizeof(uint64_t));            // inBytes
    t += alignAlloc(numInBatch * sizeof(void*));               // slack
    return t;
}

void lz4CompressBatch(StackDeviceMemory& res, const void* const* in,
                      const uint64_t* inBytes, uint32_t numInBatch,
                      uint32_t chunkSize, void* const* out,
                      uint64_t* outBytes_dev, cudaStream_t stream) {
    if (!in || !inBytes || !out || numInBatch == 0 ||
        !isValidLZ4ChunkSize(chunkSize)) {
        throw std::runtime_error("dietgpu lz4: invalid compress arguments");
    }
    uint64_t maxBytes = 0;
    std::vector<uint32_t> chunkStart(numInBatch + 1, 0);
    for (uint32_t b = 0; b < numInBatch; ++b) {
        // An empty member may carry a null input pointer (nothing is read).
        if ((!in[b] && inBytes[b] != 0) || !out[b]) {
            throw std::runtime_error("dietgpu lz4: null member pointer");
        }
        // Per-chunk offsets are u32: the member's compressed data must fit.
        if (lz4MaxCompressedSize(inBytes[b], chunkSize) > 0xffffffffull) {
            throw std::runtime_error(
                "dietgpu lz4: member too large for u32 chunk offsets; shard "
                "it");
        }
        maxBytes = std::max(maxBytes, inBytes[b]);
        chunkStart[b + 1] = chunkStart[b] + lz4NumChunks(inBytes[b], chunkSize);
    }
    uint32_t totalChunks = chunkStart[numInBatch];
    uint32_t maxChunks = lz4NumChunks(maxBytes, chunkSize);
    uint64_t maxChunkComp = lz4BlockBound(chunkSize);
    uint32_t htLog = htLogForChunk(chunkSize);
    uint32_t htSize = 1u << htLog;

    auto inPtrs = res.copyAlloc(stream, in, numInBatch);
    auto outPtrs = res.copyAlloc(stream, out, numInBatch);
    auto inBytesDev = res.copyAlloc(stream, inBytes, numInBatch);
    auto chunkStartDev =
        res.copyAlloc(stream, chunkStart.data(), numInBatch + 1);

    auto globalOff = res.alloc<uint32_t>(stream, totalChunks + 1);
    if (totalChunks == 0) {
        // All members empty: headers only (offsets are all zero).
        CUDA_VERIFY(
            cudaMemsetAsync(globalOff.data(), 0, sizeof(uint32_t), stream));
        lz4FinalizeKernel<<<divUp(numInBatch, 128u), 128, 0, stream>>>(
            (const void* const*)inPtrs.data(), inBytesDev.data(),
            chunkStartDev.data(), globalOff.data(), chunkSize, numInBatch,
            (void* const*)outPtrs.data(), outBytes_dev);
        CUDA_TEST_ERROR();
        return;
    }

    auto staging = res.alloc<uint8_t>(stream, totalChunks * maxChunkComp);
    auto ht = res.alloc<uint32_t>(stream, totalChunks * htSize);
    CUDA_VERIFY(cudaMemsetAsync(
        ht.data(), 0xff, totalChunks * htSize * sizeof(uint32_t), stream));
    auto sizes = res.alloc<uint32_t>(stream, totalChunks);

    dim3 grid(maxChunks, numInBatch);
    lz4EncodeChunkKernel<<<grid, 128, 0, stream>>>(
        (const void* const*)inPtrs.data(), inBytesDev.data(),
        chunkStartDev.data(), chunkSize, htLog, maxChunkComp, staging.data(),
        ht.data(), htSize, sizes.data());

    size_t tempBytes = 0;
    CUDA_VERIFY(cub::DeviceScan::ExclusiveSum(nullptr, tempBytes, sizes.data(),
                                              globalOff.data(), totalChunks,
                                              stream));
    auto temp = res.alloc<uint8_t>(stream, tempBytes);
    CUDA_VERIFY(cub::DeviceScan::ExclusiveSum(temp.data(), tempBytes,
                                              sizes.data(), globalOff.data(),
                                              totalChunks, stream));
    lz4ScanTailKernel<<<1, 1, 0, stream>>>(sizes.data(), globalOff.data(),
                                           totalChunks);

    lz4FinalizeKernel<<<divUp(numInBatch, 128u), 128, 0, stream>>>(
        (const void* const*)inPtrs.data(), inBytesDev.data(),
        chunkStartDev.data(), globalOff.data(), chunkSize, numInBatch,
        (void* const*)outPtrs.data(), outBytes_dev);

    lz4PlaceKernel<<<grid, 128, 0, stream>>>(
        (const void* const*)inPtrs.data(), inBytesDev.data(),
        chunkStartDev.data(), sizes.data(), chunkSize, maxChunkComp,
        staging.data(), (void* const*)outPtrs.data());
    CUDA_TEST_ERROR();
}

void lz4DecompressBatch(StackDeviceMemory& res, const void* const* in,
                        const uint64_t* inBytes, uint32_t numInBatch,
                        void* const* out, const uint64_t* outCapacity,
                        uint8_t* outSuccess_dev, uint64_t* outBytes_dev,
                        cudaStream_t stream) {
    if (!in || !inBytes || !out || !outCapacity || numInBatch == 0) {
        throw std::runtime_error("dietgpu lz4: invalid decompress arguments");
    }
    for (uint32_t b = 0; b < numInBatch; ++b) {
        // An empty output may carry a null pointer (nothing is written).
        if (!in[b] || (!out[b] && outCapacity[b] != 0)) {
            throw std::runtime_error("dietgpu lz4: null member pointer");
        }
    }
    auto inPtrs = res.copyAlloc(stream, in, numInBatch);
    auto inBytesDev = res.copyAlloc(stream, inBytes, numInBatch);
    auto outPtrs = res.copyAlloc(stream, out, numInBatch);
    auto capDev = res.copyAlloc(stream, outCapacity, numInBatch);
    auto errFlags = res.alloc<uint32_t>(stream, numInBatch);
    CUDA_VERIFY(cudaMemsetAsync(errFlags.data(), 0,
                                numInBatch * sizeof(uint32_t), stream));

    constexpr int kThreads = 256;
    uint32_t maxGrid =
        getMaxResidentBlocks(lz4DecodeKernel<kThreads>, kThreads);
    uint32_t perBatchGrid = divUp(maxGrid, numInBatch) * 4;
    auto grid = dim3(perBatchGrid, numInBatch);
    lz4DecodeKernel<kThreads><<<grid, kThreads, 0, stream>>>(
        (const void* const*)inPtrs.data(), inBytesDev.data(),
        (void* const*)outPtrs.data(), capDev.data(), outSuccess_dev,
        outBytes_dev, errFlags.data());
    lz4StatusFinalizeKernel<<<divUp(numInBatch, 128u), 128, 0, stream>>>(
        numInBatch, errFlags.data(), outSuccess_dev);
    CUDA_TEST_ERROR();
}

}  // namespace dietgpu