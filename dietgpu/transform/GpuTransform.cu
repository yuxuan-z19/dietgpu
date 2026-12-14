/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Host wrappers for the data transforms: validation, grid sizing, CUB
// scratch (from the caller's StackDeviceMemory) and trailing-byte passthrough.

#include <algorithm>
#include <cub/cub.cuh>
#include <stdexcept>
#include <type_traits>

#include "dietgpu/transform/GpuTransform.cuh"
#include "dietgpu/transform/TransformCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

namespace {

void checkElemSize(uint32_t elementSize) {
    if (elementSize != 1 && elementSize != 2 && elementSize != 4 &&
        elementSize != 8) {
        throw std::runtime_error(
            "dietgpu transform: elementSize must be 1, 2, 4 or 8");
    }
}

// Trailing bytes that no full element / block covers pass through unchanged.
void copyTail(const void* in, void* out, uint64_t n, uint64_t covered,
              cudaStream_t stream) {
    if (covered < n) {
        CUDA_VERIFY(cudaMemcpyAsync((uint8_t*)out + covered,
                                    (const uint8_t*)in + covered, n - covered,
                                    cudaMemcpyDeviceToDevice, stream));
    }
}

template <typename F>
void dispatchElem(uint32_t elementSize, F&& f) {
    switch (elementSize) {
        case 1:
            f(std::integral_constant<int, 1>{});
            break;
        case 2:
            f(std::integral_constant<int, 2>{});
            break;
        case 4:
            f(std::integral_constant<int, 4>{});
            break;
        case 8:
            f(std::integral_constant<int, 8>{});
            break;
        default:
            throw std::runtime_error("dietgpu transform: bad elementSize");
    }
}

// CUB scans are two-phase: query the scratch size, allocate it from the
// caller's stack, then run. Every transform scan shares this shape.
template <typename InT, typename OutT>
void inclusiveScan(StackDeviceMemory& res, const InT* in, OutT* out, uint64_t n,
                   cudaStream_t stream) {
    size_t tempBytes = 0;
    CUDA_VERIFY(
        cub::DeviceScan::InclusiveSum(nullptr, tempBytes, in, out, n, stream));
    auto temp = res.alloc<uint8_t>(stream, tempBytes);
    CUDA_VERIFY(cub::DeviceScan::InclusiveSum(temp.data(), tempBytes, in, out,
                                              n, stream));
}

template <typename InT, typename OutT>
void exclusiveScan(StackDeviceMemory& res, const InT* in, OutT* out, uint64_t n,
                   cudaStream_t stream) {
    size_t tempBytes = 0;
    CUDA_VERIFY(
        cub::DeviceScan::ExclusiveSum(nullptr, tempBytes, in, out, n, stream));
    auto temp = res.alloc<uint8_t>(stream, tempBytes);
    CUDA_VERIFY(cub::DeviceScan::ExclusiveSum(temp.data(), tempBytes, in, out,
                                              n, stream));
}

// The bitpack blob header is [min (elementSize bytes)][bits u8], read back
// to the host to size the pack / unpack grids (one small D2H, the same
// convention as the ANS compressed-size readback).
struct BitpackHeader {
    uint32_t bits;
    uint64_t min;
};

BitpackHeader readBitpackHeader(const uint8_t* blob, uint32_t elementSize,
                                cudaStream_t stream) {
    uint8_t header[16];
    CUDA_VERIFY(cudaMemcpyAsync(header, blob, elementSize + 1,
                                cudaMemcpyDeviceToHost, stream));
    CUDA_VERIFY(cudaStreamSynchronize(stream));
    uint64_t mn = 0;
    for (uint32_t j = 0; j < elementSize; ++j) {
        mn |= uint64_t(header[j]) << (8 * j);
    }
    return {header[elementSize], mn};
}

}  // namespace

void byteShuffle(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                 uint32_t elementSize, bool inverse, cudaStream_t stream) {
    (void)res;
    checkElemSize(elementSize);
    uint64_t nElems = n / elementSize;
    if (nElems) {
        auto grid = transformGrid(nElems);
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            if (inverse) {
                byteShuffleKernel<E, true>
                    <<<grid, kTransformThreads, 0, stream>>>(
                        (const uint8_t*)in, (uint8_t*)out, nElems);
            } else {
                byteShuffleKernel<E, false>
                    <<<grid, kTransformThreads, 0, stream>>>(
                        (const uint8_t*)in, (uint8_t*)out, nElems);
            }
        });
    }
    copyTail(in, out, n, nElems * elementSize, stream);
    CUDA_TEST_ERROR();
}

void bitShuffle(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                uint32_t elementSize, uint32_t blockSize, bool inverse,
                cudaStream_t stream) {
    (void)res;
    checkElemSize(elementSize);
    if (blockSize == 0 || blockSize % (elementSize * 8) != 0) {
        throw std::runtime_error(
            "dietgpu transform: bitShuffle blockSize must be a positive "
            "multiple of elementSize * 8");
    }
    uint64_t nBlocks = n / blockSize;
    if (nBlocks) {
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            if (inverse) {
                bitShuffleInvKernel<E>
                    <<<uint32_t(nBlocks), kTransformThreads, blockSize,
                       stream>>>((const uint8_t*)in, (uint8_t*)out, blockSize);
            } else {
                bitShuffleFwdKernel<E>
                    <<<uint32_t(nBlocks), E * 8, blockSize, stream>>>(
                        (const uint8_t*)in, (uint8_t*)out, blockSize);
            }
        });
    }
    copyTail(in, out, n, nBlocks * blockSize, stream);
    CUDA_TEST_ERROR();
}

void deltaForward(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                  uint32_t elementSize, cudaStream_t stream) {
    (void)res;
    checkElemSize(elementSize);
    uint64_t nElems = n / elementSize;
    if (nElems) {
        auto grid = transformGrid(nElems);
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            deltaFwdKernel<E><<<grid, kTransformThreads, 0, stream>>>(
                (const uint8_t*)in, (uint8_t*)out, nElems);
        });
    }
    copyTail(in, out, n, nElems * elementSize, stream);
    CUDA_TEST_ERROR();
}

void deltaInverse(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                  uint32_t elementSize, cudaStream_t stream) {
    checkElemSize(elementSize);
    uint64_t nElems = n / elementSize;
    if (nElems) {
        auto wideIn = res.alloc<uint64_t>(stream, nElems);
        auto wideOut = res.alloc<uint64_t>(stream, nElems);
        auto grid = transformGrid(nElems);
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            deltaWidenKernel<E><<<grid, kTransformThreads, 0, stream>>>(
                (const uint8_t*)in, wideIn.data(), nElems);
        });
        inclusiveScan(res, wideIn.data(), wideOut.data(), nElems, stream);
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            deltaNarrowKernel<E><<<grid, kTransformThreads, 0, stream>>>(
                wideOut.data(), (uint8_t*)out, nElems);
        });
    }
    copyTail(in, out, n, nElems * elementSize, stream);
    CUDA_TEST_ERROR();
}

void xorTransform(StackDeviceMemory& res, const void* in, const void* ref,
                  void* out, uint64_t n, cudaStream_t stream) {
    (void)res;
    if (n == 0) {
        return;
    }
    bool aligned =
        ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(ref) |
          reinterpret_cast<uintptr_t>(out)) &
         15) == 0;
    xorKernel<<<transformGrid(n), kTransformThreads, 0, stream>>>(
        (const uint8_t*)in, (const uint8_t*)ref, (uint8_t*)out, n, aligned);
    CUDA_TEST_ERROR();
}

uint64_t rleMaxRuns(uint64_t n) { return n; }

void rleEncode(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
               uint8_t* values, uint32_t* runs, uint32_t* numRuns_dev,
               uint64_t maxRuns, cudaStream_t stream) {
    if (n == 0) {
        CUDA_VERIFY(cudaMemsetAsync(numRuns_dev, 0, sizeof(uint32_t), stream));
        return;
    }
    if (maxRuns < n) {
        throw std::runtime_error("dietgpu transform: rle maxRuns < n");
    }
    auto flags = res.alloc<uint32_t>(stream, n);
    auto runIdx = res.alloc<uint32_t>(stream, n);
    auto starts = res.alloc<uint32_t>(stream, n);
    auto ends = res.alloc<uint32_t>(stream, n);
    CUDA_VERIFY(cudaMemsetAsync(ends.data(), 0, n * sizeof(uint32_t), stream));

    auto grid = transformGrid(n);
    rleFlagsKernel<<<grid, kTransformThreads, 0, stream>>>(in, flags.data(), n);

    // Inclusive prefix: runIdx[i] counts run starts at or before i, so the
    // run owning byte i is runIdx[i] - 1 (an exclusive prefix would misindex
    // every byte after a run's first).
    inclusiveScan(res, flags.data(), runIdx.data(), n, stream);

    rleScatterKernel<<<grid, kTransformThreads, 0, stream>>>(
        in, flags.data(), runIdx.data(), values, starts.data(), ends.data(), n);
    rleCountKernel<<<1, 1, 0, stream>>>(runIdx.data(), numRuns_dev, n);

    // numRuns is needed on the host to size the finalize grid; the count is
    // also kept on device for the pipeline. One u32 D2H here is the same
    // convention as the ANS compressed-size readback.
    uint32_t numRuns = 0;
    CUDA_VERIFY(cudaMemcpyAsync(&numRuns, numRuns_dev, sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream));
    CUDA_VERIFY(cudaStreamSynchronize(stream));
    if (numRuns) {
        rleFinalizeKernel<<<transformGrid(numRuns), kTransformThreads, 0,
                            stream>>>(starts.data(), ends.data(), runs,
                                      numRuns);
    }
    CUDA_TEST_ERROR();
}

void rleDecode(StackDeviceMemory& res, const uint8_t* values,
               const uint32_t* runs, uint32_t numRuns, uint8_t* out, uint64_t n,
               cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    auto offsets = res.alloc<uint32_t>(stream, numRuns);
    exclusiveScan(res, runs, offsets.data(), numRuns, stream);
    rleDecodeKernel<<<transformGrid(n), kTransformThreads, 0, stream>>>(
        values, offsets.data(), numRuns, out, n);
    CUDA_TEST_ERROR();
}

void sparse2to4Pack(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
                    uint8_t* meta, uint8_t* nz, uint32_t* errorCount_dev,
                    cudaStream_t stream) {
    (void)res;
    if (n % 4 != 0) {
        throw std::runtime_error(
            "dietgpu transform: 2:4 pack needs a multiple of 4 bytes");
    }
    uint64_t nGroups = n / 4;
    if (nGroups) {
        sparse2to4PackKernel<<<transformGrid(nGroups), kTransformThreads, 0,
                               stream>>>(in, nGroups, meta, nz, errorCount_dev);
    }
    CUDA_TEST_ERROR();
}

void sparse2to4Unpack(StackDeviceMemory& res, const uint8_t* meta,
                      const uint8_t* nz, uint64_t n, uint8_t* out,
                      cudaStream_t stream) {
    (void)res;
    if (n % 4 != 0) {
        throw std::runtime_error(
            "dietgpu transform: 2:4 unpack needs a multiple of 4 bytes");
    }
    uint64_t nGroups = n / 4;
    if (nGroups) {
        sparse2to4UnpackKernel<<<transformGrid(nGroups), kTransformThreads, 0,
                                 stream>>>(meta, nz, nGroups, out);
    }
    CUDA_TEST_ERROR();
}

void zeroBlockPack(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
                   uint32_t zeroBlockSize, uint8_t* bitmap, uint8_t* nz,
                   uint32_t* numNz_dev, cudaStream_t stream) {
    if (zeroBlockSize == 0) {
        throw std::runtime_error(
            "dietgpu transform: zeroBlockSize must be > 0");
    }
    if (n == 0) {
        CUDA_VERIFY(cudaMemsetAsync(numNz_dev, 0, sizeof(uint32_t), stream));
        return;
    }
    uint32_t numBlocks = uint32_t(divUp(n, uint64_t(zeroBlockSize)));
    auto flags = res.alloc<uint32_t>(stream, numBlocks);
    auto nzIdx = res.alloc<uint32_t>(stream, numBlocks);

    zeroBlockFlagsKernel<<<numBlocks, kTransformThreads, 0, stream>>>(
        in, n, zeroBlockSize, flags.data());

    exclusiveScan(res, flags.data(), nzIdx.data(), numBlocks, stream);

    uint32_t bitmapBytes = divUp(numBlocks, 8u);
    zeroBlockBitmapKernel<<<transformGrid(bitmapBytes), kTransformThreads, 0,
                            stream>>>(flags.data(), numBlocks, bitmap);
    zeroBlockCopyKernel<<<transformGrid(n), kTransformThreads, 0, stream>>>(
        in, flags.data(), nzIdx.data(), zeroBlockSize, n, nz);
    zeroBlockCountKernel<<<1, 1, 0, stream>>>(flags.data(), nzIdx.data(),
                                              numBlocks, numNz_dev);
    CUDA_TEST_ERROR();
}

void zeroBlockUnpack(StackDeviceMemory& res, const uint8_t* bitmap,
                     const uint8_t* nz, uint64_t n, uint32_t zeroBlockSize,
                     uint8_t* out, cudaStream_t stream) {
    if (zeroBlockSize == 0) {
        throw std::runtime_error(
            "dietgpu transform: zeroBlockSize must be > 0");
    }
    if (n == 0) {
        return;
    }
    uint32_t numBlocks = uint32_t(divUp(n, uint64_t(zeroBlockSize)));
    auto flags = res.alloc<uint32_t>(stream, numBlocks);
    auto nzIdx = res.alloc<uint32_t>(stream, numBlocks);

    zeroBlockUnflagsKernel<<<transformGrid(numBlocks), kTransformThreads, 0,
                             stream>>>(bitmap, numBlocks, flags.data());
    exclusiveScan(res, flags.data(), nzIdx.data(), numBlocks, stream);
    zeroBlockScatterKernel<<<transformGrid(n), kTransformThreads, 0, stream>>>(
        nz, flags.data(), nzIdx.data(), zeroBlockSize, n, out);
    CUDA_TEST_ERROR();
}

uint64_t bitpackMaxBytes(uint64_t n, uint32_t elementSize) {
    // header (rounded to 4) + worst-case packed bytes (full element width),
    // rounded to 4: atomicOr touches whole words, so the physical packed
    // region needs word padding even when the logical size is not aligned.
    return roundUp(uint64_t(elementSize + 1), 4ull) + roundUp(n, 4ull);
}

void bitpackEncode(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
                   uint32_t elementSize, uint8_t* out, uint64_t outCapacity,
                   uint64_t* outBytes_dev, cudaStream_t stream) {
    checkElemSize(elementSize);
    if (outCapacity < bitpackMaxBytes(n, elementSize)) {
        throw std::runtime_error(
            "dietgpu transform: bitpack output capacity below worst case");
    }
    uint64_t nElems = n / elementSize;
    uint64_t packedOff = roundUp(uint64_t(elementSize + 1), 4ull);

    // Zero the header's alignment padding so archives are byte-reproducible
    // (uninitialized padding would leak allocator residue into persisted
    // blobs); the header kernel overwrites the first elementSize + 1 bytes.
    CUDA_VERIFY(cudaMemsetAsync(out, 0, packedOff, stream));

    auto minVal = res.alloc<uint64_t>(stream, 1);
    auto maxVal = res.alloc<uint64_t>(stream, 1);
    CUDA_VERIFY(cudaMemsetAsync(minVal.data(), 0xff, sizeof(uint64_t), stream));
    CUDA_VERIFY(cudaMemsetAsync(maxVal.data(), 0, sizeof(uint64_t), stream));

    if (nElems) {
        auto grid = transformGrid(nElems);
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            bitpackMinMaxKernel<E><<<grid, kTransformThreads, 0, stream>>>(
                in, nElems, minVal.data(), maxVal.data());
        });
    }
    uint64_t tail = n - nElems * elementSize;
    dispatchElem(elementSize, [&](auto es) {
        constexpr int E = decltype(es)::value;
        bitpackHeaderKernel<E><<<1, 1, 0, stream>>>(
            minVal.data(), maxVal.data(), nElems, tail, out, outBytes_dev);
    });

    // Zero the packed region (atomicOr accumulates); nElems * elementSize is
    // an upper bound on its used size at any bit width.
    CUDA_VERIFY(
        cudaMemsetAsync(out + packedOff, 0, nElems * elementSize, stream));

    // bits / min live in the blob header just written; read them back for the
    // pack grid.
    auto hdr = readBitpackHeader(out, elementSize, stream);
    uint32_t bits = hdr.bits;
    uint64_t mn = hdr.min;
    if (nElems && bits) {
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            bitpackPackKernel<E>
                <<<transformGrid(nElems), kTransformThreads, 0, stream>>>(
                    in, nElems, bits, mn, (uint32_t*)(out + packedOff));
        });
    }
    // Trailing partial-element bytes ride at the blob's end, unchanged.
    if (tail) {
        uint64_t packedBytes = divUp(nElems * uint64_t(bits), 8ull);
        CUDA_VERIFY(cudaMemcpyAsync(out + packedOff + packedBytes,
                                    in + nElems * elementSize, tail,
                                    cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_TEST_ERROR();
}

void bitpackDecode(StackDeviceMemory& res, const uint8_t* blob, uint8_t* out,
                   uint64_t n, uint32_t elementSize, cudaStream_t stream) {
    (void)res;
    checkElemSize(elementSize);
    uint64_t nElems = n / elementSize;
    auto hdr = readBitpackHeader(blob, elementSize, stream);
    uint32_t bits = hdr.bits;
    uint64_t mn = hdr.min;
    if (nElems) {
        dispatchElem(elementSize, [&](auto es) {
            constexpr int E = decltype(es)::value;
            bitpackUnpackKernel<E>
                <<<transformGrid(nElems), kTransformThreads, 0, stream>>>(
                    blob, out, nElems, bits, mn);
        });
    }
    uint64_t tail = n - nElems * elementSize;
    if (tail) {
        uint64_t packedOff = roundUp(uint64_t(elementSize + 1), 4ull);
        uint64_t packedBytes = divUp(nElems * uint64_t(bits), 8ull);
        CUDA_VERIFY(cudaMemcpyAsync(out + nElems * elementSize,
                                    blob + packedOff + packedBytes, tail,
                                    cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_TEST_ERROR();
}

}  // namespace dietgpu