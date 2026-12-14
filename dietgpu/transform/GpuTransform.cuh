/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>
#include <stdint.h>

#include "dietgpu/utils/DeviceDefs.cuh"
#include "dietgpu/utils/StaticUtils.h"

// Device kernels for the data transforms (TransformCodec.h). Size-preserving
// transforms pass trailing partial elements / blocks through unchanged, so
// arbitrary byte counts round-trip. Structural transforms follow the same
// stream-ordered, caller-scratch conventions as the ANS kernels.
//
// The bitpacking blob layout and the RLE / zero-block stream shapes are part
// of the public format (dietgpu/container.py registry); the 2:4 pattern index
// LUT matches the original Python transform so legacy archives stay
// interoperable.

namespace dietgpu {

constexpr int kTransformThreads = 256;

inline uint32_t transformGrid(uint64_t n) {
    return uint32_t(std::min<uint64_t>(divUp(n, kTransformThreads), 8192));
}

// Little-endian element assembly / scatter over byte pointers (no alignment
// requirement).
template <int ElemSize>
__device__ __forceinline__ uint64_t loadElem(const uint8_t* p) {
    uint64_t v = 0;
#pragma unroll
    for (int j = 0; j < ElemSize; ++j) {
        v |= uint64_t(p[j]) << (8 * j);
    }
    return v;
}

template <int ElemSize>
__device__ __forceinline__ void storeElem(uint8_t* p, uint64_t v) {
#pragma unroll
    for (int j = 0; j < ElemSize; ++j) {
        p[j] = uint8_t(v >> (8 * j));
    }
}

// ---- byte shuffle ----

template <int ElemSize, bool Inverse>
__global__ void byteShuffleKernel(const uint8_t* __restrict__ in,
                                  uint8_t* __restrict__ out, uint64_t nElems) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
#pragma unroll
        for (int j = 0; j < ElemSize; ++j) {
            if (Inverse) {
                out[i * ElemSize + j] = in[j * nElems + i];
            } else {
                out[j * nElems + i] = in[i * ElemSize + j];
            }
        }
    }
}

// ---- bit shuffle ----
// One CTA per full block of blockSize bytes (blockSize % (ElemSize*8) == 0).
// Forward: thread p packs bit plane p from the smem-staged block. Inverse:
// thread e reconstructs element e from the staged planes. Trailing partial
// blocks are copied through by the host wrapper.

template <int ElemSize>
__global__ void bitShuffleFwdKernel(const uint8_t* __restrict__ in,
                                    uint8_t* __restrict__ out,
                                    uint32_t blockSize) {
    constexpr int kBits = ElemSize * 8;
    extern __shared__ uint8_t smem[];
    const uint64_t blockOff = uint64_t(blockIdx.x) * blockSize;
    const uint32_t numElems = blockSize / ElemSize;
    const uint32_t planeStride = numElems / 8;

    for (uint32_t i = threadIdx.x; i < blockSize; i += blockDim.x) {
        smem[i] = in[blockOff + i];
    }
    __syncthreads();

    const uint32_t p = threadIdx.x;  // blockDim.x == kBits
    uint8_t* planeOut = out + blockOff + p * planeStride;
    for (uint32_t k = 0; k < planeStride; ++k) {
        uint8_t byte = 0;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint32_t e = 8 * k + b;
            uint32_t bit = (smem[e * ElemSize + p / 8] >> (p % 8)) & 1;
            byte |= uint8_t(bit << b);
        }
        planeOut[k] = byte;
    }
}

template <int ElemSize>
__global__ void bitShuffleInvKernel(const uint8_t* __restrict__ in,
                                    uint8_t* __restrict__ out,
                                    uint32_t blockSize) {
    extern __shared__ uint8_t smem[];
    const uint64_t blockOff = uint64_t(blockIdx.x) * blockSize;
    const uint32_t numElems = blockSize / ElemSize;
    const uint32_t planeStride = numElems / 8;

    for (uint32_t i = threadIdx.x; i < blockSize; i += blockDim.x) {
        smem[i] = in[blockOff + i];
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < numElems; e += blockDim.x) {
#pragma unroll
        for (int j = 0; j < ElemSize; ++j) {
            uint8_t byte = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t p = j * 8 + b;
                uint32_t bit = (smem[p * planeStride + e / 8] >> (e % 8)) & 1;
                byte |= uint8_t(bit << b);
            }
            out[blockOff + e * ElemSize + j] = byte;
        }
    }
}

// ---- delta ----

template <int ElemSize>
__global__ void deltaFwdKernel(const uint8_t* __restrict__ in,
                               uint8_t* __restrict__ out, uint64_t nElems) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
        uint64_t cur = loadElem<ElemSize>(in + i * ElemSize);
        uint64_t prev = i ? loadElem<ElemSize>(in + (i - 1) * ElemSize) : 0;
        storeElem<ElemSize>(out + i * ElemSize, cur - prev);
    }
}

template <int ElemSize>
__global__ void deltaWidenKernel(const uint8_t* __restrict__ in,
                                 uint64_t* __restrict__ wide, uint64_t nElems) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
        wide[i] = loadElem<ElemSize>(in + i * ElemSize);
    }
}

template <int ElemSize>
__global__ void deltaNarrowKernel(const uint64_t* __restrict__ wide,
                                  uint8_t* __restrict__ out, uint64_t nElems) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
        // Truncation commutes with the modular sum: scanning in uint64 and
        // keeping the low ElemSize bytes is the element-width prefix sum.
        storeElem<ElemSize>(out + i * ElemSize, wide[i]);
    }
}

// ---- xor ----

__global__ void xorKernel(const uint8_t* __restrict__ in,
                          const uint8_t* __restrict__ ref,
                          uint8_t* __restrict__ out, uint64_t n, bool aligned) {
    const uint64_t stride = gridDim.x * blockDim.x;
    if (aligned) {
        const uint4* in4 = (const uint4*)in;
        const uint4* ref4 = (const uint4*)ref;
        uint4* out4 = (uint4*)out;
        uint64_t n16 = n / 16;
        for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16;
             i += stride) {
            uint4 a = in4[i];
            uint4 b = ref4[i];
            out4[i] = uint4{a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w};
        }
        for (uint64_t i = n16 * 16 + blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = in[i] ^ ref[i];
        }
    } else {
        for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
             i += stride) {
            out[i] = in[i] ^ ref[i];
        }
    }
}

// ---- RLE ----

__global__ void rleFlagsKernel(const uint8_t* __restrict__ in,
                               uint32_t* __restrict__ flags, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        flags[i] = (i == 0 || in[i] != in[i - 1]) ? 1u : 0u;
    }
}

__global__ void rleScatterKernel(const uint8_t* __restrict__ in,
                                 const uint32_t* __restrict__ flags,
                                 const uint32_t* __restrict__ runIdx,
                                 uint8_t* __restrict__ values,
                                 uint32_t* __restrict__ starts,
                                 uint32_t* __restrict__ ends, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        uint32_t r = runIdx[i] - 1;  // inclusive prefix -> 0-based run index
        if (flags[i]) {
            values[r] = in[i];
            starts[r] = uint32_t(i);
        }
        atomicMax(&ends[r], uint32_t(i + 1));
    }
}

__global__ void rleFinalizeKernel(const uint32_t* __restrict__ starts,
                                  const uint32_t* __restrict__ ends,
                                  uint32_t* __restrict__ runs,
                                  uint32_t numRuns) {
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < numRuns;
         r += gridDim.x * blockDim.x) {
        runs[r] = ends[r] - starts[r];
    }
}

__global__ void rleCountKernel(const uint32_t* __restrict__ runIdx,
                               uint32_t* __restrict__ numRuns, uint64_t n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        // Inclusive prefix total = number of run starts = number of runs.
        *numRuns = n ? runIdx[n - 1] : 0;
    }
}

// One thread per output byte: find its run by binary search over the run
// start offsets (uniform parallelism even for very long runs).
__global__ void rleDecodeKernel(const uint8_t* __restrict__ values,
                                const uint32_t* __restrict__ offsets,
                                uint32_t numRuns, uint8_t* __restrict__ out,
                                uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        uint32_t lo = 0, hi = numRuns;
        while (hi - lo > 1) {
            uint32_t mid = (lo + hi) / 2;
            if (uint64_t(offsets[mid]) <= i) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        out[i] = values[lo];
    }
}

// ---- 2:4 structured sparsity ----
// Pattern index LUT: the 6 masks with exactly two set bits, in the original
// Python transform's order (3,5,6,9,10,12) -> indices 0..5.

__device__ __constant__ uint8_t kMask2Idx[16] = {
    255, 255, 255, 0, 255, 1, 2, 255, 255, 3, 4, 255, 5, 255, 255, 255};
__device__ __constant__ uint8_t kIdx2Mask[6] = {3, 5, 6, 9, 10, 12};

__global__ void sparse2to4PackKernel(const uint8_t* __restrict__ in,
                                     uint64_t nGroups,
                                     uint8_t* __restrict__ meta,
                                     uint8_t* __restrict__ nz,
                                     uint32_t* __restrict__ errorCount) {
    for (uint64_t g = blockIdx.x * blockDim.x + threadIdx.x; g < nGroups;
         g += gridDim.x * blockDim.x) {
        uint8_t b[4];
        uint32_t mask = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            b[p] = in[4 * g + p];
            if (b[p]) {
                mask |= 1u << p;
            }
        }
        if (__popc(mask) != 2) {
            if (errorCount) {
                atomicAdd(errorCount, 1u);
            }
            meta[g] = 255;
            nz[2 * g] = 0;
            nz[2 * g + 1] = 0;
            continue;
        }
        meta[g] = kMask2Idx[mask];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (mask & (1u << p)) {
                uint32_t rank = __popc(mask & ((1u << p) - 1));
                nz[2 * g + rank] = b[p];
            }
        }
    }
}

__global__ void sparse2to4UnpackKernel(const uint8_t* __restrict__ meta,
                                       const uint8_t* __restrict__ nz,
                                       uint64_t nGroups,
                                       uint8_t* __restrict__ out) {
    for (uint64_t g = blockIdx.x * blockDim.x + threadIdx.x; g < nGroups;
         g += gridDim.x * blockDim.x) {
        uint8_t idx = meta[g];
        uint32_t mask = idx < 6 ? kIdx2Mask[idx] : 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (mask & (1u << p)) {
                uint32_t rank = __popc(mask & ((1u << p) - 1));
                out[4 * g + p] = nz[2 * g + rank];
            } else {
                out[4 * g + p] = 0;
            }
        }
    }
}

// ---- zero-block skipping ----

__global__ void zeroBlockFlagsKernel(const uint8_t* __restrict__ in, uint64_t n,
                                     uint32_t zbs,
                                     uint32_t* __restrict__ flags) {
    const uint64_t blockOff = uint64_t(blockIdx.x) * zbs;
    const uint64_t remain = n - blockOff;
    const uint32_t blockBytes = uint32_t(remain < zbs ? remain : zbs);
    bool any = false;
    for (uint32_t i = threadIdx.x; i < blockBytes; i += blockDim.x) {
        any |= in[blockOff + i] != 0;
    }
    any = __syncthreads_or(any);
    if (threadIdx.x == 0) {
        flags[blockIdx.x] = any ? 1u : 0u;
    }
}

__global__ void zeroBlockBitmapKernel(const uint32_t* __restrict__ flags,
                                      uint32_t numBlocks,
                                      uint8_t* __restrict__ bitmap) {
    uint32_t numBytes = divUp(numBlocks, 8u);
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < numBytes;
         k += gridDim.x * blockDim.x) {
        uint8_t byte = 0;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint32_t blk = 8 * k + b;
            // bit 1 = zero block
            if (blk < numBlocks && flags[blk] == 0) {
                byte |= uint8_t(1u << b);
            }
        }
        bitmap[k] = byte;
    }
}

__global__ void zeroBlockCopyKernel(const uint8_t* __restrict__ in,
                                    const uint32_t* __restrict__ flags,
                                    const uint32_t* __restrict__ nzIdx,
                                    uint32_t zbs, uint64_t n,
                                    uint8_t* __restrict__ nz) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        uint32_t b = uint32_t(i / zbs);
        if (flags[b]) {
            nz[uint64_t(nzIdx[b]) * zbs + (i % zbs)] = in[i];
        }
    }
}

__global__ void zeroBlockCountKernel(const uint32_t* __restrict__ flags,
                                     const uint32_t* __restrict__ nzIdx,
                                     uint32_t numBlocks,
                                     uint32_t* __restrict__ numNz) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *numNz = numBlocks ? nzIdx[numBlocks - 1] + flags[numBlocks - 1] : 0;
    }
}

__global__ void zeroBlockUnflagsKernel(const uint8_t* __restrict__ bitmap,
                                       uint32_t numBlocks,
                                       uint32_t* __restrict__ flags) {
    for (uint32_t b = blockIdx.x * blockDim.x + threadIdx.x; b < numBlocks;
         b += gridDim.x * blockDim.x) {
        flags[b] = (bitmap[b / 8] >> (b % 8)) & 1 ? 0u : 1u;
    }
}

__global__ void zeroBlockScatterKernel(const uint8_t* __restrict__ nz,
                                       const uint32_t* __restrict__ flags,
                                       const uint32_t* __restrict__ nzIdx,
                                       uint32_t zbs, uint64_t n,
                                       uint8_t* __restrict__ out) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        uint32_t b = uint32_t(i / zbs);
        out[i] = flags[b] ? nz[uint64_t(nzIdx[b]) * zbs + (i % zbs)] : 0;
    }
}

// ---- bitpacking ----
// Blob: [min: ElemSize bytes][bits: u8][pad to 4-byte boundary][packed words].
// The packed region is 4-byte aligned so atomicOr is legal.

template <int ElemSize>
__global__ void bitpackMinMaxKernel(const uint8_t* __restrict__ in,
                                    uint64_t nElems,
                                    uint64_t* __restrict__ minVal,
                                    uint64_t* __restrict__ maxVal) {
    uint64_t localMin = ~0ull, localMax = 0;
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
        uint64_t v = loadElem<ElemSize>(in + i * ElemSize);
        localMin = min(localMin, v);
        localMax = max(localMax, v);
    }
    if (localMin != ~0ull) {
        atomicMin((unsigned long long*)minVal, (unsigned long long)localMin);
        atomicMax((unsigned long long*)maxVal, (unsigned long long)localMax);
    }
}

template <int ElemSize>
__global__ void bitpackHeaderKernel(const uint64_t* __restrict__ minVal,
                                    const uint64_t* __restrict__ maxVal,
                                    uint64_t nElems, uint64_t tail,
                                    uint8_t* __restrict__ out,
                                    uint64_t* __restrict__ outBytes) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t mn = nElems ? *minVal : 0;
        uint64_t range = nElems ? *maxVal - mn : 0;
        uint32_t bits = range ? 64 - __clzll(range) : 0;
        storeElem<ElemSize>(out, mn);
        out[ElemSize] = uint8_t(bits);
        uint64_t packedOff = roundUp(uint64_t(ElemSize + 1), 4ull);
        uint64_t packedBytes = divUp(nElems * bits, 8ull);
        // Trailing partial-element bytes ride at the blob's end, unchanged.
        *outBytes = packedOff + packedBytes + tail;
    }
}

template <int ElemSize>
__global__ void bitpackPackKernel(const uint8_t* __restrict__ in,
                                  uint64_t nElems, uint32_t bits, uint64_t mn,
                                  uint32_t* __restrict__ packed) {
    if (bits == 0) {
        return;
    }
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
        uint64_t v = loadElem<ElemSize>(in + i * ElemSize) - mn;
        uint64_t bitPos = i * bits;
        uint64_t word = bitPos / 32;
        uint32_t off = uint32_t(bitPos % 32);
        uint64_t shifted = v << off;
        atomicOr(&packed[word], uint32_t(shifted));
        if (off + bits > 32) {
            atomicOr(&packed[word + 1], uint32_t(shifted >> 32));
        }
    }
}

template <int ElemSize>
__global__ void bitpackUnpackKernel(const uint8_t* __restrict__ blob,
                                    uint8_t* __restrict__ out, uint64_t nElems,
                                    uint32_t bits, uint64_t mn) {
    const uint32_t* packed =
        (const uint32_t*)(blob + roundUp(uint64_t(ElemSize + 1), 4ull));
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nElems;
         i += gridDim.x * blockDim.x) {
        uint64_t v = 0;
        if (bits) {
            uint64_t bitPos = i * bits;
            uint64_t word = bitPos / 32;
            uint32_t off = uint32_t(bitPos % 32);
            uint64_t lo = packed[word];
            uint64_t v64 = lo >> off;
            if (off + bits > 32) {
                v64 |= uint64_t(packed[word + 1]) << (32 - off);
            }
            v = v64 & ((1ull << bits) - 1);
        }
        storeElem<ElemSize>(out + i * ElemSize, mn + v);
    }
}

}  // namespace dietgpu