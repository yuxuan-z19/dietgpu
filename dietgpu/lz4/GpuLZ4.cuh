/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * Strategy adapted from nvCOMP branch-2.2 (BSD-3, see LZ4Codec.h for the
 * NVIDIA notice): independent chunks, hash-table sizing by chunk size, and
 * bounds-checked decode of corrupt streams. The encoder here is a serial
 * per-chunk scan (parallelism = chunk count); the decoder is warp-cooperative
 * (lane 0 parses and broadcasts, the warp copies literals and matches).
 */

#pragma once

#include <cuda.h>
#include <stdint.h>

#include "dietgpu/lz4/LZ4Codec.h"
#include "dietgpu/utils/DeviceDefs.cuh"
#include "dietgpu/utils/StaticUtils.h"

namespace dietgpu {

constexpr uint32_t kLZ4HeaderFixed = 16;
constexpr uint32_t kLZ4MaxOffset = 65535;
// The last 5 bytes of a block are always literals; the last match must start
// at least 12 bytes before the end (LZ4 block format parsing rules).
constexpr uint32_t kLZ4MinEndingLiterals = 5;
constexpr uint32_t kLZ4LastValidMatch = 12;

__device__ __forceinline__ uint32_t lz4Load32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ uint32_t lz4Load16(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8);
}

__device__ __forceinline__ void lz4Store16(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}

// Worst-case compressed size of one block (LZ4_compressBound).
__host__ __device__ __forceinline__ uint64_t lz4BlockBound(uint64_t n) {
    return n + n / 255 + 16;
}

// ---- encoder (one thread per chunk) ----

// Emit a literal run followed by a match field; returns bytes written.
// The match offset / length LSIC are appended by the caller.
__device__ __forceinline__ uint32_t lz4EmitLiterals(uint8_t* out,
                                                    const uint8_t* lits,
                                                    uint32_t litLen,
                                                    uint32_t matchField) {
    uint32_t op = 0;
    uint32_t litTok = litLen < 15 ? litLen : 15;
    uint32_t matTok = matchField < 15 ? matchField : 15;
    out[op++] = uint8_t((litTok << 4) | matTok);
    if (litLen >= 15) {
        uint32_t rem = litLen - 15;
        while (rem >= 255) {
            out[op++] = 255;
            rem -= 255;
        }
        out[op++] = uint8_t(rem);
    }
    for (uint32_t i = 0; i < litLen; ++i) {
        out[op++] = lits[i];
    }
    return op;
}

__device__ __forceinline__ uint32_t lz4EmitMatchLSIC(uint8_t* out,
                                                     uint32_t matchField) {
    uint32_t op = 0;
    if (matchField >= 15) {
        uint32_t rem = matchField - 15;
        while (rem >= 255) {
            out[op++] = 255;
            rem -= 255;
        }
        out[op++] = uint8_t(rem);
    }
    return op;
}

// Serial LZ4 fast scan of one block. `ht` is a per-chunk hash table of
// htSize (power of two) u32 positions, pre-filled with 0xffffffff.
__device__ uint32_t lz4EncodeBlock(const uint8_t* in, uint32_t n, uint8_t* out,
                                   uint32_t* ht, uint32_t htLog) {
    uint32_t pos = 0, anchor = 0, op = 0;
    const uint32_t htMask = (1u << htLog) - 1;
    if (n >= kLZ4LastValidMatch + 1) {
        while (pos + kLZ4LastValidMatch < n) {
            uint32_t key = lz4Load32(in + pos);
            uint32_t h = (key * 2654435761u) >> (32 - htLog);
            h &= htMask;
            uint32_t cand = ht[h];
            ht[h] = pos;
            if (cand != 0xffffffffu && pos - cand <= kLZ4MaxOffset &&
                lz4Load32(in + cand) == key) {
                // Extend the match; it must end at least 5 bytes before n.
                uint32_t mlen = 4;
                uint32_t limit = n - kLZ4MinEndingLiterals;
                while (pos + mlen < limit &&
                       in[cand + mlen] == in[pos + mlen]) {
                    ++mlen;
                }
                uint32_t litLen = pos - anchor;
                op += lz4EmitLiterals(out + op, in + anchor, litLen, mlen - 4);
                lz4Store16(out + op, pos - cand);
                op += 2;
                op += lz4EmitMatchLSIC(out + op, mlen - 4);
                pos += mlen;
                anchor = pos;
            } else {
                ++pos;
            }
        }
    }
    // Final sequence: literals only (>= 5 bytes when n >= 13).
    op += lz4EmitLiterals(out + op, in + anchor, n - anchor, 0);
    return op;
}

// grid(maxChunksPerMember, numMembers): thread x compresses chunk x of
// member y into its fixed-stride staging slot and records the size.
__global__ void lz4EncodeChunkKernel(
    const void* const* __restrict__ in, const uint64_t* __restrict__ inBytes,
    const uint32_t* __restrict__ chunkStart, uint32_t chunkSize, uint32_t htLog,
    uint64_t maxChunkComp, uint8_t* __restrict__ staging,
    uint32_t* __restrict__ htBase, uint32_t htSize,
    uint32_t* __restrict__ sizes) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    uint64_t n = inBytes[b];
    uint32_t nc = uint32_t(divUp(n, uint64_t(chunkSize)));
    if (c >= nc) {
        return;
    }
    uint64_t off = uint64_t(c) * chunkSize;
    uint64_t remain = n - off;
    uint32_t cn = uint32_t(remain < chunkSize ? remain : chunkSize);
    uint32_t gc = chunkStart[b] + c;
    uint32_t sz = lz4EncodeBlock((const uint8_t*)in[b] + off, cn,
                                 staging + uint64_t(gc) * maxChunkComp,
                                 htBase + uint64_t(gc) * htSize, htLog);
    sizes[gc] = sz;
}

// One thread per member: write the archive header (offsets relative to the
// member's data start) from the global exclusive prefix of chunk sizes.
__global__ void lz4FinalizeKernel(const void* const* __restrict__ in,
                                  const uint64_t* __restrict__ inBytes,
                                  const uint32_t* __restrict__ chunkStart,
                                  const uint32_t* __restrict__ globalOff,
                                  uint32_t chunkSize, uint32_t numMembers,
                                  void* const* __restrict__ out,
                                  uint64_t* __restrict__ outBytes) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= numMembers) {
        return;
    }
    uint64_t n = inBytes[b];
    uint32_t nc = uint32_t(divUp(n, uint64_t(chunkSize)));
    uint32_t base = chunkStart[b];
    uint32_t dataBytes = globalOff[base + nc] - globalOff[base];
    uint64_t headerBytes = kLZ4HeaderFixed + 4ull * (nc + 1);
    uint8_t* o = (uint8_t*)out[b];
    // fixed header
    o[0] = uint8_t(nc);
    o[1] = uint8_t(nc >> 8);
    o[2] = uint8_t(nc >> 16);
    o[3] = uint8_t(nc >> 24);
    o[4] = uint8_t(chunkSize);
    o[5] = uint8_t(chunkSize >> 8);
    o[6] = uint8_t(chunkSize >> 16);
    o[7] = uint8_t(chunkSize >> 24);
    for (int j = 0; j < 8; ++j) {
        o[8 + j] = uint8_t(n >> (8 * j));
    }
    uint32_t relBase = globalOff[base];
    for (uint32_t c = 0; c <= nc; ++c) {
        uint32_t rel = globalOff[base + c] - relBase;
        uint64_t p = kLZ4HeaderFixed + 4ull * c;
        o[p] = uint8_t(rel);
        o[p + 1] = uint8_t(rel >> 8);
        o[p + 2] = uint8_t(rel >> 16);
        o[p + 3] = uint8_t(rel >> 24);
    }
    if (outBytes) {
        outBytes[b] = headerBytes + dataBytes;
    }
}

// ExclusiveSum writes only N outputs; the (N+1)-th prefix (the total) is
// needed by the finalize pass, so compute it explicitly.
__global__ void lz4ScanTailKernel(const uint32_t* __restrict__ sizes,
                                  uint32_t* __restrict__ globalOff,
                                  uint32_t totalChunks) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && totalChunks > 0) {
        globalOff[totalChunks] =
            globalOff[totalChunks - 1] + sizes[totalChunks - 1];
    }
}

// Copy each staged chunk to its final home in the member archive.
__global__ void lz4PlaceKernel(const void* const* __restrict__ in,
                               const uint64_t* __restrict__ inBytes,
                               const uint32_t* __restrict__ chunkStart,
                               const uint32_t* __restrict__ sizes,
                               uint32_t chunkSize, uint64_t maxChunkComp,
                               const uint8_t* __restrict__ staging,
                               void* const* __restrict__ out) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    uint64_t n = inBytes[b];
    uint32_t nc = uint32_t(divUp(n, uint64_t(chunkSize)));
    if (c >= nc) {
        return;
    }
    uint32_t gc = chunkStart[b] + c;
    uint8_t* o = (uint8_t*)out[b];
    uint32_t nc2 = lz4Load32(o);
    uint64_t headerBytes = kLZ4HeaderFixed + 4ull * (nc2 + 1);
    uint32_t rel = lz4Load32(o + kLZ4HeaderFixed + 4ull * c);
    const uint8_t* src = staging + uint64_t(gc) * maxChunkComp;
    uint8_t* dst = o + headerBytes + rel;
    for (uint32_t i = 0; i < sizes[gc]; ++i) {
        dst[i] = src[i];
    }
}

// ---- decoder (one warp per chunk) ----

// Warp-cooperative decode of one standard LZ4 block. Lane 0 parses and
// broadcasts; every index is bounds-checked so a corrupt block fails cleanly
// instead of reading/writing out of bounds. Returns warp-uniform success.
__device__ __forceinline__ bool lz4WarpDecodeBlock(const uint8_t* comp,
                                                   uint32_t compSize,
                                                   uint8_t* out, uint32_t outN,
                                                   uint32_t lane) {
    uint32_t pos = 0;     // compressed cursor (lane 0 owns)
    uint32_t outPos = 0;  // decoded cursor
    bool ok = true;

    while (ok) {
        uint32_t token = 0, litLen = 0, matchLen = 0, offset = 0;
        if (lane == 0) {
            if (pos >= compSize) {
                // end of block
                token = 0;
                litLen = 0;
                pos = compSize;  // signal loop end via litLen == 0
            } else {
                token = comp[pos++];
                litLen = token >> 4;
                if (litLen == 15) {
                    uint32_t b;
                    do {
                        if (pos >= compSize) {
                            ok = false;
                            break;
                        }
                        b = comp[pos++];
                        litLen += b;
                    } while (b == 255 && litLen <= outN);
                }
                if (ok && litLen > outN - outPos) {
                    ok = false;
                }
                if (ok && pos + litLen > compSize) {
                    ok = false;
                }
            }
        }
        ok = __shfl_sync(0xffffffff, ok, 0);
        litLen = __shfl_sync(0xffffffff, litLen, 0);
        // pos advanced on lane 0 during parsing; every lane needs it for the
        // literal source pointer below.
        pos = __shfl_sync(0xffffffff, pos, 0);
        if (!ok) {
            return false;
        }
        // lane 0 signalled end-of-block with an empty literal run
        uint32_t done = __shfl_sync(
            0xffffffff, (pos >= compSize && litLen == 0) ? 1u : 0u, 0);
        if (done) {
            break;
        }

        // copy literals (warp-parallel, no overlap)
        const uint8_t* lits = comp + pos;
        for (uint32_t i = lane; i < litLen; i += kWarpSize) {
            out[outPos + i] = lits[i];
        }
        __syncwarp();
        if (lane == 0) {
            pos += litLen;
        }
        pos = __shfl_sync(0xffffffff, pos, 0);
        outPos += litLen;

        if (pos == compSize) {
            break;  // last sequence is literals-only
        }

        if (lane == 0) {
            if (pos + 2 > compSize) {
                ok = false;
            } else {
                offset = lz4Load16(comp + pos);
                pos += 2;
                matchLen = (token & 15) + 4;
                if ((token & 15) == 15) {
                    uint32_t b;
                    do {
                        if (pos >= compSize) {
                            ok = false;
                            break;
                        }
                        b = comp[pos++];
                        matchLen += b;
                    } while (b == 255 && matchLen <= outN);
                }
                if (ok && (offset == 0 || offset > outPos ||
                           matchLen > outN - outPos)) {
                    ok = false;
                }
            }
        }
        ok = __shfl_sync(0xffffffff, ok, 0);
        offset = __shfl_sync(0xffffffff, offset, 0);
        matchLen = __shfl_sync(0xffffffff, matchLen, 0);
        if (!ok) {
            return false;
        }

        // copy match (warp-parallel, overlap-safe rounds of `offset` bytes:
        // each round reads only bytes written by earlier rounds)
        uint32_t remaining = matchLen;
        uint32_t src = outPos - offset;
        uint32_t dst = outPos;
        while (remaining) {
            uint32_t round = remaining < offset ? remaining : offset;
            for (uint32_t i = lane; i < round; i += kWarpSize) {
                out[dst + i] = out[src + i];
            }
            __syncwarp();
            dst += round;
            src += round;
            remaining -= round;
        }
        outPos += matchLen;
    }
    return true;
}

template <int Threads>
__global__ __launch_bounds__(Threads) void lz4DecodeKernel(
    const void* const* __restrict__ in, const uint64_t* __restrict__ inBytes,
    void* const* __restrict__ out, const uint64_t* __restrict__ outCapacity,
    uint8_t* __restrict__ outSuccess, uint64_t* __restrict__ outBytes,
    uint32_t* __restrict__ errFlags) {
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    const uint8_t* archive = (const uint8_t*)in[b];
    uint32_t nc = lz4Load32(archive);
    uint32_t chunkSize = lz4Load32(archive + 4);
    uint64_t totalUnc = 0;
    for (int j = 0; j < 8; ++j) {
        totalUnc |= uint64_t(archive[8 + j]) << (8 * j);
    }
    uint64_t headerBytes = kLZ4HeaderFixed + 4ull * (nc + 1);
    const uint32_t* offsets = (const uint32_t*)(archive + kLZ4HeaderFixed);
    const uint8_t* data = archive + headerBytes;

    bool success = chunkSize >= kLZ4MinChunkSize &&
                   chunkSize <= kLZ4MaxChunkSize &&
                   nc == uint32_t(divUp(totalUnc, uint64_t(chunkSize))) &&
                   headerBytes <= inBytes[b] && outCapacity[b] >= totalUnc;
    if (success && nc > 0) {
        uint32_t last = lz4Load32((const uint8_t*)(offsets + nc));
        success = headerBytes + last <= inBytes[b];
    }

    if (blockIdx.x == 0 && tid == 0) {
        if (outSuccess) {
            outSuccess[b] = success ? 1 : 0;
        }
        if (outBytes) {
            outBytes[b] = totalUnc;
        }
    }
    if (!success) {
        return;
    }

    uint32_t globalWarpId =
        __shfl_sync(0xffffffff, (blockIdx.x * blockDim.x + tid) / kWarpSize, 0);
    uint32_t warpsPerGrid = gridDim.x * Threads / kWarpSize;
    uint32_t lane = tid % kWarpSize;
    uint32_t firstWarpInCTA = (blockIdx.x * Threads) / kWarpSize;
    if (firstWarpInCTA >= nc) {
        return;
    }

    uint32_t lastOff = nc ? lz4Load32((const uint8_t*)(offsets + nc)) : 0;
    for (uint32_t c = globalWarpId; c < nc; c += warpsPerGrid) {
        uint32_t off0 = lz4Load32((const uint8_t*)(offsets + c));
        uint32_t off1 = lz4Load32((const uint8_t*)(offsets + c + 1));
        uint64_t outOff = uint64_t(c) * chunkSize;
        uint64_t outRemain = totalUnc - outOff;
        uint32_t outN = uint32_t(outRemain < chunkSize ? outRemain : chunkSize);
        bool ok = off0 <= off1 && off1 <= lastOff;
        if (ok) {
            ok = lz4WarpDecodeBlock(data + off0, off1 - off0,
                                    (uint8_t*)out[b] + outOff, outN, lane);
        }
        if (!ok && lane == 0) {
            atomicOr(&errFlags[b], 1u);
        }
    }
}

__global__ void lz4StatusFinalizeKernel(uint32_t numMembers,
                                        const uint32_t* __restrict__ errFlags,
                                        uint8_t* __restrict__ outSuccess) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < numMembers && outSuccess) {
        if (errFlags[b]) {
            outSuccess[b] = 0;
        }
    }
}

}  // namespace dietgpu