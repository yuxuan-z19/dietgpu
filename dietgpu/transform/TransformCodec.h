/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * The scan-based RLE / delta / bitpacking approach references the Cascaded
 * building blocks of nvCOMP branch-2.2 (src/RunLengthEncodeGPU.cu,
 * src/DeltaGPU.cu, src/BitPackGPU.cu), which carry the following notice:
 *
 * Copyright (c) 2020-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include <cuda.h>
#include <stdint.h>

#include "dietgpu/utils/StackDeviceMemory.h"

// Data transforms: lossless rearrangements / representations applied before
// (and inverted after) an entropy codec. They change no information; they
// expose redundancy the codec can exploit. The Pipeline runtime chains them
// and records the chain in the archive (dietgpu/container.py).
//
// Two kinds:
// - size-preserving (byte_shuffle, bit_shuffle, delta, xor): N bytes -> N
//   bytes, pure permutations or modular arithmetic;
// - structural (sparse_2to4, zero_block_skip, rle, bitpack): produce one or
//   more derived streams whose sizes depend on the data.
//
// All functions are stream-ordered and take scratch from `res` (the same
// caller-supplied StackDeviceMemory convention as the ANS codecs). Inputs
// are device pointers; `n` is a byte count. Size-preserving transforms
// handle a trailing partial element (n % elementSize bytes) by passing it
// through unchanged, so arbitrary byte counts round-trip.
//
// elementSize is 1, 2, 4 or 8 (the tensor dtype's width). blockSize is a
// byte granularity. Alignment: byte-level access throughout, no alignment
// requirement beyond what the caller's buffers already satisfy.

namespace dietgpu {

// Transform ids -- the public registry in dietgpu/container.py (container
// chain).
enum class TransformId : uint8_t {
    None = 0,
    Sparse2to4 = 1,
    ZeroBlockSkip = 2,
    ByteShuffle = 3,
    BitShuffle = 4,
    Delta = 5,
    Xor = 6,
    Rle = 7,
    Bitpack = 8,
};

// ---- size-preserving transforms ----

// Byte-plane shuffle: element i's byte j moves to plane j at position i
// (out[j * (n / elementSize) + i]). Inverse restores the interleaved layout.
// A trailing n % elementSize bytes pass through unchanged.
void byteShuffle(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                 uint32_t elementSize, bool inverse, cudaStream_t stream);

// Bit-plane shuffle within blocks of blockSize bytes: bit p of every element
// in the block is gathered into a contiguous plane (LSB-first packing).
// Exposes bit-level structure for dictionary / RLE coders. Inverse restores.
void bitShuffle(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                uint32_t elementSize, uint32_t blockSize, bool inverse,
                cudaStream_t stream);

// Element-wise forward delta: out[0] = in[0], out[i] = in[i] - in[i-1]
// (modular, so any byte pattern round-trips). Inverse is a prefix sum.
void deltaForward(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                  uint32_t elementSize, cudaStream_t stream);
void deltaInverse(StackDeviceMemory& res, const void* in, void* out, uint64_t n,
                  uint32_t elementSize, cudaStream_t stream);

// XOR against a reference buffer (e.g. the previous checkpoint). Self-inverse:
// applying it twice with the same reference restores the input. `ref` must
// cover at least n bytes. The decoder must supply the identical reference --
// it is side information, like the learned mode's PMFs.
void xorTransform(StackDeviceMemory& res, const void* in, const void* ref,
                  void* out, uint64_t n, cudaStream_t stream);

// ---- structural transforms ----

// Run-length encoding of a byte stream. Produces two streams: values (u8)
// and runs (u32), one entry per maximal run of identical bytes.
// `maxRuns` must be >= n (worst case: no repeats). numRuns_dev (device u32)
// receives the run count. rleDecode reconstructs exactly n bytes.
void rleEncode(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
               uint8_t* values, uint32_t* runs, uint32_t* numRuns_dev,
               uint64_t maxRuns, cudaStream_t stream);
void rleDecode(StackDeviceMemory& res, const uint8_t* values,
               const uint32_t* runs, uint32_t numRuns, uint8_t* out, uint64_t n,
               cudaStream_t stream);

// 2:4 structured sparsity pack (Ampere+ sparse tensor core layout): every
// aligned 4-byte group must hold exactly 2 non-zero bytes. Produces a pattern
// index stream (one byte per group, 6 symbols) and the non-zero bytes (2 per
// group). n must be a multiple of 4. Groups violating the 2:4 constraint are
// counted in errorCount_dev (optional, zeroed device u32) and packed with
// index 255; the caller should validate before compressing.
void sparse2to4Pack(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
                    uint8_t* meta, uint8_t* nz, uint32_t* errorCount_dev,
                    cudaStream_t stream);
void sparse2to4Unpack(StackDeviceMemory& res, const uint8_t* meta,
                      const uint8_t* nz, uint64_t n, uint8_t* out,
                      cudaStream_t stream);

// Zero-block skipping: split into blocks of zeroBlockSize bytes; all-zero
// blocks are recorded in a LSB-first bitmap (one bit per block, 1 = zero)
// and only non-zero blocks are copied to `nz`. numNz_dev (device u32)
// receives the non-zero block count. The trailing partial block is treated
// as non-zero unless entirely zero. Unpack zero-fills skipped blocks and
// writes exactly n bytes.
void zeroBlockPack(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
                   uint32_t zeroBlockSize, uint8_t* bitmap, uint8_t* nz,
                   uint32_t* numNz_dev, cudaStream_t stream);
void zeroBlockUnpack(StackDeviceMemory& res, const uint8_t* bitmap,
                     const uint8_t* nz, uint64_t n, uint32_t zeroBlockSize,
                     uint8_t* out, cudaStream_t stream);

// Bitpacking (nvCOMP Cascaded style): find the global min of the element
// stream, pack each (value - min) into the minimum bit width. Output blob:
//   [min: elementSize bytes][bits: u8][packed: ceil(numElems * bits / 8)]
// `outCapacity` must be >= elementSize + 1 + n (worst case bits = full width
// plus header); outBytes_dev (device u64) receives the actual blob size.
// bitpackDecode reconstructs n bytes from the blob.
void bitpackEncode(StackDeviceMemory& res, const uint8_t* in, uint64_t n,
                   uint32_t elementSize, uint8_t* out, uint64_t outCapacity,
                   uint64_t* outBytes_dev, cudaStream_t stream);
void bitpackDecode(StackDeviceMemory& res, const uint8_t* blob, uint8_t* out,
                   uint64_t n, uint32_t elementSize, cudaStream_t stream);

// Worst-case output sizes for capacity planning.
uint64_t rleMaxRuns(uint64_t n);
uint64_t bitpackMaxBytes(uint64_t n, uint32_t elementSize);

}  // namespace dietgpu