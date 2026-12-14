/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * The chunking strategy, hash-table sizing and corrupt-stream OOB checking
 * approach are adapted from nvCOMP branch-2.2 (src/LZ4Kernels.cuh,
 * src/lowlevel/LZ4CompressionKernels.cu), which carries the following notice:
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

// Batched LZ4 over STANDARD LZ4 blocks: every chunk is an independent,
// spec-conformant LZ4 block (CPU liblz4 interoperable). Each batch member is
// split into chunks of chunkSize bytes; chunks compress/decompress in
// parallel. A chunk that does not shrink is stored as an all-literals LZ4
// block (still standard), so the format needs no raw-fallback flag.
//
// Member archive layout (self-describing, little-endian):
//   [u32 numChunks][u32 chunkSize][u64 totalUncompressed]
//   [u32 offsets[numChunks + 1]]   -- byte offsets of each block relative to
//                                     the data start; offsets[numChunks] is
//                                     the total data size
//   [LZ4 block bytes...]
//
// Decode validates every stream-derived index against the chunk and output
// bounds (corrupt blocks report per-member failure, never an illegal memory
// access). Sizes and status are reported on device, like the ANS codecs.

namespace dietgpu {

constexpr uint32_t kLZ4DefaultChunkSize = 65536;
constexpr uint32_t kLZ4MinChunkSize = 32768;
constexpr uint32_t kLZ4MaxChunkSize = 16u * 1024u * 1024u;

bool isValidLZ4ChunkSize(uint32_t chunkSize);

uint32_t lz4NumChunks(uint64_t uncompressedBytes, uint32_t chunkSize);

// Worst-case archive size for one member (header + per-chunk expansion).
uint64_t lz4MaxCompressedSize(uint64_t uncompressedBytes, uint32_t chunkSize);

// Scratch bound for compressing a batch (staging + hash tables + scans).
size_t lz4CompressTempSize(uint32_t numInBatch, uint64_t maxUncompressedBytes,
                           uint32_t chunkSize);

// Compress a batch. `in` / `out` are host arrays of device pointers;
// `inBytes` is a host array of member sizes. Each out[b] must have room for
// lz4MaxCompressedSize(inBytes[b], chunkSize). outBytes_dev (device u64
// array, optional) receives the actual archive sizes.
void lz4CompressBatch(StackDeviceMemory& res, const void* const* in,
                      const uint64_t* inBytes, uint32_t numInBatch,
                      uint32_t chunkSize, void* const* out,
                      uint64_t* outBytes_dev, cudaStream_t stream);

// Decompress a batch of LZ4 archives. inBytes is a host array of the archive
// buffer sizes (used to validate the self-describing header). outCapacity is
// a host array of output buffer capacities; a member whose archive needs more
// fails. outSuccess_dev (device u8 array, optional) receives 1/0 per member;
// outBytes_dev (device u64 array, optional) receives the decoded size, or the
// required size on capacity failure.
void lz4DecompressBatch(StackDeviceMemory& res, const void* const* in,
                        const uint64_t* inBytes, uint32_t numInBatch,
                        void* const* out, const uint64_t* outCapacity,
                        uint8_t* outSuccess_dev, uint64_t* outBytes_dev,
                        cudaStream_t stream);

}  // namespace dietgpu