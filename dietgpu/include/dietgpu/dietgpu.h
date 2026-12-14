/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file dietgpu.h
 * @brief Public C API of DietGPU (torch-free).
 *
 * Batched, asynchronous, caller-allocated compression over the ANS byte,
 * float and LZ4 codecs plus the learned / context ANS family (external PMF
 * models), mirroring the shape of nvCOMP's batched C interface so that
 * C/C++ consumers can migrate without a framework dependency. The Python /
 * PyTorch API remains the tensor-level front end; this header is what a plain
 * C or C++ program links against (libdietgpu_c + the CUDA runtime).
 *
 * Conventions (shared with the C++ core API):
 * - All data pointers are device pointers; pointer *arrays* and size arrays
 *   are host arrays unless named device*.
 * - Everything is ordered with respect to `stream` and asynchronous, except
 *   that decompression with checksums synchronizes to compare them on host.
 * - Compression output buffers must be at least the bound reported by the
 *   GetMaxOutputSize functions; the actual sizes are reported in
 *   deviceOutBytes (device array, one u32 per member).
 * - `blockSize` 0 means the default (4096); other accepted values are 8192
 *   and 32768 (byte path only; the float path is fixed at 4096).
 * - `deviceTemp` is optional scratch. Passing at least the GetTempSize bound
 *   avoids internal cudaMalloc/cudaFree (which warn on stderr); a smaller or
 *   null buffer falls back to internal allocation, it is not an error.
 * - Input pointers must be 4-byte aligned (byte path) or word-size aligned
 *   (float path); float outputs must be word-size aligned.
 *
 * Error handling: argument validation and size-limit violations return error
 * codes. A CUDA failure inside the core (e.g. an invalid device pointer)
 * aborts via glog, as in the C++ API -- validate pointers before calling.
 * Decompression reports per-member success in deviceOutSuccess when given;
 * with checksums enabled, a mismatch additionally returns
 * DIETGPU_ERROR_CHECKSUM.
 */

#ifndef DIETGPU_INCLUDE_DIETGPU_DIETGPU_H
#define DIETGPU_INCLUDE_DIETGPU_DIETGPU_H

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DIETGPU_SUCCESS = 0,
    DIETGPU_ERROR_INVALID_VALUE = 1,
    DIETGPU_ERROR_NOT_SUPPORTED = 2,
    DIETGPU_ERROR_CHECKSUM = 3,
    DIETGPU_ERROR_CUDA = 4,
    DIETGPU_ERROR_INTERNAL = 5,
    DIETGPU_ERROR_CORRUPT_STREAM = 6,
} dietgpuStatus_t;

typedef enum {
    DIETGPU_FLOAT16 = 1,
    DIETGPU_BFLOAT16 = 2,
    DIETGPU_FLOAT32 = 3,
} dietgpuFloatType_t;

/** Human-readable name of a status code. */
const char* dietgpuGetErrorString(dietgpuStatus_t status);

/* ------------------------------------------------------------------------ */
/* Byte-path ANS (any data consumed as raw bytes)                            */
/* ------------------------------------------------------------------------ */

/**
 * Maximum compressed size in bytes of one member of `uncompressedBytes`.
 * `blockSize` 0 selects the default 4096. Returns
 * DIETGPU_ERROR_INVALID_VALUE above the per-member cap (see
 * dietgpuAnsGetMaxUncompressedSize).
 */
dietgpuStatus_t dietgpuAnsCompressGetMaxOutputSize(uint32_t uncompressedBytes,
                                                   uint32_t blockSize,
                                                   uint32_t* maxOutputBytes);

/** Largest uncompressed bytes per batch member for this block size. */
dietgpuStatus_t dietgpuAnsGetMaxUncompressedSize(uint32_t blockSize,
                                                 uint32_t* maxBytes);

/**
 * Recommended scratch bytes for compressing a batch whose largest member is
 * `maxUncompressedBytes`. An upper bound for the default (multi-launch) path.
 */
dietgpuStatus_t dietgpuAnsCompressGetTempSize(uint32_t batchSize,
                                              uint32_t maxUncompressedBytes,
                                              uint32_t blockSize,
                                              size_t* tempBytes);

/** Recommended scratch bytes for decompressing a batch (O(batchSize)). */
dietgpuStatus_t dietgpuAnsDecompressGetTempSize(uint32_t batchSize,
                                                size_t* tempBytes);

/**
 * Compress a batch of byte arrays.
 *
 * @param deviceInPtrs   host array of batchSize device input pointers
 * @param inBytes        host array of batchSize member sizes in bytes
 * @param useChecksum    store a checksum in each archive (nonzero = yes)
 * @param blockSize      0 (default 4096), 8192 or 32768
 * @param deviceOutPtrs  host array of batchSize device output pointers, each
 *                       with room for dietgpuAnsCompressGetMaxOutputSize
 * @param deviceOutBytes device array of batchSize u32 receiving actual
 *                       compressed sizes (may be NULL)
 */
dietgpuStatus_t dietgpuAnsCompressAsync(
    const void* const* deviceInPtrs, const uint32_t* inBytes,
    uint32_t batchSize, int useChecksum, uint32_t blockSize, void* deviceTemp,
    size_t tempBytes, void* const* deviceOutPtrs, uint32_t* deviceOutBytes,
    cudaStream_t stream);

/**
 * Decompress a batch of byte archives produced by dietgpuAnsCompressAsync.
 *
 * @param outCapacity     host array of output buffer capacities in bytes; a
 *                        member whose archive needs more fails (reported in
 *                        deviceOutSuccess / deviceOutBytes)
 * @param deviceOutSuccess device array of batchSize u8 receiving 1/0 per
 *                        member (may be NULL)
 * @param deviceOutBytes  device array of batchSize u32 receiving the decoded
 *                        size, or the required size on capacity failure
 *                        (may be NULL)
 */
dietgpuStatus_t dietgpuAnsDecompressAsync(
    const void* const* deviceInPtrs, uint32_t batchSize, int useChecksum,
    void* deviceTemp, size_t tempBytes, void* const* deviceOutPtrs,
    const uint32_t* outCapacity, uint8_t* deviceOutSuccess,
    uint32_t* deviceOutBytes, cudaStream_t stream);

/* ------------------------------------------------------------------------ */
/* Float ANS (fp16 / bf16 / fp32; sizes in float WORDS unless noted)         */
/* ------------------------------------------------------------------------ */

/** Maximum compressed size in BYTES of one member of `numWords` words. */
dietgpuStatus_t dietgpuFloatCompressGetMaxOutputSize(dietgpuFloatType_t type,
                                                     uint32_t numWords,
                                                     uint32_t* maxOutputBytes);

/** Recommended scratch bytes for float compression (upper bound). */
dietgpuStatus_t dietgpuFloatCompressGetTempSize(uint32_t batchSize,
                                                uint32_t maxWords,
                                                dietgpuFloatType_t type,
                                                size_t* tempBytes);

/** Recommended scratch bytes for float decompression (O(batchSize)). */
dietgpuStatus_t dietgpuFloatDecompressGetTempSize(uint32_t batchSize,
                                                  size_t* tempBytes);

/**
 * Compress a batch of float arrays. `inWords` are member sizes in float
 * words; `deviceOutBytes` receives compressed sizes in BYTES.
 */
dietgpuStatus_t dietgpuFloatCompressAsync(
    const void* const* deviceInPtrs, const uint32_t* inWords,
    uint32_t batchSize, dietgpuFloatType_t type, int useChecksum,
    void* deviceTemp, size_t tempBytes, void* const* deviceOutPtrs,
    uint32_t* deviceOutBytes, cudaStream_t stream);

/**
 * Decompress a batch of float archives. `outCapacityWords` are output
 * capacities in float WORDS; `deviceOutWords` receives decoded sizes in
 * WORDS (or the required size on capacity failure).
 */
dietgpuStatus_t dietgpuFloatDecompressAsync(
    const void* const* deviceInPtrs, uint32_t batchSize,
    dietgpuFloatType_t type, int useChecksum, void* deviceTemp,
    size_t tempBytes, void* const* deviceOutPtrs,
    const uint32_t* outCapacityWords, uint8_t* deviceOutSuccess,
    uint32_t* deviceOutWords, cudaStream_t stream);

/* ------------------------------------------------------------------------ */
/* LZ4 (standard LZ4 blocks, chunk-parallel; CPU liblz4 interoperable)       */
/* ------------------------------------------------------------------------ */

/** Worst-case archive size for one member. chunkSize 0 = default 65536. */
dietgpuStatus_t dietgpuLz4CompressGetMaxOutputSize(uint64_t uncompressedBytes,
                                                   uint32_t chunkSize,
                                                   uint64_t* maxOutputBytes);

/** Recommended scratch bytes for LZ4 compression (upper bound). */
dietgpuStatus_t dietgpuLz4CompressGetTempSize(uint32_t batchSize,
                                              uint64_t maxUncompressedBytes,
                                              uint32_t chunkSize,
                                              size_t* tempBytes);

/**
 * Compress a batch into self-describing LZ4 archives (LZ4Codec.h layout).
 * inBytes / deviceOutBytes are u64 arrays (host / device respectively).
 */
dietgpuStatus_t dietgpuLz4CompressAsync(
    const void* const* deviceInPtrs, const uint64_t* inBytes,
    uint32_t batchSize, uint32_t chunkSize, void* deviceTemp, size_t tempBytes,
    void* const* deviceOutPtrs, uint64_t* deviceOutBytes, cudaStream_t stream);

/**
 * Decompress a batch of LZ4 archives. inBytes is a host array of archive
 * buffer sizes; outCapacity a host array of output capacities. Corrupt
 * blocks fail the member (deviceOutSuccess 0), never crash.
 */
dietgpuStatus_t dietgpuLz4DecompressAsync(
    const void* const* deviceInPtrs, const uint64_t* inBytes,
    uint32_t batchSize, void* deviceTemp, size_t tempBytes,
    void* const* deviceOutPtrs, const uint64_t* outCapacity,
    uint8_t* deviceOutSuccess, uint64_t* deviceOutBytes, cudaStream_t stream);

/* ------------------------------------------------------------------------ */
/* Learned / context ANS (external PMF models; rANS and tANS)                */
/*                                                                           */
/* The codec does not model data: the caller supplies frequency tables       */
/* (uint32 freqs[numDist][maxAlphabet], device) and per-symbol distribution */
/* indexes (int32 indexes[numRows][numSymbols], device). Both ends must */
/* rebuild bit-identical tables from the same model; this path has no */
/* checksum. offsets (int32[numDist], device) is subtracted before coding */
/* and added after decoding; pass a zero-filled array for no offset. */
/* probBits is in [7, 15]; maxAlphabet (+1 with useBypass) must be <= */
/* 2^probBits. bypassPrecision is 16 or 32. */
/* ------------------------------------------------------------------------ */

/**
 * Buffer sizes (bytes) for the rANS coding tables built by
 * dietgpuLearnedBuildTables. `lookupBits` (host, may be NULL) receives the
 * resolved inverse-CDF table log q; pass it to dietgpuLearnedDecodeAsync.
 * inverseCdfPrecision -1 selects the measured auto tuning.
 */
dietgpuStatus_t dietgpuLearnedGetTableSizes(
    uint32_t numDist, uint32_t maxAlphabet, uint32_t probBits, int useBypass,
    int inverseCdfPrecision, size_t* encTableBytes, size_t* cdfBytes,
    size_t* decTableBytes, uint32_t* lookupBits);

/** Build rANS tables from device freqs (init-time; caller-allocated). */
dietgpuStatus_t dietgpuLearnedBuildTables(
    const uint32_t* deviceFreqs, uint32_t numDist, uint32_t maxAlphabet,
    uint32_t probBits, int useBypass, int inverseCdfPrecision,
    void* deviceEncTable, uint32_t* deviceCdf, uint32_t* deviceDecTable,
    cudaStream_t stream);

/** Worst-case rANS row capacity in uint16 words. */
dietgpuStatus_t dietgpuLearnedRansRowStride(uint32_t numSymbols, int useBypass,
                                            uint32_t bypassPrecision,
                                            uint32_t* rowStrideWords);

/**
 * rANS-encode numRows rows of numSymbols int32 symbols.
 * deviceWords: uint16[numRows][rowStrideWords]; deviceStates:
 * uint32[numRows][32]; deviceNumWords: uint32[numRows] (actual word counts).
 */
dietgpuStatus_t dietgpuLearnedEncodeAsync(
    const int32_t* deviceSymbols, const int32_t* deviceIndexes,
    const int32_t* deviceOffsets, uint32_t numRows, uint32_t numSymbols,
    uint32_t numDist, uint32_t probBits, uint32_t maxAlphabet, int useBypass,
    uint32_t bypassPrecision, const void* deviceEncTable, uint16_t* deviceWords,
    uint32_t* deviceStates, uint32_t* deviceNumWords, uint32_t rowStrideWords,
    cudaStream_t stream);

/** rANS-decode back to int32 symbols (tables must match the encoder's). */
dietgpuStatus_t dietgpuLearnedDecodeAsync(
    const uint16_t* deviceWords, const uint32_t* deviceStates,
    const uint32_t* deviceNumWords, uint32_t rowStrideWords,
    const int32_t* deviceIndexes, const int32_t* deviceOffsets,
    uint32_t numRows, uint32_t numSymbols, uint32_t numDist, uint32_t probBits,
    uint32_t maxAlphabet, int useBypass, uint32_t bypassPrecision,
    const uint32_t* deviceCdf, const uint32_t* deviceDecTable,
    uint32_t lookupBits, int32_t* deviceOutSymbols, cudaStream_t stream);

/** Buffer sizes (bytes) for the tANS tables (N = 2^probBits). */
dietgpuStatus_t dietgpuLearnedTansGetTableSizes(
    uint32_t numDist, uint32_t maxAlphabet, uint32_t probBits, int useBypass,
    size_t* stateTableBytes, size_t* symbolTTBytes, size_t* dtableBytes,
    size_t* pdfBytes);

/** Build tANS (FSE-style) tables from device freqs (init-time). */
dietgpuStatus_t dietgpuLearnedTansBuildTables(
    const uint32_t* deviceFreqs, uint32_t numDist, uint32_t maxAlphabet,
    uint32_t probBits, int useBypass, uint32_t* deviceStateTable,
    int32_t* deviceSymbolTT, uint32_t* deviceDtable, uint32_t* devicePdf,
    cudaStream_t stream);

/**
 * Worst-case tANS row capacity in bytes. numInterleaves (lane-group width)
 * must be 1, 2, 4, 8 or 32; 1 is byte-identical to the serial coder and the
 * smallest archive.
 */
dietgpuStatus_t dietgpuLearnedTansRowStride(uint32_t numSymbols,
                                            uint32_t probBits, int useBypass,
                                            uint32_t bypassPrecision,
                                            uint32_t numInterleaves,
                                            uint32_t* rowStrideBytes);

/**
 * tANS-encode. deviceWords: uint8[numRows][rowStrideBytes]; deviceNumBits:
 * uint32[numRows][numInterleaves] (per-lane exact bit counts). streamBits
 * (8 or 16) is the decoder's reload chunk width and must match at decode.
 */
dietgpuStatus_t dietgpuLearnedTansEncodeAsync(
    const int32_t* deviceSymbols, const int32_t* deviceIndexes,
    const int32_t* deviceOffsets, uint32_t numRows, uint32_t numSymbols,
    uint32_t numDist, uint32_t probBits, uint32_t maxAlphabet, int useBypass,
    uint32_t bypassPrecision, uint32_t streamBits, uint32_t numInterleaves,
    const uint32_t* deviceStateTable, const int32_t* deviceSymbolTT,
    const uint32_t* devicePdf, uint8_t* deviceWords, uint32_t* deviceNumBits,
    uint32_t rowStrideBytes, cudaStream_t stream);

/**
 * tANS-decode. Every stream-derived index is clamped, so a corrupt stream
 * yields bounded garbage, never an illegal access. With validate != 0 the
 * call additionally synchronizes and returns DIETGPU_ERROR_CORRUPT_STREAM
 * when structurally corrupt rows are detected (length / index violations;
 * payload flips are best-effort without a checksum).
 */
dietgpuStatus_t dietgpuLearnedTansDecodeAsync(
    const uint8_t* deviceWords, const uint32_t* deviceNumBits,
    uint32_t rowStrideBytes, const int32_t* deviceIndexes,
    const int32_t* deviceOffsets, uint32_t numRows, uint32_t numSymbols,
    uint32_t numDist, uint32_t probBits, uint32_t maxAlphabet, int useBypass,
    uint32_t bypassPrecision, uint32_t streamBits, uint32_t numInterleaves,
    const uint32_t* deviceDtable, int32_t* deviceOutSymbols, int validate,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* DIETGPU_INCLUDE_DIETGPU_DIETGPU_H */