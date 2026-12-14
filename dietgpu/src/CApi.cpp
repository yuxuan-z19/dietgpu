/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// C ABI over the torch-free core (see include/dietgpu/dietgpu.h). Argument
// validation happens here so common caller mistakes return error codes
// instead of tripping glog CHECKs inside the core; size-limit violations
// surface as std::runtime_error from getMaxCompressedSize and are translated.

// clang-format off
// Load-bearing order: dietgpu.h pulls in cuda_runtime_api.h, whose
// host_defines.h provides __align__ for plain-C++ compilation of the core
// .cuh headers below. Sorting it after them breaks the host build.
#include "dietgpu/dietgpu.h"
// clang-format on

#include <algorithm>
#include <exception>
#include <stdexcept>

#include "dietgpu/ans/GpuANSCodec.h"
#include "dietgpu/float/GpuFloatCodec.h"
#include "dietgpu/learned/LearnedCodec.h"
#include "dietgpu/lz4/LZ4Codec.h"
#include "dietgpu/utils/DeviceUtils.h"
#include "dietgpu/utils/StackDeviceMemory.h"
#include "dietgpu/utils/StaticUtils.h"

using namespace dietgpu;

namespace {

// Every StackDeviceMemory reservation is rounded up to this alignment, so a
// temp bound must account for it per allocation, not just in total.
size_t alignAlloc(size_t bytes) {
    return std::max(kSDMAlignment, roundUp(bytes, kSDMAlignment));
}

uint32_t resolveBlockSize(uint32_t blockSize) {
    return blockSize == 0 ? kDefaultBlockSize : blockSize;
}

bool validBlockSize(uint32_t blockSize) {
    return blockSize == 0 || isValidBlockSize(blockSize);
}

// Upper bound of the default (multi-launch) byte-path encode allocations:
// staging, table, histogram, checksum, counters and the pointer/size array
// copies, each rounded to the allocator's alignment, plus one slot of slack.
size_t ansCompressTemp(uint32_t batch, uint32_t maxBytes, uint32_t blockSize) {
    uint32_t blocks = divUp(maxBytes, blockSize);
    uint32_t stride = roundUp(blockSize + blockSize / 4, kBlockAlignment);
    size_t t = alignAlloc(size_t(batch) * blocks * stride);
    t += alignAlloc(size_t(batch) * kNumSymbols * sizeof(uint4));  // table
    t += alignAlloc(size_t(batch) * kNumSymbols * sizeof(uint32_t));
    t += alignAlloc(size_t(batch) * sizeof(uint32_t));      // checksum
    t += alignAlloc(size_t(batch) * 2 * sizeof(uint32_t));  // encode counters
    t += 2 * alignAlloc(size_t(batch) * sizeof(void*));     // in/out ptr arrays
    t += alignAlloc(size_t(batch) * sizeof(uint32_t));      // size array
    t += alignAlloc(size_t(batch) * sizeof(void*));         // slack
    return t;
}

// Decompression allocates O(batch): pointer/capacity copies and, with
// checksums, the checksum/size/info arrays. A handful of aligned slots per
// member covers both paths.
size_t decompressTemp(uint32_t batch) {
    return 8 * alignAlloc(size_t(batch) * sizeof(void*));
}

dietgpuStatus_t translate(const std::exception& e) {
    // getMaxCompressedSize / getMaxUncompressedSize signal an over-cap member
    // with runtime_error; everything else is an internal failure.
    if (dynamic_cast<const std::runtime_error*>(&e)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    return DIETGPU_ERROR_INTERNAL;
}

bool aligned(const void* p, size_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0;
}

StackDeviceMemory makeRes(void* temp, size_t tempBytes) {
    if (temp && tempBytes >= kSDMAlignment) {
        return StackDeviceMemory(getCurrentDevice(), temp, tempBytes);
    }
    return StackDeviceMemory(getCurrentDevice(), kDefaultStackSize);
}

dietgpuStatus_t decodeStatusToApi(ANSDecodeError e) {
    return e == ANSDecodeError::None ? DIETGPU_SUCCESS : DIETGPU_ERROR_CHECKSUM;
}

dietgpuStatus_t decodeStatusToApi(FloatDecompressError e) {
    return e == FloatDecompressError::None ? DIETGPU_SUCCESS
                                           : DIETGPU_ERROR_CHECKSUM;
}

// Shared argument checks for the learned family: table-log range, bypass
// width, and the slot budget (every present symbol owns >= 1 slot).
bool validLearnedParams(uint32_t probBits, uint32_t maxAlphabet, int useBypass,
                        uint32_t bypassPrecision) {
    return isValidLearnedProbBits(int(probBits)) &&
           isValidLearnedBypassPrecision(bypassPrecision) && maxAlphabet > 0 &&
           learnedNumSlots(maxAlphabet, useBypass != 0) <= (1u << probBits);
}

bool validTansInterleaves(uint32_t g) {
    return g == 1 || g == 2 || g == 4 || g == 8 || g == 32;
}

bool validStreamBits(uint32_t sb) { return sb == 8 || sb == 16; }

}  // namespace

extern "C" {

const char* dietgpuGetErrorString(dietgpuStatus_t status) {
    switch (status) {
        case DIETGPU_SUCCESS:
            return "DIETGPU_SUCCESS";
        case DIETGPU_ERROR_INVALID_VALUE:
            return "DIETGPU_ERROR_INVALID_VALUE";
        case DIETGPU_ERROR_NOT_SUPPORTED:
            return "DIETGPU_ERROR_NOT_SUPPORTED";
        case DIETGPU_ERROR_CHECKSUM:
            return "DIETGPU_ERROR_CHECKSUM";
        case DIETGPU_ERROR_CUDA:
            return "DIETGPU_ERROR_CUDA";
        case DIETGPU_ERROR_INTERNAL:
            return "DIETGPU_ERROR_INTERNAL";
        case DIETGPU_ERROR_CORRUPT_STREAM:
            return "DIETGPU_ERROR_CORRUPT_STREAM";
    }
    return "DIETGPU_ERROR_UNKNOWN";
}

dietgpuStatus_t dietgpuAnsCompressGetMaxOutputSize(uint32_t uncompressedBytes,
                                                   uint32_t blockSize,
                                                   uint32_t* maxOutputBytes) {
    if (!maxOutputBytes || !validBlockSize(blockSize)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        *maxOutputBytes = getMaxCompressedSize(uncompressedBytes,
                                               resolveBlockSize(blockSize));
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuAnsGetMaxUncompressedSize(uint32_t blockSize,
                                                 uint32_t* maxBytes) {
    if (!maxBytes || !validBlockSize(blockSize)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *maxBytes = getMaxUncompressedSize(resolveBlockSize(blockSize));
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuAnsCompressGetTempSize(uint32_t batchSize,
                                              uint32_t maxUncompressedBytes,
                                              uint32_t blockSize,
                                              size_t* tempBytes) {
    if (!tempBytes || batchSize == 0 || !validBlockSize(blockSize)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *tempBytes = ansCompressTemp(batchSize, maxUncompressedBytes,
                                 resolveBlockSize(blockSize));
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuAnsDecompressGetTempSize(uint32_t batchSize,
                                                size_t* tempBytes) {
    if (!tempBytes || batchSize == 0) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *tempBytes = decompressTemp(batchSize);
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuAnsCompressAsync(
    const void* const* deviceInPtrs, const uint32_t* inBytes,
    uint32_t batchSize, int useChecksum, uint32_t blockSize, void* deviceTemp,
    size_t tempBytes, void* const* deviceOutPtrs, uint32_t* deviceOutBytes,
    cudaStream_t stream) {
    if (!deviceInPtrs || !inBytes || !deviceOutPtrs || batchSize == 0 ||
        !validBlockSize(blockSize)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    blockSize = resolveBlockSize(blockSize);
    try {
        auto cap = getMaxUncompressedSize(blockSize);
        for (uint32_t i = 0; i < batchSize; ++i) {
            if (!deviceInPtrs[i] || !deviceOutPtrs[i] || inBytes[i] > cap ||
                !aligned(deviceInPtrs[i], kANSRequiredAlignment)) {
                return DIETGPU_ERROR_INVALID_VALUE;
            }
        }
        auto res = makeRes(deviceTemp, tempBytes);
        ANSCodecConfig config(kANSDefaultProbBits, useChecksum != 0, false,
                              blockSize);
        ansEncodeBatchPointer(res, config, batchSize,
                              const_cast<const void**>(deviceInPtrs), inBytes,
                              nullptr, const_cast<void**>(deviceOutPtrs),
                              deviceOutBytes, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuAnsDecompressAsync(
    const void* const* deviceInPtrs, uint32_t batchSize, int useChecksum,
    void* deviceTemp, size_t tempBytes, void* const* deviceOutPtrs,
    const uint32_t* outCapacity, uint8_t* deviceOutSuccess,
    uint32_t* deviceOutBytes, cudaStream_t stream) {
    if (!deviceInPtrs || !deviceOutPtrs || !outCapacity || batchSize == 0) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        for (uint32_t i = 0; i < batchSize; ++i) {
            if (!deviceInPtrs[i] || !deviceOutPtrs[i]) {
                return DIETGPU_ERROR_INVALID_VALUE;
            }
        }
        auto res = makeRes(deviceTemp, tempBytes);
        ANSCodecConfig config(kANSDefaultProbBits, useChecksum != 0);
        auto status = ansDecodeBatchPointer(
            res, config, batchSize, const_cast<const void**>(deviceInPtrs),
            const_cast<void**>(deviceOutPtrs), outCapacity, deviceOutSuccess,
            deviceOutBytes, stream);
        return decodeStatusToApi(status.error);
    } catch (const std::exception& e) {
        return translate(e);
    }
}

dietgpuStatus_t dietgpuFloatCompressGetMaxOutputSize(dietgpuFloatType_t type,
                                                     uint32_t numWords,
                                                     uint32_t* maxOutputBytes) {
    if (!maxOutputBytes || type < DIETGPU_FLOAT16 || type > DIETGPU_FLOAT32) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        *maxOutputBytes = getMaxFloatCompressedSize(FloatType(type), numWords);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuFloatCompressGetTempSize(uint32_t batchSize,
                                                uint32_t maxWords,
                                                dietgpuFloatType_t type,
                                                size_t* tempBytes) {
    if (!tempBytes || batchSize == 0 || type < DIETGPU_FLOAT16 ||
        type > DIETGPU_FLOAT32) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    // The ANS stage codes one byte per word; float32 additionally stages that
    // byte stream, and large batches copy their pointer arrays to device.
    size_t t = ansCompressTemp(batchSize, maxWords, kDefaultBlockSize);
    if (type == DIETGPU_FLOAT32) {
        t += alignAlloc(size_t(batchSize) * maxWords);
    }
    t += alignAlloc(size_t(batchSize) * 3 * sizeof(void*));
    *tempBytes = t;
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuFloatDecompressGetTempSize(uint32_t batchSize,
                                                  size_t* tempBytes) {
    return dietgpuAnsDecompressGetTempSize(batchSize, tempBytes);
}

dietgpuStatus_t dietgpuFloatCompressAsync(
    const void* const* deviceInPtrs, const uint32_t* inWords,
    uint32_t batchSize, dietgpuFloatType_t type, int useChecksum,
    void* deviceTemp, size_t tempBytes, void* const* deviceOutPtrs,
    uint32_t* deviceOutBytes, cudaStream_t stream) {
    if (!deviceInPtrs || !inWords || !deviceOutPtrs || batchSize == 0 ||
        type < DIETGPU_FLOAT16 || type > DIETGPU_FLOAT32) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    size_t wordSize = type == DIETGPU_FLOAT32 ? 4 : 2;
    try {
        for (uint32_t i = 0; i < batchSize; ++i) {
            if (!deviceInPtrs[i] || !deviceOutPtrs[i] ||
                !aligned(deviceInPtrs[i], wordSize)) {
                return DIETGPU_ERROR_INVALID_VALUE;
            }
        }
        auto res = makeRes(deviceTemp, tempBytes);
        FloatCodecConfig config(FloatType(type), ANSCodecConfig(), false,
                                useChecksum != 0);
        floatCompress(
            res, config, batchSize, const_cast<const void**>(deviceInPtrs),
            inWords, const_cast<void**>(deviceOutPtrs), deviceOutBytes, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuFloatDecompressAsync(
    const void* const* deviceInPtrs, uint32_t batchSize,
    dietgpuFloatType_t type, int useChecksum, void* deviceTemp,
    size_t tempBytes, void* const* deviceOutPtrs,
    const uint32_t* outCapacityWords, uint8_t* deviceOutSuccess,
    uint32_t* deviceOutWords, cudaStream_t stream) {
    if (!deviceInPtrs || !deviceOutPtrs || !outCapacityWords ||
        batchSize == 0 || type < DIETGPU_FLOAT16 || type > DIETGPU_FLOAT32) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    size_t wordSize = type == DIETGPU_FLOAT32 ? 4 : 2;
    try {
        for (uint32_t i = 0; i < batchSize; ++i) {
            if (!deviceInPtrs[i] || !deviceOutPtrs[i] ||
                !aligned(deviceOutPtrs[i], wordSize)) {
                return DIETGPU_ERROR_INVALID_VALUE;
            }
        }
        auto res = makeRes(deviceTemp, tempBytes);
        FloatCodecConfig config(FloatType(type), ANSCodecConfig(), false,
                                useChecksum != 0);
        auto status = floatDecompress(
            res, config, batchSize, const_cast<const void**>(deviceInPtrs),
            const_cast<void**>(deviceOutPtrs), outCapacityWords,
            deviceOutSuccess, deviceOutWords, stream);
        return decodeStatusToApi(status.error);
    } catch (const std::exception& e) {
        return translate(e);
    }
}

dietgpuStatus_t dietgpuLz4CompressGetMaxOutputSize(uint64_t uncompressedBytes,
                                                   uint32_t chunkSize,
                                                   uint64_t* maxOutputBytes) {
    if (!maxOutputBytes ||
        (chunkSize != 0 && !isValidLZ4ChunkSize(chunkSize))) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *maxOutputBytes = lz4MaxCompressedSize(
        uncompressedBytes, chunkSize == 0 ? kLZ4DefaultChunkSize : chunkSize);
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLz4CompressGetTempSize(uint32_t batchSize,
                                              uint64_t maxUncompressedBytes,
                                              uint32_t chunkSize,
                                              size_t* tempBytes) {
    if (!tempBytes || batchSize == 0 ||
        (chunkSize != 0 && !isValidLZ4ChunkSize(chunkSize))) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *tempBytes =
        lz4CompressTempSize(batchSize, maxUncompressedBytes,
                            chunkSize == 0 ? kLZ4DefaultChunkSize : chunkSize);
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLz4CompressAsync(
    const void* const* deviceInPtrs, const uint64_t* inBytes,
    uint32_t batchSize, uint32_t chunkSize, void* deviceTemp, size_t tempBytes,
    void* const* deviceOutPtrs, uint64_t* deviceOutBytes, cudaStream_t stream) {
    if (!deviceInPtrs || !inBytes || !deviceOutPtrs || batchSize == 0 ||
        (chunkSize != 0 && !isValidLZ4ChunkSize(chunkSize))) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        auto res = makeRes(deviceTemp, tempBytes);
        lz4CompressBatch(res, deviceInPtrs, inBytes, batchSize,
                         chunkSize == 0 ? kLZ4DefaultChunkSize : chunkSize,
                         deviceOutPtrs, deviceOutBytes, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLz4DecompressAsync(
    const void* const* deviceInPtrs, const uint64_t* inBytes,
    uint32_t batchSize, void* deviceTemp, size_t tempBytes,
    void* const* deviceOutPtrs, const uint64_t* outCapacity,
    uint8_t* deviceOutSuccess, uint64_t* deviceOutBytes, cudaStream_t stream) {
    if (!deviceInPtrs || !inBytes || !deviceOutPtrs || !outCapacity ||
        batchSize == 0) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        auto res = makeRes(deviceTemp, tempBytes);
        lz4DecompressBatch(res, deviceInPtrs, inBytes, batchSize, deviceOutPtrs,
                           outCapacity, deviceOutSuccess, deviceOutBytes,
                           stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

/* ---- learned / context ANS ---- */

dietgpuStatus_t dietgpuLearnedGetTableSizes(
    uint32_t numDist, uint32_t maxAlphabet, uint32_t probBits, int useBypass,
    int inverseCdfPrecision, size_t* encTableBytes, size_t* cdfBytes,
    size_t* decTableBytes, uint32_t* lookupBits) {
    if (!encTableBytes || !cdfBytes || !decTableBytes || numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass, 32)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass != 0);
    uint32_t q =
        learnedLookupBits(probBits, numSlots, numDist, inverseCdfPrecision);
    *encTableBytes = size_t(numDist) * numSlots * sizeof(LearnedEncTableT);
    *cdfBytes = size_t(numDist) * (numSlots + 1) * sizeof(uint32_t);
    *decTableBytes = size_t(numDist) * (size_t(1) << q) * 3 * sizeof(uint32_t);
    if (lookupBits) {
        *lookupBits = q;
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedBuildTables(
    const uint32_t* deviceFreqs, uint32_t numDist, uint32_t maxAlphabet,
    uint32_t probBits, int useBypass, int inverseCdfPrecision,
    void* deviceEncTable, uint32_t* deviceCdf, uint32_t* deviceDecTable,
    cudaStream_t stream) {
    if (!deviceFreqs || !deviceEncTable || !deviceCdf || !deviceDecTable ||
        numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass, 32)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        learnedBuildTables(deviceFreqs, numDist, maxAlphabet, probBits,
                           useBypass != 0, inverseCdfPrecision,
                           (LearnedEncTableT*)deviceEncTable, deviceCdf,
                           deviceDecTable, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedRansRowStride(uint32_t numSymbols, int useBypass,
                                            uint32_t bypassPrecision,
                                            uint32_t* rowStrideWords) {
    if (!rowStrideWords || !isValidLearnedBypassPrecision(bypassPrecision)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *rowStrideWords =
        learnedRansRowStride(numSymbols, useBypass != 0, bypassPrecision);
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedEncodeAsync(
    const int32_t* deviceSymbols, const int32_t* deviceIndexes,
    const int32_t* deviceOffsets, uint32_t numRows, uint32_t numSymbols,
    uint32_t numDist, uint32_t probBits, uint32_t maxAlphabet, int useBypass,
    uint32_t bypassPrecision, const void* deviceEncTable, uint16_t* deviceWords,
    uint32_t* deviceStates, uint32_t* deviceNumWords, uint32_t rowStrideWords,
    cudaStream_t stream) {
    if (!deviceSymbols || !deviceIndexes || !deviceOffsets || !deviceEncTable ||
        !deviceWords || !deviceStates || !deviceNumWords || numRows == 0 ||
        numSymbols == 0 || numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass,
                            bypassPrecision) ||
        rowStrideWords <
            learnedRansRowStride(numSymbols, useBypass != 0, bypassPrecision)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        // rANS codes one warp per row: numInterleaves stays at the default 32.
        LearnedCodecConfig config(probBits, maxAlphabet, useBypass != 0,
                                  bypassPrecision);
        learnedEncode(deviceSymbols, deviceIndexes, deviceOffsets, numRows,
                      numSymbols, numDist, config,
                      (const LearnedEncTableT*)deviceEncTable, deviceWords,
                      deviceStates, deviceNumWords, rowStrideWords, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedDecodeAsync(
    const uint16_t* deviceWords, const uint32_t* deviceStates,
    const uint32_t* deviceNumWords, uint32_t rowStrideWords,
    const int32_t* deviceIndexes, const int32_t* deviceOffsets,
    uint32_t numRows, uint32_t numSymbols, uint32_t numDist, uint32_t probBits,
    uint32_t maxAlphabet, int useBypass, uint32_t bypassPrecision,
    const uint32_t* deviceCdf, const uint32_t* deviceDecTable,
    uint32_t lookupBits, int32_t* deviceOutSymbols, cudaStream_t stream) {
    if (!deviceWords || !deviceStates || !deviceNumWords || !deviceIndexes ||
        !deviceOffsets || !deviceCdf || !deviceDecTable || !deviceOutSymbols ||
        numRows == 0 || numSymbols == 0 || numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass,
                            bypassPrecision) ||
        lookupBits > probBits ||
        rowStrideWords <
            learnedRansRowStride(numSymbols, useBypass != 0, bypassPrecision)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        LearnedCodecConfig config(probBits, maxAlphabet, useBypass != 0,
                                  bypassPrecision);
        learnedDecode(deviceWords, deviceStates, deviceNumWords, rowStrideWords,
                      numRows, numSymbols, numDist, config, deviceCdf,
                      deviceDecTable, lookupBits, deviceIndexes, deviceOffsets,
                      deviceOutSymbols, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedTansGetTableSizes(
    uint32_t numDist, uint32_t maxAlphabet, uint32_t probBits, int useBypass,
    size_t* stateTableBytes, size_t* symbolTTBytes, size_t* dtableBytes,
    size_t* pdfBytes) {
    if (!stateTableBytes || !symbolTTBytes || !dtableBytes || !pdfBytes ||
        numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass, 32)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass != 0);
    size_t n = size_t(1) << probBits;
    *stateTableBytes = size_t(numDist) * n * sizeof(uint32_t);
    *symbolTTBytes = size_t(numDist) * numSlots * 2 * sizeof(int32_t);
    *dtableBytes = size_t(numDist) * n * 3 * sizeof(uint32_t);
    *pdfBytes = size_t(numDist) * numSlots * sizeof(uint32_t);
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedTansBuildTables(
    const uint32_t* deviceFreqs, uint32_t numDist, uint32_t maxAlphabet,
    uint32_t probBits, int useBypass, uint32_t* deviceStateTable,
    int32_t* deviceSymbolTT, uint32_t* deviceDtable, uint32_t* devicePdf,
    cudaStream_t stream) {
    if (!deviceFreqs || !deviceStateTable || !deviceSymbolTT || !deviceDtable ||
        !devicePdf || numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass, 32)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        learnedBuildTansTables(deviceFreqs, numDist, maxAlphabet, probBits,
                               useBypass != 0, deviceStateTable, deviceSymbolTT,
                               deviceDtable, devicePdf, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedTansRowStride(uint32_t numSymbols,
                                            uint32_t probBits, int useBypass,
                                            uint32_t bypassPrecision,
                                            uint32_t numInterleaves,
                                            uint32_t* rowStrideBytes) {
    // Row capacity is alphabet-independent; only the coding parameters matter.
    if (!rowStrideBytes || !isValidLearnedProbBits(int(probBits)) ||
        !isValidLearnedBypassPrecision(bypassPrecision) ||
        !validTansInterleaves(numInterleaves)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    *rowStrideBytes = learnedTansRowStrideBytes(
        numSymbols, probBits, useBypass != 0, bypassPrecision, numInterleaves);
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedTansEncodeAsync(
    const int32_t* deviceSymbols, const int32_t* deviceIndexes,
    const int32_t* deviceOffsets, uint32_t numRows, uint32_t numSymbols,
    uint32_t numDist, uint32_t probBits, uint32_t maxAlphabet, int useBypass,
    uint32_t bypassPrecision, uint32_t streamBits, uint32_t numInterleaves,
    const uint32_t* deviceStateTable, const int32_t* deviceSymbolTT,
    const uint32_t* devicePdf, uint8_t* deviceWords, uint32_t* deviceNumBits,
    uint32_t rowStrideBytes, cudaStream_t stream) {
    if (!deviceSymbols || !deviceIndexes || !deviceOffsets ||
        !deviceStateTable || !deviceSymbolTT || !devicePdf || !deviceWords ||
        !deviceNumBits || numRows == 0 || numSymbols == 0 || numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass,
                            bypassPrecision) ||
        !validStreamBits(streamBits) || !validTansInterleaves(numInterleaves) ||
        rowStrideBytes <
            learnedTansRowStrideBytes(numSymbols, probBits, useBypass != 0,
                                      bypassPrecision, numInterleaves)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    try {
        LearnedCodecConfig config(probBits, maxAlphabet, useBypass != 0,
                                  bypassPrecision);
        config.numInterleaves = numInterleaves;
        learnedTansEncode(deviceSymbols, deviceIndexes, deviceOffsets, numRows,
                          numSymbols, numDist, config, deviceStateTable,
                          deviceSymbolTT, devicePdf, deviceWords, deviceNumBits,
                          rowStrideBytes, stream);
    } catch (const std::exception& e) {
        return translate(e);
    }
    return DIETGPU_SUCCESS;
}

dietgpuStatus_t dietgpuLearnedTansDecodeAsync(
    const uint8_t* deviceWords, const uint32_t* deviceNumBits,
    uint32_t rowStrideBytes, const int32_t* deviceIndexes,
    const int32_t* deviceOffsets, uint32_t numRows, uint32_t numSymbols,
    uint32_t numDist, uint32_t probBits, uint32_t maxAlphabet, int useBypass,
    uint32_t bypassPrecision, uint32_t streamBits, uint32_t numInterleaves,
    const uint32_t* deviceDtable, int32_t* deviceOutSymbols, int validate,
    cudaStream_t stream) {
    if (!deviceWords || !deviceNumBits || !deviceIndexes || !deviceOffsets ||
        !deviceDtable || !deviceOutSymbols || numRows == 0 || numSymbols == 0 ||
        numDist == 0 ||
        !validLearnedParams(probBits, maxAlphabet, useBypass,
                            bypassPrecision) ||
        !validStreamBits(streamBits) || !validTansInterleaves(numInterleaves) ||
        rowStrideBytes <
            learnedTansRowStrideBytes(numSymbols, probBits, useBypass != 0,
                                      bypassPrecision, numInterleaves)) {
        return DIETGPU_ERROR_INVALID_VALUE;
    }
    // validate is opt-in and synchronous: a small device counter collects the
    // kernel's per-corrupt-row flags, read back after a stream sync.
    uint32_t* errorCount_dev = nullptr;
    if (validate) {
        if (cudaMalloc(&errorCount_dev, sizeof(uint32_t)) != cudaSuccess) {
            return DIETGPU_ERROR_CUDA;
        }
        if (cudaMemsetAsync(errorCount_dev, 0, sizeof(uint32_t), stream) !=
            cudaSuccess) {
            cudaFree(errorCount_dev);
            return DIETGPU_ERROR_CUDA;
        }
    }
    try {
        LearnedCodecConfig config(probBits, maxAlphabet, useBypass != 0,
                                  bypassPrecision);
        config.numInterleaves = numInterleaves;
        learnedTansDecode(deviceWords, deviceNumBits, rowStrideBytes, numRows,
                          numSymbols, numDist, config, streamBits, deviceDtable,
                          deviceIndexes, deviceOffsets, deviceOutSymbols,
                          stream, errorCount_dev);
    } catch (const std::exception& e) {
        if (errorCount_dev) {
            cudaFree(errorCount_dev);
        }
        return translate(e);
    }
    if (validate) {
        uint32_t n = 0;
        bool ok = cudaStreamSynchronize(stream) == cudaSuccess &&
                  cudaMemcpy(&n, errorCount_dev, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(errorCount_dev);
        if (!ok) {
            return DIETGPU_ERROR_CUDA;
        }
        if (n != 0) {
            return DIETGPU_ERROR_CORRUPT_STREAM;
        }
    }
    return DIETGPU_SUCCESS;
}

}  // extern "C"