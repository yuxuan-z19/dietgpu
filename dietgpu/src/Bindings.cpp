/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Torch bindings for the learned, transform and lz4 sub-libraries. The three
// families live in one translation unit; each still keeps its own anonymous-
// namespace helpers and its own TORCH_LIBRARY_FRAGMENT(dietgpu, m) block, so
// adding a new codec means just appending another section below. Bulk ANS and
// float registrations live separately in DietGpu.cpp.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <torch/types.h>

#include "BindingUtils.h"
#include "dietgpu/learned/GpuLearnedTable.cuh"
#include "dietgpu/learned/LearnedCodec.h"
#include "dietgpu/lz4/LZ4Codec.h"
#include "dietgpu/transform/TransformCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

// =========================================================================
// Learned / context (was dietgpu/LearnedBindings.cpp). Low-level tensor ops
// mirroring the C++ API; the CompressAI-style TorchANSInterface in
// dietgpu/_api/learned.py wraps these. The learned kernels take no temp_mem
// and allocate no StackDeviceMemory (constructing one costs a cudaMalloc/
// cudaFree pair per call).
// =========================================================================
namespace dietgpu {

namespace {

// The learned kernels need no scratch memory: the coding tables are built on
// the host at init time and the bitstream buffers are caller-visible outputs.
// So these ops deliberately take no temp_mem and allocate no StackDeviceMemory
// (constructing one costs a cudaMalloc/cudaFree pair per call).

void checkBypassPrecision(int64_t bp) {
    TORCH_CHECK(isValidLearnedBypassPrecision(uint32_t(bp)),
                "bypass_precision must be 16 or 32, got ", bp);
}

}  // namespace

// freqs: int32 [K, S] -> enc_table int32 [K, S+useBypass, 4], cdf int32
// [K, S+useBypass+1], dec_table int32 [K, 2^q, 3], and lookup_bits q. The
// encode table's last dim is {pdf, cdf, div_m1, shift}, layout-compatible with
// uint4. With use_bypass the extra slot at index S is the bypass sentinel.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
learned_build_tables(const torch::Tensor& freqs, int64_t probBits,
                     bool useBypass, int64_t inverseCdfPrecision) {
    checkCudaInt32(freqs, "freqs");
    TORCH_CHECK(freqs.dim() == 2, "freqs must be 2-D [numDist, maxAlphabet]");
    TORCH_CHECK(isValidLearnedProbBits(int(probBits)),
                "dietgpu learned: prob_bits must be in [", kLearnedMinProbBits,
                ", ", kLearnedMaxProbBits, "]");

    int dev = freqs.get_device();
    DeviceScope device(dev);
    auto stream = at::cuda::getCurrentCUDAStream();

    uint32_t numDist = uint32_t(freqs.size(0));
    uint32_t maxAlphabet = uint32_t(freqs.size(1));
    uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    TORCH_CHECK(numSlots <= (1u << uint32_t(probBits)),
                "max_alphabet (+1 for the bypass sentinel) must be <= "
                "2^prob_bits; got ",
                numSlots, " vs ", (1u << uint32_t(probBits)));
    uint32_t q = learnedLookupBits(uint32_t(probBits), numSlots, numDist,
                                   int(inverseCdfPrecision));

    auto opts =
        torch::TensorOptions().device(freqs.device()).dtype(torch::kInt);
    auto encTable = torch::empty({numDist, numSlots, 4}, opts);
    auto cdf = torch::empty({numDist, numSlots + 1}, opts);
    auto decTable = torch::empty({numDist, int64_t(1u << q), 3}, opts);

    learnedBuildTables((const uint32_t*)freqs.data_ptr(), numDist, maxAlphabet,
                       uint32_t(probBits), useBypass, int(inverseCdfPrecision),
                       (LearnedEncTableT*)encTable.data_ptr(),
                       (uint32_t*)cdf.data_ptr(),
                       (uint32_t*)decTable.data_ptr(), stream);

    return std::make_tuple(encTable, cdf, decTable, int64_t(q));
}

// symbols/indexes: int32 [B, N]. Returns words int16 [B, rowStride], states
// int32 [B, 32], num_words int32 [B]. Bypassed symbols are coded as the
// sentinel with their raw value in the stream, so there are no side arrays.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> learned_encode(
    const torch::Tensor& symbols, const torch::Tensor& indexes,
    const torch::Tensor& encTable, int64_t probBits, bool useBypass,
    int64_t bypassPrecision, const std::optional<torch::Tensor>& offsets,
    const std::optional<torch::Tensor>& wordsOut,
    const std::optional<torch::Tensor>& statesOut,
    const std::optional<torch::Tensor>& numWordsOut) {
    checkCudaInt32(symbols, "symbols");
    checkCudaInt32(indexes, "indexes");
    checkCudaInt32(encTable, "enc_table");
    checkBypassPrecision(bypassPrecision);
    TORCH_CHECK(symbols.dim() == 2 && indexes.sizes() == symbols.sizes(),
                "symbols and indexes must be 2-D with the same shape");
    TORCH_CHECK(encTable.dim() == 3 && encTable.size(2) == 4,
                "enc_table must be [numDist, numSlots, 4]");

    int dev = symbols.get_device();
    DeviceScope device(dev);
    TORCH_CHECK(indexes.get_device() == dev && encTable.get_device() == dev,
                "all tensors must be on the same device");
    auto stream = at::cuda::getCurrentCUDAStream();

    uint32_t numRows = uint32_t(symbols.size(0));
    uint32_t numSymbols = uint32_t(symbols.size(1));
    uint32_t numDist = uint32_t(encTable.size(0));
    uint32_t numSlots = uint32_t(encTable.size(1));
    TORCH_CHECK(numSlots >= (useBypass ? 1u : 0u) + 1u,
                "enc_table has no room for the user alphabet");
    uint32_t maxAlphabet = numSlots - (useBypass ? 1u : 0u);
    uint32_t rowStride =
        learnedRansRowStride(numSymbols, useBypass, uint32_t(bypassPrecision));

    LearnedCodecConfig config(uint32_t(probBits), maxAlphabet, useBypass,
                              uint32_t(bypassPrecision));

    auto optsInt =
        torch::TensorOptions().device(symbols.device()).dtype(torch::kInt);
    torch::Tensor offsetsKeep;
    const int32_t* offsetsPtr =
        resolveOffsets(offsets, numDist, optsInt, offsetsKeep);
    auto words = resolveOut(
        wordsOut, {numRows, rowStride},
        torch::TensorOptions().device(symbols.device()).dtype(torch::kShort),
        "words_out");
    auto states = resolveOut(statesOut, {numRows, 32}, optsInt, "states_out");
    auto numWords =
        resolveOut(numWordsOut, {numRows}, optsInt, "num_words_out");

    learnedEncode(
        (const LearnedSymbolT*)symbols.data_ptr(),
        (const int32_t*)indexes.data_ptr(), offsetsPtr, numRows, numSymbols,
        numDist, config, (const LearnedEncTableT*)encTable.data_ptr(),
        (LearnedEncodedT*)words.data_ptr(), (uint32_t*)states.data_ptr(),
        (uint32_t*)numWords.data_ptr(), rowStride, stream);

    return std::make_tuple(words, states, numWords);
}

// Decode back to int32 symbols [B, N]. maxAlphabet is cdf.size(1)-1 minus the
// bypass sentinel slot when use_bypass is on.
torch::Tensor learned_decode(
    const torch::Tensor& words, const torch::Tensor& states,
    const torch::Tensor& numWords, const torch::Tensor& indexes,
    const torch::Tensor& cdf, const torch::Tensor& decTable, int64_t probBits,
    int64_t lookupBits, bool useBypass, int64_t bypassPrecision,
    const std::optional<torch::Tensor>& offsets,
    const std::optional<torch::Tensor>& outBuf) {
    checkCudaInt32(indexes, "indexes");
    checkCudaInt32(cdf, "cdf");
    checkCudaInt32(decTable, "dec_table");
    checkCudaInt32(states, "states");
    checkCudaInt32(numWords, "num_words");
    checkBypassPrecision(bypassPrecision);
    TORCH_CHECK(words.device().type() == at::kCUDA &&
                    words.dtype() == torch::kShort && words.is_contiguous(),
                "words must be a contiguous CUDA int16 tensor");
    TORCH_CHECK(indexes.dim() == 2, "indexes must be 2-D [B, N]");
    TORCH_CHECK(cdf.dim() == 2, "cdf must be 2-D [numDist, numSlots+1]");

    int dev = indexes.get_device();
    DeviceScope device(dev);
    auto stream = at::cuda::getCurrentCUDAStream();

    uint32_t numRows = uint32_t(indexes.size(0));
    uint32_t numSymbols = uint32_t(indexes.size(1));
    uint32_t numSlots = uint32_t(cdf.size(1)) - 1;
    uint32_t maxAlphabet = numSlots - (useBypass ? 1u : 0u);
    uint32_t numDist = uint32_t(cdf.size(0));
    TORCH_CHECK(
        words.size(0) == numRows &&
            words.size(1) >= learnedRansRowStride(numSymbols, useBypass,
                                                  uint32_t(bypassPrecision)),
        "words shape must be [B, >= worst-case row capacity]");
    TORCH_CHECK(states.sizes() == torch::IntArrayRef({numRows, 32}),
                "states must be [B, 32]");
    TORCH_CHECK(numWords.numel() == numRows, "num_words must have B entries");

    LearnedCodecConfig config(uint32_t(probBits), maxAlphabet, useBypass,
                              uint32_t(bypassPrecision));

    auto out = resolveOut(
        outBuf, {numRows, numSymbols},
        torch::TensorOptions().device(indexes.device()).dtype(torch::kInt),
        "out");
    torch::Tensor offsetsKeep;
    const int32_t* offsetsPtr =
        resolveOffsets(offsets, numDist, out.options(), offsetsKeep);

    learnedDecode((const LearnedEncodedT*)words.data_ptr(),
                  (const uint32_t*)states.data_ptr(),
                  (const uint32_t*)numWords.data_ptr(), uint32_t(words.size(1)),
                  numRows, numSymbols, numDist, config,
                  (const uint32_t*)cdf.data_ptr(),
                  (const uint32_t*)decTable.data_ptr(), uint32_t(lookupBits),
                  (const int32_t*)indexes.data_ptr(), offsetsPtr,
                  (LearnedSymbolT*)out.data_ptr(), stream);

    return out;
}

// ---- tANS ----

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
learned_tans_build_tables(const torch::Tensor& freqs, int64_t probBits,
                          bool useBypass) {
    checkCudaInt32(freqs, "freqs");
    TORCH_CHECK(freqs.dim() == 2, "freqs must be 2-D [numDist, maxAlphabet]");
    TORCH_CHECK(isValidLearnedProbBits(int(probBits)),
                "dietgpu learned: prob_bits out of range");

    int dev = freqs.get_device();
    DeviceScope device(dev);
    auto stream = at::cuda::getCurrentCUDAStream();

    uint32_t numDist = uint32_t(freqs.size(0));
    uint32_t maxAlphabet = uint32_t(freqs.size(1));
    uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    uint32_t N = 1u << uint32_t(probBits);
    TORCH_CHECK(numSlots <= N,
                "max_alphabet (+1 for the bypass sentinel) must be <= "
                "2^prob_bits; got ",
                numSlots, " vs ", N);

    auto opts =
        torch::TensorOptions().device(freqs.device()).dtype(torch::kInt);
    auto stateTable = torch::empty({numDist, N}, opts);
    auto symbolTT = torch::empty({numDist, numSlots, 2}, opts);
    auto dtable = torch::empty({numDist, N, 3}, opts);
    auto pdf = torch::empty({numDist, numSlots}, opts);

    learnedBuildTansTables(
        (const uint32_t*)freqs.data_ptr(), numDist, maxAlphabet,
        uint32_t(probBits), useBypass, (uint32_t*)stateTable.data_ptr(),
        (int32_t*)symbolTT.data_ptr(), (uint32_t*)dtable.data_ptr(),
        (uint32_t*)pdf.data_ptr(), stream);
    return std::make_tuple(stateTable, symbolTT, dtable, pdf);
}

std::tuple<torch::Tensor, torch::Tensor> learned_tans_encode(
    const torch::Tensor& symbols, const torch::Tensor& indexes,
    const torch::Tensor& stateTable, const torch::Tensor& symbolTT,
    const torch::Tensor& pdf, int64_t probBits, bool useBypass,
    int64_t bypassPrecision, int64_t streamBits,
    const std::optional<torch::Tensor>& offsets,
    const std::optional<torch::Tensor>& wordsOut,
    const std::optional<torch::Tensor>& numBitsOut, int64_t numInterleaves) {
    checkCudaInt32(symbols, "symbols");
    checkCudaInt32(indexes, "indexes");
    checkCudaInt32(pdf, "pdf");
    checkBypassPrecision(bypassPrecision);
    TORCH_CHECK(symbols.dim() == 2 && indexes.sizes() == symbols.sizes(),
                "symbols and indexes must be 2-D with the same shape");

    int dev = symbols.get_device();
    DeviceScope device(dev);
    auto stream = at::cuda::getCurrentCUDAStream();

    uint32_t numRows = uint32_t(symbols.size(0));
    uint32_t numSymbols = uint32_t(symbols.size(1));
    uint32_t numDist = uint32_t(pdf.size(0));
    uint32_t numSlots = uint32_t(pdf.size(1));
    uint32_t maxAlphabet = numSlots - (useBypass ? 1u : 0u);
    uint32_t rowStride = learnedTansRowStrideBytes(
        numSymbols, uint32_t(probBits), useBypass, uint32_t(bypassPrecision),
        uint32_t(numInterleaves));
    LearnedCodecConfig config(uint32_t(probBits), maxAlphabet, useBypass,
                              uint32_t(bypassPrecision));
    config.numInterleaves = uint32_t(numInterleaves);

    auto optsInt =
        torch::TensorOptions().device(symbols.device()).dtype(torch::kInt);
    auto words = resolveOut(
        wordsOut, {numRows, rowStride},
        torch::TensorOptions().device(symbols.device()).dtype(torch::kByte),
        "words_out");
    auto numBits = resolveOut(numBitsOut, {numRows, numInterleaves}, optsInt,
                              "num_bits_out");
    torch::Tensor offsetsKeep;
    const int32_t* offsetsPtr =
        resolveOffsets(offsets, numDist, optsInt, offsetsKeep);

    learnedTansEncode(
        (const LearnedSymbolT*)symbols.data_ptr(),
        (const int32_t*)indexes.data_ptr(), offsetsPtr, numRows, numSymbols,
        numDist, config, (const uint32_t*)stateTable.data_ptr(),
        (const int32_t*)symbolTT.data_ptr(), (const uint32_t*)pdf.data_ptr(),
        (uint8_t*)words.data_ptr(), (uint32_t*)numBits.data_ptr(), rowStride,
        stream);
    return std::make_tuple(words, numBits);
}

torch::Tensor learned_tans_decode(const torch::Tensor& words,
                                  const torch::Tensor& numBits,
                                  const torch::Tensor& indexes,
                                  const torch::Tensor& dtable, int64_t probBits,
                                  int64_t maxAlphabet, bool useBypass,
                                  int64_t bypassPrecision, int64_t streamBits,
                                  const std::optional<torch::Tensor>& offsets,
                                  const std::optional<torch::Tensor>& outBuf,
                                  int64_t numInterleaves, bool validate) {
    checkCudaInt32(indexes, "indexes");
    checkCudaInt32(numBits, "num_bits");
    checkCudaInt32(dtable, "dtable");
    checkBypassPrecision(bypassPrecision);
    TORCH_CHECK(words.device().type() == at::kCUDA &&
                    words.dtype() == torch::kByte && words.is_contiguous(),
                "words must be a contiguous CUDA uint8 tensor");
    TORCH_CHECK(indexes.dim() == 2, "indexes must be 2-D [B, N]");

    int dev = indexes.get_device();
    DeviceScope device(dev);
    auto stream = at::cuda::getCurrentCUDAStream();

    uint32_t numRows = uint32_t(indexes.size(0));
    uint32_t numSymbols = uint32_t(indexes.size(1));
    uint32_t numDist = uint32_t(dtable.size(0));
    LearnedCodecConfig config(uint32_t(probBits), uint32_t(maxAlphabet),
                              useBypass, uint32_t(bypassPrecision));
    config.numInterleaves = uint32_t(numInterleaves);

    auto out = resolveOut(
        outBuf, {numRows, numSymbols},
        torch::TensorOptions().device(indexes.device()).dtype(torch::kInt),
        "out");
    torch::Tensor offsetsKeep;
    const int32_t* offsetsPtr =
        resolveOffsets(offsets, numDist, out.options(), offsetsKeep);

    // validate=True asks the kernel to count structurally corrupt rows and
    // turns that count into a catchable error. It costs a stream sync, so it
    // is opt-in (the checksum= precedent of the bulk path); the clamps that
    // prevent illegal memory access are always active either way.
    torch::Tensor errorCount;
    uint32_t* errorCountPtr = nullptr;
    if (validate) {
        errorCount = torch::zeros(
            {1},
            torch::TensorOptions().device(indexes.device()).dtype(torch::kInt));
        errorCountPtr = (uint32_t*)errorCount.data_ptr();
    }

    learnedTansDecode(
        (const uint8_t*)words.data_ptr(), (const uint32_t*)numBits.data_ptr(),
        uint32_t(words.size(1)), numRows, numSymbols, numDist, config,
        uint32_t(streamBits), (const uint32_t*)dtable.data_ptr(),
        (const int32_t*)indexes.data_ptr(), offsetsPtr,
        (LearnedSymbolT*)out.data_ptr(), stream, errorCountPtr);

    if (validate) {
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto n = errorCount.item<int64_t>();
        TORCH_CHECK(n == 0, "dietgpu learned: corrupt tANS stream (", n,
                    " row(s) failed structural validation); the decoded "
                    "output is not trustworthy");
    }
    return out;
}

TORCH_LIBRARY_FRAGMENT(dietgpu, m) {
    m.def(
        "learned_build_tables(Tensor freqs, int prob_bits, "
        "bool use_bypass=False, int inverse_cdf_precision=-1) -> "
        "(Tensor, Tensor, Tensor, int)");
    m.def(
        "learned_encode(Tensor symbols, Tensor indexes, Tensor enc_table, "
        "int prob_bits, bool use_bypass=False, int bypass_precision=32, "
        "Tensor? offsets=None, Tensor? words_out=None, Tensor? "
        "states_out=None, "
        "Tensor? num_words_out=None) -> (Tensor, Tensor, Tensor)");
    m.def(
        "learned_decode(Tensor words, Tensor states, Tensor num_words, "
        "Tensor indexes, Tensor cdf, Tensor dec_table, int prob_bits, "
        "int lookup_bits, bool use_bypass=False, int bypass_precision=32, "
        "Tensor? offsets=None, Tensor? out=None) -> Tensor");
    m.def(
        "learned_tans_build_tables(Tensor freqs, int prob_bits, "
        "bool use_bypass=False) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def(
        "learned_tans_encode(Tensor symbols, Tensor indexes, "
        "Tensor state_table, Tensor symbol_tt, Tensor pdf, int prob_bits, "
        "bool use_bypass=False, int bypass_precision=32, int stream_bits=16, "
        "Tensor? offsets=None, Tensor? words_out=None, "
        "Tensor? num_bits_out=None, int num_interleaves=1) -> (Tensor, "
        "Tensor)");
    m.def(
        "learned_tans_decode(Tensor words, Tensor num_bits, Tensor indexes, "
        "Tensor dtable, int prob_bits, int max_alphabet, "
        "bool use_bypass=False, int bypass_precision=32, "
        "int stream_bits=16, Tensor? offsets=None, Tensor? out=None, "
        "int num_interleaves=1, bool validate=False) -> Tensor");

    m.impl(TORCH_SELECTIVE_NAME("dietgpu::learned_build_tables"),
           TORCH_FN(learned_build_tables));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::learned_encode"),
           TORCH_FN(learned_encode));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::learned_decode"),
           TORCH_FN(learned_decode));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::learned_tans_build_tables"),
           TORCH_FN(learned_tans_build_tables));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::learned_tans_encode"),
           TORCH_FN(learned_tans_encode));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::learned_tans_decode"),
           TORCH_FN(learned_tans_decode));
}

}  // namespace dietgpu

// =========================================================================
// Transforms (was dietgpu/TransformBindings.cpp). Low-level tensor ops; the
// Pipeline runtime chains them and the legacy 2:4 / zero-block one-shots use
// the pack/unpack ops directly. Conventions match the bulk path: uint8 CUDA
// contiguous inputs, optional caller scratch (temp_mem); without it a default
// stack is allocated per call (pass temp_mem in benchmarks and hot loops).
// Structural transforms return worst-case-sized streams plus a device count
// tensor; the caller trims.
// =========================================================================
namespace dietgpu {

namespace {

uint64_t nbytes(const torch::Tensor& t) { return uint64_t(t.numel()); }

}  // namespace

torch::Tensor transform_byte_shuffle(
    const torch::Tensor& t, int64_t elementSize, bool inverse,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    OpScope op(t, tempMem);
    auto out = torch::empty_like(t);
    byteShuffle(op.res, t.data_ptr(), out.data_ptr(), nbytes(t),
                uint32_t(elementSize), inverse, op.stream);
    return out;
}

torch::Tensor transform_bit_shuffle(
    const torch::Tensor& t, int64_t elementSize, int64_t blockSize,
    bool inverse, const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    OpScope op(t, tempMem);
    auto out = torch::empty_like(t);
    bitShuffle(op.res, t.data_ptr(), out.data_ptr(), nbytes(t),
               uint32_t(elementSize), uint32_t(blockSize), inverse, op.stream);
    return out;
}

torch::Tensor transform_delta(const torch::Tensor& t, int64_t elementSize,
                              bool inverse,
                              const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    OpScope op(t, tempMem);
    auto out = torch::empty_like(t);
    if (inverse) {
        deltaInverse(op.res, t.data_ptr(), out.data_ptr(), nbytes(t),
                     uint32_t(elementSize), op.stream);
    } else {
        deltaForward(op.res, t.data_ptr(), out.data_ptr(), nbytes(t),
                     uint32_t(elementSize), op.stream);
    }
    return out;
}

torch::Tensor transform_xor(const torch::Tensor& t, const torch::Tensor& ref,
                            const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    checkU8(ref, "ref");
    TORCH_CHECK(ref.numel() >= t.numel(), "ref must cover t");
    OpScope op(t, tempMem);
    auto out = torch::empty_like(t);
    xorTransform(op.res, t.data_ptr(), ref.data_ptr(), out.data_ptr(),
                 nbytes(t), op.stream);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> transform_rle_encode(
    const torch::Tensor& t, const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    OpScope op(t, tempMem);
    auto n = nbytes(t);
    auto values = torch::empty({int64_t(n ? n : 1)}, t.options());
    auto runs =
        torch::empty({int64_t(n ? n : 1)}, t.options().dtype(torch::kInt));
    auto numRuns = torch::empty({1}, t.options().dtype(torch::kInt));
    rleEncode(op.res, (const uint8_t*)t.data_ptr(), n,
              (uint8_t*)values.data_ptr(), (uint32_t*)runs.data_ptr(),
              (uint32_t*)numRuns.data_ptr(), n ? n : 1, op.stream);
    return std::make_tuple(values, runs, numRuns);
}

torch::Tensor transform_rle_decode(
    const torch::Tensor& values, const torch::Tensor& runs, int64_t n,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(values, "values");
    TORCH_CHECK(
        runs.device().type() == at::kCUDA && runs.dtype() == torch::kInt,
        "runs must be CUDA int32");
    OpScope op(values, tempMem);
    auto out = torch::empty({n}, values.options());
    rleDecode(op.res, (const uint8_t*)values.data_ptr(),
              (const uint32_t*)runs.data_ptr(), uint32_t(runs.numel()),
              (uint8_t*)out.data_ptr(), uint64_t(n), op.stream);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> transform_2to4_pack(
    const torch::Tensor& t, const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    TORCH_CHECK(t.numel() % 4 == 0, "2:4 pack needs a multiple of 4 bytes");
    OpScope op(t, tempMem);
    auto n = nbytes(t);
    auto meta = torch::empty({int64_t(n / 4)}, t.options());
    auto nz = torch::empty({int64_t(n / 2)}, t.options());
    auto errs = torch::zeros({1}, t.options().dtype(torch::kInt));
    sparse2to4Pack(op.res, (const uint8_t*)t.data_ptr(), n,
                   (uint8_t*)meta.data_ptr(), (uint8_t*)nz.data_ptr(),
                   (uint32_t*)errs.data_ptr(), op.stream);
    return std::make_tuple(meta, nz, errs);
}

torch::Tensor transform_2to4_unpack(
    const torch::Tensor& meta, const torch::Tensor& nz, int64_t n,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(meta, "meta");
    checkU8(nz, "nz");
    TORCH_CHECK(n % 4 == 0, "2:4 unpack needs a multiple of 4 bytes");
    OpScope op(meta, tempMem);
    auto out = torch::empty({n}, meta.options());
    sparse2to4Unpack(op.res, (const uint8_t*)meta.data_ptr(),
                     (const uint8_t*)nz.data_ptr(), uint64_t(n),
                     (uint8_t*)out.data_ptr(), op.stream);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
transform_zeroblock_pack(const torch::Tensor& t, int64_t zeroBlockSize,
                         const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    TORCH_CHECK(zeroBlockSize > 0, "zero_block_size must be > 0");
    OpScope op(t, tempMem);
    auto n = nbytes(t);
    uint64_t numBlocks =
        (n + uint64_t(zeroBlockSize) - 1) / uint64_t(zeroBlockSize);
    auto bitmap = torch::empty({int64_t((numBlocks + 7) / 8)}, t.options());
    auto nz = torch::empty({int64_t(n ? n : 1)}, t.options());
    auto numNz = torch::empty({1}, t.options().dtype(torch::kInt));
    zeroBlockPack(op.res, (const uint8_t*)t.data_ptr(), n,
                  uint32_t(zeroBlockSize), (uint8_t*)bitmap.data_ptr(),
                  (uint8_t*)nz.data_ptr(), (uint32_t*)numNz.data_ptr(),
                  op.stream);
    return std::make_tuple(bitmap, nz, numNz);
}

torch::Tensor transform_zeroblock_unpack(
    const torch::Tensor& bitmap, const torch::Tensor& nz, int64_t n,
    int64_t zeroBlockSize, const std::optional<torch::Tensor>& tempMem) {
    checkU8(bitmap, "bitmap");
    checkU8(nz, "nz");
    OpScope op(bitmap, tempMem);
    auto out = torch::empty({n}, bitmap.options());
    zeroBlockUnpack(op.res, (const uint8_t*)bitmap.data_ptr(),
                    (const uint8_t*)nz.data_ptr(), uint64_t(n),
                    uint32_t(zeroBlockSize), (uint8_t*)out.data_ptr(),
                    op.stream);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> transform_bitpack_encode(
    const torch::Tensor& t, int64_t elementSize,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    OpScope op(t, tempMem);
    auto n = nbytes(t);
    auto cap = bitpackMaxBytes(n, uint32_t(elementSize));
    auto blob = torch::empty({int64_t(cap)}, t.options());
    auto blobBytes = torch::empty({1}, t.options().dtype(torch::kLong));
    bitpackEncode(op.res, (const uint8_t*)t.data_ptr(), n,
                  uint32_t(elementSize), (uint8_t*)blob.data_ptr(), cap,
                  (uint64_t*)blobBytes.data_ptr(), op.stream);
    return std::make_tuple(blob, blobBytes);
}

torch::Tensor transform_bitpack_decode(
    const torch::Tensor& blob, int64_t n, int64_t elementSize,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(blob, "blob");
    OpScope op(blob, tempMem);
    auto out = torch::empty({n}, blob.options());
    bitpackDecode(op.res, (const uint8_t*)blob.data_ptr(),
                  (uint8_t*)out.data_ptr(), uint64_t(n), uint32_t(elementSize),
                  op.stream);
    return out;
}

TORCH_LIBRARY_FRAGMENT(dietgpu, m) {
    m.def(
        "transform_byte_shuffle(Tensor t, int element_size, bool "
        "inverse=False, "
        "Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_bit_shuffle(Tensor t, int element_size, int block_size, "
        "bool inverse=False, Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_delta(Tensor t, int element_size, bool inverse=False, "
        "Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_xor(Tensor t, Tensor ref, Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_rle_encode(Tensor t, Tensor? temp_mem=None) -> "
        "(Tensor, Tensor, Tensor)");
    m.def(
        "transform_rle_decode(Tensor values, Tensor runs, int n, "
        "Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_2to4_pack(Tensor t, Tensor? temp_mem=None) -> "
        "(Tensor, Tensor, Tensor)");
    m.def(
        "transform_2to4_unpack(Tensor meta, Tensor nz, int n, "
        "Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_zeroblock_pack(Tensor t, int zero_block_size, "
        "Tensor? temp_mem=None) -> (Tensor, Tensor, Tensor)");
    m.def(
        "transform_zeroblock_unpack(Tensor bitmap, Tensor nz, int n, "
        "int zero_block_size, Tensor? temp_mem=None) -> Tensor");
    m.def(
        "transform_bitpack_encode(Tensor t, int element_size, "
        "Tensor? temp_mem=None) -> (Tensor, Tensor)");
    m.def(
        "transform_bitpack_decode(Tensor blob, int n, int element_size, "
        "Tensor? temp_mem=None) -> Tensor");

    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_byte_shuffle"),
           TORCH_FN(transform_byte_shuffle));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_bit_shuffle"),
           TORCH_FN(transform_bit_shuffle));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_delta"),
           TORCH_FN(transform_delta));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_xor"),
           TORCH_FN(transform_xor));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_rle_encode"),
           TORCH_FN(transform_rle_encode));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_rle_decode"),
           TORCH_FN(transform_rle_decode));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_2to4_pack"),
           TORCH_FN(transform_2to4_pack));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_2to4_unpack"),
           TORCH_FN(transform_2to4_unpack));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_zeroblock_pack"),
           TORCH_FN(transform_zeroblock_pack));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_zeroblock_unpack"),
           TORCH_FN(transform_zeroblock_unpack));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_bitpack_encode"),
           TORCH_FN(transform_bitpack_encode));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::transform_bitpack_decode"),
           TORCH_FN(transform_bitpack_decode));
}

}  // namespace dietgpu

// =========================================================================
// LZ4 (was dietgpu/LZ4Bindings.cpp). Single-member convenience ops; the
// Pipeline runtime uses the C++ batch API directly. Archives are self-
// describing (LZ4Codec.h); compress returns a worst-case-sized buffer plus
// the actual size for trimming.
// =========================================================================
namespace dietgpu {

std::tuple<torch::Tensor, torch::Tensor> lz4_compress(
    const torch::Tensor& t, int64_t chunkSize,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(t, "t");
    TORCH_CHECK(isValidLZ4ChunkSize(uint32_t(chunkSize)),
                "chunk_size must be in [32768, 16777216]");
    OpScope op(t, tempMem);
    uint64_t n = uint64_t(t.numel());
    auto archive = torch::empty(
        {int64_t(lz4MaxCompressedSize(n, uint32_t(chunkSize)))}, t.options());
    auto size = torch::empty({1}, t.options().dtype(torch::kLong));
    const void* ins[1] = {t.data_ptr()};
    void* outs[1] = {archive.data_ptr()};
    uint64_t sizes[1] = {n};
    lz4CompressBatch(op.res, ins, sizes, 1, uint32_t(chunkSize), outs,
                     (uint64_t*)size.data_ptr(), op.stream);
    return std::make_tuple(archive, size);
}

std::tuple<torch::Tensor, torch::Tensor> lz4_decompress(
    const torch::Tensor& archive, int64_t n,
    const std::optional<torch::Tensor>& tempMem) {
    checkU8(archive, "archive");
    OpScope op(archive, tempMem);
    auto out = torch::empty({n}, archive.options());
    auto success = torch::empty({1}, archive.options());
    const void* ins[1] = {archive.data_ptr()};
    void* outs[1] = {out.data_ptr()};
    uint64_t caps[1] = {uint64_t(n)};
    uint64_t archSizes[1] = {uint64_t(archive.numel())};
    lz4DecompressBatch(op.res, ins, archSizes, 1, outs, caps,
                       (uint8_t*)success.data_ptr(), nullptr, op.stream);
    return std::make_tuple(out, success);
}

TORCH_LIBRARY_FRAGMENT(dietgpu, m) {
    m.def(
        "lz4_compress(Tensor t, int chunk_size=65536, Tensor? temp_mem=None) "
        "-> (Tensor, Tensor)");
    m.def(
        "lz4_decompress(Tensor archive, int n, Tensor? temp_mem=None) -> "
        "(Tensor, Tensor)");
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::lz4_compress"),
           TORCH_FN(lz4_compress));
    m.impl(TORCH_SELECTIVE_NAME("dietgpu::lz4_decompress"),
           TORCH_FN(lz4_decompress));
}

}  // namespace dietgpu