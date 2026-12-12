/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Torch bindings for the learned / context compression mode (dietgpu/learned).
// Low-level tensor ops mirroring the C++ API; the CompressAI-style high-level
// TorchANSInterface (dietgpu/learned.py) wraps these. Kept in a separate TU
// from DietGpu.cpp so the bulk-path bindings stay untouched.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>

#include "dietgpu/learned/GpuLearnedTable.cuh"
#include "dietgpu/learned/LearnedCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

namespace {

void checkCudaInt32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == at::kCUDA, name, " must be a CUDA tensor");
    TORCH_CHECK(t.dtype() == torch::kInt, name, " must have dtype torch.int32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// The learned kernels need no scratch memory: the coding tables are built on
// the host at init time and the bitstream buffers are caller-visible outputs.
// So these ops deliberately take no temp_mem and allocate no StackDeviceMemory
// (constructing one costs a cudaMalloc/cudaFree pair per call).

void checkBypassPrecision(int64_t bp) {
    TORCH_CHECK(isValidLearnedBypassPrecision(uint32_t(bp)),
                "bypass_precision must be 16 or 32, got ", bp);
}

// Resolve the optional per-distribution offsets to a device pointer. The
// zero-filled fallback is kept alive in `keep` until the launch returns; the
// CUDA caching allocator is stream-ordered, so its later release is safe.
const int32_t* resolveOffsets(const std::optional<torch::Tensor>& offsets,
                              uint32_t numDist,
                              const torch::TensorOptions& opts,
                              torch::Tensor& keep) {
    if (offsets) {
        checkCudaInt32(*offsets, "offsets");
        TORCH_CHECK(offsets->numel() == numDist,
                    "offsets must have one entry per distribution (", numDist,
                    "), got ", offsets->numel());
        return (const int32_t*)offsets->data_ptr();
    }
    keep = torch::zeros({numDist}, opts);
    return (const int32_t*)keep.data_ptr();
}

// Reuse a caller-supplied output buffer when it matches exactly, else allocate.
// At small batches the allocations dominate the op (measured ~4.5 us each on
// sm_89, ~11.7 us for encode's three), so letting the high-level interface
// cache them removes most of the fixed per-call floor. Reusing a buffer means
// the previously returned tensor is overwritten -- the caller opts into that.
torch::Tensor resolveOut(const std::optional<torch::Tensor>& out,
                         at::IntArrayRef shape,
                         const torch::TensorOptions& opts, const char* name) {
    if (out) {
        TORCH_CHECK(out->device() == opts.device(), name,
                    " must be on the same device as the inputs");
        TORCH_CHECK(out->dtype() == opts.dtype(), name, " has the wrong dtype");
        TORCH_CHECK(out->is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(out->sizes() == shape, name, " must have shape ", shape,
                    ", got ", out->sizes());
        return *out;
    }
    return torch::empty(shape, opts);
}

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

torch::Tensor learned_tans_decode(
    const torch::Tensor& words, const torch::Tensor& numBits,
    const torch::Tensor& indexes, const torch::Tensor& dtable, int64_t probBits,
    int64_t maxAlphabet, bool useBypass, int64_t bypassPrecision,
    int64_t streamBits, const std::optional<torch::Tensor>& offsets,
    const std::optional<torch::Tensor>& outBuf, int64_t numInterleaves) {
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

    learnedTansDecode(
        (const uint8_t*)words.data_ptr(), (const uint32_t*)numBits.data_ptr(),
        uint32_t(words.size(1)), numRows, numSymbols, numDist, config,
        uint32_t(streamBits), (const uint32_t*)dtable.data_ptr(),
        (const int32_t*)indexes.data_ptr(), offsetsPtr,
        (LearnedSymbolT*)out.data_ptr(), stream);
    return out;
}

}  // namespace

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
        "int num_interleaves=1) -> Tensor");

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
