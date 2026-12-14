/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Shared helpers for the torch binding TUs (transform / LZ4 / learned ops).
// The bulk path (DietGpu.cpp) keeps its own richer validation helpers; these
// cover the conventions the newer op families have in common: contiguous
// CUDA tensor checks, optional caller scratch, and optional output buffers.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>

#include "dietgpu/utils/DeviceUtils.h"
#include "dietgpu/utils/StackDeviceMemory.h"

namespace dietgpu {

inline void checkU8(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == at::kCUDA && t.dtype() == torch::kByte &&
                    t.is_contiguous(),
                name, " must be a contiguous CUDA uint8 tensor");
}

inline void checkCudaInt32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == at::kCUDA, name, " must be a CUDA tensor");
    TORCH_CHECK(t.dtype() == torch::kInt, name, " must have dtype torch.int32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Wrap an optional scratch buffer in a StackDeviceMemory; without one (or
// below the allocator's alignment) fall back to a default-sized stack.
inline StackDeviceMemory makeRes(const std::optional<torch::Tensor>& tempMem,
                                 int dev) {
    if (tempMem && tempMem->numel() >= kSDMAlignment) {
        return StackDeviceMemory(dev, tempMem->data_ptr(), tempMem->numel());
    }
    return StackDeviceMemory(dev, kDefaultStackSize);
}

// Per-op setup shared by the transform and LZ4 bindings: the device guard
// must outlive the stream query and the scratch allocation, so the members
// are declared (and initialized) in that order.
struct OpScope {
    DeviceScope device;
    cudaStream_t stream;
    StackDeviceMemory res;

    OpScope(const torch::Tensor& t, const std::optional<torch::Tensor>& tempMem)
        : device(t.get_device()),
          stream(at::cuda::getCurrentCUDAStream()),
          res(makeRes(tempMem, t.get_device())) {}
};

// Reuse a caller-supplied output buffer when it matches exactly, else
// allocate. Reusing means the previously returned tensor is overwritten --
// the caller opts into that.
inline torch::Tensor resolveOut(const std::optional<torch::Tensor>& out,
                                at::IntArrayRef shape,
                                const torch::TensorOptions& opts,
                                const char* name) {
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

// Resolve optional per-distribution offsets to a device pointer. The
// zero-filled fallback is kept alive in `keep` until the launch returns; the
// CUDA caching allocator is stream-ordered, so its later release is safe.
inline const int32_t* resolveOffsets(
    const std::optional<torch::Tensor>& offsets, uint32_t numDist,
    const torch::TensorOptions& opts, torch::Tensor& keep) {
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

}  // namespace dietgpu