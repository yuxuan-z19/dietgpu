/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "dietgpu/learned/GpuLearnedTable.cuh"
#include "dietgpu/utils/DeviceUtils.h"

namespace dietgpu {

void learnedQuantizeHost(const uint32_t* freqs, uint32_t maxAlphabet,
                         uint32_t target, uint32_t* pdf, uint32_t* cdf) {
    uint64_t total = 0;
    for (uint32_t s = 0; s < maxAlphabet; ++s) {
        total += freqs[s];
    }

    if (total == 0) {
        // Degenerate distribution: no symbol has probability. The caller must
        // not code against it; leave a zero table (with bypass on, the sentinel
        // takes every slot so all symbols bypass).
        for (uint32_t s = 0; s < maxAlphabet; ++s) {
            pdf[s] = 0;
            cdf[s] = 0;
        }
        cdf[maxAlphabet] = 0;
        return;
    }

    // Initial floor quantization; every present symbol gets at least one slot.
    std::vector<uint32_t> q(maxAlphabet);
    std::vector<uint32_t> present;
    uint64_t sumq = 0;
    for (uint32_t s = 0; s < maxAlphabet; ++s) {
        if (freqs[s] == 0) {
            q[s] = 0;
        } else {
            uint32_t v = uint32_t((uint64_t(target) * freqs[s]) / total);
            q[s] = v == 0 ? 1 : v;
            present.push_back(s);
        }
        sumq += q[s];
    }

    // Each present symbol owns >= 1 of the target slots, so there cannot be
    // more present symbols than slots.
    if (present.size() > target) {
        throw std::runtime_error(
            "dietgpu learned: alphabet has more present symbols than "
            "probability slots; raise probBits or shrink the alphabet");
    }

    int64_t diff = int64_t(target) - int64_t(sumq);
    if (diff > 0) {
        // Add the shortfall to the largest probabilities first.
        std::sort(present.begin(), present.end(), [&](uint32_t a, uint32_t b) {
            if (q[a] != q[b]) {
                return q[a] > q[b];
            }
            return a < b;
        });
        for (int64_t i = 0; i < diff; ++i) {
            q[present[i % present.size()]] += 1;
        }
    } else if (diff < 0) {
        // Remove the excess from the smallest probabilities that exceed 1.
        std::sort(present.begin(), present.end(), [&](uint32_t a, uint32_t b) {
            if (q[a] != q[b]) {
                return q[a] < q[b];
            }
            return a < b;
        });
        int64_t need = -diff;
        while (need > 0) {
            bool progressed = false;
            for (uint32_t s : present) {
                if (q[s] > 1) {
                    q[s] -= 1;
                    --need;
                    progressed = true;
                    if (need == 0) {
                        break;
                    }
                }
            }
            if (!progressed) {
                throw std::runtime_error(
                    "dietgpu learned: cannot quantize to the target slot count "
                    "(too many present symbols)");
            }
        }
    }

    cdf[0] = 0;
    for (uint32_t s = 0; s < maxAlphabet; ++s) {
        pdf[s] = q[s];
        cdf[s + 1] = cdf[s] + q[s];
    }
}

uint32_t learnedLookupBits(uint32_t probBits, uint32_t numSlots,
                           uint32_t numDist, int inverseCdfPrecision) {
    if (inverseCdfPrecision >= 0) {
        uint32_t q = uint32_t(inverseCdfPrecision);
        return q < probBits ? q : probBits;
    }
    // Auto, tuned by measurement on sm_89 (rows=2048 n=1024 alphabet=256,
    // decode Gsym/s). The driver is the per-distribution row footprint, not
    // probBits: a dense 2^probBits row is 12 B/slot, so at probBits=12 it is
    // 48 KiB and leaves L1, which cost ~60% of decode throughput once more than
    // one distribution is in play (46.4 dense vs 73.9 at q=8).
    //
    // q = log2(alphabet) puts ~1 symbol per bucket, so the resolving walk is
    // ~1 step; 8 is the measured sweet spot for every multi-distribution case
    // at probBits 10/12/13/15. A single distribution can afford a denser row,
    // so grow q toward probBits while the row stays within an L1-friendly
    // 16 KiB budget (that lands on q=10, the measured single-dist optimum).
    uint32_t lg = 0;
    while ((1u << (lg + 1)) <= numSlots && lg < probBits) {
        ++lg;
    }
    uint32_t q = lg;
    if (numDist <= 1) {
        while (q < probBits && (size_t(1u << (q + 1)) * 3 * sizeof(uint32_t)) <=
                                   kLearnedLookupRowBudget) {
            ++q;
        }
    } else if (q < kLearnedMultiDistLookupBits) {
        q = kLearnedMultiDistLookupBits;
    }
    return q < probBits ? q : probBits;
}

void learnedBuildTables(const uint32_t* freqs_dev, uint32_t numDist,
                        uint32_t maxAlphabet, uint32_t probBits, bool useBypass,
                        int inverseCdfPrecision, LearnedEncTableT* encTable_dev,
                        uint32_t* cdf_dev, uint32_t* decTable_dev,
                        cudaStream_t stream) {
    if (!isValidLearnedProbBits(int(probBits))) {
        throw std::runtime_error("dietgpu learned: probBits out of range");
    }
    const uint32_t numSlots = learnedNumSlots(maxAlphabet, useBypass);
    if (maxAlphabet == 0 || numSlots > (1u << probBits)) {
        throw std::runtime_error(
            "dietgpu learned: maxAlphabet (+1 for the bypass sentinel) must be "
            "in [1, 2^probBits]");
    }

    const uint32_t q =
        learnedLookupBits(probBits, numSlots, numDist, inverseCdfPrecision);
    const uint32_t numBuckets = 1u << q;
    const uint32_t shift = probBits - q;
    // Reserve one slot for the bypass sentinel when enabled.
    const uint32_t target = (1u << probBits) - (useBypass ? 1u : 0u);

    const size_t n = size_t(numDist) * maxAlphabet;
    std::vector<uint32_t> freqs(n);
    CUDA_VERIFY(cudaMemcpyAsync(freqs.data(), freqs_dev, n * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream));
    CUDA_VERIFY(cudaStreamSynchronize(stream));

    std::vector<LearnedEncTableT> enc(size_t(numDist) * numSlots);
    std::vector<uint32_t> cdf(size_t(numDist) * (numSlots + 1));
    std::vector<uint32_t> dec(size_t(numDist) * numBuckets * 3);
    std::vector<uint32_t> pdf(numSlots);

    for (uint32_t k = 0; k < numDist; ++k) {
        uint32_t* cdfK = cdf.data() + size_t(k) * (numSlots + 1);
        learnedQuantizeHost(freqs.data() + size_t(k) * maxAlphabet, maxAlphabet,
                            target, pdf.data(), cdfK);
        if (useBypass) {
            // The sentinel takes whatever the user distribution left over: one
            // slot normally, all of them for a degenerate all-zero row.
            uint32_t sentinelPdf = (1u << probBits) - cdfK[maxAlphabet];
            pdf[maxAlphabet] = sentinelPdf;
            cdfK[maxAlphabet + 1] = cdfK[maxAlphabet] + sentinelPdf;
        }

        for (uint32_t s = 0; s < numSlots; ++s) {
            uint32_t magic, shift_;
            learnedMagicDiv(pdf[s], magic, shift_);
            enc[size_t(k) * numSlots + s] =
                make_uint4(pdf[s], cdfK[s], magic, shift_);
        }

        // Inverse-CDF lookup: bucket b covers frequencies [b<<shift, ...).
        // Store the symbol owning the bucket's lower bound (dense: every
        // frequency).
        uint32_t* decK = dec.data() + size_t(k) * numBuckets * 3;
        uint32_t s = 0;
        for (uint32_t b = 0; b < numBuckets; ++b) {
            uint32_t freq = b << shift;
            while (s + 1 < numSlots && cdfK[s + 1] <= freq) {
                ++s;
            }
            decK[b * 3 + 0] = s;
            decK[b * 3 + 1] = pdf[s];
            decK[b * 3 + 2] = cdfK[s];
        }
    }

    CUDA_VERIFY(cudaMemcpyAsync(encTable_dev, enc.data(),
                                enc.size() * sizeof(LearnedEncTableT),
                                cudaMemcpyHostToDevice, stream));
    CUDA_VERIFY(cudaMemcpyAsync(cdf_dev, cdf.data(),
                                cdf.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
    CUDA_VERIFY(cudaMemcpyAsync(decTable_dev, dec.data(),
                                dec.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream));
}

}  // namespace dietgpu
