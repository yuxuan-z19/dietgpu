/**
 * Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/* Plain C consumer of the public C API: byte and float batch round trips,
 * LZ4, learned rANS/tANS round trips with corrupt-stream validation, size
 * bounds, and argument-validation error codes. Compiled as C11 against
 * the installed header only -- no torch, no C++ -- which is exactly what an
 * external C consumer gets. Requires a GPU at run time (compile-only in
 * GPU-less CI). */

#include <cuda_runtime.h>
#include <dietgpu/dietgpu.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_OK(x)                                               \
    do {                                                         \
        cudaError_t e_ = (x);                                    \
        if (e_ != cudaSuccess) {                                 \
            fprintf(stderr, "CUDA error %s at %s:%d\n",          \
                    cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                             \
        }                                                        \
    } while (0)

#define DG_OK(x)                                                    \
    do {                                                            \
        dietgpuStatus_t s_ = (x);                                   \
        if (s_ != DIETGPU_SUCCESS) {                                \
            fprintf(stderr, "dietgpu error %s at %s:%d\n",          \
                    dietgpuGetErrorString(s_), __FILE__, __LINE__); \
            exit(1);                                                \
        }                                                           \
    } while (0)

#define DG_EXPECT(x, want)                                                  \
    do {                                                                    \
        dietgpuStatus_t s_ = (x);                                           \
        if (s_ != (want)) {                                                 \
            fprintf(stderr, "expected %s, got %s at %s:%d\n",               \
                    dietgpuGetErrorString(want), dietgpuGetErrorString(s_), \
                    __FILE__, __LINE__);                                    \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

static void test_byte_path(void) {
    const uint32_t batch = 3;
    const uint32_t sizes[3] = {10000, 4097, 0};
    uint8_t* host[3];
    void* in[3];
    void* out[3];
    uint32_t caps[3];
    uint32_t maxOut[3];

    for (uint32_t i = 0; i < batch; ++i) {
        host[i] = (uint8_t*)malloc(sizes[i] ? sizes[i] : 1);
        for (uint32_t j = 0; j < sizes[i]; ++j) {
            /* skewed bytes: mostly zero, some small values */
            host[i][j] = (j % 7 == 0) ? (uint8_t)(j % 15 + 1) : 0;
        }
        /* cudaMalloc(0) may return NULL; give the empty member a real
         * (unused) allocation so the pointer validation sees non-null. */
        CUDA_OK(cudaMalloc(&in[i], sizes[i] ? sizes[i] : 4));
        if (sizes[i]) {
            CUDA_OK(
                cudaMemcpy(in[i], host[i], sizes[i], cudaMemcpyHostToDevice));
        }
        DG_OK(dietgpuAnsCompressGetMaxOutputSize(sizes[i], 0, &maxOut[i]));
        CUDA_OK(cudaMalloc(&out[i], maxOut[i]));
        caps[i] = sizes[i] ? sizes[i] : 4;
    }

    size_t tempBytes = 0;
    DG_OK(dietgpuAnsCompressGetTempSize(batch, 10000, 0, &tempBytes));
    void* temp = NULL;
    CUDA_OK(cudaMalloc(&temp, tempBytes));

    uint32_t* compSizes_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&compSizes_dev, batch * sizeof(uint32_t)));

    DG_OK(dietgpuAnsCompressAsync((const void* const*)in, sizes, batch, 1, 0,
                                  temp, tempBytes, (void* const*)out,
                                  compSizes_dev, 0));
    CUDA_OK(cudaDeviceSynchronize());

    uint32_t compSizes[3];
    CUDA_OK(cudaMemcpy(compSizes, compSizes_dev, sizeof(compSizes),
                       cudaMemcpyDeviceToHost));

    /* Decompress into fresh buffers and compare byte-for-byte. */
    void* dec[3];
    uint8_t* success_dev = NULL;
    uint32_t* decSizes_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&success_dev, batch));
    CUDA_OK(cudaMalloc((void**)&decSizes_dev, batch * sizeof(uint32_t)));
    for (uint32_t i = 0; i < batch; ++i) {
        CUDA_OK(cudaMalloc(&dec[i], caps[i]));
    }
    size_t dtempBytes = 0;
    DG_OK(dietgpuAnsDecompressGetTempSize(batch, &dtempBytes));
    void* dtemp = NULL;
    CUDA_OK(cudaMalloc(&dtemp, dtempBytes));

    DG_OK(dietgpuAnsDecompressAsync((const void* const*)out, batch, 1, dtemp,
                                    dtempBytes, (void* const*)dec, caps,
                                    success_dev, decSizes_dev, 0));
    CUDA_OK(cudaDeviceSynchronize());

    uint8_t success[3];
    uint32_t decSizes[3];
    CUDA_OK(cudaMemcpy(success, success_dev, sizeof(success),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(decSizes, decSizes_dev, sizeof(decSizes),
                       cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < batch; ++i) {
        if (!success[i] || decSizes[i] != sizes[i]) {
            fprintf(stderr, "byte member %u: success=%u size=%u want=%u\n", i,
                    success[i], decSizes[i], sizes[i]);
            exit(1);
        }
        if (sizes[i]) {
            uint8_t* back = (uint8_t*)malloc(sizes[i]);
            CUDA_OK(cudaMemcpy(back, dec[i], sizes[i], cudaMemcpyDeviceToHost));
            if (memcmp(back, host[i], sizes[i]) != 0) {
                fprintf(stderr, "byte member %u: payload mismatch\n", i);
                exit(1);
            }
            free(back);
        }
        /* compression must not exceed the advertised bound */
        if (compSizes[i] > maxOut[i]) {
            fprintf(stderr, "byte member %u: bound violated\n", i);
            exit(1);
        }
    }

    for (uint32_t i = 0; i < batch; ++i) {
        free(host[i]);
        CUDA_OK(cudaFree(in[i]));
        CUDA_OK(cudaFree(out[i]));
        CUDA_OK(cudaFree(dec[i]));
    }
    CUDA_OK(cudaFree(temp));
    CUDA_OK(cudaFree(dtemp));
    CUDA_OK(cudaFree(compSizes_dev));
    CUDA_OK(cudaFree(success_dev));
    CUDA_OK(cudaFree(decSizes_dev));
    printf("byte path: OK (sizes %u/%u/%u)\n", compSizes[0], compSizes[1],
           compSizes[2]);
}

static void test_float_path(void) {
    const uint32_t words = 5000;
    uint16_t* host = (uint16_t*)malloc(words * sizeof(uint16_t));
    for (uint32_t i = 0; i < words; ++i) {
        /* fp16 bit patterns with a small exponent alphabet */
        host[i] = (uint16_t)(0x3800 | (i % 64));
    }
    void* in = NULL;
    void* out = NULL;
    void* dec = NULL;
    CUDA_OK(cudaMalloc(&in, words * sizeof(uint16_t)));
    CUDA_OK(
        cudaMemcpy(in, host, words * sizeof(uint16_t), cudaMemcpyHostToDevice));
    uint32_t maxOut = 0;
    DG_OK(
        dietgpuFloatCompressGetMaxOutputSize(DIETGPU_FLOAT16, words, &maxOut));
    CUDA_OK(cudaMalloc(&out, maxOut));
    CUDA_OK(cudaMalloc(&dec, words * sizeof(uint16_t)));

    size_t tempBytes = 0;
    DG_OK(
        dietgpuFloatCompressGetTempSize(1, words, DIETGPU_FLOAT16, &tempBytes));
    void* temp = NULL;
    CUDA_OK(cudaMalloc(&temp, tempBytes));
    uint32_t* compSize_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&compSize_dev, sizeof(uint32_t)));

    const void* ins[1] = {in};
    void* outs[1] = {out};
    const uint32_t inWords[1] = {words};
    DG_OK(dietgpuFloatCompressAsync((const void* const*)ins, inWords, 1,
                                    DIETGPU_FLOAT16, 1, temp, tempBytes,
                                    (void* const*)outs, compSize_dev, 0));
    CUDA_OK(cudaDeviceSynchronize());

    void* decs[1] = {dec};
    const uint32_t capWords[1] = {words};
    uint8_t* success_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&success_dev, 1));
    DG_OK(dietgpuFloatDecompressAsync(
        (const void* const*)outs, 1, DIETGPU_FLOAT16, 1, temp, tempBytes,
        (void* const*)decs, capWords, success_dev, NULL, 0));
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t success = 0;
    CUDA_OK(cudaMemcpy(&success, success_dev, 1, cudaMemcpyDeviceToHost));
    uint16_t* back = (uint16_t*)malloc(words * sizeof(uint16_t));
    CUDA_OK(cudaMemcpy(back, dec, words * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost));
    if (!success || memcmp(back, host, words * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "float round trip mismatch\n");
        exit(1);
    }
    uint32_t compSize = 0;
    CUDA_OK(cudaMemcpy(&compSize, compSize_dev, sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));
    if (compSize > maxOut) {
        fprintf(stderr, "float bound violated\n");
        exit(1);
    }
    free(host);
    free(back);
    CUDA_OK(cudaFree(in));
    CUDA_OK(cudaFree(out));
    CUDA_OK(cudaFree(dec));
    CUDA_OK(cudaFree(temp));
    CUDA_OK(cudaFree(compSize_dev));
    CUDA_OK(cudaFree(success_dev));
    printf("float path: OK (%u words -> %u bytes)\n", words, compSize);
}

static void test_validation(void) {
    uint32_t v = 0;
    size_t t = 0;
    /* over-cap member */
    uint32_t cap = 0;
    DG_OK(dietgpuAnsGetMaxUncompressedSize(0, &cap));
    DG_EXPECT(dietgpuAnsCompressGetMaxOutputSize(cap + 1, 0, &v),
              DIETGPU_ERROR_INVALID_VALUE);
    /* bad block size */
    DG_EXPECT(dietgpuAnsCompressGetMaxOutputSize(100, 1234, &v),
              DIETGPU_ERROR_INVALID_VALUE);
    /* null out params / empty batch */
    DG_EXPECT(dietgpuAnsCompressGetMaxOutputSize(100, 0, NULL),
              DIETGPU_ERROR_INVALID_VALUE);
    DG_EXPECT(dietgpuAnsCompressGetTempSize(0, 100, 0, &t),
              DIETGPU_ERROR_INVALID_VALUE);
    DG_EXPECT(
        dietgpuAnsCompressAsync(NULL, NULL, 0, 0, 0, NULL, 0, NULL, NULL, 0),
        DIETGPU_ERROR_INVALID_VALUE);
    DG_EXPECT(
        dietgpuFloatCompressGetMaxOutputSize((dietgpuFloatType_t)9, 100, &v),
        DIETGPU_ERROR_INVALID_VALUE);
    printf("validation: OK\n");
}

static void test_lz4_path(void) {
    const uint32_t n = 100000;
    uint8_t* host = (uint8_t*)malloc(n);
    const char* phrase = "the quick brown fox jumps over the lazy dog. ";
    size_t pl = strlen(phrase);
    for (uint32_t i = 0; i < n; ++i) host[i] = (uint8_t)phrase[i % pl];
    void* in = NULL;
    void* out = NULL;
    void* dec = NULL;
    CUDA_OK(cudaMalloc(&in, n));
    CUDA_OK(cudaMemcpy(in, host, n, cudaMemcpyHostToDevice));
    uint64_t maxOut = 0;
    DG_OK(dietgpuLz4CompressGetMaxOutputSize(n, 0, &maxOut));
    CUDA_OK(cudaMalloc(&out, maxOut));
    CUDA_OK(cudaMalloc(&dec, n));
    size_t tempBytes = 0;
    DG_OK(dietgpuLz4CompressGetTempSize(1, n, 0, &tempBytes));
    void* temp = NULL;
    CUDA_OK(cudaMalloc(&temp, tempBytes));
    uint64_t* compSize_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&compSize_dev, sizeof(uint64_t)));
    const void* ins[1] = {in};
    void* outs[1] = {out};
    const uint64_t sizes[1] = {n};
    DG_OK(dietgpuLz4CompressAsync((const void* const*)ins, sizes, 1, 0, temp,
                                  tempBytes, (void* const*)outs, compSize_dev,
                                  0));
    CUDA_OK(cudaDeviceSynchronize());
    uint64_t compSize = 0;
    CUDA_OK(cudaMemcpy(&compSize, compSize_dev, sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
    if (compSize >= n / 4) {
        fprintf(stderr, "lz4: repetitive data did not shrink\n");
        exit(1);
    }
    void* decs[1] = {dec};
    const uint64_t caps[1] = {n};
    const uint64_t archSizes[1] = {compSize};
    uint8_t* success_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&success_dev, 1));
    DG_OK(dietgpuLz4DecompressAsync((const void* const*)outs, archSizes, 1,
                                    temp, tempBytes, (void* const*)decs, caps,
                                    success_dev, NULL, 0));
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t success = 0;
    CUDA_OK(cudaMemcpy(&success, success_dev, 1, cudaMemcpyDeviceToHost));
    uint8_t* back = (uint8_t*)malloc(n);
    CUDA_OK(cudaMemcpy(back, dec, n, cudaMemcpyDeviceToHost));
    if (!success || memcmp(back, host, n) != 0) {
        fprintf(stderr, "lz4 round trip mismatch\n");
        exit(1);
    }
    free(host);
    free(back);
    CUDA_OK(cudaFree(in));
    CUDA_OK(cudaFree(out));
    CUDA_OK(cudaFree(dec));
    CUDA_OK(cudaFree(temp));
    CUDA_OK(cudaFree(compSize_dev));
    CUDA_OK(cudaFree(success_dev));
    printf("lz4 path: OK (%u -> %llu bytes)\n", n,
           (unsigned long long)compSize);
}

static void test_learned_path(void) {
    const uint32_t K = 4, S = 64, B = 8, N = 256;
    const uint32_t nSym = B * N;
    uint32_t* freqs = (uint32_t*)malloc(K * S * sizeof(uint32_t));
    int32_t* syms = (int32_t*)malloc(nSym * sizeof(int32_t));
    int32_t* idx = (int32_t*)malloc(nSym * sizeof(int32_t));
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t s = 0; s < S; ++s) {
            freqs[k * S + s] = 1 + ((k * 31 + s * 17) % 997);
        }
    }
    for (uint32_t i = 0; i < nSym; ++i) {
        syms[i] = (int32_t)(i % S);
        idx[i] = (int32_t)((i / S) % K);
    }
    uint32_t *freqs_dev = NULL, *offsets_dev = NULL;
    int32_t *syms_dev = NULL, *idx_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&freqs_dev, K * S * sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(freqs_dev, freqs, K * S * sizeof(uint32_t),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc((void**)&offsets_dev, K * sizeof(int32_t)));
    CUDA_OK(cudaMemset(offsets_dev, 0, K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc((void**)&syms_dev, nSym * sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(syms_dev, syms, nSym * sizeof(int32_t),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc((void**)&idx_dev, nSym * sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(idx_dev, idx, nSym * sizeof(int32_t),
                       cudaMemcpyHostToDevice));

    /* ---- rANS ---- */
    const uint32_t pb = 12;
    size_t encB = 0, cdfB = 0, decB = 0;
    uint32_t q = 0;
    DG_OK(
        dietgpuLearnedGetTableSizes(K, S, pb, 0, -1, &encB, &cdfB, &decB, &q));
    void *enc_dev = NULL, *cdf_dev = NULL, *dec_dev = NULL;
    CUDA_OK(cudaMalloc(&enc_dev, encB));
    CUDA_OK(cudaMalloc(&cdf_dev, cdfB));
    CUDA_OK(cudaMalloc(&dec_dev, decB));
    DG_OK(dietgpuLearnedBuildTables(freqs_dev, K, S, pb, 0, -1, enc_dev,
                                    cdf_dev, dec_dev, 0));
    uint32_t strideW = 0;
    DG_OK(dietgpuLearnedRansRowStride(N, 0, 32, &strideW));
    uint16_t* words_dev = NULL;
    uint32_t *states_dev = NULL, *numWords_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&words_dev, B * strideW * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc((void**)&states_dev, B * 32 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc((void**)&numWords_dev, B * sizeof(uint32_t)));
    DG_OK(dietgpuLearnedEncodeAsync(syms_dev, idx_dev, offsets_dev, B, N, K, pb,
                                    S, 0, 32, enc_dev, words_dev, states_dev,
                                    numWords_dev, strideW, 0));
    int32_t* out_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&out_dev, nSym * sizeof(int32_t)));
    DG_OK(dietgpuLearnedDecodeAsync(words_dev, states_dev, numWords_dev,
                                    strideW, idx_dev, offsets_dev, B, N, K, pb,
                                    S, 0, 32, cdf_dev, dec_dev, q, out_dev, 0));
    CUDA_OK(cudaDeviceSynchronize());
    int32_t* back = (int32_t*)malloc(nSym * sizeof(int32_t));
    CUDA_OK(cudaMemcpy(back, out_dev, nSym * sizeof(int32_t),
                       cudaMemcpyDeviceToHost));
    if (memcmp(back, syms, nSym * sizeof(int32_t)) != 0) {
        fprintf(stderr, "learned rANS round trip mismatch\n");
        exit(1);
    }
    CUDA_OK(cudaFree(enc_dev));
    CUDA_OK(cudaFree(cdf_dev));
    CUDA_OK(cudaFree(dec_dev));
    CUDA_OK(cudaFree(words_dev));
    CUDA_OK(cudaFree(states_dev));
    CUDA_OK(cudaFree(numWords_dev));

    /* ---- tANS (G=1, validate on) ---- */
    const uint32_t tpb = 10;
    size_t stB = 0, ttB = 0, dtB = 0, pdfB = 0;
    DG_OK(
        dietgpuLearnedTansGetTableSizes(K, S, tpb, 0, &stB, &ttB, &dtB, &pdfB));
    uint32_t *st_dev = NULL, *dt_dev = NULL, *pdf_dev = NULL;
    int32_t* tt_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&st_dev, stB));
    CUDA_OK(cudaMalloc((void**)&tt_dev, ttB));
    CUDA_OK(cudaMalloc((void**)&dt_dev, dtB));
    CUDA_OK(cudaMalloc((void**)&pdf_dev, pdfB));
    DG_OK(dietgpuLearnedTansBuildTables(freqs_dev, K, S, tpb, 0, st_dev, tt_dev,
                                        dt_dev, pdf_dev, 0));
    uint32_t strideB = 0;
    DG_OK(dietgpuLearnedTansRowStride(N, tpb, 0, 32, 1, &strideB));
    uint8_t* tw_dev = NULL;
    uint32_t* nb_dev = NULL;
    CUDA_OK(cudaMalloc((void**)&tw_dev, B * strideB));
    CUDA_OK(cudaMalloc((void**)&nb_dev, B * sizeof(uint32_t)));
    DG_OK(dietgpuLearnedTansEncodeAsync(syms_dev, idx_dev, offsets_dev, B, N, K,
                                        tpb, S, 0, 32, 16, 1, st_dev, tt_dev,
                                        pdf_dev, tw_dev, nb_dev, strideB, 0));
    DG_OK(dietgpuLearnedTansDecodeAsync(tw_dev, nb_dev, strideB, idx_dev,
                                        offsets_dev, B, N, K, tpb, S, 0, 32, 16,
                                        1, dt_dev, out_dev, 1, 0));
    CUDA_OK(cudaMemcpy(back, out_dev, nSym * sizeof(int32_t),
                       cudaMemcpyDeviceToHost));
    if (memcmp(back, syms, nSym * sizeof(int32_t)) != 0) {
        fprintf(stderr, "learned tANS round trip mismatch\n");
        exit(1);
    }
    /* A zeroed lane bit-count is a structural corruption: validate must
     * report it as an error code, not crash. */
    CUDA_OK(cudaMemset(nb_dev, 0, sizeof(uint32_t)));
    DG_EXPECT(dietgpuLearnedTansDecodeAsync(tw_dev, nb_dev, strideB, idx_dev,
                                            offsets_dev, B, N, K, tpb, S, 0, 32,
                                            16, 1, dt_dev, out_dev, 1, 0),
              DIETGPU_ERROR_CORRUPT_STREAM);
    CUDA_OK(cudaFree(st_dev));
    CUDA_OK(cudaFree(tt_dev));
    CUDA_OK(cudaFree(dt_dev));
    CUDA_OK(cudaFree(pdf_dev));
    CUDA_OK(cudaFree(tw_dev));
    CUDA_OK(cudaFree(nb_dev));
    CUDA_OK(cudaFree(out_dev));

    /* argument validation */
    DG_EXPECT(
        dietgpuLearnedGetTableSizes(K, S, 6, 0, -1, &encB, &cdfB, &decB, &q),
        DIETGPU_ERROR_INVALID_VALUE);
    DG_EXPECT(dietgpuLearnedTansRowStride(N, tpb, 0, 32, 3, &strideB),
              DIETGPU_ERROR_INVALID_VALUE);

    free(freqs);
    free(syms);
    free(idx);
    free(back);
    CUDA_OK(cudaFree(freqs_dev));
    CUDA_OK(cudaFree(offsets_dev));
    CUDA_OK(cudaFree(syms_dev));
    CUDA_OK(cudaFree(idx_dev));
    printf("learned path: OK (rANS q=%u, tANS corrupt-stream detected)\n", q);
}

int main(void) {
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount == 0) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }
    test_byte_path();
    test_float_path();
    test_validation();
    test_lz4_path();
    test_learned_path();
    printf("capi_test: PASS\n");
    return 0;
}