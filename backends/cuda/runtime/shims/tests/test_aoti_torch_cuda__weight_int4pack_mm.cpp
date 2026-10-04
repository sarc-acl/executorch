/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cuda_runtime.h>
#include <executorch/backends/aoti/slim/c10/core/DeviceType.h>
#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>
#include <executorch/backends/cuda/runtime/shims/int4mm.h>
#include <executorch/backends/cuda/runtime/shims/memory.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/platform.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <vector>

// Use explicit types to avoid ambiguity between different Tensor typedefs
using executorch::backends::cuda::aoti_torch_cuda__weight_int4pack_mm;
using executorch::backends::cuda::aoti_torch_empty_strided;
using executorch::backends::cuda::AOTITorchError;
using executorch::runtime::Error;
namespace slim_c10 = executorch::backends::aoti::slim::c10;

// Tensor type definition using SlimTensor
using Tensor = executorch::backends::aoti::slim::SlimTensor;

// Test fixture for aoti_torch_cuda__weight_int4pack_mm tests
class AOTITorchInt4MMTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Initialize ExecuTorch Platform Abstraction Layer
    et_pal_init();

    // Check if CUDA is available
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "CUDA not available, skipping CUDA tests";
    }

    // Check if GPU supports sm_80+ (required for int4mm)
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int compute_capability = prop.major * 10 + prop.minor;
    if (compute_capability < 80) {
      GTEST_SKIP() << "GPU compute capability " << compute_capability
                   << " < 80 (Ampere+), int4mm requires sm_80+";
    }
  }

  // Helper to create a BFloat16 tensor
  Tensor* create_bfloat16_tensor(const std::vector<int64_t>& sizes) {
    Tensor* tensor;

    AOTITorchError error = aoti_torch_empty_strided(
        sizes.size(),
        sizes.data(),
        nullptr, // default strides
        static_cast<int32_t>(slim_c10::ScalarType::BFloat16),
        static_cast<int32_t>(slim_c10::DeviceType::CUDA),
        0, // device index
        &tensor);

    return (error == Error::Ok) ? tensor : nullptr;
  }

  // Helper to create an Int32 tensor
  Tensor* create_int32_tensor(const std::vector<int64_t>& sizes) {
    Tensor* tensor;

    AOTITorchError error = aoti_torch_empty_strided(
        sizes.size(),
        sizes.data(),
        nullptr, // default strides
        static_cast<int32_t>(slim_c10::ScalarType::Int),
        static_cast<int32_t>(slim_c10::DeviceType::CUDA),
        0, // device index
        &tensor);

    return (error == Error::Ok) ? tensor : nullptr;
  }
};

// Test basic int4mm functionality with minimal valid inputs
TEST_F(AOTITorchInt4MMTest, BasicFunctionality) {
  // Create input tensor A: [m, k] = [2, 128] in BFloat16
  int64_t m = 2;
  int64_t k = 128;
  int64_t n = 64;
  int64_t qGroupSize = 128;

  Tensor* A = create_bfloat16_tensor({m, k});
  ASSERT_NE(A, nullptr) << "Failed to create input tensor A";

  // Create weight tensor B (int4 packed): [n/8, k/(innerKTiles*16), 32, 4] in
  // Int32 For int4mm, innerKTiles is typically 8, so k/(8*16) = 128/128 = 1
  int64_t B_innerKTiles = 8;
  int64_t B_kTiles = k / (B_innerKTiles * 16);
  Tensor* B = create_int32_tensor({n / 8, B_kTiles, 32, 4});
  ASSERT_NE(B, nullptr) << "Failed to create weight tensor B";

  // Create scale and zeros tensor: [k/qGroupSize, n, 2] in BFloat16
  // For k=128, qGroupSize=128, k/qGroupSize=1
  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  ASSERT_NE(qScaleAndZeros, nullptr)
      << "Failed to create qScaleAndZeros tensor";

  // Create output tensor: [m, n] in BFloat16
  Tensor* output = create_bfloat16_tensor({m, n});
  ASSERT_NE(output, nullptr) << "Failed to create output tensor";

  printf("Testing int4mm with shapes:\n");
  printf("  A: [%ldx%ld] BFloat16\n", m, k);
  printf("  B: [%ldx%ldx32x4] Int32\n", n / 8, B_kTiles);
  printf("  qScaleAndZeros: [%ldx%ldx2] BFloat16\n", k / qGroupSize, n);
  printf("  qGroupSize: %ld\n", qGroupSize);
  printf("  Output: [%ldx%ld] BFloat16\n", m, n);

  // Call int4mm
  AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
      A, B, qGroupSize, qScaleAndZeros, &output);

  // Check if the function succeeded
  EXPECT_EQ(error, Error::Ok) << "int4mm operation should succeed";

  // Verify output tensor properties
  EXPECT_EQ(output->dim(), 2);
  EXPECT_EQ(output->size(0), m);
  EXPECT_EQ(output->size(1), n);

  printf("int4mm test passed successfully!\n");
}

// Test with different qGroupSize values
TEST_F(AOTITorchInt4MMTest, DifferentQGroupSizes) {
  int64_t m = 4;
  int64_t k = 256;
  int64_t n = 128;
  int64_t B_innerKTiles = 8;

  // Test qGroupSize = 64
  {
    int64_t qGroupSize = 64;

    Tensor* A = create_bfloat16_tensor({m, k});
    ASSERT_NE(A, nullptr);

    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    ASSERT_NE(B, nullptr);

    Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_NE(qScaleAndZeros, nullptr);

    Tensor* output = create_bfloat16_tensor({m, n});
    ASSERT_NE(output, nullptr);

    printf("Testing int4mm with qGroupSize=64\n");

    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::Ok) << "int4mm with qGroupSize=64 should succeed";
  }

  // Test qGroupSize = 128
  {
    int64_t qGroupSize = 128;

    Tensor* A = create_bfloat16_tensor({m, k});
    ASSERT_NE(A, nullptr);

    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    ASSERT_NE(B, nullptr);

    Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_NE(qScaleAndZeros, nullptr);

    Tensor* output = create_bfloat16_tensor({m, n});
    ASSERT_NE(output, nullptr);

    printf("Testing int4mm with qGroupSize=128\n");

    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::Ok) << "int4mm with qGroupSize=128 should succeed";
  }

  // Test qGroupSize = 256
  {
    int64_t qGroupSize = 256;

    Tensor* A = create_bfloat16_tensor({m, k});
    ASSERT_NE(A, nullptr);

    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    ASSERT_NE(B, nullptr);

    Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_NE(qScaleAndZeros, nullptr);

    Tensor* output = create_bfloat16_tensor({m, n});
    ASSERT_NE(output, nullptr);

    printf("Testing int4mm with qGroupSize=256\n");

    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::Ok) << "int4mm with qGroupSize=256 should succeed";
  }
}

// Test error handling with null inputs
TEST_F(AOTITorchInt4MMTest, NullInputHandling) {
  int64_t m = 2;
  int64_t k = 128;
  int64_t n = 64;
  int64_t qGroupSize = 128;
  int64_t B_innerKTiles = 8;

  Tensor* A = create_bfloat16_tensor({m, k});
  Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  Tensor* output = create_bfloat16_tensor({m, n});

  // Test null A
  {
    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        nullptr, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null A tensor";
  }

  // Test null B
  {
    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, nullptr, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null B tensor";
  }

  // Test null qScaleAndZeros
  {
    AOTITorchError error =
        aoti_torch_cuda__weight_int4pack_mm(A, B, qGroupSize, nullptr, &output);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null qScaleAndZeros tensor";
  }

  // Test null output pointer
  {
    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, nullptr);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null output pointer";
  }
}

// Test with larger batch size
TEST_F(AOTITorchInt4MMTest, LargerBatchSize) {
  int64_t m = 16; // Batch size
  int64_t k = 256;
  int64_t n = 128;
  int64_t qGroupSize = 128;
  int64_t B_innerKTiles = 8;

  Tensor* A = create_bfloat16_tensor({m, k});
  ASSERT_NE(A, nullptr);

  Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
  ASSERT_NE(B, nullptr);

  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  ASSERT_NE(qScaleAndZeros, nullptr);

  Tensor* output = create_bfloat16_tensor({m, n});
  ASSERT_NE(output, nullptr);

  printf("Testing int4mm with larger batch: m=%ld\n", m);

  AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
      A, B, qGroupSize, qScaleAndZeros, &output);

  EXPECT_EQ(error, Error::Ok) << "int4mm with larger batch should succeed";
  EXPECT_EQ(output->size(0), m);
  EXPECT_EQ(output->size(1), n);
}

// Test with larger tensors
TEST_F(AOTITorchInt4MMTest, LargerTensors) {
  int64_t m = 8;
  int64_t k = 512;
  int64_t n = 256;
  int64_t qGroupSize = 128;
  int64_t B_innerKTiles = 8;

  Tensor* A = create_bfloat16_tensor({m, k});
  ASSERT_NE(A, nullptr);

  Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
  ASSERT_NE(B, nullptr);

  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  ASSERT_NE(qScaleAndZeros, nullptr);

  Tensor* output = create_bfloat16_tensor({m, n});
  ASSERT_NE(output, nullptr);

  printf(
      "Testing int4mm with larger tensors: [%ldx%ld] x [weight] -> [%ldx%ld]\n",
      m,
      k,
      m,
      n);

  AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
      A, B, qGroupSize, qScaleAndZeros, &output);

  EXPECT_EQ(error, Error::Ok) << "int4mm with larger tensors should succeed";
  EXPECT_EQ(output->dim(), 2);
  EXPECT_EQ(output->size(0), m);
  EXPECT_EQ(output->size(1), n);
}

// The large-M path (dequant + tiled GEMM) must agree with tinygemm, which
// handles the same rows when they are fed in chunks below the threshold.
TEST_F(AOTITorchInt4MMTest, LargeMMatchesTinygemm) {
  const int64_t m = 208; // spans two 128-row tiles, last one partial
  const int64_t chunk = 16;
  const int64_t k = 512;
  const int64_t n = 136; // spans two 128-column tiles, last one partial
  const int64_t B_innerKTiles = 8;

  for (int64_t qGroupSize : {32, 128}) {
    std::vector<uint16_t> a_host(m * k);
    std::vector<int32_t> b_host((n / 8) * (k / (B_innerKTiles * 16)) * 32 * 4);
    std::vector<uint16_t> q_host((k / qGroupSize) * n * 2);
    uint32_t state = 12345u + qGroupSize;
    auto next = [&state]() {
      state = state * 1664525u + 1013904223u;
      return state;
    };
    // bf16 bit patterns for values in [-1, 1) (a) and scale/zero in [0.5, 1)
    // via exponent 0x3F0 with random mantissa.
    for (auto& v : a_host) {
      v = 0x3F00 | (next() >> 25) | ((next() >> 31) << 15);
    }
    for (auto& v : b_host) {
      v = static_cast<int32_t>(next());
    }
    for (auto& v : q_host) {
      v = 0x3F00 | (next() >> 25);
    }

    Tensor* A = create_bfloat16_tensor({m, k});
    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    Tensor* Q = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_EQ(cudaMemcpy(A->data_ptr(), a_host.data(), a_host.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(B->data_ptr(), b_host.data(), b_host.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(Q->data_ptr(), q_host.data(), q_host.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    auto bf16 = [](uint16_t bits) {
      uint32_t u = static_cast<uint32_t>(bits) << 16;
      float f;
      memcpy(&f, &u, sizeof(f));
      return f;
    };
    auto run = [&](Tensor* a, int64_t rows) {
      Tensor* out = nullptr;
      EXPECT_EQ(aoti_torch_cuda__weight_int4pack_mm(a, B, qGroupSize, Q, &out), Error::Ok);
      std::vector<uint16_t> host(rows * n);
      EXPECT_EQ(cudaMemcpy(host.data(), out->data_ptr(), host.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      return host;
    };

    std::vector<uint16_t> large = run(A, m);
    float max_abs = 0.0f;
    float max_diff = 0.0f;
    for (int64_t row0 = 0; row0 < m; row0 += chunk) {
      Tensor* A_chunk = create_bfloat16_tensor({chunk, k});
      ASSERT_EQ(
          cudaMemcpy(A_chunk->data_ptr(), a_host.data() + row0 * k, chunk * k * 2, cudaMemcpyHostToDevice),
          cudaSuccess);
      std::vector<uint16_t> small = run(A_chunk, chunk);
      for (int64_t i = 0; i < chunk * n; ++i) {
        float ref = bf16(small[i]);
        max_abs = std::max(max_abs, std::fabs(ref));
        max_diff = std::max(max_diff, std::fabs(ref - bf16(large[row0 * n + i])));
      }
    }
    EXPECT_GT(max_abs, 1.0f);
    // Both accumulate in fp32 and round once to bf16 (8 significant bits).
    EXPECT_LT(max_diff, max_abs * 0.02f) << "qGroupSize=" << qGroupSize;
  }
}
