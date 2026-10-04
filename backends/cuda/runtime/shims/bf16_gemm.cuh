/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Large-M bf16 GEMM for the int4 linear fallback: C [m][n] = A [m][k] * W [n][k]^T,
// all row-major bf16, fp32 accumulation. Each CTA computes a 128x128 output tile
// with 8 warps (4 along m, 2 along n; 32x64 per warp) using mma.sync m16n8k16,
// staging 128x32 slices of A and W in shared memory with double-buffered cp.async.
// Requires k % 32 == 0; m and n are arbitrary (tiles are zero-padded).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace executorch::backends::cuda::bf16_gemm {

constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kStepK = 32;
constexpr int kThreads = 256;
// One staged slice: 128 rows x 32 bf16, row-major.
constexpr int kSliceElems = kTileM * kStepK;

__device__ __forceinline__ void cp_async_16(void* smem, const void* global) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(addr), "l"(global));
}

// Stage rows [row0, row0 + 128) x cols [k0, k0 + 32) of a row-major [rows][k]
// matrix. Each thread copies two 16-byte chunks; rows past the end are zeroed.
__device__ __forceinline__ void stage_slice(
    __nv_bfloat16* smem,
    const __nv_bfloat16* src,
    int rows,
    int k,
    int row0,
    int k0) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int chunk = threadIdx.x + i * kThreads; // 512 chunks of 8 bf16
    int r = chunk >> 2;
    int c = (chunk & 3) * 8;
    __nv_bfloat16* dst = smem + r * kStepK + c;
    if (row0 + r < rows) {
      cp_async_16(dst, src + static_cast<int64_t>(row0 + r) * k + k0 + c);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
  }
}

__global__ void __launch_bounds__(kThreads) gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ C,
    int m,
    int n,
    int k) {
  __shared__ __align__(16) __nv_bfloat16 sA[2][kSliceElems];
  __shared__ __align__(16) __nv_bfloat16 sW[2][kSliceElems];

  // x walks m so that consecutive CTAs share a W tile: W is often larger than L2, A is not.
  const int m0 = blockIdx.x * kTileM;
  const int n0 = blockIdx.y * kTileN;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int group = lane >> 2;
  const int tid = lane & 3;
  // Warp sub-tile: 32 rows of m, 64 columns of n.
  const int wm = (warp & 3) * 32;
  const int wn = (warp >> 2) * 64;

  float acc[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[i][j][r] = 0.0f;
      }
    }
  }

  const int steps = k / kStepK;
  stage_slice(sA[0], A, m, k, m0, 0);
  stage_slice(sW[0], W, n, k, n0, 0);
  asm volatile("cp.async.commit_group;\n" ::);

  for (int step = 0; step < steps; ++step) {
    const int cur = step & 1;
    if (step + 1 < steps) {
      stage_slice(sA[cur ^ 1], A, m, k, m0, (step + 1) * kStepK);
      stage_slice(sW[cur ^ 1], W, n, k, n0, (step + 1) * kStepK);
      asm volatile("cp.async.commit_group;\n" ::);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

#pragma unroll
    for (int kt = 0; kt < kStepK / 16; ++kt) {
      // A fragments (m16 x k16) for the two m-tiles of this warp.
      uint32_t a[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const __nv_bfloat16* base = sA[cur] + (wm + i * 16 + group) * kStepK + kt * 16 + tid * 2;
        a[i][0] = *reinterpret_cast<const uint32_t*>(base);
        a[i][1] = *reinterpret_cast<const uint32_t*>(base + 8 * kStepK);
        a[i][2] = *reinterpret_cast<const uint32_t*>(base + 8);
        a[i][3] = *reinterpret_cast<const uint32_t*>(base + 8 * kStepK + 8);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        // B fragment (k16 x n8): column n = group, rows k = tid * 2 (+8).
        const __nv_bfloat16* base = sW[cur] + (wn + j * 8 + group) * kStepK + kt * 16 + tid * 2;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(base);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(base + 8);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
              : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  // C fragment: acc[0..1] -> row group, cols tid * 2 (+1); acc[2..3] -> row group + 8.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = n0 + wn + j * 8 + tid * 2;
      if (col >= n) {
        continue;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int row = m0 + wm + i * 16 + group + h * 8;
        if (row < m) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[i][j][h * 2], acc[i][j][h * 2 + 1]);
          __nv_bfloat16* out = C + static_cast<int64_t>(row) * n + col;
          if (col + 1 < n) {
            *reinterpret_cast<__nv_bfloat162*>(out) = v;
          } else {
            *out = v.x;
          }
        }
      }
    }
  }
}

inline void launch(
    const void* A,
    const void* W,
    void* C,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
  dim3 grid((m + kTileM - 1) / kTileM, (n + kTileN - 1) / kTileN);
  gemm_kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(A),
      static_cast<const __nv_bfloat16*>(W),
      static_cast<__nv_bfloat16*>(C),
      m,
      n,
      k);
}

} // namespace executorch::backends::cuda::bf16_gemm
