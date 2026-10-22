/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Large-M bf16 GEMM for the int4 linear fallback: C [m][n] = A [m][k] * W [n][k]^T,
// all row-major bf16, fp32 accumulation. Each CTA computes a 128x128 output tile
// with 8 warps (4 along m, 2 along n; 32x64 per warp) using mma.sync m16n8k16.
// 128x32 slices of A and W are staged in shared memory through a kStages-deep
// cp.async ring (one __syncthreads per K step) and read with ldmatrix.x4.
// Shared rows are 64 bytes, so the four 16-byte chunks of each row are XOR
// swizzled with (row >> 1) & 3: the 8 rows an ldmatrix phase reads then cover
// all 32 banks instead of 2 x 4-way conflicts. All shared and global addresses
// are computed once per thread; the K loop only adds the ring slot base.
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
// 3 stages x (A + W) x 8 KB = 48 KB: two CTAs still fit per SM on sm_89; four
// stages (64 KB) drop to one CTA per SM and are slower.
constexpr int kStages = 3;
// One staged slice: 128 rows x 32 bf16, row-major (swizzled), in bytes.
constexpr uint32_t kSliceBytes = kTileM * kStepK * 2;
constexpr uint32_t kSlotBytes = 2 * kSliceBytes; // A slice, then W slice
constexpr int kSmemBytes = kStages * kSlotBytes;

// Byte offset of element (r, c) in a swizzled [128][32] bf16 slice.
__device__ __forceinline__ uint32_t swizzled_offset(int r, int c) {
  return (r * kStepK + (((c >> 3) ^ ((r >> 1) & 3)) << 3) + (c & 7)) * 2;
}

__device__ __forceinline__ void cp_async_16(uint32_t smem, const void* global) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem), "l"(global));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], uint32_t smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(smem));
}

__global__ void __launch_bounds__(kThreads) gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ C,
    int m,
    int n,
    int k) {
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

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

  // Producer: each thread copies two 16-byte chunks of A and two of W per slice;
  // rows past the end are zero-filled.
  const __nv_bfloat16* src_a[2];
  const __nv_bfloat16* src_w[2];
  uint32_t chunk_offset[2];
  bool valid_a[2];
  bool valid_w[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int chunk = threadIdx.x + i * kThreads; // 512 chunks of 8 bf16
    int r = chunk >> 2;
    int c = (chunk & 3) * 8;
    chunk_offset[i] = swizzled_offset(r, c);
    valid_a[i] = m0 + r < m;
    valid_w[i] = n0 + r < n;
    src_a[i] = A + static_cast<int64_t>(valid_a[i] ? m0 + r : 0) * k + c;
    src_w[i] = W + static_cast<int64_t>(valid_w[i] ? n0 + r : 0) * k + c;
  }
  auto stage_slot = [&](int slot, int k0) {
    const uint32_t a_slice = smem_base + slot * kSlotBytes;
    unsigned char* a_generic = smem + slot * kSlotBytes;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (valid_a[i]) {
        cp_async_16(a_slice + chunk_offset[i], src_a[i] + k0);
      } else {
        *reinterpret_cast<uint4*>(a_generic + chunk_offset[i]) = make_uint4(0, 0, 0, 0);
      }
      if (valid_w[i]) {
        cp_async_16(a_slice + kSliceBytes + chunk_offset[i], src_w[i] + k0);
      } else {
        *reinterpret_cast<uint4*>(a_generic + kSliceBytes + chunk_offset[i]) = make_uint4(0, 0, 0, 0);
      }
    }
  };

  // Consumer: ldmatrix row addresses inside a slice for each k16 half (kt).
  // A (m16 x k16, x4): lanes 0-15 rows 0-15 at k 0, lanes 16-31 rows 0-15 at k 8.
  // W (two n8 x k16 tiles, x4): lanes 0-7 / 8-15 rows n 0-7 at k 0 / 8, lanes 16-31 the same for n 8-15.
  uint32_t a_frag_offset[2][2];
  uint32_t w_frag_offset[2][4];
#pragma unroll
  for (int kt = 0; kt < kStepK / 16; ++kt) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      a_frag_offset[kt][i] = swizzled_offset(wm + i * 16 + (lane & 15), kt * 16 + (lane >> 4) * 8);
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      w_frag_offset[kt][jj] =
          swizzled_offset(wn + jj * 16 + (lane & 7) + ((lane >> 4) << 3), kt * 16 + ((lane >> 3) & 1) * 8);
    }
  }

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
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < steps) {
      stage_slot(s, s * kStepK);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  }

  int read_slot = 0;
  int write_slot = kStages - 1;
  for (int step = 0; step < steps; ++step) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2));
    // Slice `step` has landed for every thread, and every warp is done with the
    // slot computed in step - 1, which is the one refilled below.
    __syncthreads();
    if (step + kStages - 1 < steps) {
      stage_slot(write_slot, (step + kStages - 1) * kStepK);
    }
    asm volatile("cp.async.commit_group;\n" ::);

    const uint32_t a_slice = smem_base + read_slot * kSlotBytes;
    const uint32_t w_slice = a_slice + kSliceBytes;
#pragma unroll
    for (int kt = 0; kt < kStepK / 16; ++kt) {
      uint32_t a[2][4];
      ldmatrix_x4(a[0], a_slice + a_frag_offset[kt][0]);
      ldmatrix_x4(a[1], a_slice + a_frag_offset[kt][1]);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        // b[0], b[1]: n-tile 2 * jj at k 0 / 8; b[2], b[3]: n-tile 2 * jj + 1.
        uint32_t b[4];
        ldmatrix_x4(b, w_slice + w_frag_offset[kt][jj]);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            float(&c)[4] = acc[i][2 * jj + t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[2 * t]), "r"(b[2 * t + 1]));
          }
        }
      }
    }
    read_slot = read_slot + 1 == kStages ? 0 : read_slot + 1;
    write_slot = write_slot + 1 == kStages ? 0 : write_slot + 1;
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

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
  static_assert(kSmemBytes <= 48 * 1024, "above the default dynamic shared memory limit");
  dim3 grid((m + kTileM - 1) / kTileM, (n + kTileN - 1) / kTileN);
  gemm_kernel<<<grid, kThreads, kSmemBytes, stream>>>(
      static_cast<const __nv_bfloat16*>(A),
      static_cast<const __nv_bfloat16*>(W),
      static_cast<__nv_bfloat16*>(C),
      m,
      n,
      k);
}

} // namespace executorch::backends::cuda::bf16_gemm
