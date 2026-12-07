/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// SARC selection rows for AMD GPUs. First matching row wins, so list the most
// specific device first. Status kVerified requires sarc/tools/verify.sh
// evidence on that device (see sarc/README.md).

#include <executorch/backends/vulkan/runtime/graph/ops/impl/sarc/Select.h>

namespace vkcompute {
namespace sarc {
namespace {

// The shipped RDNA coopmat variants were built and validated for wave64
// adapters that support cooperative matrix; they force subgroup 32 per
// pipeline (SUBGROUP_SIZE in the yaml).
bool amd_wave64(const DeviceInfo& d) {
  return d.is_amd && d.subgroup_size == 64;
}

// t128x128k32g42s32 with fp32 accumulate and the drain staged in Ash.
constexpr TileDims k780mDims = {128, 128, 32, 4, 2, 32, 16, true};

const Row kAmdRows[] = {
    // Radeon 780M (gfx1103, RADV, Mesa 25.2.7). Verified on release 1.5
    // (openspec/changes/sarc-1.5-bootstrap/results/780m): 2048-token prefill
    // 1B/3B/8B 1916/683/352 tok/s vs stock 1.5 1205/421/194; kernel times
    // within -1.6..-0.2 % of the 1.4 study; next token == tiled; pdiff pass.
    // Release 1.6 (Mesa 26.1.1), verify.sh: microbench correctness and pdiff
    // pass; 1B next token == tiled (prompts of 1972 and 1792 tokens, the latter
    // aligned); 1B decode only. The microbench linear comparison is invalid
    // (rc 1: its tiled case dispatched coopmat). The 8B tiled baseline aborted
    // on a GPU ring timeout. Prefill 1B/3B/8B 2667/1086/486 tok/s vs tiled
    // 825/297/120; the 8B tiled rate is from a separate rerun with
    // ET_VK_EXECUTE_NODE_THRESHOLD=16.
    // Not verified: in the e2e check on an unaligned 8B prompt (1972 tokens),
    // where this path falls back to linear_q4gsw_tiled, the GPU ring timed out
    // (2 s amdgpu lockup timeout) and was reset, and the next token was wrong.
    {"780m",
     amd_wave64,
     Op::kQ4gswLinear,
     "sarc_linear_q4gsw_coopmat_t128x128k32g42s32f32c",
     k780mDims,
     kTex3dTex2d | kBufTex2d | kBufBuf,
     /*shape_ok=*/nullptr,
     Status::kUnverified},
    // Radeon 780M 8da4w: zpg (4h4w activations), full A map. Verified on
    // release 1.5 (sarc-1.5-8da4w-port): kernels 0.992x of the 1.4 study;
    // with the SDPA rows, prefill 1B/3B/8B 2544/1048/487 tok/s (1.4:
    // 2538/1055/486).
    // Release 1.6 (Mesa 26.1.1), verify.sh: microbench correctness and pdiff
    // (nonzero zp) pass; 1B next token == tiled (prompts of 1972 and 1792
    // tokens, the latter aligned); 1B decode only. The microbench linear
    // comparison is invalid (rc 1: its tiled case dispatched coopmat). Prefill
    // 1B/3B/8B 2727/1114/496 tok/s vs tiled 2286/899/395.
    // Next-token id == tiled on 1B/3B/8B real text in all 9 items, aligned
    // (1792 tokens, row dispatched) and unaligned (1972, 1501; runtime
    // fallback); the top-1 logit value is equal only on the 6 unaligned items.
    // Not verified: after the aligned 1B prefill, greedy decode differs from
    // tiled at decode step 4 (the fifth emitted token), and the near-tie stage
    // rejects it: the fp32 reference's top-two margin is 0.6065 and default's
    // token 7943 is outside its recorded top ten.
    {"780m",
     amd_wave64,
     Op::kDq8caLinear,
     "sarc_linear_dq8ca_coopmat_zpg_t128x64k32g42s32",
     {128, 64, 32, 4, 2, 32, 16, false},
     kTex3dTex2d | kBufTex2d,
     nullptr,
     Status::kUnverified},

    // Samsung Xclipse (M51): 4w on the 1.4 tile with fp32 accumulate and, for
    // texture3d, the one-pass full-tile drain from a shared LDS pool (required
    // on this device; root cause not determined).
    // 8da4w: the 1.4 default.
    // Owned by the M51 agent, not verified on release 1.5.
    {"xclipse",
     amd_wave64,
     Op::kQ4gswLinear,
     "sarc_linear_q4gsw_coopmat_t128x128k16g22s32f32xp",
     {128, 128, 16, 2, 2, 32, 16, false, /*csh_full=*/true, /*csh_pool=*/true},
     kTex3dTex2d | kBufTex2d | kBufBuf,
     nullptr,
     Status::kUnverified},
    {"xclipse",
     amd_wave64,
     Op::kDq8caLinear,
     "sarc_linear_dq8ca_coopmat_zpgtr_t128x64k32g42s32",
     {128, 64, 32, 4, 2, 32, 16, false},
     kTex3dTex2d | kBufTex2d,
     nullptr,
     Status::kUnverified,
     /*rowmajor_a=*/true},

    // Radeon 780M: SDPA prefill coopmat (QK^T, attn*V; the softmax truncation comes
    // with them). Verified on release 1.5 (sarc-1.5-sdpa-port): SDPA correctness
    // 4/4 (0 mismatches); prefill back to the 1.4 level, 1B 4w 2695 vs 2702.
    // Release 1.6 (Mesa 26.1.1): SDPA correctness 4/4 (0 mismatches) in 3 repeats,
    // but not verified: an active QK row also selects the SARC softmax at every
    // prompt length, and on 8B prompts whose length is not a multiple of 128
    // (upstream QK^T/attn*V, SARC softmax) the next token differs from upstream
    // attention and the near-tie stage rejects the flips (1972 tokens, 4w and
    // 8da4w; 1501 tokens, 8da4w, where upstream gives the reference token).
    {"780m",
     amd_wave64,
     Op::kSdpaQk,
     "sarc_sdpa_qk_coopmat_t128x64k32g22s64",
     {128, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    {"780m",
     amd_wave64,
     Op::kSdpaAv,
     "sarc_sdpa_av_coopmat_t64x64k32g22s64",
     {64, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    // Samsung Xclipse (M51): SDPA prefill coopmat (QK^T, attn*V; the softmax truncation comes
    // with them). 1.4 SARC branches; on the 780M it recovers ~307 ms of the
    // 1B 2048-token prefill (.artifacts/sarc-1.5/sdpa-gap/REPORT.md).
    {"xclipse",
     amd_wave64,
     Op::kSdpaQk,
     "sarc_sdpa_qk_coopmat_t128x64k32g22s64",
     {128, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    {"xclipse",
     amd_wave64,
     Op::kSdpaAv,
     "sarc_sdpa_av_coopmat_t64x64k32g22s64",
     {64, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    // RX 7900 XTX (gfx1100, AMDVLK 2025.Q2.1), not yet verified on release 1.5
    // (openspec/changes/sarc-1.5-7900xtx-4w). 4w: fp32 accumulate (the fp16-accumulate tile
    // fails the 8B production diff here), column-major B staging, texture3d IO only.
    {"7900 xtx",
     amd_wave64,
     Op::kQ4gswLinear,
     "sarc_linear_q4gsw_coopmat_t256x128k32g24s32f32cbt",
     {256, 128, 32, 2, 4, 32, 16, true},
     kTex3dTex2d,
     nullptr,
     Status::kUnverified},
    // The 780M SDPA prefill kernels and 8da4w zpg kernel. QK^T's shared memory (Ash + Bsh +
    // Csh, 30.5 KB) fits this card's 32 KB limit.
    {"7900 xtx",
     amd_wave64,
     Op::kSdpaQk,
     "sarc_sdpa_qk_coopmat_t128x64k32g22s64",
     {128, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    {"7900 xtx",
     amd_wave64,
     Op::kSdpaAv,
     "sarc_sdpa_av_coopmat_t64x64k32g22s64",
     {64, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    {"7900 xtx",
     amd_wave64,
     Op::kDq8caLinear,
     "sarc_linear_dq8ca_coopmat_zpg_t128x64k32g42s32",
     {128, 64, 32, 4, 2, 32, 16, false},
     kTex3dTex2d | kBufTex2d,
     nullptr,
     Status::kUnverified},
    // RX 7600 (gfx1102, Navi33, RADV Mesa 26.2.3 -- the first RADV with
    // VK_KHR_cooperative_matrix here; Mesa 23.2 has none), not yet verified on
    // release 1.5. 4w: the 7900 XTX tile won the 2026-09-28 sweep on this card
    // (fp32 accumulate: RADV's fp16-accumulate WMMA is the slower roof here).
    {"rx 7600",
     amd_wave64,
     Op::kQ4gswLinear,
     "sarc_linear_q4gsw_coopmat_t256x128k32g24s32f32cbt",
     {256, 128, 32, 2, 4, 32, 16, true},
     kTex3dTex2d,
     nullptr,
     Status::kUnverified},
    // The 780M SDPA prefill kernels and 8da4w zpg kernel.
    {"rx 7600",
     amd_wave64,
     Op::kSdpaQk,
     "sarc_sdpa_qk_coopmat_t128x64k32g22s64",
     {128, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    {"rx 7600",
     amd_wave64,
     Op::kSdpaAv,
     "sarc_sdpa_av_coopmat_t64x64k32g22s64",
     {64, 64, 32, 2, 2, 64, 16, false},
     kBufBuf,
     nullptr,
     Status::kUnverified},
    {"rx 7600",
     amd_wave64,
     Op::kDq8caLinear,
     "sarc_linear_dq8ca_coopmat_zpg_t128x64k32g42s32",
     {128, 64, 32, 4, 2, 32, 16, false},
     kTex3dTex2d | kBufTex2d,
     nullptr,
     Status::kUnverified},
};

struct Registrar {
  Registrar() {
    register_rows(kAmdRows, sizeof(kAmdRows) / sizeof(kAmdRows[0]));
  }
} registrar;

} // namespace
} // namespace sarc
} // namespace vkcompute
