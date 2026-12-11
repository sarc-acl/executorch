#!/usr/bin/env python3
"""prof_apply.py TREE dump|prof: applies the measurement-only changes to a source copy of the worktree (never to the
worktree). dump: the benchmark writes each validated output to ET_VK_DUMP_OUTPUT_DIR and, with ET_VK_PROF_WARM=N, runs
the validation graph N extra times first. prof: also times the phases of conv2d_pw_coopmat with VK_KHR_shader_clock.
Every subgroup of a work group writes, at the tile's rows from slice * (NUM_SUBGROUPS * (1 + rows per record)):
(profnr, split-K: slice s at rows s * NUM_SUBGROUPS, in the tile only, plus a marker in its scratch partial at those
texels, so the merge keeps them and merges every other texel) row sg, texels 0..2 = cycles / 32 of [setup, barrier, fetch, mma] [store, drain, total, K steps (not scaled)]
[loop control and timing, recorded steps, 0, 0], then the device clock (low 30 bits, three 10-bit parts) at the wave's
start and end of the kernel; rows NUM_SUBGROUPS + sg * rows per record = two texels per recorded K
step, [release clock >> 10, release clock & 1023, barrier / 8, fetch / 8] [mma / 8, store / 8, 0, 1]. Up to PROF_W steps
are recorded, in shared memory, from the third loop iteration when the loop is long enough."""
import sys
T, MODE = sys.argv[1:3]
F = f"{T}/backends/vulkan/test/ops/benchmark_v2/framework"
G = f"{T}/backends/vulkan/runtime/graph/ops/glsl/convolution/conv2d"

def edit(path, pairs):
    s = open(path).read()
    for a, b in pairs:
        # SG_DRAIN (_sd) closes the drain-pass branch after the DRAIN_PASSES check.
        e = 'must be 1 to 4"\n#endif\n'
        if s.count(a) != 1 and e + "}" in a and s.count(a.replace(e + "}", e + "#endif\n}")) == 1:
            a, b = a.replace(e + "}", e + "#endif\n}"), b.replace(e, e + "#endif\n", 1)
        if s.count(a) != 1:
            sys.exit(f"{path}: {s.count(a)} matches for {a[:60]!r}")
        s = s.replace(a, b)
    open(path, "w").write(s)

edit(f"{F}/Reference.cpp", [("#include <cstdio>\n", "#include <cstdio>\n#include <cstdlib>\n"),
    ('      output["digest"] = std::string(hex);\n    }\n', '''      output["digest"] = std::string(hex);
    }
    if (const char* dump_dir = std::getenv("ET_VK_DUMP_OUTPUT_DIR")) {
      static int dump_index = 0;
      const std::string path = std::string(dump_dir) + "/out_" +
          std::to_string(dump_index++) + "_" + item.first + ".f32";
      if (FILE* f = std::fopen(path.c_str(), "wb")) {
        for (const double v : computed->second) {
          const float x = static_cast<float>(v);
          std::fwrite(&x, sizeof(x), 1, f);
        }
        std::fclose(f);
      }
    }
''')])
edit(f"{F}/OperatorBenchmark.cpp", [('''    copy_validation_inputs(spec, graph, tensors, host_data);
    graph.execute();
    Report result =
        operator_report(''', '''    copy_validation_inputs(spec, graph, tensors, host_data);
    if (const char* warm = std::getenv("ET_VK_PROF_WARM")) {
      for (int i = 0, n = std::atoi(warm); i < n; ++i) {
        graph.execute();
      }
    }
    graph.execute();
    Report result =
        operator_report(''')])
s = open(f"{F}/OperatorBenchmark.cpp").read()
if "#include <cstdlib>" not in s:
    i = s.index("#include <"); open(f"{F}/OperatorBenchmark.cpp", "w").write(s[:i] + "#include <cstdlib>\n" + s[i:])

if MODE in ("prof", "profnr", "res"):
    A =f"{T}/backends/vulkan/runtime/vk_api/Adapter.cpp"
    edit(A, [("      VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,\n",
              "      VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,\n      VK_KHR_SHADER_CLOCK_EXTENSION_NAME,\n"),
             ("  void* extension_list_top = nullptr;\n", """  void* extension_list_top = nullptr;
  VkPhysicalDeviceShaderClockFeaturesKHR shader_clock_features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
      nullptr,
      VK_TRUE,
      VK_TRUE};
  extension_list_top = &shader_clock_features;
"""),
             ("bool Adapter::supports_spirv_capability(const uint32_t value) {\n",
              "bool Adapter::supports_spirv_capability(const uint32_t value) {\n  if (value == 5055u) {\n    return true;\n  }\n")])
    edit(f"{G}/conv2d_pw_coopmat.glsl", [("#extension GL_EXT_control_flow_attributes : enable\n",
        "#extension GL_EXT_control_flow_attributes : enable\n#extension GL_ARB_shader_clock : require\n#extension GL_EXT_shader_realtime_clock : require\n#extension GL_KHR_shader_subgroup_basic : require\n#define PROF_REQ\n")])
if MODE == "res":
    # The residency probe overwrites output texels and marks nothing: its split-K merge is skipped.
    edit(f"{G}/conv2d_pw_coopmat_sk_merge.glsl", [("void main() {\n", "void main() {\n  return;\n")])
if MODE in ("prof", "profnr"):
    # Split-K: each slice writes its counters to the output texels of its slot rows and stores PROF_MARK in its own
    # scratch partial at those texels; the merge leaves every texel with a marked partial alone and merges the rest,
    # so the output outside the slots can be checked against the unmodified kernel.
    edit(f"{G}/conv2d_pw_coopmat_sk_merge.glsl", [("  VEC4_T v = VEC4_T(0);\n", """  VEC4_T v = VEC4_T(0);
#ifdef RUNTIME_SLICES
  const uint prof_slices = uint(stride_h);
#else
  const uint prof_slices = K_SLICES;
#endif
  for (uint s = 0; s < prof_slices; ++s) {
    const uint t = (s * M + m) * N4 + n4;
#ifdef ACC_FP32
    if (t_weight_u2[base + 2u * t].x == 0x7FC1D00Du) {
#else
    if (t_weight_u2[base + t].x == 0x7FC1D00Du) {
#endif
      return;
    }
  }
""")])
if MODE == "res":
    # Residency probe: no shared memory and no phase counters. Each subgroup writes the device clock (low 30 bits, three
    # 10-bit parts) at the start and end of the kernel to two texels at tile row slice * NUM_SUBGROUPS + subgroup.
    edit(f"{G}/conv2d_pw_coopmat_body.glslh", [
        ("  const uint tile_m_start = WG_TILE_M * tile_m;\n", """  const uint tile_m_start = WG_TILE_M * tile_m;
#if defined(PROF_REQ) && !defined(DIRECT_B) && !defined(DIAG_ONCE) && !defined(SIMT)
#define RES_PROBE
  const uvec2 rt_start = clockRealtime2x32EXT();
#endif
"""),
        ("""#if DRAIN_PASSES < 1 || DRAIN_PASSES > 4
#error "DRAIN_PASSES must be 1 to 4"
#endif
}
""", """#if DRAIN_PASSES < 1 || DRAIN_PASSES > 4
#error "DRAIN_PASSES must be 1 to 4"
#endif
#ifdef RES_PROBE
  const uvec2 rt_end = clockRealtime2x32EXT();
  memoryBarrierImage();
  barrier();
  if (subgroupElect() && n4_start + 1u < N4) {
#ifdef SPLIT_K
    const uint res_row = tile_m_start + g_k_slice * NUM_SUBGROUPS + gl_SubgroupID;
#else
    const uint res_row = tile_m_start + gl_SubgroupID;
#endif
    if (res_row < M) {
#ifdef I2C
      const ivec2 xy = ivec2(res_row % W_out, g_oh_offset + res_row / W_out);
#else
      const ivec2 xy = ivec2(res_row % W_out, res_row / W_out);
#endif
      imageStore(t_out, ivec3(xy, n4_start), vec4(float((rt_start.x >> 20u) & 1023u), float((rt_start.x >> 10u) & 1023u), float(rt_start.x & 1023u), 1.0));
      imageStore(t_out, ivec3(xy, n4_start + 1u), vec4(float((rt_end.x >> 20u) & 1023u), float((rt_end.x >> 10u) & 1023u), float(rt_end.x & 1023u), 1.0));
    }
  }
#endif
}
""")])
    print("applied", MODE); sys.exit()
if MODE in ("prof", "profnr"):
    edit(f"{G}/conv2d_pw_coopmat_body.glslh", [
        ("""#else
  t_weight_u2[base + t] = uvec2(packFloat2x16(v.xy), packFloat2x16(v.zw));
#endif
}
#endif
""", """#else
  t_weight_u2[base + t] = uvec2(packFloat2x16(v.xy), packFloat2x16(v.zw));
#endif
}

#if defined(PROF_REQ) && !defined(DIRECT_B) && !defined(DIAG_ONCE) && !defined(SIMT)
void prof_mark(const uint m, const uint n4, const uint M, const uint N4) {
#ifdef CHUNKED
  const uint base = uint(CHUNK_SCRATCH_K4) * N4 * 4u;
  const uint t = ((g_k_slice + uint(CHUNK_SLICE_BASE)) * M + m) * N4 + n4;
#elif defined(DIRECT)
  const uint base = DG_K4_PACKED * N4 * 4u;
  const uint t = (g_k_slice * M + m) * N4 + n4;
#else
  const uint K4 = uint(div_up_4(in_sizes.z));
  const uint base = K4 * N4 * 4u;
  const uint t = (g_k_slice * M + m) * N4 + n4;
#endif
#ifdef ACC_FP32
  t_weight_u2[base + 2u * t] = uvec2(0x7FC1D00Du);
  t_weight_u2[base + 2u * t + 1u] = uvec2(0x7FC1D00Du);
#else
  t_weight_u2[base + t] = uvec2(0x7FC1D00Du);
#endif
}
#endif
#endif
"""),
        ("void main() {\n  const uvec2 sg =", '''#if defined(PROF_REQ) && !defined(DIRECT_B) && !defined(DIAG_ONCE) && !defined(SIMT)
#define PROF
#define PCLK() (clock2x32ARB().x)
#define PDELTA(a, b) (((b) - (a)) & 0xFFFFFu)
const uint PROF_W = 8u;
shared uvec4 prof_sh[NUM_SUBGROUPS * PROF_W * 2u];
uint g_prof_first = 0u;
uint g_prof_n = 0u;

void prof_window(const uint iterations) {
  g_prof_first = iterations > PROF_W + 2u ? 2u : 0u;
  g_prof_n = min(iterations - g_prof_first, PROF_W);
}

void prof_rec(const uint it, const uint q0, const uint q1, const uint q2, const uint q3, const uint q4) {
  const uint r = it - g_prof_first;
  if (r < g_prof_n && subgroupElect()) {
    const uint b = 2u * (gl_SubgroupID * PROF_W + r);
    prof_sh[b] = uvec4(q1 & 0xFFFFFu, PDELTA(q0, q1), PDELTA(q1, q2), PDELTA(q2, q3));
    prof_sh[b + 1u] = uvec4(PDELTA(q3, q4), 0u, 0u, 0u);
  }
}
#endif

void main() {
  const uvec2 sg ='''),
        ("  const uint tile_m_start = WG_TILE_M * tile_m;\n", '''  const uint tile_m_start = WG_TILE_M * tile_m;
#ifdef PROF
  const uint pt_main = PCLK();
  const uvec2 rt_start = clockRealtime2x32EXT();
  uint p_setup = 0u, p_bar = 0u, p_fetch = 0u, p_mma = 0u, p_store = 0u, p_loop = 0u, q_prev = 0u;
#endif
'''),
        ('''  store_ab(0u, temp_a, temp_b, map);
  uint step;
  for (step = s0; step + 1u < s1; ++step) {
    memoryBarrierShared();
    barrier();
    const uint k_next = (step + 1u) * WG_TILE_K;
    load_a(temp_a, map, k_next, K4);
    load_b(temp_b, map, k_next, n4_start, K4, N4);
    mma_step((step - s0) % 2u, sg);
    store_ab((step - s0 + 1u) % 2u, temp_a, temp_b, map);
  }
  memoryBarrierShared();
  barrier();
  mma_step((step - s0) % 2u, sg);
''', '''  store_ab(0u, temp_a, temp_b, map);
#ifdef PROF
  prof_window(s1 - s0 - 1u);
  q_prev = PCLK();
  p_setup = PDELTA(pt_main, q_prev);
#endif
  uint step;
  for (step = s0; step + 1u < s1; ++step) {
#ifdef PROF
    const uint q0 = PCLK();
    p_loop += PDELTA(q_prev, q0);
#endif
    memoryBarrierShared();
    barrier();
#ifdef PROF
    const uint q1 = PCLK();
#endif
    const uint k_next = (step + 1u) * WG_TILE_K;
    load_a(temp_a, map, k_next, K4);
    load_b(temp_b, map, k_next, n4_start, K4, N4);
#ifdef PROF
    const uint q2 = PCLK();
#endif
    mma_step((step - s0) % 2u, sg);
#ifdef PROF
    const uint q3 = PCLK();
#endif
    store_ab((step - s0 + 1u) % 2u, temp_a, temp_b, map);
#ifdef PROF
    const uint q4 = PCLK();
    p_bar += PDELTA(q0, q1);
    p_fetch += PDELTA(q1, q2);
    p_mma += PDELTA(q2, q3);
    p_store += PDELTA(q3, q4);
    prof_rec(step - s0, q0, q1, q2, q3, q4);
    q_prev = q4;
#endif
  }
#ifdef PROF
  const uint q5 = PCLK();
  p_loop += PDELTA(q_prev, q5);
#endif
  memoryBarrierShared();
  barrier();
#ifdef PROF
  const uint q6 = PCLK();
#endif
  mma_step((step - s0) % 2u, sg);
#ifdef PROF
  const uint q7 = PCLK();
  p_bar += PDELTA(q5, q6);
  p_mma += PDELTA(q6, q7);
  const uint prof_steps = s1 - s0;
#endif
'''),
        ('''  store_ab(0u, temp_a, temp_b, map);

#ifdef DIAG_ONCE''', '''  store_ab(0u, temp_a, temp_b, map);
#ifdef PROF
  prof_window(num_k_steps - 1u);
  q_prev = PCLK();
  p_setup = PDELTA(pt_main, q_prev);
#endif

#ifdef DIAG_ONCE'''),
        ('''  for (step = 0; step + 1u < num_k_steps; ++step) {
    // barrier() alone does not order shared stores against a following
    // coopMatLoad on every driver.
    memoryBarrierShared();
    barrier();
    const uint k_next = (step + 1u) * WG_TILE_K;
    load_a(temp_a, map, k_next, K4);
    load_b(temp_b, map, k_next, n4_start, K4, N4);
    mma_step(step % 2u, sg);
    store_ab((step + 1u) % 2u, temp_a, temp_b, map);
  }
  memoryBarrierShared();
  barrier();
  mma_step(step % 2u, sg);
#endif
#endif
''', '''  for (step = 0; step + 1u < num_k_steps; ++step) {
    // barrier() alone does not order shared stores against a following
    // coopMatLoad on every driver.
#ifdef PROF
    const uint q0 = PCLK();
    p_loop += PDELTA(q_prev, q0);
#endif
    memoryBarrierShared();
    barrier();
#ifdef PROF
    const uint q1 = PCLK();
#endif
    const uint k_next = (step + 1u) * WG_TILE_K;
    load_a(temp_a, map, k_next, K4);
    load_b(temp_b, map, k_next, n4_start, K4, N4);
#ifdef PROF
    const uint q2 = PCLK();
#endif
    mma_step(step % 2u, sg);
#ifdef PROF
    const uint q3 = PCLK();
#endif
    store_ab((step + 1u) % 2u, temp_a, temp_b, map);
#ifdef PROF
    const uint q4 = PCLK();
    p_bar += PDELTA(q0, q1);
    p_fetch += PDELTA(q1, q2);
    p_mma += PDELTA(q2, q3);
    p_store += PDELTA(q3, q4);
    prof_rec(step, q0, q1, q2, q3, q4);
    q_prev = q4;
#endif
  }
#ifdef PROF
  const uint q5 = PCLK();
  p_loop += PDELTA(q_prev, q5);
#endif
  memoryBarrierShared();
  barrier();
#ifdef PROF
  const uint q6 = PCLK();
#endif
  mma_step(step % 2u, sg);
#ifdef PROF
  const uint q7 = PCLK();
  p_bar += PDELTA(q5, q6);
  p_mma += PDELTA(q6, q7);
  const uint prof_steps = num_k_steps;
#endif
#endif
#endif
'''),
        ('''#if DRAIN_PASSES < 1 || DRAIN_PASSES > 4
#error "DRAIN_PASSES must be 1 to 4"
#endif
}
''', '''#if DRAIN_PASSES < 1 || DRAIN_PASSES > 4
#error "DRAIN_PASSES must be 1 to 4"
#endif
#ifdef PROF
  const uint q9 = PCLK();
  const uvec2 rt_end = clockRealtime2x32EXT();
  const uint p_drain = PDELTA(q7, q9);
  const uint p_total = PDELTA(pt_main, q9);
  memoryBarrierImage();
#ifdef SPLIT_K
  memoryBarrierBuffer();
#endif
  memoryBarrierShared();
  barrier();
  if (subgroupElect()) {
#ifdef SPLIT_K
    const uint prof_slice = g_k_slice;
#else
    const uint prof_slice = 0u;
#endif
#ifdef I2C
#define PROF_POS(m) ivec2((m) % W_out, g_oh_offset + (m) / W_out)
#else
#define PROF_POS(m) ivec2((m) % W_out, (m) / W_out)
#endif
#if defined(SPLIT_K) && defined(I2C)
#define PROF_MARK(m, n4) prof_mark(g_oh_offset * W_out + (m), (n4), W_out * uint(out_sizes.y), N4)
#elif defined(SPLIT_K)
#define PROF_MARK(m, n4) prof_mark((m), (n4), M, N4)
#else
#define PROF_MARK(m, n4)
#endif
    const uint tt = min(WG_TILE_N / 4u, N4 - n4_start);
    const uint rec_rows = (2u * PROF_W + tt - 1u) / tt;
    const uint base = tile_m_start + prof_slice * (NUM_SUBGROUPS * (1u + rec_rows));
    const uint row = base + gl_SubgroupID;
#ifdef SPLIT_K
    // A slice marks its own scratch partial at its slot texels; a slot row outside the work group's tile would mark a
    // partial that the neighbouring tile's slice also writes, so such a slot is not written.
    if (row < M && row < tile_m_start + WG_TILE_M && tt >= 5u) {
#else
    if (row < M && tt >= 5u) {
#endif
      const ivec2 xy = PROF_POS(row);
      imageStore(t_out, ivec3(xy, n4_start),
          vec4(float(p_setup), float(p_bar), float(p_fetch), float(p_mma)) / 32.0);
      imageStore(t_out, ivec3(xy, n4_start + 1u),
          vec4(float(p_store) / 32.0, float(p_drain) / 32.0, float(p_total) / 32.0, float(prof_steps)));
      imageStore(t_out, ivec3(xy, n4_start + 2u), vec4(float(p_loop) / 32.0, float(g_prof_n), 0.0, 0.0));
      imageStore(t_out, ivec3(xy, n4_start + 3u),
          vec4(float((rt_start.x >> 20u) & 1023u), float((rt_start.x >> 10u) & 1023u), float(rt_start.x & 1023u), 0.0));
      imageStore(t_out, ivec3(xy, n4_start + 4u),
          vec4(float((rt_end.x >> 20u) & 1023u), float((rt_end.x >> 10u) & 1023u), float(rt_end.x & 1023u), 0.0));
#ifdef SPLIT_K
      for (uint i = 0u; i < 5u; ++i) {
        PROF_MARK(row, n4_start + i);
      }
#endif
    }
    for (uint r = 0u; r < g_prof_n; ++r) {
      const uint b = 2u * (gl_SubgroupID * PROF_W + r);
      const uvec4 u0 = prof_sh[b];
      const uvec4 u1 = prof_sh[b + 1u];
      const uint i0 = 2u * r;
      const uint m0 = base + NUM_SUBGROUPS + gl_SubgroupID * rec_rows + i0 / tt;
      const uint m1 = base + NUM_SUBGROUPS + gl_SubgroupID * rec_rows + (i0 + 1u) / tt;
      if (m0 < M) {
        imageStore(t_out, ivec3(PROF_POS(m0), n4_start + i0 % tt),
            vec4(float(u0.x >> 10u), float(u0.x & 1023u), float(min(u0.y / 8u, 2047u)), float(min(u0.z / 8u, 2047u))));
        PROF_MARK(m0, n4_start + i0 % tt);
      }
      if (m1 < M) {
        imageStore(t_out, ivec3(PROF_POS(m1), n4_start + (i0 + 1u) % tt),
            vec4(float(min(u0.w / 8u, 2047u)), float(min(u1.x / 8u, 2047u)), 0.0, 1.0));
        PROF_MARK(m1, n4_start + (i0 + 1u) % tt);
      }
    }
  }
#endif
}
''')])
if MODE == "profnr":
    # Phase totals only: the per-step records' 2 KiB of shared memory would take the 32 KiB forms over the threshold
    # that doubles their resident work groups. The array becomes private and no step is recorded.
    edit(f"{G}/conv2d_pw_coopmat_body.glslh", [
        ("shared uvec4 prof_sh[NUM_SUBGROUPS * PROF_W * 2u];\n", "uvec4 prof_sh[2];\n"),
        ("  g_prof_n = min(iterations - g_prof_first, PROF_W);\n", "  g_prof_n = 0u;\n"),
        # No step rows are written, so the split-K slices' slots are packed (slice s at rows s * NUM_SUBGROUPS ...) and
        # stay inside the tile for every AMD split-K form; non-split-K shaders are unchanged (prof_slice is 0 there).
        ("    const uint base = tile_m_start + prof_slice * (NUM_SUBGROUPS * (1u + rec_rows));\n",
         "#ifdef SPLIT_K\n    const uint base = tile_m_start + prof_slice * NUM_SUBGROUPS;\n#else\n"
         "    const uint base = tile_m_start + prof_slice * (NUM_SUBGROUPS * (1u + rec_rows));\n#endif\n")])
print("applied", MODE)
