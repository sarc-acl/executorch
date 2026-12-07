/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Host-only test of SARC kernel selection (impl/sarc/Select.cpp + the vendor
// tables). No GPU and no Vulkan: it links only the selection sources. For
// every device fixture and Llama prefill shape it compares the table's choice
// with an independent statement of that device's rules, so a table change for
// one device cannot silently change another. Run by sarc/tools/check.sh.
//
// Build (see sarc/tools/check.sh): c++ -std=c++17 -I<parent of repo root>
//   test_sarc_select.cpp impl/sarc/Select.cpp impl/sarc/table_*.cpp
//   [impl/sarc_dev/*.cpp]; args: the sarc yaml files.
//
// With the development zone linked it also checks the fused attention node's
// slot (impl/sarc_dev/FusedSlot.h): the node that runs does not depend on the
// order of the static initializers, and two requested nodes abort. Its
// functions are declared weak, so that the release-only build links too.

#include <executorch/backends/vulkan/runtime/graph/ops/impl/sarc/Select.h>
#define SARC_DEV_DECL __attribute__((weak))
#include <executorch/backends/vulkan/runtime/graph/ops/impl/sarc_dev/FusedSlot.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

using namespace vkcompute::sarc;

static int failures = 0;
static int checked = 0;

#define EXPECT(cond, ...)                              \
  do {                                                 \
    checked++;                                         \
    if (!(cond)) {                                     \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
      failures++;                                      \
    }                                                  \
  } while (0)

static DeviceInfo device(
    const char* name,
    bool amd,
    uint32_t sg,
    uint32_t sg_min,
    uint32_t sg_max) {
  DeviceInfo d;
  d.name = name;
  d.is_amd = amd;
  d.subgroup_size = sg;
  d.min_subgroup_size = sg_min;
  d.max_subgroup_size = sg_max;
  d.subgroup_size_control = true;
  d.coopmat = true;
  d.int8_coopmat = true;
  d.max_shared_bytes = 65536;
  return d;
}

// Family keys as the measured members report them (vulkaninfo /
// vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, sarc-1.5-wmma-families).
static DeviceInfo xe2(DeviceInfo d, uint32_t driver = kDriverIntelMesa) {
  d.vendor_id = kVendorIntel;
  d.driver_id = driver;
  d.coopmat_shapes = {
      {8, 16, 16, CoopmatType::kFp16, CoopmatType::kFp16},
      {8, 16, 16, CoopmatType::kFp16, CoopmatType::kFp32},
      {8, 16, 32, CoopmatType::kSint8, CoopmatType::kSint32}};
  return d;
}

static DeviceInfo nvidia(
    DeviceInfo d,
    uint32_t driver = kDriverNvidiaProprietary) {
  d.vendor_id = kVendorNvidia;
  d.driver_id = driver;
  d.coopmat_shapes = {
      {16, 16, 16, CoopmatType::kFp16, CoopmatType::kFp16},
      {16, 8, 16, CoopmatType::kFp16, CoopmatType::kFp16},
      {16, 16, 16, CoopmatType::kFp16, CoopmatType::kFp32},
      {16, 16, 32, CoopmatType::kSint8, CoopmatType::kSint32}};
  return d;
}

static ShapeInfo prefill(int64_t M, int64_t K, int64_t N, Storage io) {
  ShapeInfo s;
  s.op = Op::kQ4gswLinear;
  s.M = M;
  s.K = K;
  s.N = N;
  s.group_size = 128;
  s.half = true;
  s.input = io;
  s.output = io;
  s.weight = Storage::kTexture2D;
  s.io_width_packed = true;
  return s;
}

// (K, N) of every 4w linear in Llama 3.2 1B/3B and 3.1 8B.
static const int64_t kShapes[][2] = {
    {2048, 2048}, {2048, 512},  {2048, 8192},  {8192, 2048}, // 1B
    {3072, 3072}, {3072, 1024}, {3072, 8192},  {8192, 3072}, // 3B
    {4096, 4096}, {4096, 1024}, {4096, 14336}, {14336, 4096}, // 8B
};

static const std::string kQ = "sarc_linear_q4gsw_coopmat_";

// The intended kernel base per device ("" = stock path), restated from the
// 1.4 per-GPU branches independently of the tables.
using Rule = std::function<std::string(const ShapeInfo&)>;

struct Fixture {
  const char* label;
  DeviceInfo dev;
  Rule rule; // 4w
  Rule rule8; // 8da4w
};

static const std::string kD = "sarc_linear_dq8ca_coopmat_";
static std::string none(const ShapeInfo&) {
  return "";
}

// Xe2 family (B580 and B70 alike).
static std::string xe2_rule(const ShapeInfo& s) {
  return kQ +
      (s.output == Storage::kTexture3D ? "t128x128k16g82s16m8flib"
                                       : "t128x128k16g44s16m8fli");
}
static std::string xe2_rule8(const ShapeInfo& s) {
  return kD +
      (s.K * s.N >= 24000000 ? "zpg_xe2bto_t128x128k64g84s16m8n13"
                             : "zpg_xe2bto_t128x128k64g84s16m8i");
}

// NVIDIA family on a device without per-device rows (texture3d only; the
// measured Llama projections at M = 2048).
static std::string nv_family_rule(const ShapeInfo& s) {
  if (s.output != Storage::kTexture3D) {
    return "";
  }
  return kQ +
      (s.K > 8192 ? "bx_t128x128k32g42s32f32c" : "t256x128k16g42s32bt");
}
static std::string nv_family_rule8(const ShapeInfo& s) {
  return s.output == Storage::kTexture3D
      ? kD + "zpgtr_bf_t128x128k64g24s32mk32ra"
      : "";
}

static bool active(const DeviceInfo& d, Op op) {
  for (const Row& r : rows()) {
    if (r.op == op &&
        (r.status == Status::kVerified || get_override().allow_unverified) &&
        d.name.find(r.device_substr) != std::string::npos &&
        (r.device_ok == nullptr || r.device_ok(d))) {
      return true;
    }
  }
  return false;
}

// Fake fused nodes: node N's serves() records N.
static int last_served = -1;
template <int N>
bool fake_serves(vkcompute::ComputeGraph*, const std::vector<int32_t>&) {
  last_served = N;
  return true;
}
template <int N>
void fake_add(vkcompute::ComputeGraph&, const std::vector<int32_t>&) {}
static const FusedEntry kFakes[kFusedNodes] = {
    {fake_add<0>, fake_serves<0>},
    {fake_add<1>, fake_serves<1>},
    {fake_add<2>, fake_serves<2>},
    {fake_add<3>, fake_serves<3>},
    {fake_add<4>, fake_serves<4>},
};

// True if resolve_fused_node(lists) kills the process with SIGABRT.
static bool resolve_aborts(const char* const (&lists)[kFusedNodes]) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    std::freopen("/dev/null", "w", stderr);
    resolve_fused_node(lists);
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

// Runs this binary again with `env` (NAME=value pairs) added; its static
// initializers resolve the fused node from the real profiles. Returns the node
// it requested, or -2 if it aborted, -3 on another failure.
static int probe_fused_node(std::initializer_list<const char*> env) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    std::freopen("/dev/null", "w", stderr);
    for (const char* e : env) {
      putenv(const_cast<char*>(e));
    }
    execl("/proc/self/exe", "test_sarc_select", "--probe-fused", (char*)nullptr);
    _exit(99);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  if (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) {
    return -2;
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) >= 10 &&
      WEXITSTATUS(status) < 10 + 1 + kFusedNodes) {
    return WEXITSTATUS(status) - 11;
  }
  return -3;
}

static void check_fused_slot() {
  // Every order of the five registrations and the request gives the requested
  // node, or nothing when the requested node is not linked.
  for (int want = -1; want < kFusedNodes; ++want) {
    for (int linked_mask : {0x1f, 0x1f & ~(want >= 0 ? 1 << want : 0)}) {
      std::vector<int> events = {0, 1, 2, 3, 4, kFusedNodes}; // kFusedNodes = request
      std::sort(events.begin(), events.end());
      int orders = 0;
      bool all_ok = true;
      do {
        FusedSlots s;
        for (int e : events) {
          if (e == kFusedNodes) {
            s.request(want);
          } else if (linked_mask & (1 << e)) {
            s.put(static_cast<FusedNode>(e), kFakes[e].add, kFakes[e].serves);
          }
        }
        const FusedEntry a = s.active();
        const bool linked = want >= 0 && (linked_mask & (1 << want));
        last_served = -1;
        const bool served = a.serves != nullptr && a.serves(nullptr, {});
        all_ok = all_ok &&
            (linked ? a.add == kFakes[want].add && served && last_served == want
                    : a.add == nullptr && a.serves == nullptr);
        ++orders;
      } while (std::next_permutation(events.begin(), events.end()));
      EXPECT(
          all_ok && orders == 720,
          "fused slot: request %d, linked 0x%x: order-dependent result",
          want,
          linked_mask);
    }
  }

  // Resolution from the variant lists.
  const char* const none[kFusedNodes] = {nullptr, "", nullptr, "", nullptr};
  EXPECT(resolve_fused_node(none) == -1, "fused slot: empty lists request a node");
  for (int i = 0; i < kFusedNodes; ++i) {
    const char* one[kFusedNodes] = {nullptr, "", nullptr, "", nullptr};
    one[i] = "fused3sb_d64_t32x32g11s32rko,fused3sb_d128_t16x64g11s32rko";
    EXPECT(resolve_fused_node(one) == i, "fused slot: node %d not resolved", i);
  }
  // Retired kernels (the 780M's fused2 and fused3, owner decision 2026-10-15):
  // requesting one aborts, wherever it stands in the list; fused3sb does not.
  // c8 to c10 and 780m-final are checked against the real profiles below.
  for (const char* retired :
       {"fused3_d64_t32x32g11s32rko,fused3_d128_t16x64g11s32rko",
        "fused3sb_d64_t32x32g11s32rko,fused3_d128_t16x64g11s32rk",
        "fused2_d64_t128x32g18s32,fused2_d128_t64x32g14s32"}) {
    const char* l780m[kFusedNodes] = {retired, nullptr, nullptr, nullptr, nullptr};
    EXPECT(resolve_aborts(l780m), "fused slot: retired 780m list %s accepted", retired);
    EXPECT(
        retired_fused_variant(static_cast<int>(FusedNode::k780m), retired) != nullptr,
        "fused slot: %s not retired",
        retired);
  }
  EXPECT(
      retired_fused_variant(
          static_cast<int>(FusedNode::k780m),
          "fused3sb_d64_t32x32g11s32rko,fused3sb_d128_t16x64g11s32rko") == nullptr,
      "fused slot: fused3sb retired");
  EXPECT(
      retired_fused_variant(
          static_cast<int>(FusedNode::kM51),
          "fused3_d64_t16x64g11s64rk,fused3_d128_t16x64g11s32rk") == nullptr,
      "fused slot: the M51's own fused3 kernels retired with the 780M's");
  const char* const two[kFusedNodes] = {"fused3_d64_t32x32g11s32rk", "",
                                        "d64_t16x64s16m8g4roj", nullptr, nullptr};
  EXPECT(resolve_aborts(two), "fused slot: two requested nodes do not abort");
  const char* const three[kFusedNodes] = {nullptr, "a", nullptr, "b", "c"};
  EXPECT(resolve_aborts(three), "fused slot: three requested nodes do not abort");

  // The process: without fused variables nothing is installed or served
  // (check.sh runs this binary with ET_VK_SARC_UNVERIFIED=1 only).
  const bool fused_env =
      std::getenv("ET_VK_SARC_780M_SDPA_FUSED") != nullptr ||
      std::getenv("ET_VK_SARC_ORIN_SDPA_FUSED") != nullptr ||
      std::getenv("ET_VK_SARC_M51_SDPA_FUSED") != nullptr ||
      std::getenv("ET_VK_SARC_780M_PROFILE") != nullptr ||
      std::getenv("ET_VK_SARC_M51_PROFILE") != nullptr ||
      std::getenv("ET_VK_SARC_DEV_PROFILE") != nullptr;
  if (!fused_env) {
    EXPECT(
        get_override().sdpa_fused_add == nullptr &&
            get_override().sdpa_fused_serves == nullptr &&
            fused_slots().requested == -1,
        "fused slot: a node is installed without a fused variable");
  }
  // The real profiles. The finals that run a fused node resolve to it; the
  // 780M profiles c8 to c10 and a retired ET_VK_SARC_780M_SDPA_FUSED abort.
  const int k780m = static_cast<int>(FusedNode::k780m);
  EXPECT(probe_fused_node({}) == -1, "fused slot: a node without variables");
  EXPECT(
      probe_fused_node({"ET_VK_SARC_DEV_PROFILE=780m-final"}) == k780m,
      "fused slot: 780m-final");
  EXPECT(
      probe_fused_node(
          {"ET_VK_SARC_780M_PROFILE=c7",
           "ET_VK_SARC_780M_SDPA_FUSED=fused3sb_d64_t32x32g11s32rko,fused3sb_d128_t16x64g11s32rko",
           "ET_VK_SARC_RX7600_PROFILE=rx7600-refine5"}) == k780m,
      "fused slot: the RX 7600 final");
  EXPECT(
      probe_fused_node({"ET_VK_SARC_DEV_PROFILE=4070ti-fused1"}) ==
          static_cast<int>(FusedNode::k4070ti),
      "fused slot: 4070ti-fused1");
  EXPECT(
      probe_fused_node({"ET_VK_SARC_DEV_PROFILE=b70-fused1-order-i-n26-w16m"}) ==
          static_cast<int>(FusedNode::kXe2),
      "fused slot: b70 final");
  EXPECT(
      probe_fused_node({"ET_VK_SARC_DEV_PROFILE=orin-fused1"}) ==
          static_cast<int>(FusedNode::kOrin),
      "fused slot: orin-fused1");
  EXPECT(
      probe_fused_node({"ET_VK_SARC_M51_PROFILE=c8"}) ==
          static_cast<int>(FusedNode::kM51),
      "fused slot: M51 c8");
  for (const char* retired :
       {"ET_VK_SARC_780M_PROFILE=c8", "ET_VK_SARC_780M_PROFILE=c9",
        "ET_VK_SARC_780M_PROFILE=c10",
        "ET_VK_SARC_780M_SDPA_FUSED=fused2_d64_t128x32g18s32"}) {
    EXPECT(probe_fused_node({retired}) == -2, "fused slot: %s does not abort", retired);
  }
  EXPECT(
      probe_fused_node(
          {"ET_VK_SARC_DEV_PROFILE=4070ti-fused1",
           "ET_VK_SARC_780M_SDPA_FUSED=fused3sb_d64_t32x32g11s32rko"}) == -2,
      "fused slot: two devices' variables do not abort");

  // A node registered after the request is still the one dispatched.
  const int saved = fused_slots().requested;
  const FusedEntry saved_m51 = fused_slots().entries[4];
  fused_slots().request(static_cast<int>(FusedNode::kM51));
  register_fused_node(FusedNode::kM51, kFakes[4].add, kFakes[4].serves);
  last_served = -1;
  EXPECT(
      fused_dispatch_serves(nullptr, {}) && last_served == 4,
      "fused slot: dispatcher does not reach a node registered late");
  fused_slots().entries[4] = saved_m51;
  fused_slots().request(saved);
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--probe-fused") {
    return 11 + fused_slots().requested; // probe_fused_node
  }
  const Fixture fixtures[] = {
      {"780M",
       device("amd radeon 780m graphics (radv phoenix)", true, 64, 32, 64),
       [](const ShapeInfo&) { return kQ + "t128x128k32g42s32f32c"; },
       [](const ShapeInfo&) { return kD + "zpg_t128x64k32g42s32"; }},
      {"B580",
       xe2(device("intel(r) arc(tm) b580 graphics (bmg g21)", false, 32, 8, 32)),
       xe2_rule,
       xe2_rule8},
      {"B70",
       xe2(device("intel(r) graphics (bmg g31)", false, 32, 8, 32)),
       xe2_rule,
       xe2_rule8},
      // Not a measured member: the family key, not the name, selects.
      {"Xe2Unlisted",
       xe2(device("intel(r) graphics (lnl)", false, 32, 8, 32)),
       xe2_rule,
       xe2_rule8},
      // Same silicon, other driver (Windows proprietary, VK_DRIVER_ID 5).
      {"B580OtherDriver",
       xe2(device("intel(r) arc(tm) b580 graphics (bmg g21)", false, 32, 8, 32), 5),
       none,
       none},
      {"4070TiS",
       nvidia(device("nvidia geforce rtx 4070 ti super", false, 32, 32, 32)),
       [](const ShapeInfo& s) {
         if (s.output == Storage::kTexture3D) {
           if (s.K > 8192) { // per-device override of the family's bx
             return kQ + "t256x128k16g42s32ga";
           }
           return kQ + "t256x128k16g42s32bt";
         }
         return kQ +
             (s.M % 128 == 0 && s.N % 256 == 0 && s.N > 512
                  ? "t128x256k16g42s32ga"
                  : "t128x128k16g42s32ga");
       },
       [](const ShapeInfo& s) {
         return s.output == Storage::kTexture3D
             ? kD + "zpgtr_bf_t128x128k64g24s32mk32ra"
             : kD + "zpgtr_t128x128k64g44s32mk32ra";
       }},
      {"Orin",
       nvidia(device("nvidia tegra orin (nvgpu)", false, 32, 32, 32)),
       nv_family_rule,
       nv_family_rule8},
      // Not a measured member: same key, no per-device rows.
      {"NvidiaUnlisted",
       nvidia(device("nvidia geforce rtx 3080", false, 32, 32, 32)),
       nv_family_rule,
       nv_family_rule8},
      // Same silicon under NVK (VK_DRIVER_ID_MESA_NVK 24): no family.
      {"OrinNvk",
       nvidia(device("nvidia tegra orin (nvgpu)", false, 32, 32, 32), 24),
       none,
       none},
      {"M51",
       device("samsung xclipse 940", true, 64, 32, 64),
       [](const ShapeInfo&) { return kQ + "t128x128k16g22s32f32xp"; },
       [](const ShapeInfo&) { return kD + "zpgtr_t128x64k32g42s32"; }},
      {"RX7900XTX",
       [] {
         DeviceInfo d = device("radeon rx 7900 xtx", true, 64, 32, 64);
         d.max_shared_bytes = 32768;
         return d;
       }(),
       [](const ShapeInfo& s) -> std::string {
         return s.output == Storage::kTexture3D
             ? kQ + "t256x128k32g24s32f32cbt"
             : "";
       },
       [](const ShapeInfo&) { return kD + "zpg_t128x64k32g42s32"; }},
      {"RX7600",
       [] {
         DeviceInfo d = device("amd radeon rx 7600 (radv navi33)", true, 64, 32, 64);
         d.max_shared_bytes = 65536;
         return d;
       }(),
       [](const ShapeInfo& s) -> std::string {
         return s.output == Storage::kTexture3D
             ? kQ + "t256x128k32g24s32f32cbt"
             : "";
       },
       [](const ShapeInfo&) { return kD + "zpg_t128x64k32g42s32"; }},
      {"Adreno840",
       device("adreno (tm) 840", false, 64, 64, 128),
       [](const ShapeInfo&) { return kQ + "t64x64k32g21s64m64x32x16"; },
       none},
      {"MaliG1",
       device("mali-g1-ultra mc12", false, 16, 16, 16),
       [](const ShapeInfo& s) -> std::string {
         return s.N * s.K >= (int64_t(1) << 24)
             ? kQ + "t64x128k32g44s16m16x32x32gahb"
             : "";
       },
       none},
      {"GenericNoRows",
       device("some other gpu", false, 32, 32, 32),
       none,
       none},
  };

  for (const Fixture& f : fixtures) {
   for (Op op : {Op::kQ4gswLinear, Op::kDq8caLinear}) {
    const bool on = active(f.dev, op);
    const Rule& rule = op == Op::kQ4gswLinear ? f.rule : f.rule8;
    for (const auto& kn : kShapes) {
      for (Storage io : {Storage::kTexture3D, Storage::kBuffer}) {
        ShapeInfo s = prefill(2048, kn[0], kn[1], io);
        s.op = op;
        const auto c = select(f.dev, s);
        const std::string want = on ? rule(s) : "";
        const std::string got = c.has_value() ? c->kernel_base : "";
        EXPECT(
            got == want,
            "%s K=%lld N=%lld io=%s: got '%s' want '%s'",
            f.label,
            (long long)kn[0],
            (long long)kn[1],
            io == Storage::kBuffer ? "buffer" : "texture3d",
            got.c_str(),
            want.c_str());
        EXPECT(
            builds_on_sarc(f.dev, s) == (get_override().force_path || !want.empty()),
            "%s K=%lld N=%lld: builds_on_sarc mismatch",
            f.label,
            (long long)kn[0],
            (long long)kn[1]);
      }
    }
   }
    // Shapes no SARC variant may take, on every device.
    Override saved = get_override();
    Override all = saved;
    all.allow_unverified = true;
    all.select = nullptr;
    set_override(all);
    ShapeInfo s = prefill(2048, 4096, 4096, Storage::kTexture3D);
    // A row-major dq8ca row must still serve decode / unaligned M when the
    // alignment check is waived (the forced path of pick_sarc_dq8ca_shader).
    {
      ShapeInfo r = s;
      r.op = Op::kDq8caLinear;
      r.int8_layout = Int8Layout::kRowMajor;
      r.M = 1304;
      r.ignore_alignment = true;
      const auto c = select_table(f.dev, r);
      const auto aligned = [&] {
        ShapeInfo a = r;
        a.M = 2048;
        a.ignore_alignment = false;
        return select_table(f.dev, a);
      }();
      if (aligned.has_value() && aligned->rowmajor_a) {
        EXPECT(
            c.has_value() && c->kernel_base == aligned->kernel_base,
            "%s: forced row-major path lost its kernel",
            f.label);
      }
      ShapeInfo w = r; // wrong layout for a row-major row
      w.M = 2048;
      w.ignore_alignment = false;
      w.int8_layout = Int8Layout::k4H4W;
      const auto c4 = select_table(f.dev, w);
      EXPECT(
          !c4.has_value() || !c4->rowmajor_a,
          "%s: 4h4w activations must not get a row-major kernel",
          f.label);
    }
    ShapeInfo u = s;
    u.M = 1304; // unaligned prompt
    ShapeInfo g = s;
    g.M = 1;
    g.gemv = true;
    ShapeInfo b = s;
    b.has_bias = true;
    ShapeInfo h = s;
    h.half = false;
    ShapeInfo mixed = s;
    mixed.input = Storage::kBuffer;
    for (const ShapeInfo* x : {&u, &g, &b, &h, &mixed}) {
      EXPECT(!select(f.dev, *x).has_value(), "%s: must fall back", f.label);
    }
    // The runtime choice of a q4gsw op built for 2048 rows keeps the aligned
    // kernel on an unaligned prompt of at least one tile that fits when
    // rounded up, and nothing else.
    {
      const auto aligned = select(f.dev, s);
      const auto rt = [&](const ShapeInfo& x, int64_t max_M) {
        return select_q4gsw_runtime(f.dev, x, max_M);
      };
      EXPECT(
          rt(s, 2048).has_value() == aligned.has_value(),
          "%s: runtime choice differs on the aligned shape",
          f.label);
      for (const ShapeInfo* x : {&g, &b, &h, &mixed}) {
        EXPECT(!rt(*x, 2048).has_value(), "%s: runtime must fall back", f.label);
      }
      if (aligned.has_value()) {
        const int64_t tile_m = aligned->dims.m;
        const auto c = rt(u, 2048);
        EXPECT(
            c.has_value() && c->kernel_base == aligned->kernel_base,
            "%s: unaligned prompt lost the aligned kernel",
            f.label);
        ShapeInfo small = s;
        small.M = tile_m - 1;
        EXPECT(!rt(small, 2048).has_value(), "%s: M below one tile", f.label);
        ShapeInfo last = s;
        last.M = 2048 - tile_m + 1;
        EXPECT(rt(last, 2048).has_value(), "%s: last tile", f.label);
        EXPECT(
            !rt(u, 1304 + tile_m - 1).has_value(),
            "%s: rounded-up M exceeds the build-time M",
            f.label);
      }
    }
    set_override(saved);
  }

  // Rows verified on release 1.6 (device substring, op); every other row is
  // kUnverified until verify.sh evidence on that device says otherwise. None
  // yet: the 780M rows failed the port's checks (see sarc/README.md).
  {
    const std::vector<std::pair<std::string, Op>> verified_16 = {};
    for (const Row& r : rows()) {
      const bool listed =
          std::find(
              verified_16.begin(),
              verified_16.end(),
              std::make_pair(std::string(r.device_substr), r.op)) !=
          verified_16.end();
      EXPECT(
          (r.status == Status::kVerified) == listed,
          "row %s (%s, op %d): status does not match the release 1.6 list",
          r.kernel_base,
          r.device_substr,
          (int)r.op);
    }
  }

  // NVIDIA family edges: shapes the 256-row tile leaves out, an unmeasured
  // shape, and the family key on its own. Tile choice only: the rows' status
  // is covered by the fixtures above, so unverified rows are allowed here.
  {
    const Override saved = get_override();
    Override all = saved;
    all.allow_unverified = true;
    set_override(all);
    const DeviceInfo ti =
        nvidia(device("nvidia geforce rtx 4070 ti super", false, 32, 32, 32));
    const DeviceInfo orin =
        nvidia(device("nvidia tegra orin (nvgpu)", false, 32, 32, 32));
    struct Edge {
      int64_t M, K, N;
      const char* ti;
      const char* orin;
    };
    const Edge edges[] = {
        // M not a multiple of 256: the 128-row tiles.
        {384, 2048, 2048, "t128x128k16g24s32ga", "t128x128k16g22s32"},
        // M = 256 at N % 2048 != 0: the Orin rule leaves bt out.
        {256, 3072, 1024, "t256x128k16g42s32ga", "t128x128k16g22s32"},
        {256, 2048, 8192, "t256x128k16g42s32bt", "t256x128k16g42s32bt"},
        // K > 8192 with M not a multiple of 256: bx on both.
        {384, 14336, 4096, "bx_t128x128k32g42s32f32c", "bx_t128x128k32g42s32f32c"},
        // Unmeasured (vocabulary projection): device rows or stock.
        {2048, 2048, 128256, "t256x128k16g42s32ga", nullptr},
    };
    for (const Edge& e : edges) {
      ShapeInfo s = prefill(e.M, e.K, e.N, Storage::kTexture3D);
      const auto ct = select(ti, s);
      const auto co = select(orin, s);
      EXPECT(
          ct.has_value() && ct->kernel_base == kQ + e.ti,
          "4070TiS edge M=%lld K=%lld N=%lld: got '%s'",
          (long long)e.M, (long long)e.K, (long long)e.N,
          ct.has_value() ? ct->kernel_base.c_str() : "");
      EXPECT(
          e.orin == nullptr ? !co.has_value()
                            : co.has_value() && co->kernel_base == kQ + e.orin,
          "Orin edge M=%lld K=%lld N=%lld: got '%s'",
          (long long)e.M, (long long)e.K, (long long)e.N,
          co.has_value() ? co->kernel_base.c_str() : "");
    }
    EXPECT(device_family(ti) == Family::kNvidia, "4070TiS family");
    EXPECT(device_family(orin) == Family::kNvidia, "Orin family");
    DeviceInfo no_int8 = orin;
    no_int8.int8_coopmat = false;
    EXPECT(device_family(no_int8) == Family::kNone, "family needs int8 coopmat");
    DeviceInfo amd = device("amd radeon 780m graphics (radv phoenix)", true, 64, 32, 64);
    EXPECT(device_family(amd) == Family::kNone, "780M has no family key yet");
    DeviceInfo xe2_sg8 = xe2(device("intel(r) graphics (lnl)", false, 8, 8, 8));
    xe2_sg8.subgroup_size_control = false;
    EXPECT(device_family(xe2_sg8) == Family::kNone, "Xe2 key needs subgroup 16");
    set_override(saved);
  }

  // SDPA prefill rows: only the AMD wave64 devices (780M, M51); the QK^T
  // (M=S, N=context, K=D) and attn*V (M=S, N=D, K=context) tiles.
  for (const Fixture& f : fixtures) {
    const bool amd = f.dev.is_amd;
    for (Op op : {Op::kSdpaQk, Op::kSdpaAv}) {
      const bool on = amd && active(f.dev, op);
      ShapeInfo s;
      s.op = op;
      s.M = 2048;
      s.N = op == Op::kSdpaQk ? 2048 : 64;
      s.K = op == Op::kSdpaQk ? 64 : 2048;
      s.group_size = s.K;
      s.half = true;
      s.input = s.output = s.weight = Storage::kBuffer;
      const auto c = select(f.dev, s);
      const std::string want = !on ? ""
          : op == Op::kSdpaQk ? "sarc_sdpa_qk_coopmat_t128x64k32g22s64"
                              : "sarc_sdpa_av_coopmat_t64x64k32g22s64";
      EXPECT(
          (c.has_value() ? c->kernel_base : "") == want,
          "%s SDPA op %d: wrong choice",
          f.label,
          (int)op);
      ShapeInfo g = s; // decode stays upstream
      g.M = 1;
      g.gemv = true;
      EXPECT(!select(f.dev, g).has_value(), "%s SDPA decode", f.label);
      ShapeInfo t = s; // texture storage stays upstream
      t.input = t.output = Storage::kTexture3D;
      EXPECT(!select(f.dev, t).has_value(), "%s SDPA texture", f.label);
    }
  }

  bool fused_slot_checked = false;
  if (&resolve_fused_node != nullptr) { // development zone linked
    check_fused_slot();
    fused_slot_checked = true;
  }

  // Every kernel name the tables can produce must exist in a yaml.
  if (argc > 1) {
    std::string yamls;
    for (int i = 1; i < argc; i++) {
      std::ifstream in(argv[i]);
      std::stringstream ss;
      ss << in.rdbuf();
      yamls += ss.str();
    }
    const std::pair<uint8_t, const char*> combos[] = {
        {kTex3dTex2d, "_texture3d_texture2d_half"},
        {kBufTex2d, "_buffer_texture2d_half"},
        {kBufBuf, "_buffer_buffer_half"}};
    for (const auto* store : {&rows(), &candidates()}) {
      for (const Row& r : *store) {
        for (const auto& c : combos) {
          if (r.storages & c.first) {
            const std::string n = std::string(r.kernel_base) + c.second;
            // Spelled out, or generated from the base name by the yaml's
            // generate_variant_forall (storage/dtype suffixes).
            EXPECT(
                yamls.find("NAME: " + n + "\n") != std::string::npos ||
                    yamls.find("NAME: " + std::string(r.kernel_base) + "\n") !=
                        std::string::npos,
                "no yaml variant %s",
                n.c_str());
          }
        }
      }
    }
  }

  std::printf(
      "test_sarc_select: %s (%d checks, %zu rows, %zu candidates, dev zone "
      "%s, unverified %s%s)\n",
      failures == 0 ? "PASS" : "FAIL",
      checked,
      rows().size(),
      candidates().size(),
      get_override().select != nullptr ? "linked" : "absent",
      get_override().allow_unverified ? "on" : "off",
      fused_slot_checked ? ", fused slot checked" : "");
  return failures == 0 ? 0 : 1;
}
