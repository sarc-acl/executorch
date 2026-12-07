/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/vulkan/runtime/graph/ops/impl/sarc/Select.h>

#include <algorithm>

namespace vkcompute {
namespace sarc {

namespace {

std::vector<Row>& row_store() {
  static std::vector<Row> store;
  return store;
}

std::vector<Row>& candidate_store() {
  static std::vector<Row> store;
  return store;
}

Override& override_store() {
  static Override o;
  return o;
}

bool row_matches_device(const Row& row, const DeviceInfo& device) {
  if (device.name.find(row.device_substr) == std::string::npos) {
    return false;
  }
  return row.device_ok == nullptr || row.device_ok(device);
}

bool row_active(const Row& row) {
  return row.status == Status::kVerified || get_override().allow_unverified;
}

bool has_shape(
    const DeviceInfo& device,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    CoopmatType a,
    CoopmatType result) {
  for (const CoopmatShape& s : device.coopmat_shapes) {
    if (s.m == m && s.n == n && s.k == k && s.a == a && s.result == result) {
      return true;
    }
  }
  return false;
}

bool subgroup_size_available(const DeviceInfo& device, uint32_t size) {
  return device.subgroup_size == size ||
      (device.subgroup_size_control && size >= device.min_subgroup_size &&
       size <= device.max_subgroup_size);
}

} // namespace

Family device_family(const DeviceInfo& device) {
  if (!device.coopmat || !device.int8_coopmat) {
    return Family::kNone;
  }
  if (device.vendor_id == kVendorIntel &&
      device.driver_id == kDriverIntelMesa &&
      has_shape(device, 8, 16, 16, CoopmatType::kFp16, CoopmatType::kFp16) &&
      has_shape(device, 8, 16, 32, CoopmatType::kSint8, CoopmatType::kSint32) &&
      subgroup_size_available(device, 16)) {
    return Family::kXe2;
  }
  if (device.vendor_id == kVendorNvidia &&
      device.driver_id == kDriverNvidiaProprietary &&
      has_shape(device, 16, 16, 16, CoopmatType::kFp16, CoopmatType::kFp16) &&
      has_shape(device, 16, 16, 16, CoopmatType::kFp16, CoopmatType::kFp32) &&
      has_shape(device, 16, 16, 32, CoopmatType::kSint8, CoopmatType::kSint32) &&
      subgroup_size_available(device, 32)) {
    return Family::kNvidia;
  }
  return Family::kNone;
}

bool in_xe2_family(const DeviceInfo& device) {
  return device_family(device) == Family::kXe2;
}

bool in_nvidia_family(const DeviceInfo& device) {
  return device_family(device) == Family::kNvidia;
}

void register_rows(const Row* rows, size_t count) {
  row_store().insert(row_store().end(), rows, rows + count);
}

void register_candidates(const Row* rows, size_t count) {
  candidate_store().insert(candidate_store().end(), rows, rows + count);
}

const std::vector<Row>& rows() {
  return row_store();
}

const std::vector<Row>& candidates() {
  return candidate_store();
}

void set_override(const Override& o) {
  override_store() = o;
}

const Override& get_override() {
  return override_store();
}

bool q4gsw_coopmat_fits(
    const DeviceInfo& device,
    const ShapeInfo& shape,
    const Row& row) {
  const TileDims& dims = row.dims;
  // The shaders build only HAS_BIAS=false variants and read no leading dim.
  if (shape.has_bias || shape.gemv || shape.batch != 1 || !shape.half) {
    return false;
  }
  if (!device.coopmat) {
    return false;
  }
  if (shape.op == Op::kDq8caLinear) {
    if (!device.int8_coopmat) {
      return false;
    }
    const Int8Layout want =
        row.rowmajor_a ? Int8Layout::kRowMajor : Int8Layout::k4H4W;
    if (shape.int8_layout != Int8Layout::kAny && shape.int8_layout != want) {
      return false;
    }
  }
  // The pipeline requires the variant's subgroup size.
  if (dims.subgroup_size != device.subgroup_size &&
      !(device.subgroup_size_control &&
        dims.subgroup_size >= device.min_subgroup_size &&
        dims.subgroup_size <= device.max_subgroup_size)) {
    return false;
  }
  // One IO_STORAGE parameter covers input and output.
  uint8_t combo = 0;
  if (shape.output == Storage::kBuffer && shape.input == Storage::kBuffer) {
    combo = shape.weight == Storage::kBuffer
        ? kBufBuf
        : (shape.weight == Storage::kTexture2D ? kBufTex2d : 0);
  } else if (
      shape.output == Storage::kTexture3D &&
      shape.input == Storage::kTexture3D && shape.io_width_packed &&
      shape.weight == Storage::kTexture2D) {
    combo = kTex3dTex2d;
    // The texture epilogue stages SG_GRID_Y * MMA_M rows x WG_TILE_N fp16,
    // on top of Ash/Bsh unless CSH_IN_ASH reuses Ash. A tile over the limit
    // hung a GPU instead of failing pipeline creation (1.4, 2026-08-09).
    if (dims.csh_full) {
      // Full-tile drain (4w): double-buffered Ash/Bsh (row-padded by 8 fp16)
      // plus the whole fp16 tile, or their max when they share one pool.
      // Check the total, not just the Csh: a separate full-tile Csh can exceed
      // the device's shared memory.
      const uint64_t ab_bytes = 2u * 2u *
          (uint64_t(dims.m) * (dims.k + 8u) + uint64_t(dims.k) * (dims.n + 8u));
      const uint64_t c_bytes = uint64_t(dims.m) * dims.n * 2u;
      const uint64_t lds_bytes =
          dims.csh_pool ? std::max(ab_bytes, c_bytes) : ab_bytes + c_bytes;
      if (lds_bytes > device.max_shared_bytes) {
        return false;
      }
    } else if (!dims.csh_in_ash) {
      const uint64_t csh_bytes =
          uint64_t(dims.sg_grid_y) * dims.mma_m * dims.n * 2u;
      if (csh_bytes >= device.max_shared_bytes) {
        return false;
      }
    }
  }
  if ((combo & row.storages) == 0) {
    return false;
  }
  if (!shape.ignore_alignment &&
      (shape.M % dims.m != 0 || shape.N % dims.n != 0 ||
       shape.K % dims.k != 0 || shape.group_size % dims.k != 0)) {
    return false;
  }
  return row.shape_ok == nullptr || row.shape_ok(shape);
}

std::optional<Choice> select_table(
    const DeviceInfo& device,
    const ShapeInfo& shape) {
  for (const Row& row : rows()) {
    if (row.op != shape.op || !row_active(row) ||
        !row_matches_device(row, device)) {
      continue;
    }
    if (q4gsw_coopmat_fits(device, shape, row)) {
      return Choice{row.kernel_base, row.dims, row.rowmajor_a};
    }
  }
  return std::nullopt;
}

std::optional<Choice> select_q4gsw_runtime(
    const DeviceInfo& device,
    const ShapeInfo& shape,
    const int64_t max_M) {
  std::optional<Choice> choice = select(device, shape);
  if (choice.has_value() || shape.gemv || shape.M >= max_M) {
    return choice;
  }
  ShapeInfo built = shape;
  built.M = max_M;
  choice = select(device, built);
  if (!choice.has_value()) {
    return choice;
  }
  const int64_t tile_m = choice->dims.m;
  const int64_t padded_M = (shape.M + tile_m - 1) / tile_m * tile_m;
  if (shape.M < tile_m || padded_M > max_M) {
    return std::nullopt;
  }
  return choice;
}

bool device_has_active_rows(const DeviceInfo& device, Op op) {
  for (const Row& row : rows()) {
    if (row.op == op && row_active(row) && row_matches_device(row, device)) {
      return true;
    }
  }
  return false;
}

bool builds_on_sarc(const DeviceInfo& device, const ShapeInfo& shape) {
  return get_override().force_path || select_table(device, shape).has_value();
}

std::optional<Choice> select(const DeviceInfo& device, const ShapeInfo& shape) {
  const std::optional<Choice> choice = select_table(device, shape);
  const Override& o = get_override();
  if (o.select != nullptr) {
    return o.select(device, shape, choice);
  }
  return choice;
}

std::optional<TileDims> dims_for_kernel(const std::string& kernel_name) {
  for (const auto* store : {&rows(), &candidates()}) {
    for (const Row& row : *store) {
      const std::string base(row.kernel_base);
      if (kernel_name.size() > base.size() &&
          kernel_name.compare(0, base.size(), base) == 0 &&
          kernel_name[base.size()] == '_') {
        return row.dims;
      }
    }
  }
  return std::nullopt;
}

} // namespace sarc
} // namespace vkcompute
