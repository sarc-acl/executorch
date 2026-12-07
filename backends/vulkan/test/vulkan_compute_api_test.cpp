/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/platform/runtime.h>

#include <executorch/backends/vulkan/runtime/ExternalIO.h>
#include <executorch/backends/vulkan/runtime/api/api.h>

#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/Common.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Staging.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv1d/Conv1dSimt.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2d.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2dCoopmatTable.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2dSimt.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/im2col/Conv2dGemm.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/q8ta/Q8taConv2dCoopmat.h>

#include <executorch/backends/vulkan/runtime/graph/ops/utils/StagingUtils.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/TensorUtils.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/utils/QPackUtils.h>

#include <executorch/backends/vulkan/test/utils/test_utils.h>

#include <executorch/backends/vulkan/runtime/graph/ops/DispatchNode.h>

#include <executorch/backends/vulkan/runtime/graph/ops/impl/Int8x4Staging.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/QuantizeDequantize.h>

#include <executorch/backends/vulkan/runtime/utils/VecUtils.h>

#include <executorch/backends/vulkan/runtime/vk_api/DispatchGrid.h>

using namespace vkcompute;
namespace etvk = executorch::backends::vulkan;
using namespace vkcompute::api;
using executorch::runtime::Error;

std::vector<float>
transpose_matrix(std::vector<float>& mat, const int H, const int W) {
  std::vector<float> out(W * H);
  for (int out_y = 0; out_y < H; ++out_y) {
    for (int out_x = 0; out_x < W; ++out_x) {
      out[out_x * H + out_y] = mat[out_y * W + out_x];
    }
  }
  return out;
}

std::vector<float> compute_reference_matmul(
    std::vector<float>& mat1,
    std::vector<float>& mat2,
    const int M,
    const int K,
    const int N) {
  std::vector<float> out(M * N);
  for (int out_y = 0; out_y < M; ++out_y) {
    for (int out_x = 0; out_x < N; ++out_x) {
      out[out_y * N + out_x] = 0;
      for (int k = 0; k < K; ++k) {
        out[out_y * N + out_x] += mat1[out_y * K + k] * mat2[k * N + out_x];
      }
    }
  }
  return out;
}

std::vector<std::vector<int64_t>> standard_sizes_to_test = {
    // 1D
    {7},
    {13},
    {24},
    // 2D
    {7, 11},
    {13, 6},
    // 3D
    {2, 9, 7},
    {9, 15, 19},
    {7, 11, 24},
    {13, 8, 11},
    {12, 11, 19},
    // 4D
    {2, 2, 3, 5},
    {9, 13, 11, 17},
    {17, 14, 18, 20},
    {7, 13, 12, 21},
    {3, 8, 13, 17},
};

//
// Compute API Tests
//

class VulkanSDPAD8Test
    : public ::testing::TestWithParam<std::tuple<int64_t, bool, bool, bool>> {};

TEST_P(VulkanSDPAD8Test, matches_cpu_reference) {
  const auto [length, dynamic_shapes, explicit_scale, masked] = GetParam();
  GraphConfig config;
  config.expect_dynamic_shapes = dynamic_shapes;
  ComputeGraph graph(config);

  constexpr int64_t heads = 6;
  constexpr int64_t queries = 65;
  constexpr int64_t width = 8;
  const std::vector<int64_t> q_sizes = {2, 3, queries, width};
  const std::vector<int64_t> kv_sizes = {2, 3, length, width};
  const auto q = graph.add_input_tensor(
      q_sizes, vkapi::kHalf, utils::kTexture3D, utils::kWidthPacked);
  const auto k = graph.add_input_tensor(
      kv_sizes, vkapi::kHalf, utils::kTexture3D, utils::kWidthPacked);
  const auto v = graph.add_input_tensor(
      kv_sizes, vkapi::kHalf, utils::kTexture3D, utils::kWidthPacked);
  const auto out = graph.add_tensor(
      q_sizes, vkapi::kHalf, utils::kTexture3D, utils::kWidthPacked);
  IOValueRef mask{graph.add_none(), kDummyValueRef};
  std::vector<executorch::aten::Half> mask_data;
  if (masked) {
    mask = graph.add_input_tensor(
        {2, 3, queries, length},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kWidthPacked);
    mask_data.resize(heads * queries * length);
    for (size_t i = 0; i < mask_data.size(); ++i) {
      mask_data[i] = i % 3 == 0 ? -8.0f : 0.0f;
    }
    if (graph.dtype_of(q) != vkapi::kHalf) {
      GTEST_SKIP() << "Masked FP16 fallback requires FP16 tensors";
    }
  }
  const double scale = explicit_scale ? 0.125 : 1.0 / std::sqrt(double(width));
  const size_t staging_nodes = graph.execute_nodes().size();
  VK_GET_OP_FN("et_vk.sdpa.default")
  (graph,
   {q.value,
    k.value,
    v.value,
    mask.value,
    explicit_scale ? graph.add_scalar<double>(scale) : graph.add_none(),
    out});
  const size_t dispatches = graph.execute_nodes().size() - staging_nodes;
  ASSERT_EQ(
      dispatches,
      !masked && !dynamic_shapes && length <= 256 &&
              graph.dtype_of(out) == vkapi::kHalf
          ? 1u
          : 3u);
  const auto staging_out = graph.set_output_tensor(out);
  graph.prepare();
  graph.prepack();

  std::vector<executorch::aten::Half> q_data(heads * queries * width);
  std::vector<executorch::aten::Half> k_data(heads * length * width);
  std::vector<executorch::aten::Half> v_data(k_data.size());
  for (size_t i = 0; i < q_data.size(); ++i) {
    q_data[i] = float(int(i % 17) - 8) * 0.25f;
  }
  for (size_t i = 0; i < k_data.size(); ++i) {
    k_data[i] = float(int((i * 3) % 19) - 9) * 0.125f;
    v_data[i] = float(int((i * 7) % 23) - 11) * 0.125f;
  }
  graph.maybe_cast_and_copy_into_staging(
      q.staging, q_data.data(), q_data.size(), vkapi::kHalf);
  graph.maybe_cast_and_copy_into_staging(
      k.staging, k_data.data(), k_data.size(), vkapi::kHalf);
  graph.maybe_cast_and_copy_into_staging(
      v.staging, v_data.data(), v_data.size(), vkapi::kHalf);
  if (masked) {
    graph.maybe_cast_and_copy_into_staging(
        mask.staging, mask_data.data(), mask_data.size(), vkapi::kHalf);
  }
  graph.execute();
  std::vector<executorch::aten::Half> actual(q_data.size());
  graph.maybe_cast_and_copy_from_staging(
      staging_out, actual.data(), actual.size(), vkapi::kHalf);

  for (int64_t h = 0; h < heads; ++h) {
    for (int64_t s = 0; s < queries; ++s) {
      std::vector<double> weights(length);
      for (int64_t l = 0; l < length; ++l) {
        const auto q_row = q_data.begin() + (h * queries + s) * width;
        const auto k_row = k_data.begin() + (h * length + l) * width;
        const double bias =
            masked ? double(mask_data[(h * queries + s) * length + l]) : 0.0;
        const double score =
            std::inner_product(q_row, q_row + width, k_row, 0.0);
        weights[l] = std::exp(score * scale + bias);
      }
      const double denominator =
          std::accumulate(weights.begin(), weights.end(), 0.0);
      for (int64_t d = 0; d < width; ++d) {
        double expected = 0.0;
        for (int64_t l = 0; l < length; ++l) {
          expected += weights[l] * double(v_data[(h * length + l) * width + d]);
        }
        expected /= denominator;
        const double value = double(actual[(h * queries + s) * width + d]);
        ASSERT_NEAR(value, expected, 2e-3 + 2e-3 * std::abs(expected))
            << "head=" << h << " query=" << s << " component=" << d;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    FastPathAndFallback,
    VulkanSDPAD8Test,
    ::testing::Values(
        std::make_tuple(int64_t(1), false, false, false),
        std::make_tuple(int64_t(127), false, false, false),
        std::make_tuple(int64_t(256), false, false, false),
        std::make_tuple(int64_t(256), false, true, false),
        std::make_tuple(int64_t(257), false, false, false),
        std::make_tuple(int64_t(127), true, false, false),
        std::make_tuple(int64_t(127), false, false, true)));

class VulkanComputeAPITest : public ::testing::Test {
 public:
  void SetUp() override {
    // Make sure we are starting with a clean slate
    EXPECT_TRUE(get_vma_allocation_count() == 0);
  }

  void TearDown() override {
    context()->flush();

    // Make sure we are ending with a clean slate
    EXPECT_TRUE(get_vma_allocation_count() == 0);
  }
};

TEST_F(VulkanComputeAPITest, print_adapter) {
  std::cout << *(context()->adapter_ptr()) << std::endl;
}

#ifdef VK_KHR_cooperative_matrix
TEST_F(VulkanComputeAPITest, cooperative_matrix_shape_query) {
  const vkapi::Adapter& adapter = *context()->adapter_ptr();
  const auto& props = adapter.cooperative_matrix_properties();
  constexpr VkComponentTypeKHR kF16 = VK_COMPONENT_TYPE_FLOAT16_KHR;
  constexpr VkComponentTypeKHR kF32 = VK_COMPONENT_TYPE_FLOAT32_KHR;
#ifdef ETVK_FORCE_NO_EXTENSIONS
  EXPECT_TRUE(props.empty());
  const VkComponentTypeKHR types[] = {
      kF16,
      kF32,
      VK_COMPONENT_TYPE_BFLOAT16_KHR,
      VK_COMPONENT_TYPE_SINT8_KHR,
      VK_COMPONENT_TYPE_SINT32_KHR,
      VK_COMPONENT_TYPE_UINT8_KHR,
      VK_COMPONENT_TYPE_UINT32_KHR};
  for (const uint32_t m : {8u, 16u, 32u}) {
    for (const uint32_t n : {8u, 16u, 32u}) {
      for (const uint32_t k : {8u, 16u, 32u}) {
        for (const VkComponentTypeKHR ab : types) {
          for (const VkComponentTypeKHR cr : types) {
            EXPECT_FALSE(adapter.supports_cooperative_matrix_shape(
                m, n, k, ab, ab, cr, cr));
          }
        }
      }
    }
  }
#else
  for (const VkCooperativeMatrixPropertiesKHR& p : props) {
    EXPECT_TRUE(adapter.supports_cooperative_matrix_shape(
        p.MSize,
        p.NSize,
        p.KSize,
        p.AType,
        p.BType,
        p.CType,
        p.ResultType,
        p.scope));
  }
  EXPECT_FALSE(adapter.supports_cooperative_matrix_shape(
      1, 1, 1, kF16, kF16, kF16, kF16));
  // The Intel Xe2 fp16 shape recorded for the Arc B580 and Arc Pro B70.
  if (adapter.device_name().find("bmg g") != std::string::npos) {
    EXPECT_TRUE(adapter.supports_cooperative_matrix_shape(
        8, 16, 16, kF16, kF16, kF16, kF16));
    EXPECT_TRUE(adapter.supports_cooperative_matrix_shape(
        8, 16, 16, kF16, kF16, kF32, kF32));
    EXPECT_FALSE(adapter.supports_cooperative_matrix_shape(
        16, 16, 16, kF16, kF16, kF16, kF16));
    EXPECT_FALSE(adapter.supports_cooperative_matrix_shape(
        8, 16, 16, kF16, kF16, kF16, kF16, VK_SCOPE_WORKGROUP_KHR));
  }
#endif /* ETVK_FORCE_NO_EXTENSIONS */
}
#endif /* VK_KHR_cooperative_matrix */

TEST_F(VulkanComputeAPITest, device_to_host_staging_prefers_cached_memory) {
  vkapi::VulkanBuffer staging_buffer =
      context()->adapter_ptr()->vma().create_staging_buffer(
          4096, vkapi::CopyDirection::DEVICE_TO_HOST);
  const VmaAllocator allocator = staging_buffer.vma_allocator();
  ASSERT_NE(allocator, nullptr);

  const VkPhysicalDeviceMemoryProperties* memory_properties = nullptr;
  vmaGetMemoryProperties(allocator, &memory_properties);
  ASSERT_NE(memory_properties, nullptr);

  bool has_host_cached_memory = false;
  for (uint32_t i = 0; i < memory_properties->memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags flags =
        memory_properties->memoryTypes[i].propertyFlags;
    has_host_cached_memory = has_host_cached_memory ||
        ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
         (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
  }
  if (!has_host_cached_memory) {
    GTEST_SKIP() << "Device does not expose host-cached visible memory";
  }

  const VmaAllocation allocation = staging_buffer.allocation();
  ASSERT_NE(allocation, nullptr);

  VkMemoryPropertyFlags selected_flags = 0;
  vmaGetAllocationMemoryProperties(allocator, allocation, &selected_flags);

  EXPECT_TRUE(selected_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
      << "Selected memory with flags " << selected_flags;
}

#if defined(VK_KHR_pipeline_executable_properties) && \
    defined(ETVK_INSPECT_PIPELINES)

TEST_F(VulkanComputeAPITest, print_shader_executable_properties) {
  context()->print_shader_executable_properties(
      VK_KERNEL(binary_add_nobroadcast__test_half), {0});
}

#endif // VK_KHR_pipeline_executable_properties && ETVK_INSPECT_PIPELINES

std::vector<int64_t> get_reference_dim_order(
    const size_t ndim,
    const int32_t packed_dim,
    const int32_t outer_packed_dim,
    const bool block_transposed) {
  // Special case for zero dim tensors
  if (ndim == 0) {
    return {0};
  }

  // Initialize dim_order as {0, 1, 2, ..., ndim-1}
  std::vector<int64_t> dim_order(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    dim_order[i] = static_cast<int64_t>(i);
  }

  int64_t ndim_signed = static_cast<int64_t>(ndim);

  // Convert WHCN indices to NCHW indices
  // packed_dim and outer_packed_dim are in WHCN order (0=W, 1=H, 2=C, 3=N)
  // NCHW index = ndim - 1 - WHCN index
  int64_t last_dim_nchw = ndim_signed - 1 - packed_dim;
  int64_t second_last_dim_nchw = ndim_signed - 1 - outer_packed_dim;
  if (block_transposed) {
    std::swap(last_dim_nchw, second_last_dim_nchw);
  }

  // Move last_dim_nchw to the back (if valid)
  bool last_dim_valid = last_dim_nchw >= 0 && last_dim_nchw < ndim_signed;
  if (last_dim_valid) {
    auto it = std::find(dim_order.begin(), dim_order.end(), last_dim_nchw);
    if (it != dim_order.end()) {
      dim_order.erase(it);
      dim_order.push_back(last_dim_nchw);
    }
  }

  // Move second_last_dim_nchw to:
  // a) second last position if last_dim_nchw is valid
  // b) last position if last_dim_nchw was not valid
  bool second_last_dim_valid =
      second_last_dim_nchw >= 0 && second_last_dim_nchw < ndim_signed;
  if (second_last_dim_valid) {
    auto it =
        std::find(dim_order.begin(), dim_order.end(), second_last_dim_nchw);
    if (it != dim_order.end()) {
      dim_order.erase(it);
      if (last_dim_valid && ndim >= 2) {
        // Insert at second last position
        dim_order.insert(dim_order.end() - 1, second_last_dim_nchw);
      } else {
        // Insert at last position
        dim_order.push_back(second_last_dim_nchw);
      }
    }
  }

  return dim_order;
}

std::vector<int64_t> get_reference_padded_sizes(
    const std::vector<int64_t>& sizes,
    const int32_t packed_dim,
    const int32_t packed_dim_align,
    const int32_t outer_packed_dim = -1,
    const int32_t outer_packed_dim_align = 1) {
  int64_t ndim = sizes.size();
  if (ndim == 0) {
    ndim = 1;
  }

  // Tensor sizes will be unsqueezed up to the next multiple of 4
  const int64_t ndim_up4 = utils::align_up_4(ndim);
  std::vector<int64_t> padded_sizes(ndim_up4);
  for (int64_t i = 0; i < ndim_up4; ++i) {
    padded_sizes.at(i) = utils::val_at(i - ndim_up4, sizes);
  }

  // Pad the packed dim to the next multiple of the alignment if > 1
  if (packed_dim_align > 1) {
    const int64_t dim_offset = packed_dim + 1;
    const int64_t padded_dim_size = utils::val_at(-dim_offset, sizes);
    padded_sizes.at(ndim_up4 - dim_offset) = utils::align_up(
        padded_dim_size, static_cast<int64_t>(packed_dim_align));
  }

  // For block-packed layouts, also pad the outer packed dimension if > 1
  if (outer_packed_dim >= 0 && outer_packed_dim != packed_dim &&
      outer_packed_dim_align > 1) {
    const int64_t outer_dim_offset = outer_packed_dim + 1;
    const int64_t outer_padded_dim_size =
        utils::val_at(-outer_dim_offset, sizes);
    padded_sizes.at(ndim_up4 - outer_dim_offset) = utils::align_up(
        outer_padded_dim_size, static_cast<int64_t>(outer_packed_dim_align));
  }

  return padded_sizes;
}

std::vector<int64_t> get_reference_strides(
    const std::vector<int64_t>& sizes,
    const utils::GPUMemoryLayout layout,
    const bool flip_unsqueezed = false,
    const int64_t packed_dim_align = 1) {
  int64_t C = utils::val_at(-3, sizes);
  int64_t H = utils::val_at(-2, sizes);
  int64_t W = utils::val_at(-1, sizes);

  int64_t numel = utils::multiply_integers(sizes);

  switch (layout) {
    case utils::kWidthPacked:
      W = utils::align_up(W, packed_dim_align);
      switch (sizes.size()) {
        case 1:
          if (flip_unsqueezed)
            return {1, numel, numel, numel};
          return {1};
        case 2:
          if (flip_unsqueezed)
            return {1, W, numel, numel};
          return {W, 1};
        case 3:
          if (flip_unsqueezed)
            return {1, W, H * W, numel};
          return {H * W, W, 1};
        case 4:
          if (flip_unsqueezed)
            return {1, W, H * W, C * H * W};
          return {C * H * W, H * W, W, 1};
        default:
          return {};
      }
    case utils::kHeightPacked:
      H = utils::align_up(H, packed_dim_align);
      switch (sizes.size()) {
        case 1:
          // The implicit H dim is innermost, padded to H.
          if (flip_unsqueezed)
            return {H, numel, numel, numel};
          return {H};
        case 2:
          if (flip_unsqueezed)
            return {H, 1, numel, numel};
          return {1, H};
          return {1, H};
        case 3:
          if (flip_unsqueezed)
            return {H, 1, H * W, numel};
          return {W * H, 1, H};
        case 4:
          if (flip_unsqueezed)
            return {H, 1, W * H, C * W * H};
          return {C * W * H, W * H, 1, H};
        default:
          return {};
      }
    case utils::kChannelsPacked:
      C = utils::align_up(C, packed_dim_align);
      switch (sizes.size()) {
        // The implicit C dim is innermost, padded to C.
        case 1:
          if (flip_unsqueezed)
            return {C, numel, numel, numel};
          return {C};
        case 2:
          if (flip_unsqueezed)
            return {C, W * C, numel, numel};
          return {W * C, C};
        case 3:
          if (flip_unsqueezed)
            return {C, W * C, 1, numel};
          return {1, W * C, C};
        case 4:
          if (flip_unsqueezed)
            return {C, W * C, 1, H * W * C};
          return {H * W * C, 1, W * C, C};
        default:
          return {};
      }
    default:
      VK_THROW("Unsupported memory layout: ", layout);
  }
  return {};
}

int64_t get_reference_physical_numel(
    const vkapi::ScalarType dtype,
    const std::vector<int64_t>& padded_sizes) {
  size_t numel = utils::multiply_integers(padded_sizes);

  // For kInt8x4, the data buffer is interpreted as an array of int32, where
  // each int32 contains 4xint8 values. To account for this, the number of
  // elements needs to be divided by 4.
  if (dtype == vkapi::kInt8x4) {
    // Should already be a multiple of 4 due to padding
    if (numel % 4 != 0) {
      VK_THROW("Expected numel to be multiple of 4 for kInt8x4");
    }
    numel /= 4;
  }

  // For 8-bit types, align to the next multiple of 4. For devices that do not
  // support 8-bit storage buffers, the tensor data will be interpreted as an
  // array of int32 instead.
  if (vkapi::element_size(dtype) == 1) {
    numel = utils::align_up_4(numel);
  }
  return numel;
}

utils::uvec3 get_reference_image_extents(
    const vkapi::ScalarType dtype,
    const int32_t packed_dim,
    const int32_t outer_packed_dim,
    const bool is_block_packed,
    const std::vector<int64_t>& padded_sizes,
    const std::vector<int64_t>& axis_map) {
  utils::uvec3 extents({1, 1, 1});

  const int64_t packed_dim_axis = axis_map.at(packed_dim);
  const int64_t outer_packed_dim_axis = axis_map.at(outer_packed_dim);

  // If the packed dim is not padded to the next multiple of 4, then that means
  // this tensor is using buffer storage and does not require texture extents.
  const int64_t packed_dim_idx = padded_sizes.size() - 1 - packed_dim;
  if (padded_sizes.at(packed_dim_idx) % 4 != 0) {
    return extents;
  }

  // For high dimensional tensors, buffer storage must be used. No need to
  // compute image extents in this case.
  if (padded_sizes.size() > 4) {
    return extents;
  }

  // First three elements of axis_map indicate which (X,Y,Z) image axis the
  // width, height, and channels dim of the tensor maps to.
  for (int whcn_dim = 0; whcn_dim < 3; ++whcn_dim) {
    const int64_t axis = axis_map.at(whcn_dim);
    const int64_t dim = padded_sizes.size() - 1 - whcn_dim;
    extents[axis] = utils::safe_downcast<uint32_t>(padded_sizes.at(dim));
  }

  // For "regular" tensor dtypes, 4 elements along the packed dim are packed
  // into one texel (4-component vectorized type). However, for kInt8x4 dtype,
  // an additional level of packing is employed where 4 int8 elements are
  // packed into one int32, and then 4 int32 are packed into each ivec4 texel.
  if (dtype == vkapi::kInt8x4) {
    // For layouts with only one packed dimension, loading an ivec4 texel from
    // the texture loads 16 int8 values (4 int32 that each contain 4 int8).
    if (!is_block_packed) {
      extents[packed_dim_axis] = utils::div_up(extents[packed_dim_axis], 16u);
    }
    // Layouts with two packed dimension (e.g., 4W4C, 4H4W) load a 4x4 block of
    // data from two dimensions with each ivec4 texel load, as opposed to 16
    // adjacent values from a single dimension.
    else {
      if (extents[outer_packed_dim_axis] % 4 != 0) {
        VK_THROW("Expected outer_packed_dim_axis extent to be multiple of 4");
      }
      extents[outer_packed_dim_axis] /= 4;
      if (extents[packed_dim_axis] % 4 != 0) {
        VK_THROW("Expected packed_dim_axis extent to be multiple of 4");
      }
      extents[packed_dim_axis] /= 4;
    }
  } else {
    extents[packed_dim_axis] /= 4;
  }

  // axis_map[3] indicates the WHCN index of the dimension used for batch
  // concatenation. Thus a double lookup is required to determine the image axis
  // used for batch concatenation.
  const int64_t concatted_whcn_dim = axis_map.at(3);
  const int64_t batch_axis = axis_map.at(concatted_whcn_dim);
  // Multiply the extents of the batch axis by the batch size.
  extents[batch_axis] *= padded_sizes.at(0);

  return extents;
}

TEST_F(VulkanComputeAPITest, empty_init_shader_info_test) {
  vkapi::ShaderInfo empty_shader_info;
  EXPECT_FALSE(empty_shader_info);
  EXPECT_TRUE(empty_shader_info.src_code.bin == nullptr);
  EXPECT_TRUE(empty_shader_info.src_code.size == 0u);
}

bool compare_vectors(
    const std::vector<int32_t>& v32,
    const std::vector<int64_t>& v64) {
  if (v32.size() != v64.size()) {
    return false;
  }
  for (size_t i = 0; i < v32.size(); ++i) {
    if (static_cast<int64_t>(v32[i]) != v64[i]) {
      return false;
    }
  }
  return true;
}

TEST_F(VulkanComputeAPITest, tensor_layout_metadata_test) {
  // Test all combinations of tensor sizes, storage types, and memory layouts
  // to ensure that layout metadata is computed correctly

  // Define test configuration for each layout type
  struct LayoutTestConfig {
    utils::GPUMemoryLayout layout;
    vkapi::ScalarType dtype;
    int32_t packed_dim;
    int32_t outer_packed_dim;
    bool is_block_packed;
    bool block_transposed;
  };

  std::vector<LayoutTestConfig> layout_configs = {
      // Standard layouts with float dtype
      // For non-block-packed: outer_packed_dim = (packed_dim == 0) ? 1 : 0
      {utils::kWidthPacked,
       vkapi::kFloat,
       WHCN::kWidthDim,
       WHCN::kHeightDim,
       false,
       false},
      {utils::kHeightPacked,
       vkapi::kFloat,
       WHCN::kHeightDim,
       WHCN::kWidthDim,
       false,
       false},
      {utils::kChannelsPacked,
       vkapi::kFloat,
       WHCN::kChannelsDim,
       WHCN::kWidthDim,
       false,
       false},

      // Packed int8 vector layouts (single-dimension packed)
      // Use kChar, which should be converted to kInt8x4
      {utils::kPackedInt8_4W,
       vkapi::kChar,
       WHCN::kWidthDim,
       WHCN::kHeightDim,
       false,
       false},
      {utils::kPackedInt8_4C,
       vkapi::kChar,
       WHCN::kChannelsDim,
       WHCN::kWidthDim,
       false,
       false},

      // Packed int8 block layouts (two-dimension packed)
      // Use kChar, which should be converted to kInt8x4
      {utils::kPackedInt8_4W4C,
       vkapi::kChar,
       WHCN::kChannelsDim,
       WHCN::kWidthDim,
       true,
       false},
      {utils::kPackedInt8_4H4W,
       vkapi::kChar,
       WHCN::kWidthDim,
       WHCN::kHeightDim,
       true,
       false},
      {utils::kPackedInt8_4C1W,
       vkapi::kChar,
       WHCN::kChannelsDim,
       WHCN::kWidthDim,
       false,
       true},
  };

  std::vector<utils::StorageType> storage_types = {
      utils::kBuffer, utils::kTexture3D};

  for (const auto& sizes : standard_sizes_to_test) {
    if (sizes.size() < 2) {
      continue; // Skip 1D tensors
    }

    for (const auto& storage_type : storage_types) {
      for (const auto& config : layout_configs) {
        // Skip block-packed layouts for tensors with less than 3 dimensions
        if (config.is_block_packed && sizes.size() < 3) {
          continue;
        }

        // Create tensor
        vTensor tensor(
            context(),
            sizes,
            config.dtype,
            storage_type,
            config.layout,
            /*allocate_memory = */ false);

        // Verify sizes
        ASSERT_TRUE(tensor.sizes() == sizes)
            << "Sizes mismatch for layout=" << static_cast<int>(config.layout)
            << ", storage=" << static_cast<int>(storage_type);

        // Verify dtype
        // For packed int8 layouts, kChar should be converted to kInt8x4
        vkapi::ScalarType expected_dtype = config.dtype;
        if (config.dtype == vkapi::kChar) {
          expected_dtype = vkapi::kInt8x4;
        }
        ASSERT_EQ(tensor.dtype(), expected_dtype)
            << "Dtype mismatch for layout=" << static_cast<int>(config.layout)
            << ", expected=" << static_cast<int>(expected_dtype)
            << ", got=" << static_cast<int>(tensor.dtype());

        // Determine packed_dim_block_size based on layout and storage type
        // - kInt8 non-block-packed + texture: 16 (16 values per texel)
        // - kInt8 non-block-packed + buffer: 4 (alignment)
        // - kInt8 block-packed: 4 (4 values per dim per texel)
        // - Standard texture: 4 (4 values per texel)
        // - Standard buffer: 1 (scalar elements)
        const bool is_non_block_packed_int8 =
            config.dtype == vkapi::kChar && !config.is_block_packed;
        int32_t expected_packed_dim_block_size;
        if (is_non_block_packed_int8 && storage_type != utils::kBuffer) {
          expected_packed_dim_block_size = 16;
        } else if (config.dtype == vkapi::kChar) {
          expected_packed_dim_block_size = 4;
        } else if (storage_type != utils::kBuffer) {
          expected_packed_dim_block_size = 4;
        } else {
          expected_packed_dim_block_size = 1;
        }
        const int32_t expected_packed_dim_align =
            config.dtype == vkapi::kFloat ? 4 : expected_packed_dim_block_size;

        // For block-packed layouts, outer_packed_dim is also padded
        const int32_t expected_outer_packed_dim_block_size =
            config.is_block_packed ? 4 : 1;

        // Expected block_numel is the product of the two block sizes
        const int32_t expected_block_numel = expected_packed_dim_block_size *
            expected_outer_packed_dim_block_size;

        // Verify packed_dim_info
        const auto& packed_dim_info = tensor.packed_dim_info();
        ASSERT_EQ(packed_dim_info.packed_dim, config.packed_dim)
            << "packed_dim mismatch for layout="
            << static_cast<int>(config.layout);
        ASSERT_EQ(
            packed_dim_info.packed_dim_block_size,
            expected_packed_dim_block_size)
            << "packed_dim_block_size mismatch for layout="
            << static_cast<int>(config.layout);
        ASSERT_EQ(packed_dim_info.packed_dim_align, expected_packed_dim_align)
            << "packed_dim_align mismatch for layout="
            << static_cast<int>(config.layout);
        ASSERT_EQ(packed_dim_info.outer_packed_dim, config.outer_packed_dim)
            << "outer_packed_dim mismatch for layout="
            << static_cast<int>(config.layout);
        ASSERT_EQ(
            packed_dim_info.outer_packed_dim_block_size,
            expected_outer_packed_dim_block_size)
            << "outer_packed_dim_block_size mismatch for layout="
            << static_cast<int>(config.layout);
        ASSERT_EQ(packed_dim_info.block_numel, expected_block_numel)
            << "block_numel mismatch for layout="
            << static_cast<int>(config.layout);
        ASSERT_EQ(packed_dim_info.block_transposed, config.block_transposed)
            << "block_transposed mismatch for layout="
            << static_cast<int>(config.layout);

        // Verify dim_order
        std::vector<int64_t> ref_dim_order = get_reference_dim_order(
            sizes.size(),
            config.packed_dim,
            config.outer_packed_dim,
            config.block_transposed);
        ASSERT_TRUE(tensor.dim_order() == ref_dim_order)
            << "Dim order mismatch for layout="
            << static_cast<int>(config.layout);

        // Verify padded_sizes
        std::vector<int64_t> ref_padded_sizes = get_reference_padded_sizes(
            sizes,
            config.packed_dim,
            expected_packed_dim_align,
            config.outer_packed_dim,
            expected_outer_packed_dim_block_size);
        ASSERT_TRUE(tensor.padded_sizes() == ref_padded_sizes)
            << "Padded sizes mismatch for layout="
            << static_cast<int>(config.layout);

        if (storage_type == utils::kBuffer) {
          // For buffer tensors, verify strides (only for standard layouts)
          // For int8 layouts, we rely on padded_sizes and dim_order
          // verification
          if (config.dtype == vkapi::kFloat) {
            std::vector<int64_t> ref_strides = get_reference_strides(
                sizes, config.layout, false, expected_packed_dim_align);
            ASSERT_TRUE(tensor.strides() == ref_strides)
                << "Strides mismatch for layout="
                << static_cast<int>(config.layout);

            // Also test flip_and_unsqueeze operations
            int64_t numel = utils::multiply_integers(sizes);
            std::vector<int64_t> unsqueezed_strides =
                flip_and_unsqueeze<int64_t>(
                    tensor.strides(), kTensorStrides, numel);
            std::vector<int64_t> ref_unsqueezed_strides = get_reference_strides(
                sizes, config.layout, true, expected_packed_dim_align);
            ASSERT_TRUE(unsqueezed_strides == ref_unsqueezed_strides);
          }

          // Verify physical_numel for buffer storage
          int64_t ref_physical_numel =
              get_reference_physical_numel(expected_dtype, ref_padded_sizes);
          ASSERT_EQ(tensor.physical_numel(), ref_physical_numel)
              << "Physical numel mismatch for buffer storage with layout="
              << static_cast<int>(config.layout);
        } else {
          // For texture tensors, verify axis_map
          std::vector<int64_t> expected_axis_map = {0, 1, 2, 2};
          ASSERT_TRUE(tensor.axis_map() == expected_axis_map)
              << "Axis map mismatch for texture tensor with layout="
              << static_cast<int>(config.layout);
          ASSERT_TRUE(tensor.has_standard_axis_map());

          // Verify image_extents for texture storage
          utils::uvec3 ref_image_extents = get_reference_image_extents(
              expected_dtype,
              config.packed_dim,
              config.outer_packed_dim,
              config.is_block_packed,
              ref_padded_sizes,
              expected_axis_map);
          ASSERT_EQ(tensor.image_extents(), ref_image_extents)
              << "Image extents mismatch for texture storage with layout="
              << static_cast<int>(config.layout);
        }
      }
    }
  }
}

TEST_F(VulkanComputeAPITest, tensor_layout_metadata_test_against_golden) {
  // Test with hardcoded golden values for specific test cases.
  // This complements the reference implementation test by providing concrete
  // examples with known-good values.

  struct TestCase {
    std::vector<int64_t> sizes;
    vkapi::ScalarType dtype;
    utils::GPUMemoryLayout layout;
    // Expected values for both buffer and texture storage
    std::vector<int64_t> expected_dim_order;
    std::vector<int64_t> expected_padded_sizes_buffer;
    std::vector<int64_t> expected_padded_sizes_texture;
    std::vector<int64_t> expected_strides_buffer;
    int64_t expected_physical_numel_buffer;
    int64_t expected_physical_numel_texture;
    utils::uvec3 expected_image_extents;
  };

  std::vector<TestCase> test_cases = {
      // 1D tensor [7] with width packed, float dtype
      {/* sizes */ {7},
       /* dtype */ vkapi::kFloat,
       /* layout */ utils::kWidthPacked,
       /* expected_dim_order */ {0},
       /* expected_padded_sizes_buffer */ {1, 1, 1, 8},
       /* expected_padded_sizes_texture */ {1, 1, 1, 8},
       /* expected_strides_buffer */ {1},
       /* expected_physical_numel_buffer */ 8,
       /* expected_physical_numel_texture */ 8,
       /* expected_image_extents */ {2, 1, 1}},

      // 1D tensor [13] with width packed, float dtype
      {/* sizes */ {13},
       /* dtype */ vkapi::kFloat,
       /* layout */ utils::kWidthPacked,
       /* expected_dim_order */ {0},
       /* expected_padded_sizes_buffer */ {1, 1, 1, 16},
       /* expected_padded_sizes_texture */ {1, 1, 1, 16},
       /* expected_strides_buffer */ {1},
       /* expected_physical_numel_buffer */ 16,
       /* expected_physical_numel_texture */ 16,
       /* expected_image_extents */ {4, 1, 1}},

      // 1D tensor [7] with channels packed, float dtype
      // C dimension (implicit, size 1) is padded to 4 and is innermost
      {/* sizes */ {7},
       /* dtype */ vkapi::kFloat,
       /* layout */ utils::kChannelsPacked,
       /* expected_dim_order */ {0},
       /* expected_padded_sizes_buffer */ {1, 4, 1, 7},
       /* expected_padded_sizes_texture */ {1, 4, 1, 7},
       /* expected_strides_buffer */ {4},
       /* expected_physical_numel_buffer */ 28,
       /* expected_physical_numel_texture */ 28,
       /* expected_image_extents */ {7, 1, 1}},

      // 2D tensor [5, 7] with width packed, float dtype
      {/* sizes */ {5, 7},
       /* dtype */ vkapi::kFloat,
       /* layout */ utils::kWidthPacked,
       /* expected_dim_order */ {0, 1},
       /* expected_padded_sizes_buffer */ {1, 1, 5, 8},
       /* expected_padded_sizes_texture */ {1, 1, 5, 8},
       /* expected_strides_buffer */ {8, 1},
       /* expected_physical_numel_buffer */ 40,
       /* expected_physical_numel_texture */ 40,
       /* expected_image_extents */ {2, 5, 1}},

      // 3D tensor [3, 5, 7] with channels packed, float dtype
      {/* sizes */ {3, 5, 7},
       /* dtype */ vkapi::kFloat,
       /* layout */ utils::kChannelsPacked,
       /* expected_dim_order */ {1, 2, 0},
       /* expected_padded_sizes_buffer */ {1, 4, 5, 7},
       /* expected_padded_sizes_texture */ {1, 4, 5, 7},
       /* expected_strides_buffer */ {1, 7 * 4, 4},
       /* expected_physical_numel_buffer */ 140,
       /* expected_physical_numel_texture */ 140,
       /* expected_image_extents */ {7, 5, 1}},

      // 4D tensor [2, 3, 5, 7] with height packed, float dtype
      {/* sizes */ {2, 3, 5, 7},
       /* dtype */ vkapi::kFloat,
       /* layout */ utils::kHeightPacked,
       /* expected_dim_order */ {0, 1, 3, 2},
       /* expected_padded_sizes_buffer */ {2, 3, 8, 7},
       /* expected_padded_sizes_texture */ {2, 3, 8, 7},
       /* expected_strides_buffer */ {3 * 8 * 7, 8 * 7, 1, 8},
       /* expected_physical_numel_buffer */ 336,
       /* expected_physical_numel_texture */ 336,
       /* expected_image_extents */ {7, 2, 6}},

      // 3D tensor [8, 12, 16] with packed int8 4W layout
      {/* sizes */ {8, 12, 16},
       /* dtype */ vkapi::kChar,
       /* layout */ utils::kPackedInt8_4W,
       /* expected_dim_order */ {0, 1, 2},
       /* expected_padded_sizes_buffer */ {1, 8, 12, 16},
       /* expected_padded_sizes_texture */ {1, 8, 12, 16},
       /* expected_strides_buffer */ {},
       /* expected_physical_numel_buffer */ 384,
       /* expected_physical_numel_texture */ 384,
       /* expected_image_extents */ {1, 12, 8}},

      // 3D tensor [8, 12, 16] with packed int8 4W4C block layout
      {/* sizes */ {8, 12, 16},
       /* dtype */ vkapi::kChar,
       /* layout */ utils::kPackedInt8_4W4C,
       /* expected_dim_order */ {1, 2, 0},
       /* expected_padded_sizes_buffer */ {1, 8, 12, 16},
       /* expected_padded_sizes_texture */ {1, 8, 12, 16},
       /* expected_strides_buffer */ {},
       /* expected_physical_numel_buffer */ 384,
       /* expected_physical_numel_texture */ 384,
       /* expected_image_extents */ {4, 12, 2}},

      // 3D tensor [9, 13, 17] with packed int8 4C layout (odd sizes)
      // For texture, packed_dim (channels) is padded to multiple of 16
      {/* sizes */ {9, 13, 17},
       /* dtype */ vkapi::kChar,
       /* layout */ utils::kPackedInt8_4C,
       /* expected_dim_order */ {1, 2, 0},
       /* expected_padded_sizes_buffer */ {1, 12, 13, 17},
       /* expected_padded_sizes_texture */ {1, 16, 13, 17},
       /* expected_strides_buffer */ {},
       /* expected_physical_numel_buffer */ 663,
       /* expected_physical_numel_texture */ 884,
       /* expected_image_extents */ {17, 13, 1}},

      // 3D tensor [9, 13, 17] with packed int8 4H4W block layout (odd sizes)
      {/* sizes */ {9, 13, 17},
       /* dtype */ vkapi::kChar,
       /* layout */ utils::kPackedInt8_4H4W,
       /* expected_dim_order */ {0, 1, 2},
       /* expected_padded_sizes_buffer */ {1, 9, 16, 20},
       /* expected_padded_sizes_texture */ {1, 9, 16, 20},
       /* expected_strides_buffer */ {},
       /* expected_physical_numel_buffer */ 720,
       /* expected_physical_numel_texture */ 720,
       /* expected_image_extents */ {5, 4, 9}},

      // 3D tensor [9, 13, 17] with packed int8 4C1W block-transposed layout
      // packed_dim = channels (2), outer_packed_dim = width (0)
      // block_transposed = true, so dim_order swaps: [1, 0, 2] instead of
      // [1, 2, 0] Channels padded to 12 (multiple of 4), width padded to 20
      // (multiple of 4)
      {/* sizes */ {9, 13, 17},
       /* dtype */ vkapi::kChar,
       /* layout */ utils::kPackedInt8_4C1W,
       /* expected_dim_order */ {1, 0, 2},
       /* expected_padded_sizes_buffer */ {1, 12, 13, 17},
       /* expected_padded_sizes_texture */ {1, 16, 13, 17},
       /* expected_strides_buffer */ {},
       /* expected_physical_numel_buffer */ 663,
       /* expected_physical_numel_texture */ 884,
       /* expected_image_extents */ {17, 13, 1}},

      // 4D tensor [2, 8, 12, 16] with packed int8 4C1W block-transposed layout
      // Tests 4D case with block_transposed = true
      {/* sizes */ {2, 8, 12, 16},
       /* dtype */ vkapi::kChar,
       /* layout */ utils::kPackedInt8_4C1W,
       /* expected_dim_order */ {0, 2, 1, 3},
       /* expected_padded_sizes_buffer */ {2, 8, 12, 16},
       /* expected_padded_sizes_texture */ {2, 16, 12, 16},
       /* expected_strides_buffer */ {},
       /* expected_physical_numel_buffer */ 768,
       /* expected_physical_numel_texture */ 1536,
       /* expected_image_extents */ {16, 12, 2}},
  };

  for (size_t i = 0; i < test_cases.size(); ++i) {
    const auto& tc = test_cases[i];

    // Test with buffer storage
    {
      vTensor tensor_buffer(
          context(),
          tc.sizes,
          tc.dtype,
          utils::kBuffer,
          tc.layout,
          /*allocate_memory = */ false);

      // Verify dtype (kChar -> kInt8x4)
      vkapi::ScalarType expected_dtype = tc.dtype;
      if (tc.dtype == vkapi::kChar) {
        expected_dtype = vkapi::kInt8x4;
      }
      ASSERT_EQ(tensor_buffer.dtype(), expected_dtype)
          << "Test case " << i << ": Buffer dtype mismatch";

      // Verify dim_order
      ASSERT_TRUE(tensor_buffer.dim_order() == tc.expected_dim_order)
          << "Test case " << i << ": Buffer dim_order mismatch"
          << " (expected size: " << tc.expected_dim_order.size()
          << ", actual size: " << tensor_buffer.dim_order().size() << ")";

      // Verify padded_sizes
      ASSERT_TRUE(
          tensor_buffer.padded_sizes() == tc.expected_padded_sizes_buffer)
          << "Test case " << i << ": Buffer padded_sizes mismatch";

      // Verify strides (only for float dtype)
      if (tc.dtype == vkapi::kFloat && !tc.expected_strides_buffer.empty()) {
        ASSERT_TRUE(tensor_buffer.strides() == tc.expected_strides_buffer)
            << "Test case " << i << ": Buffer strides mismatch";
      }

      // Verify physical_numel
      ASSERT_EQ(
          tensor_buffer.physical_numel(), tc.expected_physical_numel_buffer)
          << "Test case " << i << ": Buffer physical_numel mismatch";
    }

    // Test with texture storage
    {
      vTensor tensor_texture(
          context(),
          tc.sizes,
          tc.dtype,
          utils::kTexture3D,
          tc.layout,
          /*allocate_memory = */ false);

      // Verify dtype (kChar -> kInt8x4)
      vkapi::ScalarType expected_dtype = tc.dtype;
      if (tc.dtype == vkapi::kChar) {
        expected_dtype = vkapi::kInt8x4;
      }
      ASSERT_EQ(tensor_texture.dtype(), expected_dtype)
          << "Test case " << i << ": Texture dtype mismatch";

      // Verify dim_order (texture doesn't use dim_order, but it's still
      // computed)
      ASSERT_TRUE(tensor_texture.dim_order() == tc.expected_dim_order)
          << "Test case " << i << ": Texture dim_order mismatch";

      // Verify padded_sizes
      ASSERT_TRUE(
          tensor_texture.padded_sizes() == tc.expected_padded_sizes_texture)
          << "Test case " << i << ": Texture padded_sizes mismatch";

      // Verify axis_map
      std::vector<int64_t> expected_axis_map = {0, 1, 2, 2};
      ASSERT_TRUE(tensor_texture.axis_map() == expected_axis_map)
          << "Test case " << i << ": Texture axis_map mismatch";

      // Verify physical_numel
      ASSERT_EQ(
          tensor_texture.physical_numel(), tc.expected_physical_numel_texture)
          << "Test case " << i << ": Texture physical_numel mismatch";

      // Verify image_extents
      ASSERT_EQ(tensor_texture.image_extents(), tc.expected_image_extents)
          << "Test case " << i << ": Texture image_extents mismatch"
          << " (expected: [" << tc.expected_image_extents[0] << ", "
          << tc.expected_image_extents[1] << ", "
          << tc.expected_image_extents[2] << "], got: ["
          << tensor_texture.image_extents()[0] << ", "
          << tensor_texture.image_extents()[1] << ", "
          << tensor_texture.image_extents()[2] << "])";
    }
  }
}

// Test that texture-backed tensors can serve all metadata UBO requests
// (sizes, strides, dim_order, numel, logical_limits) without exceeding the
// pre-allocated UBO budget. This is a regression test for an issue where
// calculate_max_ubo_nbytes() only allocated 2 fields for texture tensors
// (sizes + logical_limits), but operators like Linear/MatMul unconditionally
// request strides_ubo() and numel_ubo() on all tensors regardless of storage
// type, causing an assertion failure:
//   "Uniform data allocation has exceeded Tensor uniform buffer size"
TEST_F(VulkanComputeAPITest, texture_tensor_ubo_metadata_budget_test) {
  // Create a texture-backed tensor (the default for most Vulkan ops)
  std::vector<int64_t> sizes = {4, 8, 8};
  vTensor texture_tensor = vTensor(
      context(),
      sizes,
      vkapi::kFloat,
      utils::StorageType::TEXTURE_3D,
      utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED);

  // These two UBOs are within the original 2-field texture budget:
  // Field 1: sizes (ivec4)
  EXPECT_NO_THROW(texture_tensor.sizes_ubo());
  // Field 2: logical_limits (uvec3)
  EXPECT_NO_THROW(texture_tensor.logical_limits_ubo());

  // These UBOs exceed the original 2-field texture budget but are
  // unconditionally requested by ops like Linear, MatMul, etc.
  // Without the fix, these will trigger:
  //   VK_CHECK_COND((uniforms_size_ + ubo_nbytes) <= max_ubo_nbytes_)
  // Field 3: strides (ivec4) - FAILS without fix
  EXPECT_NO_THROW(texture_tensor.strides_ubo());
  // Field 4: numel (int32) - FAILS without fix
  EXPECT_NO_THROW(texture_tensor.numel_ubo());
  // Field 5: dim_order (ivec4) - FAILS without fix
  EXPECT_NO_THROW(texture_tensor.dim_order_ubo());

  // Also verify a buffer-backed tensor still works (should always have had
  // enough budget for all 4+ fields)
  vTensor buffer_tensor = vTensor(
      context(),
      sizes,
      vkapi::kFloat,
      utils::StorageType::BUFFER,
      utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED);

  EXPECT_NO_THROW(buffer_tensor.sizes_ubo());
  EXPECT_NO_THROW(buffer_tensor.strides_ubo());
  EXPECT_NO_THROW(buffer_tensor.dim_order_ubo());
  EXPECT_NO_THROW(buffer_tensor.numel_ubo());
}

TEST_F(VulkanComputeAPITest, view_of_view_test) {
  constexpr int N = 3;
  constexpr int C = 5;
  constexpr int H = 17;
  constexpr int W = 19;

  std::vector<int64_t> sizes = {N, C, H, W};

  vTensor t1 = vTensor(
      context(), sizes, vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked);

  vTensor t2 = vTensor(t1);
  EXPECT_TRUE(t2.sizes() == sizes);
  vTensor t3 = vTensor(t2);
  EXPECT_TRUE(t2.sizes() == sizes);

  t2.virtual_transpose(1, 2);
  std::vector<int64_t> expected_t2_sizes = {N, H, C, W};
  EXPECT_TRUE(t2.sizes() == expected_t2_sizes);

  // Because t3 was created before t2's metadata was updated, we need to first
  // update t3's metadata to match t2's metadata. Then the transpose will yield
  // the correct metadata.
  t3.virtual_clone(t2);
  t3.virtual_transpose(2, 3);
  std::vector<int64_t> expected_t3_sizes = {N, H, W, C};
  EXPECT_TRUE(t3.sizes() == expected_t3_sizes);
}

utils::ivec3 make_temp_ivec3(int x, int y, int z) {
  return utils::ivec3{x, y, z};
}

TEST_F(VulkanComputeAPITest, vec_test) {
  {
    utils::vec3 v3({1, 2, 3});
    ASSERT_TRUE(v3[0] == 1);
    ASSERT_TRUE(v3[1] == 2);
    ASSERT_TRUE(v3[2] == 3);
    v3 = {4, 5, 6};
    ASSERT_TRUE(v3[0] == 4);
    ASSERT_TRUE(v3[1] == 5);
    ASSERT_TRUE(v3[2] == 6);
  }

  {
    utils::uvec4 uv4({4, 3, 2, 1});
    ASSERT_TRUE(uv4[0] == 4);
    ASSERT_TRUE(uv4[1] == 3);
    ASSERT_TRUE(uv4[2] == 2);
    ASSERT_TRUE(uv4[3] == 1);
    uv4 = {11, 13, 12, 88};
    ASSERT_TRUE(uv4[0] == 11);
    ASSERT_TRUE(uv4[1] == 13);
    ASSERT_TRUE(uv4[2] == 12);
    ASSERT_TRUE(uv4[3] == 88);
  }

  // Test copy from same type
  {
    utils::ivec3 v{5, 6, 8};
    utils::ivec3 v2 = v;

    ASSERT_TRUE(v2[0] == 5);
    ASSERT_TRUE(v2[1] == 6);
    ASSERT_TRUE(v2[2] == 8);
  }

  // Test copy from different type
  {
    utils::uvec3 v{5, 6, 8};
    utils::ivec3 v2 = v;

    ASSERT_TRUE(v2[0] == 5);
    ASSERT_TRUE(v2[1] == 6);
    ASSERT_TRUE(v2[2] == 8);
  }

  // Test construction from temporary vec
  {
    utils::uvec3 v{make_temp_ivec3(4, 5, 10)};
    ASSERT_TRUE(v[0] == 4);
    ASSERT_TRUE(v[1] == 5);
    ASSERT_TRUE(v[2] == 10);
  }

  // Test initialization from temporary vec
  {
    utils::uvec3 v = make_temp_ivec3(4, 5, 10);
    ASSERT_TRUE(v[0] == 4);
    ASSERT_TRUE(v[1] == 5);
    ASSERT_TRUE(v[2] == 10);
  }
}

TEST_F(VulkanComputeAPITest, retrieve_custom_shader_test) {
  // Try to get shader from custom shader library
  const vkapi::ShaderInfo& kernel = VK_KERNEL(test_shader);

  ASSERT_TRUE(kernel.kernel_name == "test_shader");
}

TEST_F(VulkanComputeAPITest, spec_var_classes_test) {
  // Check equality operator
  ASSERT_TRUE(SV(1.5f) == SV(1.5f));
  ASSERT_FALSE(SV(15.0f) == SV(15));
  ASSERT_FALSE(SV(1u) == SV(true));

  size_t sv_size = sizeof(vkapi::SpecVar);

  vkapi::SpecVarList spec_vars = {};
  ASSERT_TRUE(spec_vars.size() == 0);
  spec_vars = {SV(1.1f), SV(32), SV(45)};
  ASSERT_TRUE(spec_vars.size() == 3);
  vkapi::SpecVarList spec_vars_other = {SV(2.6f), SV(true), SV(78u), SV(5.5f)};
  spec_vars.append(spec_vars_other);
  ASSERT_TRUE(spec_vars.size() == 7);

  // Check validity of the data
  const vkapi::SpecVar* data = spec_vars.data();
  ASSERT_TRUE(*(reinterpret_cast<const float*>(data + 3)) == 2.6f);
  ASSERT_TRUE(*(reinterpret_cast<const int32_t*>(data + 1)) == 32);
  ASSERT_TRUE(*(reinterpret_cast<const int32_t*>(data + 5)) == 78u);

  // Check validity of the map entries
  std::vector<VkSpecializationMapEntry> entries =
      spec_vars.generate_map_entries();

  for (size_t i = 0; i < spec_vars.size(); ++i) {
    ASSERT_TRUE(entries[i].constantID == i);
    ASSERT_TRUE(entries[i].offset == sv_size * i);
    ASSERT_TRUE(entries[i].size == sizeof(VkBool32));
  }

  const vkapi::SpecVarList bool_vars{SV(false), SV(true)};
  const auto bool_entries = bool_vars.generate_map_entries();
  ASSERT_EQ(bool_entries[0].size, sizeof(VkBool32));
  ASSERT_EQ(bool_entries[1].size, sizeof(VkBool32));
  ASSERT_EQ(bool_vars.at(0).value.as_bool, VK_FALSE);
  ASSERT_EQ(bool_vars.at(1).value.as_bool, VK_TRUE);

  // Check copy
  vkapi::SpecVarList spec_vars_copy(spec_vars);
  ASSERT_TRUE(spec_vars_copy.size() == 7);

  // Check validity of the copied data
  const vkapi::SpecVar* copy_data = spec_vars_copy.data();
  ASSERT_TRUE(copy_data[4].value.as_bool == VK_TRUE);
  ASSERT_TRUE(*(reinterpret_cast<const int32_t*>(copy_data + 2)) == 45);
  ASSERT_TRUE(*(reinterpret_cast<const float*>(copy_data + 6)) == 5.5f);
}

TEST_F(VulkanComputeAPITest, spec_var_shader_test) {
  size_t len = 16;
  StagingBuffer buffer(
      context(), vkapi::kFloat, len, vkapi::CopyDirection::DEVICE_TO_HOST);

  float scale = 3.0f;
  float offset = 1.5f;

  {
    ParamsBuffer params(context(), int32_t(len));
    uint32_t len_div4 = utils::div_up(uint32_t(len), uint32_t(4));
    vkapi::PipelineBarrier pipeline_barrier{};
    context()->submit_compute_job(
        VK_KERNEL(fill_buffer),
        pipeline_barrier,
        GlobalWorkGrid({64u, 1u, 1u}, kExplicitWorkGrid),
        LocalWorkGroup(len_div4, 1u, 1u),
        {SV(scale), SV(offset)},
        VK_NULL_HANDLE,
        0,
        buffer.buffer(),
        params.buffer());
  }

  submit_to_gpu();

  std::vector<float> data(len);
  buffer.copy_to(data.data(), buffer.nbytes());

  for (size_t i = 0; i < len; ++i) {
    CHECK_VALUE(data, i, scale * i + offset);
  }
}

TEST_F(VulkanComputeAPITest, half_texture_store_rounds_to_nearest_even) {
  if (!context()->adapter_ptr()->has_full_float16_buffers_support()) {
    GTEST_SKIP() << "kHalf tensors are stored as float32 on this device";
  }
  // Ties, their neighbors, f16 subnormals and values at and past the largest
  // f16, where rounding toward zero differs from rounding to nearest even.
  const std::vector<float> values = {
      1.0f + 0x1p-11f,
      1.0f + 0x3p-11f,
      -(1.0f + 0x3p-11f),
      std::nextafter(1.0f + 0x1p-11f, 0.0f),
      std::nextafter(1.0f + 0x1p-11f, 2.0f),
      0x1p-25f,
      0x3p-25f,
      std::nextafter(0x1p-25f, 0.0f),
      0x1.ffcp-15f,
      -0x1.0p-24f,
      65504.0f,
      65519.0f,
      65520.0f,
      -65520.0f,
      1e6f,
      -1e6f,
  };

  struct Params final {
    utils::ivec3 size;
    int32_t fill;
    utils::vec4 values;
  };

  for (size_t i = 0; i < values.size(); i += 4) {
    vTensor a(
        context(),
        {4, 1, 1},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    Params block{
        {1, 1, 1},
        0,
        {values[i], values[i + 1], values[i + 2], values[i + 3]},
    };
    ParamsBuffer params(context(), block);

    vkapi::PipelineBarrier pipeline_barrier{};
    context()->submit_compute_job(
        VK_KERNEL(fill_texture__test_half),
        pipeline_barrier,
        GlobalWorkGrid({1u, 1u, 1u}, kExplicitWorkGrid),
        LocalWorkGroup(1u, 1u, 1u),
        {},
        VK_NULL_HANDLE,
        0,
        a.image(
            pipeline_barrier,
            vkapi::PipelineStage::COMPUTE,
            vkapi::MemoryAccessType::WRITE),
        params.buffer());

    const std::vector<float> out = extract_vtensor(a);
    for (size_t j = 0; j < 4; ++j) {
      const float expected = float(executorch::aten::Half(values[i + j]));
      // Some devices (Adreno 740 and 750) flush f16 subnormals to zero in the
      // image store's format conversion, after the shader has rounded.
      const bool flushed = expected != 0.0f && std::abs(expected) < 0x1p-14f &&
          out[j] == 0.0f && std::signbit(out[j]) == std::signbit(expected);
      if (!flushed) {
        EXPECT_EQ(out[j], expected) << "input " << values[i + j];
      }
    }
  }
}

TEST_F(VulkanComputeAPITest, update_params_between_submit) {
  context()->set_cmd(/*reusable = */ true);
  std::vector<int64_t> sizes = {4, 4, 2};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);

  std::string kernel_name("fill_texture__test");
  add_dtype_suffix(kernel_name, a.dtype());

  struct Params final {
    utils::ivec3 size;
    int32_t fill;
    utils::vec4 values;
  };

  Params block{
      {2, 4, 1},
      0,
      {5.0, 5.0, 5.0, 5.0},
  };

  ParamsBuffer params(context(), block);

  {
    vkapi::PipelineBarrier pipeline_barrier{};
    vkapi::SpecVarList specialization_constants = {};
    context()->submit_compute_job(
        VK_KERNEL_FROM_STR(kernel_name),
        pipeline_barrier,
        GlobalWorkGrid({4u, 4u, 4u}, kExplicitWorkGrid),
        LocalWorkGroup(4u, 4u, 4u),
        specialization_constants,
        VK_NULL_HANDLE,
        0,
        a.image(
            pipeline_barrier,
            vkapi::PipelineStage::COMPUTE,
            vkapi::MemoryAccessType::WRITE),
        params.buffer());
  }

  StagingBuffer staging_buffer(
      context(),
      vkapi::kFloat,
      a.staging_buffer_numel(),
      vkapi::CopyDirection::DEVICE_TO_HOST);
  record_image_to_nchw_op(context(), a, staging_buffer.buffer());

  submit_to_gpu();
  check_staging_buffer(staging_buffer, 5.0f);

  Params new_block{
      {2, 4, 1},
      0,
      {4.0, 4.0, 4.0, 4.0},
  };

  params.update(new_block);

  submit_to_gpu();
  check_staging_buffer(staging_buffer, 4.0f);
}

template <typename T, vkapi::ScalarType dtype>
void test_storage_buffer_type(const size_t len) {
  StagingBuffer buffer(
      context(), dtype, len, vkapi::CopyDirection::DEVICE_TO_HOST);

  std::string kernel_name("idx_fill_buffer");
  switch (buffer.dtype()) {
    case vkapi::kFloat:
      kernel_name += "_float";
      break;
    case vkapi::kHalf:
      kernel_name += "_half";
      break;
    case vkapi::kQInt8:
      kernel_name += "_int8";
      break;
    case vkapi::kQUInt8:
      kernel_name += "_uint8";
      break;
    default:
      throw std::runtime_error("Unsupported dtype");
      break;
  }

  ParamsBuffer params(context(), int32_t(len));

  {
    uint32_t len_div4 = utils::div_up(uint32_t(len), uint32_t(4));
    vkapi::PipelineBarrier pipeline_barrier{};
    vkapi::SpecVarList specialization_constants = {};
    context()->submit_compute_job(
        VK_KERNEL_FROM_STR(kernel_name),
        pipeline_barrier,
        GlobalWorkGrid({64u, 1u, 1u}, kExplicitWorkGrid),
        LocalWorkGroup(len_div4, 1u, 1u),
        specialization_constants,
        VK_NULL_HANDLE,
        0,
        buffer.buffer(),
        params.buffer());
  }

  submit_to_gpu();

  std::vector<T> data(len);

  if (dtype == vkapi::kHalf && buffer.dtype() == vkapi::kFloat) {
    buffer.cast_float_to_half_and_copy_to(
        reinterpret_cast<uint16_t*>(data.data()), data.size());
  } else {
    VK_CHECK_COND(dtype == buffer.dtype());
    buffer.copy_to(data.data(), buffer.nbytes());
  }

  for (size_t i = 0; i < len; ++i) {
    CHECK_VALUE(data, i, T(i));
  }
}

TEST_F(VulkanComputeAPITest, test_buffer_float) {
  test_storage_buffer_type<float, vkapi::kFloat>(16);
}

TEST_F(VulkanComputeAPITest, test_buffer_float16) {
  test_storage_buffer_type<executorch::aten::Half, vkapi::kHalf>(16);
}

TEST_F(VulkanComputeAPITest, test_buffer_int8) {
  if (!context()->adapter_ptr()->has_full_int8_buffers_support()) {
    GTEST_SKIP();
  }
  test_storage_buffer_type<int8_t, vkapi::kQInt8>(16);
}

TEST_F(VulkanComputeAPITest, test_zero_size_tensor) {
  // Simple test that performs a + b -> c

  std::vector<int64_t> sizes = {0, 5, 7};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);
  vTensor b = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);
  vTensor c = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);

  // Fill input tensors
  fill_vtensor(a, 2.5f);
  fill_vtensor(b, 1.5f);

  // a + b -> c
  record_binary_op(context(), "add", a, b, c);

  // Extract output tensor
  std::vector<float> data_out = extract_vtensor(c);

  // Assert all tensors are empty
  ASSERT_TRUE(a.numel() == 0);
  ASSERT_TRUE(b.numel() == 0);
  ASSERT_TRUE(c.numel() == 0);
  ASSERT_TRUE(a.nbytes() == 0);
  ASSERT_TRUE(b.nbytes() == 0);
  ASSERT_TRUE(c.nbytes() == 0);

  // Check output
  for (size_t i = 0; i < data_out.size(); ++i) {
    CHECK_VALUE(data_out, i, 4.0f);
  }
}

template <typename T>
void run_buffer_tensor_sanity_check(vTensor& tensor) {
  fill_vtensor(tensor, 0.0f, true);

  record_scalar_add_buffer(context(), tensor, 2.0f);
  std::vector<float> data_out = extract_vtensor(tensor);

  // Check output
  for (size_t i = 0; i < tensor.numel(); ++i) {
    CHECK_VALUE(data_out, i, i + 2.0f);
  }
}

TEST_F(VulkanComputeAPITest, buffer_tensor_sanity_check) {
  for (const auto& sizes : standard_sizes_to_test) {
    for (const auto& dtype : {vkapi::kFloat, vkapi::kHalf, vkapi::kChar}) {
      if (dtype == vkapi::kHalf &&
          !context()->adapter_ptr()->has_full_float16_buffers_support()) {
        continue;
      }
      if (dtype == vkapi::kHalf && utils::multiply_integers(sizes) >= 2048) {
        continue;
      }
      if (dtype == vkapi::kChar &&
          !context()->adapter_ptr()->has_full_int8_buffers_support()) {
        continue;
      }
      if (dtype == vkapi::kChar && utils::multiply_integers(sizes) >= 128) {
        continue;
      }
      for (const auto& layout :
           {utils::kWidthPacked,
            utils::kHeightPacked,
            utils::kChannelsPacked}) {
        vTensor a = vTensor(context(), sizes, dtype, utils::kBuffer, layout);
        switch (dtype) {
          case vkapi::kFloat:
            run_buffer_tensor_sanity_check<float>(a);
            break;
          case vkapi::kHalf:
            run_buffer_tensor_sanity_check<executorch::aten::Half>(a);
            break;
          case vkapi::kChar:
            run_buffer_tensor_sanity_check<int8_t>(a);
            break;
          default:
            VK_THROW("Unsupported dtype");
        }
      }
    }
  }
}

TEST_F(VulkanComputeAPITest, texture_add_sanity_check) {
  // Simple test that performs a + b -> c

  std::vector<int64_t> sizes = {4, 4, 1};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);
  vTensor b = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);
  vTensor c = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);

  // Fill input tensors
  fill_vtensor(a, 2.5f);
  fill_vtensor(b, 1.5f);

  // a + b -> c
  record_binary_op(context(), "add", a, b, c);

  // Extract output tensor
  std::vector<float> data_out = extract_vtensor(c);

  // Check output
  for (size_t i = 0; i < data_out.size(); ++i) {
    CHECK_VALUE(data_out, i, 4.0f);
  }
}

TEST_F(VulkanComputeAPITest, tensor_alias_test) {
  for (utils::StorageType storage_type : {utils::kTexture3D, utils::kBuffer}) {
    std::vector<int64_t> sizes = {9, 9};

    const size_t alloc_count_before = get_vma_allocation_count();

    vTensor original = vTensor(context(), sizes, vkapi::kFloat, storage_type);

    vTensor copy = vTensor(original);

    // Two tensors but only one additional allocation.
    EXPECT_TRUE(get_vma_allocation_count() == alloc_count_before + 1);
    EXPECT_TRUE(copy.is_view_of(original));

    // Fill original tensor with some data
    fill_vtensor(original, 2.5f, true);

    std::vector<float> data_out(copy.staging_buffer_numel());
    // Extract the copy tensor; should contain the data of the original tensor
    extract_vtensor(copy, data_out);

    for (size_t i = 0; i < original.numel(); ++i) {
      CHECK_VALUE(data_out, i, 2.5f + i);
    }
  }
}

TEST_F(VulkanComputeAPITest, texture_deferred_allocation_test) {
  // This test is the same as texture_add_sanity_check, except that the tensor
  // memory is allocated in a deferred fashion

  std::vector<int64_t> sizes = {4, 4, 1};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);
  vTensor b = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);
  vTensor c = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);

  // No allocations made so far
  EXPECT_TRUE(get_vma_allocation_count() == 0);

  std::vector<float> data_a(a.staging_buffer_numel());
  std::fill(data_a.begin(), data_a.end(), 2.5f);
  std::vector<float> data_b(b.staging_buffer_numel());
  std::fill(data_b.begin(), data_b.end(), 1.5f);

  // Allocate memory at the last possible opportunity
  vkapi::Allocation a_mem = allocate_memory_for(a);
  a.image().bind_allocation(a_mem);
  vkapi::Allocation b_mem = allocate_memory_for(b);
  b.image().bind_allocation(b_mem);
  vkapi::Allocation c_mem = allocate_memory_for(c);
  c.image().bind_allocation(c_mem);

  // One allocation for each tensor
  EXPECT_TRUE(get_vma_allocation_count() == 3);

  fill_vtensor(a, data_a);
  fill_vtensor(b, data_b);

  record_binary_op(context(), "add", a, b, c);

  std::vector<float> data_c(c.staging_buffer_numel());
  extract_vtensor(c, data_c);

  for (size_t i = 0; i < data_c.size(); ++i) {
    CHECK_VALUE(data_c, i, 4.0f);
  }
}

TEST_F(VulkanComputeAPITest, texture_resource_aliasing_test) {
  // This test performs the following operations:
  // 1. a + b -> c
  // 2. c + d -> e
  // and share memory between tensors whenever possible.

  std::vector<int64_t> sizes = {4, 4, 1};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);
  vTensor b = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);
  vTensor c = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);
  vTensor d = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);
  vTensor e = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);

  // No allocations made so far
  EXPECT_TRUE(get_vma_allocation_count() == 0);

  // a and d can share the same memory allocation
  vkapi::Allocation a_d_mem = allocate_memory_for(a);
  a.image().bind_allocation(a_d_mem);
  d.image().bind_allocation(a_d_mem);
  // b and e can share the same memory allocation
  vkapi::Allocation b_e_mem = allocate_memory_for(b);
  b.image().bind_allocation(b_e_mem);
  e.image().bind_allocation(b_e_mem);
  // c must have its own memory allocation
  vkapi::Allocation c_mem = allocate_memory_for(c);
  c.image().bind_allocation(c_mem);

  // 3 allocations should be made
  EXPECT_TRUE(get_vma_allocation_count() == 3);

  // Specify input data
  std::vector<float> data_a(a.staging_buffer_numel());
  std::fill(data_a.begin(), data_a.end(), 2.5f);
  std::vector<float> data_b(b.staging_buffer_numel());
  std::fill(data_b.begin(), data_b.end(), 1.5f);
  std::vector<float> data_d(b.staging_buffer_numel());
  std::fill(data_d.begin(), data_d.end(), 1.0f);

  // First, fill a and b with data
  fill_vtensor(a, data_a);
  fill_vtensor(b, data_b);

  // a + b -> c
  record_binary_op(context(), "add", a, b, c);

  // Now d can be filled with data
  fill_vtensor(d, data_d);

  // c + d -> e
  record_binary_op(context(), "add", c, d, e);

  // Extract data from e
  std::vector<float> data_e(e.staging_buffer_numel());
  extract_vtensor(e, data_e);

  // Sanity check that the values are correct
  for (size_t i = 0; i < data_e.size(); ++i) {
    CHECK_VALUE(data_e, i, 5.0f);
  }
}

TEST_F(VulkanComputeAPITest, resource_bind_twice_fails) {
  // Check that binding a resource that already has memory associated with it
  // fails

  std::vector<int64_t> sizes = {4, 4, 1};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);

  // Try to double bind a resource, which should fail
  vkapi::Allocation a_mem = allocate_memory_for(a);
  EXPECT_THROW(a.image().bind_allocation(a_mem), vkapi::Error);
}

TEST_F(VulkanComputeAPITest, resource_destructor_non_owning_memory) {
  // Check that the destructor of a vTensor that does not own its memory
  // does not free the memory

  vkapi::Allocation memory;

  // Default Allocation constructor should not allocate memory
  EXPECT_TRUE(get_vma_allocation_count() == 0);

  std::vector<int64_t> sizes = {4, 4, 1};
  {
    vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);

    memory = allocate_memory_for(a);
    EXPECT_TRUE(get_vma_allocation_count() == 1);
    a.image().bind_allocation(memory);
  }

  // Check that the memory is still allocated
  EXPECT_TRUE(get_vma_allocation_count() == 1);
}

TEST_F(VulkanComputeAPITest, use_non_bound_textures_fails) {
  // Try to encode a command buffer with a vTensor that does not have
  // memory

  std::vector<int64_t> sizes = {4, 4, 1};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ false);

  // No allocations yet
  EXPECT_TRUE(get_vma_allocation_count() == 0);

  std::vector<float> data_a(a.staging_buffer_numel());
  std::fill(data_a.begin(), data_a.end(), 2.5f);

  // Encoding a command buffer with a vTensor without memory should throw
  EXPECT_THROW(fill_vtensor(a, data_a), vkapi::Error);
}

TEST_F(VulkanComputeAPITest, buffer_resize_checks_padded_capacity) {
  vTensor tensor(
      context(), {2, 4}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  EXPECT_THROW(tensor.virtual_resize({8, 1}), vkapi::Error);
  EXPECT_EQ(tensor.sizes(), (std::vector<int64_t>{2, 4}));
  EXPECT_EQ(tensor.physical_numel(), 8);
  EXPECT_NO_THROW(tensor.virtual_resize({1, 8}));
  EXPECT_EQ(tensor.physical_numel(), 8);
}

TEST_F(VulkanComputeAPITest, buffer_reconfigure_checks_padded_capacity) {
  vTensor tensor(
      context(), {2, 4}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  EXPECT_THROW(tensor.virtual_reconfigure({8, 1}, {0, 1}), vkapi::Error);
  EXPECT_EQ(tensor.sizes(), (std::vector<int64_t>{2, 4}));
  EXPECT_EQ(tensor.physical_numel(), 8);
  EXPECT_NO_THROW(tensor.virtual_reconfigure({1, 2, 4}, {0, 1, 2}));
  EXPECT_EQ(tensor.physical_numel(), 8);
}

TEST_F(VulkanComputeAPITest, buffer_view_checks_padded_capacity) {
  vTensor tensor(
      context(), {2, 4}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  EXPECT_THROW(vTensor(tensor, {8, 1}, {0, 1}), vkapi::Error);
  vTensor view(tensor, {1, 8}, {0, 1});
  EXPECT_TRUE(view.is_view_of(tensor));
  EXPECT_EQ(view.physical_numel(), 8);
}

TEST_F(VulkanComputeAPITest, texture_virtual_resize) {
  context()->set_cmd(/*reusable = */ true);
  std::vector<int64_t> sizes = {8, 12, 12};
  vTensor a = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);
  vTensor b = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);
  vTensor c = CREATE_FLOAT_TEXTURE(sizes, /*allocate_memory = */ true);

  DEFINE_STAGING_BUFFER_AND_RECORD_TO_GPU_FOR(a)
  DEFINE_STAGING_BUFFER_AND_RECORD_TO_GPU_FOR(b)

  fill_staging(staging_buffer_a, 11.5f);
  fill_staging(staging_buffer_b, 12.5f);

  record_binary_op(context(), "add", a, b, c);

  DEFINE_STAGING_BUFFER_AND_RECORD_FROM_GPU_FOR(c)

  submit_to_gpu();
  check_staging_buffer(staging_buffer_c, 24.0f);

  std::vector<std::vector<int64_t>> new_sizes_list = {
      {4, 2, 4}, {4, 3, 6}, {8, 12, 12}, {8, 1, 1}, {8, 11, 10}};

  for (auto& new_sizes : new_sizes_list) {
    a.virtual_resize(new_sizes);
    b.virtual_resize(new_sizes);
    c.virtual_resize(new_sizes);

    fill_staging(staging_buffer_a, float(new_sizes[1] + 1.5f), a.numel());
    fill_staging(staging_buffer_b, float(new_sizes[2] + 55.0f), b.numel());

    submit_to_gpu();
    check_staging_buffer(
        staging_buffer_c,
        float(new_sizes[1] + new_sizes[2] + 56.5f),
        c.numel());
  }
}

//
// Compute Graph Tests
//

#define EXTRACT_TENSOR(name)                                                 \
  std::vector<float> data_##name(graph.staging_buffer_numel_of(name.value)); \
  graph.maybe_cast_and_copy_from_staging(                                    \
      name.staging, data_##name.data(), data_##name.size(), vkapi::kFloat);

// The purpose of this test is simply to track the size of various classes over
// time, in the interest of making sure that they doesn't grow too large.
TEST_F(VulkanComputeAPITest, print_object_sizes) {
#define PRINT_SIZE(name) \
  std::cout << #name << " size: " << sizeof(name) << " B" << std::endl
  PRINT_SIZE(vTensor);
  PRINT_SIZE(Value);
  PRINT_SIZE(StagingBuffer);
  PRINT_SIZE(ComputeGraph);
  PRINT_SIZE(DispatchNode);
#undef PRINT_SIZE

  // The actual sizes of each object is dependent on the platform. However, we
  // can alert ourselves to any significant changes in the sizes of these
  // objects by checking the `sizeof()` the class against some loose thresholds.

  // Current known size on 64 bit system: 1040 B
  EXPECT_TRUE(sizeof(vTensor) < 1200);
  // Current known size on 64 bit system: 80 B
  EXPECT_TRUE(sizeof(Value) < 100);
  // Current known size on 64 bit system: 120 B
  EXPECT_TRUE(sizeof(StagingBuffer) < 500);
  // Current known size on 64 bit system: 608 B
  EXPECT_TRUE(sizeof(ComputeGraph) < 700);
  // Current known size on 64 bit system: 528 B
  EXPECT_TRUE(sizeof(DispatchNode) < 600);
}

TEST_F(VulkanComputeAPITest, test_tensor_creation_from_vulkan_image) {
  const auto w = 16;
  const auto h = 12;
  const auto d = 1;
  const utils::uvec3 image_extents = {w, h, d};

  vkapi::Adapter* adapter_ptr = context()->adapter_ptr();

  vkapi::ImageSampler::Properties sampler_props{
      VK_FILTER_NEAREST,
      VK_SAMPLER_MIPMAP_MODE_NEAREST,
      VK_SAMPLER_ADDRESS_MODE_REPEAT,
      VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
  };

  VkFormat image_format = VK_FORMAT_R32G32B32A32_SFLOAT;
  VkImageType image_type = VK_IMAGE_TYPE_3D;
  VkImageViewType image_view_type = VK_IMAGE_VIEW_TYPE_3D;

  VkSampler sampler = adapter_ptr->sampler_cache().retrieve(sampler_props);

  auto image = adapter_ptr->vma().create_image(
      context()->device(),
      vkapi::create_extent3d(image_extents),
      image_format,
      image_type,
      context()->preferred_image_tiling(),
      image_view_type,
      sampler_props,
      sampler,
      /*allow_transfer = */ true,
      /*allocate_memory = */ true);

  auto tensor = vTensor(context(), image);

  const auto exp_sizes = std::vector<int64_t>{w, h, d * 4};
  EXPECT_TRUE(tensor.sizes() == exp_sizes);
  EXPECT_TRUE(tensor.packed_dim() == 2);

  const auto exp_numel = w * h * d * 4;
  EXPECT_TRUE(tensor.numel() == exp_numel);
}

// Sizes an image can carry but its extents cannot express: rank 4, and a
// sequence dim that is not the packed one.
static const std::vector<int64_t> kExternalSizes = {1, 37, 8, 64};

static vTensor make_image_owner() {
  return vTensor(
      context(),
      kExternalSizes,
      vkapi::kFloat,
      utils::kTexture3D,
      utils::kWidthPacked);
}

TEST_F(
    VulkanComputeAPITest,
    test_tensor_over_external_image_keeps_logical_sizes) {
  vTensor owner = make_image_owner();

  vTensor view(
      context(),
      kExternalSizes,
      vkapi::kFloat,
      utils::kTexture3D,
      utils::kWidthPacked,
      /*allocate_memory = */ false,
      utils::kDefaultAxisMap,
      &owner.image());

  EXPECT_TRUE(view.sizes() == kExternalSizes);
  EXPECT_TRUE(view.packed_dim() == 0);
  EXPECT_TRUE(view.numel() == owner.numel());

  // Reconstructing from the extents instead would collapse this to 3 sizes.
  EXPECT_TRUE(vTensor(context(), owner.image()).sizes().size() == 3);
}

TEST_F(
    VulkanComputeAPITest,
    test_tensor_over_external_image_rejects_size_mismatch) {
  vTensor owner = make_image_owner();

  std::vector<int64_t> mismatched = kExternalSizes;
  mismatched.back() *= 2;

  EXPECT_THROW(
      vTensor(
          context(),
          mismatched,
          vkapi::kFloat,
          utils::kTexture3D,
          utils::kWidthPacked,
          /*allocate_memory = */ false,
          utils::kDefaultAxisMap,
          &owner.image()),
      vkapi::Error);
}

TEST_F(VulkanComputeAPITest, test_tensor_over_external_image_does_not_own_it) {
  vTensor owner = make_image_owner();

  {
    vTensor view(
        context(),
        kExternalSizes,
        vkapi::kFloat,
        utils::kTexture3D,
        utils::kWidthPacked,
        /*allocate_memory = */ false,
        utils::kDefaultAxisMap,
        &owner.image());

    EXPECT_TRUE(view.image().is_copy_of(owner.image()));
  }

  // The view is gone and its deferred cleanup has run; the image it aliased
  // belongs to `owner` and is still live.
  context()->flush();
  EXPECT_TRUE(owner.image());
  EXPECT_FALSE(owner.image().is_copy());
}

static vTensor make_buffer_owner() {
  return vTensor(
      context(),
      kExternalSizes,
      vkapi::kFloat,
      utils::kBuffer,
      utils::kWidthPacked);
}

TEST_F(VulkanComputeAPITest, test_tensor_over_external_buffer_keeps_sizes) {
  vTensor owner = make_buffer_owner();

  vTensor view(
      context(),
      kExternalSizes,
      vkapi::kFloat,
      utils::kBuffer,
      utils::kWidthPacked,
      /*allocate_memory = */ false,
      utils::kDefaultAxisMap,
      /*external_image = */ nullptr,
      &owner.buffer());

  EXPECT_TRUE(view.sizes() == kExternalSizes);
  EXPECT_TRUE(view.numel() == owner.numel());
  EXPECT_TRUE(view.storage_type() == utils::kBuffer);
}

TEST_F(
    VulkanComputeAPITest,
    test_tensor_over_external_buffer_rejects_overflow) {
  vTensor owner = make_buffer_owner();

  std::vector<int64_t> too_large = kExternalSizes;
  too_large.back() *= 2;

  EXPECT_THROW(
      vTensor(
          context(),
          too_large,
          vkapi::kFloat,
          utils::kBuffer,
          utils::kWidthPacked,
          /*allocate_memory = */ false,
          utils::kDefaultAxisMap,
          /*external_image = */ nullptr,
          &owner.buffer()),
      vkapi::Error);
}

TEST_F(VulkanComputeAPITest, test_tensor_over_external_buffer_does_not_own_it) {
  vTensor owner = make_buffer_owner();

  {
    vTensor view(
        context(),
        kExternalSizes,
        vkapi::kFloat,
        utils::kBuffer,
        utils::kWidthPacked,
        /*allocate_memory = */ false,
        utils::kDefaultAxisMap,
        /*external_image = */ nullptr,
        &owner.buffer());

    EXPECT_TRUE(view.buffer().is_copy_of(owner.buffer()));
  }

  context()->flush();
  EXPECT_TRUE(owner.buffer());
  EXPECT_FALSE(owner.buffer().is_copy());
}

TEST_F(VulkanComputeAPITest, test_external_io_registry_binds_one_owner) {
  // The registry logs its errors.
  executorch::runtime::runtime_init();
  vkapi::VulkanBuffer buffer =
      context()->adapter_ptr()->vma().create_storage_buffer(64);
  const etvk::ExternalIOBinding binding{
      etvk::SlotType::Input,
      0,
      etvk::ExternalIOTarget::Staging,
      etvk::ExternalVkBuffer{buffer.handle(), 64}};
  const int owner_a = 0;
  const int owner_b = 0;

  ASSERT_EQ(etvk::register_external_io("registry_test", {binding}), Error::Ok);
  EXPECT_EQ(
      etvk::register_external_io("registry_test", {binding}),
      Error::InvalidState);

  auto claimed = etvk::claim_external_io("registry_test", &owner_a);
  ASSERT_TRUE(claimed.ok());
  EXPECT_EQ(claimed->size(), 1u);
  EXPECT_EQ(
      etvk::claim_external_io("registry_test", &owner_b).error(),
      Error::InvalidState);
  EXPECT_EQ(etvk::unregister_external_io("registry_test"), Error::InvalidState);

  etvk::release_external_io(&owner_a);
  EXPECT_TRUE(etvk::claim_external_io("registry_test", &owner_b).ok());
  etvk::release_external_io(&owner_b);

  EXPECT_EQ(etvk::unregister_external_io("registry_test"), Error::Ok);
  EXPECT_EQ(
      etvk::claim_external_io("registry_test", &owner_a).error(),
      Error::NotFound);
}

TEST_F(VulkanComputeAPITest, test_external_io_registry_rejects_bad_sets) {
  executorch::runtime::runtime_init();
  vkapi::VulkanBuffer buffer =
      context()->adapter_ptr()->vma().create_storage_buffer(64);
  const etvk::ExternalIOBinding input{
      etvk::SlotType::Input,
      0,
      etvk::ExternalIOTarget::Staging,
      etvk::ExternalVkBuffer{buffer.handle(), 64}};

  EXPECT_EQ(etvk::register_external_io("", {input}), Error::InvalidArgument);
  EXPECT_EQ(etvk::register_external_io("bad", {}), Error::InvalidArgument);
  EXPECT_EQ(
      etvk::register_external_io("bad", {input, input}),
      Error::InvalidArgument);

  // A staging resource may serve an input and an output; a tensor resource
  // may back only one tensor.
  etvk::ExternalIOBinding output = input;
  output.slot = etvk::SlotType::Output;
  EXPECT_EQ(etvk::register_external_io("shared", {input, output}), Error::Ok);
  EXPECT_EQ(etvk::unregister_external_io("shared"), Error::Ok);
  etvk::ExternalIOBinding tensor_input = input;
  etvk::ExternalIOBinding tensor_output = output;
  tensor_input.target = etvk::ExternalIOTarget::Tensor;
  tensor_output.target = etvk::ExternalIOTarget::Tensor;
  EXPECT_EQ(
      etvk::register_external_io("bad", {tensor_input, tensor_output}),
      Error::InvalidArgument);
  EXPECT_EQ(
      etvk::register_external_io(
          "bad",
          {{etvk::SlotType::Input,
            0,
            etvk::ExternalIOTarget::Staging,
            etvk::ExternalVkBuffer{VK_NULL_HANDLE, 64}}}),
      Error::InvalidArgument);

  vTensor image_owner(context(), {1, 4, 8}, vkapi::kFloat, utils::kTexture3D);
  const etvk::ExternalVkImage image{
      image_owner.image().handle(),
      image_owner.image().image_view(),
      image_owner.image().format(),
      image_owner.image().extents()};
  EXPECT_EQ(
      etvk::register_external_io(
          "bad",
          {{etvk::SlotType::Input, 0, etvk::ExternalIOTarget::Staging, image}}),
      Error::InvalidArgument);
#ifndef VK_ANDROID_external_memory_android_hardware_buffer
  EXPECT_EQ(
      etvk::register_external_io(
          "bad",
          {{etvk::SlotType::Input,
            0,
            etvk::ExternalIOTarget::Staging,
            etvk::ExternalAHardwareBuffer{nullptr}}}),
      Error::NotSupported);
#endif /* VK_ANDROID_external_memory_android_hardware_buffer */

  EXPECT_EQ(etvk::claim_external_io("bad", this).error(), Error::NotFound);
}

TEST(VulkanComputeGraphTest, test_external_staging_buffers) {
  // Buffer storage pads the width of 6 to 8; the staging data stays unpadded.
  for (const utils::StorageType storage : {utils::kTexture3D, utils::kBuffer}) {
    GraphConfig config;
    config.set_storage_type_override(storage);
    ComputeGraph graph(config);
    const std::vector<int64_t> sizes = {1, 4, 6};
    const size_t numel = utils::multiply_integers(sizes);

    // Host-visible buffers stand in for an app's VkBuffers.
    api::StagingBuffer app_in(
        graph.context(),
        vkapi::kFloat,
        numel,
        vkapi::CopyDirection::HOST_TO_DEVICE);
    api::StagingBuffer app_out(
        graph.context(),
        vkapi::kFloat,
        numel,
        vkapi::CopyDirection::DEVICE_TO_HOST);
    api::StagingBuffer too_small(
        graph.context(),
        vkapi::kFloat,
        numel - 1,
        vkapi::CopyDirection::HOST_TO_DEVICE);

    const ValueRef in = graph.add_tensor(sizes, vkapi::kFloat);
    EXPECT_THROW(
        graph.set_input_tensor(
            in,
            vkapi::kFloat,
            vkapi::VulkanBuffer::alias(
                too_small.buffer().handle(), too_small.nbytes())),
        vkapi::Error);
    const ValueRef in_staging = graph.set_input_tensor(
        in,
        vkapi::kFloat,
        vkapi::VulkanBuffer::alias(app_in.buffer().handle(), app_in.nbytes()));
    const ValueRef out = graph.add_tensor(sizes, vkapi::kFloat);
    VK_GET_OP_FN("aten.add.Tensor")(graph, {in, in, kDummyValueRef, out});
    graph.set_output_tensor(
        out,
        vkapi::kFloat,
        vkapi::VulkanBuffer::alias(
            app_out.buffer().handle(), app_out.nbytes()));
    EXPECT_TRUE(graph.get_staging(in_staging)->is_external());
    EXPECT_THROW(graph.get_staging(in_staging)->data(), vkapi::Error);
    graph.prepare();
    graph.prepack();

    std::vector<float> data_in(numel);
    std::iota(data_in.begin(), data_in.end(), 0.0f);
    app_in.copy_from(data_in.data(), numel * sizeof(float));
    graph.execute();

    std::vector<float> data_out(numel);
    app_out.copy_to(data_out.data(), numel * sizeof(float));
    for (size_t i = 0; i < numel; ++i) {
      CHECK_VALUE(data_out, i, 2.0f * data_in[i]);
    }
  }
}

TEST(VulkanComputeGraphTest, test_tensors_backed_by_external_buffers) {
  GraphConfig config;
  config.set_storage_type_override(utils::kBuffer);
  ComputeGraph graph(config);
  const std::vector<int64_t> sizes = {1, 64, 256};
  const size_t numel = utils::multiply_integers(sizes);
  const size_t nbytes = numel * sizeof(float);

  api::StagingBuffer app_in(
      graph.context(),
      vkapi::kFloat,
      numel,
      vkapi::CopyDirection::HOST_TO_DEVICE);
  api::StagingBuffer app_out(
      graph.context(),
      vkapi::kFloat,
      numel,
      vkapi::CopyDirection::DEVICE_TO_HOST);
  const ValueRef in = graph.add_external_vkbuffer_backed_tensor(
      sizes,
      vkapi::kFloat,
      utils::kWidthPacked,
      vkapi::VulkanBuffer::alias(app_in.buffer().handle(), app_in.nbytes()));
  graph.set_input_tensor(in, /*use_staging=*/false);
  const ValueRef out = graph.add_external_vkbuffer_backed_tensor(
      sizes,
      vkapi::kFloat,
      utils::kWidthPacked,
      vkapi::VulkanBuffer::alias(app_out.buffer().handle(), app_out.nbytes()));
  VK_GET_OP_FN("aten.add.Tensor")(graph, {in, in, kDummyValueRef, out});
  graph.set_output_tensor(out, /*use_staging=*/false);
  EXPECT_TRUE(graph.val_has_external_storage(in));

  // External tensors must not get memory of their own.
  vkapi::Allocator& vma = graph.context()->adapter_ptr()->vma();
  const VkDeviceSize allocated_before =
      vma.get_memory_statistics().total.statistics.allocationBytes;
  graph.prepare();
  graph.prepack();
  EXPECT_LT(
      vma.get_memory_statistics().total.statistics.allocationBytes -
          allocated_before,
      nbytes);

  std::vector<float> data_in(numel);
  std::iota(data_in.begin(), data_in.end(), 1.0f);
  app_in.copy_from(data_in.data(), nbytes);
  graph.execute();

  std::vector<float> data_out(numel);
  app_out.copy_to(data_out.data(), nbytes);
  for (size_t i = 0; i < numel; ++i) {
    CHECK_VALUE(data_out, i, 2.0f * data_in[i]);
  }
}

TEST(VulkanComputeGraphTest, test_tensors_backed_by_padded_external_buffers) {
  // A buffer holds the tensor's physical layout, with the packed dim padded to
  // four: here the width, and a packed dim beyond the rank, which pads every
  // element.
  const std::vector<std::pair<std::vector<int64_t>, utils::GPUMemoryLayout>>
      cases = {
          {{1, 3, 255}, utils::kWidthPacked},
          {{5, 7}, utils::kChannelsPacked},
      };
  for (const auto& [sizes, layout] : cases) {
    GraphConfig config;
    config.set_storage_type_override(utils::kBuffer);
    ComputeGraph graph(config);
    const size_t numel = utils::multiply_integers(sizes);
    const api::vTensor probe(
        graph.context(),
        sizes,
        vkapi::kFloat,
        utils::kBuffer,
        layout,
        /*allocate_memory=*/false);
    const size_t physical_numel = probe.physical_numel();
    EXPECT_GT(physical_numel, numel);

    api::StagingBuffer unpadded(
        graph.context(),
        vkapi::kFloat,
        numel,
        vkapi::CopyDirection::HOST_TO_DEVICE);
    EXPECT_THROW(
        graph.add_external_vkbuffer_backed_tensor(
            sizes,
            vkapi::kFloat,
            layout,
            vkapi::VulkanBuffer::alias(
                unpadded.buffer().handle(), unpadded.nbytes())),
        vkapi::Error);

    api::StagingBuffer app_in(
        graph.context(),
        vkapi::kFloat,
        physical_numel,
        vkapi::CopyDirection::HOST_TO_DEVICE);
    api::StagingBuffer app_out(
        graph.context(),
        vkapi::kFloat,
        physical_numel,
        vkapi::CopyDirection::DEVICE_TO_HOST);
    const ValueRef in = graph.add_external_vkbuffer_backed_tensor(
        sizes,
        vkapi::kFloat,
        layout,
        vkapi::VulkanBuffer::alias(app_in.buffer().handle(), app_in.nbytes()));
    graph.set_input_tensor(in, /*use_staging=*/false);
    const ValueRef out = graph.add_external_vkbuffer_backed_tensor(
        sizes,
        vkapi::kFloat,
        layout,
        vkapi::VulkanBuffer::alias(
            app_out.buffer().handle(), app_out.nbytes()));
    VK_GET_OP_FN("aten.add.Tensor")(graph, {in, in, kDummyValueRef, out});
    graph.set_output_tensor(out, /*use_staging=*/false);
    graph.prepare();
    graph.prepack();

    // Elements sit at their strided offsets; the padding is zero.
    const std::vector<int64_t> strides = graph.strides_of(in);
    std::vector<float> data_in(physical_numel, 0.0f);
    for (size_t i = 0; i < numel; ++i) {
      size_t rem = i;
      size_t offset = 0;
      for (size_t d = sizes.size(); d-- > 0;) {
        offset += (rem % sizes[d]) * strides[d];
        rem /= sizes[d];
      }
      ASSERT_LT(offset, physical_numel);
      data_in[offset] = i + 1.0f;
    }
    app_in.copy_from(data_in.data(), app_in.nbytes());
    const std::vector<float> poison(physical_numel, NAN);
    app_out.copy_from(poison.data(), app_out.nbytes());
    graph.execute();

    std::vector<float> data_out(physical_numel);
    app_out.copy_to(data_out.data(), app_out.nbytes());
    for (size_t i = 0; i < physical_numel; ++i) {
      CHECK_VALUE(data_out, i, 2.0f * data_in[i]);
    }
  }
}

TEST(VulkanComputeGraphTest, test_tensor_backed_by_external_image) {
  GraphConfig config;
  config.set_storage_type_override(utils::kTexture3D);
  ComputeGraph graph(config);
  const std::vector<int64_t> sizes = {1, 4, 8};

  vTensor app_image(graph.context(), sizes, vkapi::kFloat, utils::kTexture3D);
  // An app writes its image before binding it, which leaves it in
  // VK_IMAGE_LAYOUT_GENERAL.
  fill_vtensor(app_image, 0.0f);
  submit_to_gpu();
  api::context()->flush();
  const vkapi::VulkanImage& owned = app_image.image();
  ASSERT_EQ(owned.layout(), VK_IMAGE_LAYOUT_GENERAL);
  EXPECT_THROW(
      graph.add_external_vkimage_backed_tensor(
          sizes,
          vkapi::kFloat,
          utils::kChannelsPacked,
          owned.handle(),
          owned.image_view(),
          VK_FORMAT_R16G16B16A16_SFLOAT,
          owned.extents()),
      vkapi::Error);

  IOValueRef in =
      graph.add_input_tensor(sizes, vkapi::kFloat, utils::kChannelsPacked);
  const ValueRef mid = graph.add_external_vkimage_backed_tensor(
      sizes,
      vkapi::kFloat,
      utils::kChannelsPacked,
      owned.handle(),
      owned.image_view(),
      owned.format(),
      owned.extents());
  IOValueRef out = {};
  out.value = graph.add_tensor(sizes, vkapi::kFloat, utils::kChannelsPacked);
  auto add_fn = VK_GET_OP_FN("aten.add.Tensor");
  add_fn(graph, {in.value, in.value, kDummyValueRef, mid});
  add_fn(graph, {mid, mid, kDummyValueRef, out.value});
  out.staging = graph.set_output_tensor(out.value);
  graph.prepare();
  graph.prepack();
  EXPECT_TRUE(graph.val_has_external_storage(mid));

  for (int i = 0; i < 2; ++i) {
    fill_vtensor(graph, in, 1.5f + i);
    graph.execute();
    EXTRACT_TENSOR(out);
    for (size_t j = 0; j < graph.numel_of(out.value); ++j) {
      CHECK_VALUE(data_out, j, 4.0f * (1.5f + i));
    }
  }
}

TEST_F(VulkanComputeAPITest, test_external_image_stays_in_general_layout) {
  vTensor owner = make_image_owner();
  const vkapi::VulkanImage& owned = owner.image();
  const vkapi::VulkanImage alias = vkapi::VulkanImage::alias(
      context()->device(),
      {VK_IMAGE_TYPE_3D,
       owned.format(),
       owned.extents(),
       VK_IMAGE_TILING_OPTIMAL,
       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT},
      owned.handle(),
      owned.image_view(),
      owned.sampler(),
      VK_IMAGE_LAYOUT_GENERAL);
  vTensor external(
      context(),
      kExternalSizes,
      vkapi::kFloat,
      utils::kTexture3D,
      utils::kWidthPacked,
      /*allocate_memory = */ false,
      utils::kDefaultAxisMap,
      &alias);
  vTensor internal = make_image_owner();

  // A shader read moves an internal image to a read-only layout; an external
  // one stays in the layout its owner relies on.
  for (vTensor* tensor : {&external, &internal}) {
    vkapi::PipelineBarrier barrier{};
    tensor->image(
        barrier, vkapi::PipelineStage::COMPUTE, vkapi::MemoryAccessType::WRITE);
    tensor->image(
        barrier, vkapi::PipelineStage::COMPUTE, vkapi::MemoryAccessType::READ);
  }
  EXPECT_EQ(external.image().layout(), VK_IMAGE_LAYOUT_GENERAL);
  EXPECT_EQ(
      internal.image().layout(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  EXPECT_TRUE(external.memory_is_bound());
  EXPECT_TRUE(external.has_external_storage());
}

TEST(VulkanComputeGraphTest, test_values_scalars) {
  GraphConfig config;
  ComputeGraph graph(config);

  ValueRef idx;

  idx = graph.add_scalar<int64_t>(4);
  EXPECT_TRUE(graph.get_int(idx) == 4);

  idx = graph.add_scalar<double>(5.5f);
  EXPECT_TRUE(graph.get_double(idx) == 5.5f);
}

TEST(VulkanComputeGraphTest, test_values_scalar_list_inplace_constructed) {
  GraphConfig config;
  ComputeGraph graph(config);

  ValueRef idx = graph.add_scalar_list<int64_t>({1, 2, 3, 4});
  const auto arr = graph.get_int_list(idx);
  EXPECT_TRUE(arr->size() == 4);
  for (int i = 0; i < 4; i++) {
    EXPECT_TRUE(arr->at(i) == i + 1);
  }
}

TEST(VulkanComputeGraphTest, test_values_scalar_list_outside_constructed) {
  GraphConfig config;
  ComputeGraph graph(config);

  ValueRef idx;
  {
    std::vector<double> data = {5.0, 4.0, 3.0, 2.0, 1.0};
    idx = graph.add_scalar_list(std::move(data));
  }
  const auto& arr = graph.get_double_list(idx);
  EXPECT_TRUE(arr->size() == 5);
  for (int i = 0; i < 5; i++) {
    EXPECT_TRUE(arr->at(i) == (5 - i));
  }
}

TEST(VulkanComputeGraphTest, test_values_string) {
  GraphConfig config;
  ComputeGraph graph(config);

  ValueRef idx;
  {
    std::string data = "hello, world";
    idx = graph.add_string(std::move(data));
  }
  std::string stored = graph.get_string(idx);
  EXPECT_TRUE(stored == "hello, world");
}

TEST(VulkanComputeGraphTest, empty_init_graphnode_test) {
  ExecuteNode node(nullptr, {});

  GraphConfig config;
  ComputeGraph graph(config);

  // Encode an empty ExecuteNode and check that command buffer encoding does not
  // crash.
  graph.execute_nodes().emplace_back(new ExecuteNode(nullptr, {}));
}

TEST(VulkanComputeGraphTest, test_zero_dim_tensor) {
  GraphConfig config;
  ComputeGraph graph(config);

  std::vector<int64_t> size_big = {7, 3, 5};
  std::vector<int64_t> size_small = {};

  // Build graph

  IOValueRef a = graph.add_input_tensor(size_big, vkapi::kFloat);
  IOValueRef b = graph.add_input_tensor(size_small, vkapi::kFloat);

  IOValueRef out = {};

  out.value = graph.add_tensor(size_big, vkapi::kFloat);

  auto addFn = VK_GET_OP_FN("aten.add.Tensor");
  addFn(graph, {a.value, b.value, kDummyValueRef, out.value});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  // Run graph

  for (float i = 5.0f; i < 30.0f; i += 10.0f) {
    float val_a = i + 2.0f;
    float val_b = i + 1.5f;
    float val_c = val_a + val_b;

    fill_vtensor(graph, a, val_a);
    fill_vtensor(graph, b, val_b);

    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); ++i) {
      CHECK_VALUE(data_out, i, val_c);
    }
  }
}

TEST(VulkanComputeGraphTest, test_simple_graph_with_buffer) {
  GraphConfig config;
  ComputeGraph graph(config);

  std::vector<int64_t> sizes = {7, 13, 19};

  // Build graph

  IOValueRef a = graph.add_input_tensor(sizes, vkapi::kFloat, utils::kBuffer);

  IOValueRef out = {};

  out.value = graph.add_tensor(sizes, vkapi::kFloat, utils::kBuffer);

  auto addFn = VK_GET_OP_FN("aten.abs.default");
  addFn(graph, {a.value, out.value, kDummyValueRef, kDummyValueRef});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  // Run graph

  for (float i = 5.0f; i < 30.0f; i += 10.0f) {
    float val = -i + 2.0f;
    float expected_val = std::abs(val);

    fill_vtensor(graph, a, val);

    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); ++i) {
      CHECK_VALUE(data_out, i, expected_val);
    }
  }
}

TEST(VulkanComputeGraphTest, test_simple_graph) {
  GraphConfig config;
  ComputeGraph graph(config);

  std::vector<int64_t> size_big = {1, 8, 8};
  std::vector<int64_t> size_small = {1, 1, 8};

  // Build graph

  IOValueRef a = graph.add_input_tensor(size_big, vkapi::kFloat);
  IOValueRef b = graph.add_input_tensor(size_small, vkapi::kFloat);

  IOValueRef out = {};

  out.value = graph.add_tensor(size_big, vkapi::kFloat);

  auto addFn = VK_GET_OP_FN("aten.add.Tensor");
  addFn(graph, {a.value, b.value, kDummyValueRef, out.value});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  // Run graph

  for (float i = 5.0f; i < 30.0f; i += 10.0f) {
    float val_a = i + 2.0f;
    float val_b = i + 1.5f;
    float val_c = val_a + val_b;

    fill_vtensor(graph, a, val_a);
    fill_vtensor(graph, b, val_b);

    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); ++i) {
      CHECK_VALUE(data_out, i, val_c);
    }
  }
}

TEST(VulkanComputeGraphTest, test_simple_graph_with_symint) {
  GraphConfig config;
  config.set_storage_type_override(utils::kTexture3D);
  ComputeGraph graph(config);

  std::vector<int64_t> sizes = {8, 64, 124};

  // Build graph

  ValueRef scalar = graph.add_symint(1);
  IOValueRef a = graph.add_input_tensor(sizes, vkapi::kFloat);

  IOValueRef out = {};
  out.value = a.value;

  graph.execute_nodes().emplace_back(new DispatchNode(
      graph,
      VK_KERNEL_FROM_STR("scalar_add_texture"),
      graph.create_gwg(a.value),
      graph.create_lwg(a.value),
      // Inputs and Outputs
      {{out.value, vkapi::MemoryAccessType::WRITE}},
      // Shader params buffers
      {graph.logical_limits_ubo(a.value),
       graph.get_or_create_int_param_buffer(scalar)},
      // Push constants
      {},
      // Specialization Constants
      {},
      // Resizing Logic
      {},
      nullptr));

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  // Run graph

  for (float i = 5.0f; i < 30.0f; i += 10.0f) {
    int scalar_val = i - 3.0f;
    graph.set_symint(scalar, scalar_val);

    int32_t scalar_val_read = graph.read_symint(scalar);
    EXPECT_TRUE(scalar_val_read == scalar_val);

    float val_a = i + 2.0f;
    float val_out = val_a + scalar_val;

    fill_vtensor(graph, a, val_a);

    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); i++) {
      CHECK_VALUE(data_out, i, val_out);
    }
  }
}

TEST(VulkanComputeGraphTest, was_value_updated_tracks_tensor_changes) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef tensor = graph.add_tensor({2, 4}, vkapi::kFloat);

  EXPECT_FALSE(graph.was_value_updated(kDummyValueRef));
  EXPECT_FALSE(graph.was_value_updated(tensor));

  graph.virtual_resize(tensor, {2, 4});
  EXPECT_FALSE(graph.was_value_updated(tensor));

  graph.virtual_resize(tensor, {1, 4});
  EXPECT_TRUE(graph.was_value_updated(tensor));
}

TEST(VulkanComputeGraphTest, was_value_updated_tracks_symint_changes) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef symint = graph.add_symint(3);

  EXPECT_FALSE(graph.was_value_updated(symint));

  graph.set_symint(symint, 3);
  EXPECT_FALSE(graph.was_value_updated(symint));

  graph.set_symint(symint, 5);
  EXPECT_TRUE(graph.was_value_updated(symint));
}

TEST(VulkanComputeGraphTest, was_value_updated_checks_nested_value_lists) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef unchanged = graph.add_symint(1);
  const ValueRef changed = graph.add_symint(2);
  const ValueRef inner_list = graph.add_value_list({unchanged, changed});
  const ValueRef outer_list =
      graph.add_value_list({kDummyValueRef, inner_list});

  EXPECT_FALSE(graph.was_value_updated(inner_list));
  EXPECT_FALSE(graph.was_value_updated(outer_list));

  graph.set_symint(changed, 3);

  EXPECT_FALSE(graph.was_value_updated(unchanged));
  EXPECT_TRUE(graph.was_value_updated(changed));
  EXPECT_TRUE(graph.was_value_updated(inner_list));
  EXPECT_TRUE(graph.was_value_updated(outer_list));
}

TEST(VulkanComputeGraphTest, execute_node_resize_tracks_read_arg_updates) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef output = graph.add_symint(1);
  const ValueRef input = graph.add_symint(2);
  size_t resize_count = 0;
  ExecuteNode node(
      [&resize_count](ComputeGraph*, const auto&, const auto&) {
        ++resize_count;
      },
      {},
      {{output, vkapi::kWrite}, {input, vkapi::kRead}});

  graph.set_symint(input, 3);

  EXPECT_TRUE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 1);
}

TEST(VulkanComputeGraphTest, execute_node_resize_tracks_write_arg_updates) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef output = graph.add_symint(1);
  const ValueRef input = graph.add_symint(2);
  size_t resize_count = 0;
  ExecuteNode node(
      [&resize_count](ComputeGraph*, const auto&, const auto&) {
        ++resize_count;
      },
      {},
      {{output, vkapi::kWrite}, {input, vkapi::kRead}});

  graph.set_symint(output, 3);

  EXPECT_TRUE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 1);
}

TEST(VulkanComputeGraphTest, execute_node_resize_tracks_read_write_updates) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef value = graph.add_symint(1);
  size_t resize_count = 0;
  ExecuteNode node(
      [&resize_count](ComputeGraph*, const auto&, const auto&) {
        ++resize_count;
      },
      {},
      {{value, vkapi::kReadWrite}});

  graph.set_symint(value, 2);

  EXPECT_TRUE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 1);
}

TEST(VulkanComputeGraphTest, execute_node_resize_tracks_nested_resize_args) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef value = graph.add_symint(1);
  const ValueRef inner_list = graph.add_value_list({value});
  const ValueRef outer_list = graph.add_value_list({inner_list});
  size_t resize_count = 0;
  ExecuteNode node(
      [&resize_count](ComputeGraph*, const auto&, const auto&) {
        ++resize_count;
      },
      {outer_list});

  graph.set_symint(value, 2);

  EXPECT_TRUE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 1);
}

TEST(VulkanComputeGraphTest, execute_node_resize_skips_unchanged_args) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef output = graph.add_symint(1);
  const ValueRef input = graph.add_symint(2);
  size_t resize_count = 0;
  ExecuteNode node(
      [&resize_count](ComputeGraph*, const auto&, const auto&) {
        ++resize_count;
      },
      {},
      {{output, vkapi::kWrite}, {input, vkapi::kRead}});

  EXPECT_FALSE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 0);
}

TEST(VulkanComputeGraphTest, execute_node_force_resize_ignores_arg_updates) {
  GraphConfig config;
  config.force_resize = true;
  ComputeGraph graph(config);

  size_t resize_count = 0;
  ExecuteNode node([&resize_count](ComputeGraph*, const auto&, const auto&) {
    ++resize_count;
  });

  EXPECT_TRUE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 1);
}

TEST(
    VulkanComputeGraphTest,
    execute_node_data_dependent_resize_is_unconditional) {
  GraphConfig config;
  ComputeGraph graph(config);

  size_t resize_count = 0;
  ExecuteNode node(
      [&resize_count](ComputeGraph*, const auto&, const auto&) {
        ++resize_count;
      },
      {},
      {},
      "data_dependent_node",
      true);

  EXPECT_TRUE(node.trigger_resize(&graph));
  EXPECT_EQ(resize_count, 1);
}

TEST(VulkanComputeGraphTest, resize_input_marks_staging_value_updated) {
  GraphConfig config;
  ComputeGraph graph(config);

  const IOValueRef input = graph.add_input_tensor({2, 4}, vkapi::kFloat);

  EXPECT_FALSE(graph.was_value_updated(input.value));
  EXPECT_FALSE(graph.was_value_updated(input.staging));

  graph.resize_input(0, {2, 4});

  EXPECT_FALSE(graph.was_value_updated(input.value));
  EXPECT_TRUE(graph.was_value_updated(input.staging));
}

TEST(VulkanComputeGraphTest, execute_advances_value_update_generation) {
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef symint = graph.add_symint(1);
  const ValueRef values = graph.add_value_list({symint});

  graph.prepare();
  graph.set_symint(symint, 2);

  EXPECT_TRUE(graph.was_value_updated(symint));
  EXPECT_TRUE(graph.was_value_updated(values));

  graph.execute();

  EXPECT_FALSE(graph.was_value_updated(symint));
  EXPECT_FALSE(graph.was_value_updated(values));

  graph.set_symint(symint, 3);

  EXPECT_TRUE(graph.was_value_updated(symint));
  EXPECT_TRUE(graph.was_value_updated(values));

  graph.execute();

  EXPECT_FALSE(graph.was_value_updated(symint));
  EXPECT_FALSE(graph.was_value_updated(values));
}

TEST(VulkanComputeGraphTest, choose_qparams_handles_dynamic_row_counts) {
  constexpr int64_t kMaxM = 8;
  constexpr int64_t kK = 128;

  GraphConfig config;
  config.enable_querypool = true;
  config.expect_dynamic_shapes = true;
  ComputeGraph graph(config);

  const IOValueRef input =
      graph.add_input_tensor({kMaxM, kK}, vkapi::kFloat, utils::kBuffer);
  const ValueRef quant_min = graph.add_scalar<int64_t>(-128);
  const ValueRef quant_max = graph.add_scalar<int64_t>(127);
  const ValueRef scales = graph.add_tensor(
      {kMaxM}, vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked);
  const ValueRef zero_points = graph.add_tensor(
      {kMaxM}, vkapi::kChar, utils::kTexture3D, utils::kWidthPacked);

  VK_GET_OP_FN("etvk.choose_qparams_per_row.default")
  (graph, {input.value, quant_min, quant_max, scales, zero_points});

  const ValueRef scales_staging = graph.set_output_tensor(scales);
  const ValueRef zero_points_staging = graph.set_output_tensor(zero_points);

  graph.prepare();
  graph.prepack();

  for (const int64_t M : std::vector<int64_t>{kMaxM, 4, 1, kMaxM}) {
    graph.resize_input(0, {M, kK});
    graph.propagate_resize();

    EXPECT_EQ(graph.sizes_of(scales), std::vector<int64_t>({M}));
    EXPECT_EQ(graph.sizes_of(zero_points), std::vector<int64_t>({M}));

    std::vector<float> input_data(M * kK);
    for (int64_t m = 0; m < M; ++m) {
      std::fill_n(input_data.begin() + m * kK, kK, float(m + 1));
    }
    graph.maybe_cast_and_copy_into_staging(
        input.staging, input_data.data(), input_data.size(), vkapi::kFloat);

    graph.execute();

    std::vector<float> scale_data(M);
    std::vector<int8_t> zero_point_data(M);
    graph.maybe_cast_and_copy_from_staging(
        scales_staging, scale_data.data(), scale_data.size(), vkapi::kFloat);
    graph.maybe_cast_and_copy_from_staging(
        zero_points_staging,
        zero_point_data.data(),
        zero_point_data.size(),
        vkapi::kChar);

    for (int64_t m = 0; m < M; ++m) {
      EXPECT_NEAR(scale_data[m], float(m + 1) / 255.0f, 1e-6f);
      EXPECT_EQ(zero_point_data[m], -128);
    }

    graph.context()->querypool().extract_results();
    const auto shader_results =
        graph.context()->querypool().get_shader_timestamp_data();
    const auto choose_result = std::find_if(
        shader_results.begin(), shader_results.end(), [](const auto& result) {
          return result.kernel_name.find("choose_qparams_per_row") !=
              std::string::npos;
        });
    ASSERT_NE(choose_result, shader_results.end());
    EXPECT_EQ(choose_result->metadata.gwg[0], 1u);
    EXPECT_EQ(
        choose_result->metadata.gwg[1],
        utils::div_up_4(utils::safe_downcast<uint32_t>(M)));
    EXPECT_EQ(choose_result->metadata.gwg[2], 1u);
    EXPECT_EQ(choose_result->metadata.lwg[0], 64u);
    EXPECT_EQ(choose_result->metadata.lwg[1], 1u);
    EXPECT_EQ(choose_result->metadata.lwg[2], 1u);
  }
}

TEST(VulkanComputeGraphTest, choose_qparams_affine_handles_1d_input) {
  constexpr int64_t kK = 128;

  ComputeGraph graph(GraphConfig{});
  const IOValueRef input =
      graph.add_input_tensor({kK}, vkapi::kFloat, utils::kBuffer);
  const ValueRef scales = graph.add_tensor(
      {1}, vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked);
  const ValueRef zero_points = graph.add_tensor(
      {1}, vkapi::kChar, utils::kTexture3D, utils::kWidthPacked);

  VK_GET_OP_FN("torchao.choose_qparams_affine.default")
  (graph,
   {input.value,
    graph.add_none(), // mapping_type
    graph.add_scalar_list<int64_t>({kK}),
    graph.add_none(), // target_dtype
    graph.add_scalar<int64_t>(-128),
    graph.add_scalar<int64_t>(127),
    graph.add_none(), // eps
    graph.add_none(), // scale_dtype
    graph.add_none(), // zero_point_dtype
    graph.add_value_list({scales, zero_points})});

  const ValueRef scales_staging = graph.set_output_tensor(scales);
  const ValueRef zero_points_staging = graph.set_output_tensor(zero_points);

  graph.prepare();
  graph.prepack();

  // The row's maximum is its last element, so the whole row must be reduced.
  std::vector<float> input_data(kK);
  for (int64_t k = 0; k < kK; ++k) {
    input_data[k] = 0.5f * float(k);
  }
  graph.maybe_cast_and_copy_into_staging(
      input.staging, input_data.data(), input_data.size(), vkapi::kFloat);

  graph.execute();

  float scale = 0;
  int8_t zero_point = 0;
  graph.maybe_cast_and_copy_from_staging(
      scales_staging, &scale, 1, vkapi::kFloat);
  graph.maybe_cast_and_copy_from_staging(
      zero_points_staging, &zero_point, 1, vkapi::kChar);
  EXPECT_NEAR(scale, input_data.back() / 255.0f, 1e-6f);
  EXPECT_EQ(zero_point, -128);
}

TEST(VulkanComputeGraphTest, quantize_and_pack_accepts_1d_input) {
  constexpr int64_t kK = 128;

  ComputeGraph graph(GraphConfig{});
  const IOValueRef input =
      graph.add_input_tensor({kK}, vkapi::kFloat, utils::kBuffer);
  const ValueRef scales = graph.add_tensor(
      {1}, vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked);
  const ValueRef zero_points = graph.add_tensor(
      {1}, vkapi::kChar, utils::kTexture3D, utils::kWidthPacked);
  const ValueRef packed_input = graph.add_tensor(
      {1, kK}, vkapi::kInt8x4, utils::kBuffer, utils::kPackedInt8_4H4W);
  const ValueRef input_sums =
      graph.add_tensor({4}, vkapi::kInt, utils::kBuffer, utils::kWidthPacked);
  const QuantizationConfig input_quant_config(
      8, kPerChannel, {1, kK}, false, true);

  EXPECT_NO_THROW(add_quantize_and_pack_4h4w_with_group_sums_node(
      graph,
      input_quant_config,
      input.value,
      input_sums,
      scales,
      zero_points,
      packed_input,
      graph.add_scalar<int64_t>(kK)));
}

void test_quantize_and_pack_handles_dynamic_row_counts(
    const int64_t group_size_value,
    const utils::uvec3& expected_local_wg_size) {
  if (!api::context()->adapter_ptr()->supports_int8_dot_product()) {
    GTEST_SKIP() << "Quantize and pack requires integer dot product support";
  }

  constexpr int64_t kMaxM = 8;
  constexpr int64_t kK = 128;
  const int64_t num_groups = kK / group_size_value;
  const int64_t max_m4 = utils::div_up(kMaxM, int64_t(4));

  GraphConfig config;
  config.enable_querypool = true;
  config.expect_dynamic_shapes = true;
  ComputeGraph graph(config);

  const IOValueRef input =
      graph.add_input_tensor({kMaxM, kK}, vkapi::kFloat, utils::kBuffer);
  const ValueRef quant_min = graph.add_scalar<int64_t>(-128);
  const ValueRef quant_max = graph.add_scalar<int64_t>(127);
  const ValueRef scales = graph.add_tensor(
      {kMaxM}, vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked);
  const ValueRef zero_points = graph.add_tensor(
      {kMaxM}, vkapi::kChar, utils::kTexture3D, utils::kWidthPacked);

  VK_GET_OP_FN("etvk.choose_qparams_per_row.default")
  (graph, {input.value, quant_min, quant_max, scales, zero_points});

  const ValueRef packed_input = graph.add_tensor(
      {kMaxM, kK}, vkapi::kInt8x4, utils::kBuffer, utils::kPackedInt8_4H4W);
  const ValueRef input_sums = graph.add_tensor(
      {num_groups * max_m4 * 4},
      vkapi::kInt,
      utils::kBuffer,
      utils::kWidthPacked);
  const ValueRef group_size = graph.add_scalar<int64_t>(group_size_value);
  const QuantizationConfig input_quant_config(
      8, kPerChannel, {1, kK}, false, true);

  add_quantize_and_pack_4h4w_with_group_sums_node(
      graph,
      input_quant_config,
      input.value,
      input_sums,
      scales,
      zero_points,
      packed_input,
      group_size);

  const ValueRef packed_input_staging = graph.set_output_tensor(packed_input);
  const ValueRef input_sums_staging = graph.set_output_tensor(input_sums);

  graph.prepare();
  graph.prepack();

  for (const int64_t M : std::vector<int64_t>{kMaxM, 4, 1, kMaxM}) {
    graph.resize_input(0, {M, kK});
    graph.propagate_resize();

    std::vector<float> input_data(M * kK);
    for (int64_t m = 0; m < M; ++m) {
      std::fill_n(input_data.begin() + m * kK, kK, float(m + 1));
    }
    graph.maybe_cast_and_copy_into_staging(
        input.staging, input_data.data(), input_data.size(), vkapi::kFloat);

    graph.execute();

    graph.context()->querypool().extract_results();
    const auto shader_results =
        graph.context()->querypool().get_shader_timestamp_data();
    const auto quantize_result = std::find_if(
        shader_results.begin(), shader_results.end(), [](const auto& result) {
          return result.kernel_name.find(
                     "quantize_and_pack_4h4w_with_group_sums") !=
              std::string::npos;
        });

    if (M == 1) {
      EXPECT_EQ(quantize_result, shader_results.end());
      continue;
    }

    ASSERT_NE(quantize_result, shader_results.end());
    EXPECT_EQ(
        quantize_result->metadata.gwg[0],
        utils::safe_downcast<uint32_t>(num_groups));
    EXPECT_EQ(
        quantize_result->metadata.gwg[1],
        utils::div_up_4(utils::safe_downcast<uint32_t>(M)));
    EXPECT_EQ(quantize_result->metadata.gwg[2], 1u);
    EXPECT_EQ(quantize_result->metadata.lwg[0], expected_local_wg_size[0]);
    EXPECT_EQ(quantize_result->metadata.lwg[1], expected_local_wg_size[1]);
    EXPECT_EQ(quantize_result->metadata.lwg[2], expected_local_wg_size[2]);

    const size_t packed_numel = graph.staging_buffer_numel_of(packed_input);
    std::vector<int32_t> packed_data(packed_numel);
    graph.maybe_cast_and_copy_from_staging(
        packed_input_staging,
        packed_data.data(),
        packed_data.size(),
        vkapi::kInt8x4);
    for (int64_t i = 0; i < M * kK / 4; ++i) {
      EXPECT_EQ(packed_data[i], 0x7f7f7f7f);
    }

    std::vector<int32_t> sums_data(num_groups * max_m4 * 4);
    graph.maybe_cast_and_copy_from_staging(
        input_sums_staging, sums_data.data(), sums_data.size(), vkapi::kInt);
    const int64_t current_m4 = utils::div_up(M, int64_t(4));
    for (int64_t group = 0; group < num_groups; ++group) {
      for (int64_t m = 0; m < M; ++m) {
        EXPECT_EQ(
            sums_data[group * current_m4 * 4 + m], 127 * group_size_value);
      }
    }
  }
}

TEST(
    VulkanComputeGraphTest,
    quantize_and_pack_handles_dynamic_row_counts_with_small_groups) {
  test_quantize_and_pack_handles_dynamic_row_counts(32, {4u, 1u, 16u});
}

TEST(
    VulkanComputeGraphTest,
    quantize_and_pack_handles_dynamic_row_counts_with_large_groups) {
  test_quantize_and_pack_handles_dynamic_row_counts(128, {2u, 1u, 32u});
}

template <typename T>
void test_q4gsw_decode_prefill(
    vkapi::ScalarType dtype,
    const int64_t K = 384,
    const bool check_prefill = true) {
  constexpr int64_t max_m = 8;
  for (const auto storage : {utils::kBuffer, utils::kTexture3D}) {
    for (const int64_t N : {12, 1024, 1028, 2048, 4100, 8192}) {
      for (const int64_t group_size : {32, 128}) {
        for (const bool has_bias : {false, true}) {
          SCOPED_TRACE(
              ::testing::Message()
              << "N=" << N << " group_size=" << group_size
              << " bias=" << has_bias << " storage=" << int(storage));
          GraphConfig config;
          config.expect_dynamic_shapes = true;
          config.enable_querypool = true;
          ComputeGraph graph(config);

          std::mt19937 rng(419);
          std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
          std::vector<uint8_t> weights(N * K / 2);
          for (auto& value : weights) {
            value = static_cast<uint8_t>(rng());
          }
          std::vector<T> scales(K / group_size * N);
          for (auto& value : scales) {
            value = T(0.01f + 0.1f * std::abs(distribution(rng)));
          }
          std::vector<T> bias(N);
          for (auto& value : bias) {
            value = T(distribution(rng));
          }
          const auto input = graph.add_input_tensor(
              {max_m, K}, dtype, storage, utils::kWidthPacked);
          const auto output =
              graph.add_tensor({max_m, N}, dtype, storage, utils::kWidthPacked);
          VK_GET_OP_FN("et_vk.q4gsw_linear.default")
          (graph,
           {input.value,
            graph.add_tensorref({N, K / 2}, vkapi::kByte, weights.data()),
            graph.add_tensorref({K / group_size, N}, dtype, scales.data()),
            graph.add_scalar<int64_t>(group_size),
            has_bias ? graph.add_tensorref({N}, dtype, bias.data())
                     : graph.add_none(),
            output});
          const auto staging = graph.set_output_tensor(output);
          graph.prepare();
          graph.prepack();

          for (const int64_t M : {1, 8, 1, 3, 1}) {
            SCOPED_TRACE(M);
            graph.resize_input(0, {M, K});
            graph.propagate_resize();
            ASSERT_EQ(graph.sizes_of(output), std::vector<int64_t>({M, N}));
            std::vector<T> x(M * K);
            for (auto& value : x) {
              value = T(distribution(rng));
            }
            graph.maybe_cast_and_copy_into_staging(
                input.staging, x.data(), x.size(), dtype);
            graph.execute();
            std::vector<T> actual(M * N);
            graph.maybe_cast_and_copy_from_staging(
                staging, actual.data(), actual.size(), dtype);
            graph.context()->querypool().extract_results();
            bool has_gemv = false;
            bool has_gemm = false;
            bool has_grouped = false;
            for (const auto& result :
                 graph.context()->querypool().get_shader_timestamp_data()) {
              has_gemv |= result.kernel_name.find("q4gsw_linear_gemv") !=
                  std::string::npos;
              has_gemm |= result.kernel_name.find("q4gsw_linear_gemm") !=
                  std::string::npos;
              has_grouped |=
                  result.kernel_name.find("_grouped_") != std::string::npos;
            }
            EXPECT_EQ(has_gemv, M == 1);
            EXPECT_EQ(has_gemm, M != 1);
            EXPECT_EQ(
                has_grouped,
                M == 1 && K == 2048 && group_size == 128 && N > 1024);
            if (!check_prefill && M != 1) {
              continue;
            }
            double squared_error = 0.0;
            double squared_reference = 0.0;
            for (int64_t m = 0; m < M; ++m) {
              for (int64_t n = 0; n < N; ++n) {
                double expected = has_bias ? float(bias[n]) : 0.0;
                double magnitude = std::abs(expected);
                for (int64_t k = 0; k < K; ++k) {
                  const int q =
                      ((weights[n * K / 2 + k / 2] >> (4 * (k % 2))) & 15) - 8;
                  const double product = double(float(x[m * K + k])) * q *
                      float(scales[(k / group_size) * N + n]);
                  expected += product;
                  magnitude += std::abs(product);
                }
                const double half_tolerance =
                    storage == utils::kBuffer ? 5e-4 : 2e-3;
                const double tolerance = dtype == vkapi::kHalf
                    ? half_tolerance * (1.0 + std::abs(expected)) +
                        (M == 1 ? 0.0 : 5e-3 * magnitude)
                    : 2e-5 * (1.0 + std::abs(expected));
                ASSERT_NEAR(float(actual[m * N + n]), expected, tolerance)
                    << "m=" << m << " n=" << n;
                const double error = float(actual[m * N + n]) - expected;
                squared_error += error * error;
                squared_reference += expected * expected;
              }
            }
            EXPECT_LT(
                std::sqrt(squared_error / squared_reference),
                dtype == vkapi::kHalf ? (M == 1 ? 2e-3 : 1e-2) : 2e-5);
          }
        }
      }
    }
  }
}

TEST(VulkanComputeGraphTest, q4gsw_decode_prefill_float) {
  test_q4gsw_decode_prefill<float>(vkapi::kFloat);
}

TEST(VulkanComputeGraphTest, q4gsw_decode_prefill_half) {
  if (!api::context()->adapter_ptr()->supports_16bit_storage_buffers() ||
      !api::context()->adapter_ptr()->supports_float16_shader_types()) {
    GTEST_SKIP();
  }
  test_q4gsw_decode_prefill<executorch::aten::Half>(vkapi::kHalf);
}

TEST(VulkanComputeGraphTest, q4gsw_decode_grouped_float) {
  test_q4gsw_decode_prefill<float>(
      vkapi::kFloat, 2048, /*check_prefill=*/false);
}

TEST(VulkanComputeGraphTest, q4gsw_decode_grouped_half) {
  if (!api::context()->adapter_ptr()->supports_16bit_storage_buffers() ||
      !api::context()->adapter_ptr()->supports_float16_shader_types()) {
    GTEST_SKIP();
  }
  test_q4gsw_decode_prefill<executorch::aten::Half>(
      vkapi::kHalf, 2048, /*check_prefill=*/false);
}

template <typename T>
void test_q4gsw_decode_with_padded_weights(
    vkapi::ScalarType dtype,
    const int64_t K = 12,
    const int64_t padded_K = 16,
    const int64_t N = 128,
    const int64_t group_size = 12,
    const bool expect_grouped = false) {
  const int64_t num_groups = (K + group_size - 1) / group_size;
  std::vector<utils::StorageType> storages = {utils::kBuffer};
  if ((std::max(padded_K, N) + 3) / 4 <=
      api::context()->adapter_ptr()->max_texture3d_dim()) {
    storages.push_back(utils::kTexture3D);
  }
  for (const auto storage : storages) {
    SCOPED_TRACE(int(storage));
    GraphConfig config;
    config.expect_dynamic_shapes = true;
    config.enable_querypool = true;
    ComputeGraph graph(config);
    const auto input = graph.add_input_tensor(
        {1, padded_K}, dtype, storage, utils::kWidthPacked);
    graph.resize_input(0, {1, K});
    const auto output =
        graph.add_tensor({1, N}, dtype, storage, utils::kWidthPacked);

    // Match export's zero padding before packing pairs of signed 4-bit weights.
    std::vector<uint8_t> weights(N * padded_K / 2, 0x88);
    for (int64_t n = 0; n < N; ++n) {
      std::fill_n(weights.begin() + n * padded_K / 2, K / 2, 0x99);
    }
    std::vector<T> scales(num_groups * N, T(1.0f));
    VK_GET_OP_FN("et_vk.q4gsw_linear.default")
    (graph,
     {input.value,
      graph.add_tensorref({N, padded_K / 2}, vkapi::kByte, weights.data()),
      graph.add_tensorref({num_groups, N}, dtype, scales.data()),
      graph.add_scalar<int64_t>(group_size),
      graph.add_none(),
      output});
    const auto staging = graph.set_output_tensor(output);
    graph.prepare();
    graph.prepack();

    // Poison spare input capacity using only the staging node. Zero weights
    // must not hide activation reads beyond logical K.
    graph.resize_input(0, {1, padded_K});
    graph.propagate_resize();
    std::vector<T> x(padded_K, T(std::numeric_limits<float>::quiet_NaN()));
    graph.maybe_cast_and_copy_into_staging(
        input.staging, x.data(), x.size(), dtype);
    graph.context()->set_cmd();
    graph.execute_nodes().front()->encode(&graph);
    graph.context()->submit_cmd_to_gpu();
    graph.context()->wait_for_queue();

    graph.resize_input(0, {1, K});
    graph.propagate_resize();
    std::fill_n(x.begin(), K, T(1.0f));
    graph.maybe_cast_and_copy_into_staging(input.staging, x.data(), K, dtype);
    graph.execute();
    graph.context()->querypool().extract_results();
    bool has_grouped = false;
    for (const auto& result :
         graph.context()->querypool().get_shader_timestamp_data()) {
      has_grouped |= result.kernel_name.find("_grouped_") != std::string::npos;
    }
    EXPECT_EQ(has_grouped, expect_grouped);
    std::vector<T> actual(N);
    graph.maybe_cast_and_copy_from_staging(
        staging, actual.data(), actual.size(), dtype);
    for (int64_t n = 0; n < N; ++n) {
      ASSERT_EQ(float(actual[n]), float(K)) << "n=" << n;
    }
  }
}

TEST(VulkanComputeGraphTest, q4gsw_decode_with_padded_weights_float) {
  test_q4gsw_decode_with_padded_weights<float>(vkapi::kFloat);
  test_q4gsw_decode_with_padded_weights<float>(
      vkapi::kFloat, 2044, 2048, 4100, 128, /*expect_grouped=*/true);
  test_q4gsw_decode_with_padded_weights<float>(
      vkapi::kFloat, 572, 576, 8192, 64, /*expect_grouped=*/true);
  test_q4gsw_decode_with_padded_weights<float>(
      vkapi::kFloat, 4348, 4352, 2048, 256, /*expect_grouped=*/true);
  test_q4gsw_decode_with_padded_weights<float>(
      vkapi::kFloat, 33248, 33280, 1024, 512, /*expect_grouped=*/false);
}

TEST(VulkanComputeGraphTest, q4gsw_decode_with_padded_weights_half) {
  if (!api::context()->adapter_ptr()->supports_16bit_storage_buffers() ||
      !api::context()->adapter_ptr()->supports_float16_shader_types()) {
    GTEST_SKIP();
  }
  test_q4gsw_decode_with_padded_weights<executorch::aten::Half>(vkapi::kHalf);
  test_q4gsw_decode_with_padded_weights<executorch::aten::Half>(
      vkapi::kHalf, 2044, 2048, 4100, 128, /*expect_grouped=*/true);
  test_q4gsw_decode_with_padded_weights<executorch::aten::Half>(
      vkapi::kHalf, 572, 576, 8192, 64, /*expect_grouped=*/true);
  test_q4gsw_decode_with_padded_weights<executorch::aten::Half>(
      vkapi::kHalf, 4348, 4352, 2048, 256, /*expect_grouped=*/true);
  test_q4gsw_decode_with_padded_weights<executorch::aten::Half>(
      vkapi::kHalf, 33248, 33280, 1024, 512, /*expect_grouped=*/false);
}

#define CREATE_WEIGHT_TENSOR(name, sizes, dtype, val)              \
  std::vector<float> data_##name(utils::multiply_integers(sizes)); \
  std::fill(data_##name.begin(), data_##name.end(), val);          \
  ValueRef name = graph.add_tensorref(sizes, dtype, data_##name.data());

TEST(VulkanComputeGraphTest, test_simple_prepacked_graph) {
  GraphConfig config;
  config.enable_querypool = true;
  ComputeGraph graph(config);

  std::vector<int64_t> size_big = {8, 73, 62};
  std::vector<int64_t> size_small = {8, 73, 1};

  CREATE_WEIGHT_TENSOR(w1, size_small, vkapi::kFloat, 3.5f);
  CREATE_WEIGHT_TENSOR(w2, size_small, vkapi::kFloat, 3.0f);

  // Build graph

  IOValueRef a = graph.add_input_tensor(size_big, vkapi::kFloat);

  ValueRef c = graph.add_tensor(size_big, vkapi::kFloat);
  ValueRef e = graph.add_tensor(size_big, vkapi::kFloat);

  ValueRef w1_packed = graph.add_tensor(size_small, vkapi::kFloat);
  ValueRef w2_packed = graph.add_tensor(size_small, vkapi::kFloat);

  auto prepackFn = VK_GET_OP_FN("et_vk.prepack.default");
  prepackFn(graph, {w1, w1_packed});
  prepackFn(graph, {w2, w2_packed});

  auto addFn = VK_GET_OP_FN("aten.add.Tensor");
  addFn(graph, {a.value, w1_packed, kDummyValueRef, c});

  auto mulFn = VK_GET_OP_FN("aten.mul.Tensor");
  mulFn(graph, {c, w2_packed, e});

  IOValueRef out = {};
  out.value = e;
  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();

  graph.prepack();

  // Run graph

  for (float i = 5.0f; i < 30.0f; i += 10.0f) {
    float val_out = (i + 3.5f) * 3.0f;

    fill_vtensor(graph, a, i);

    // Execute graph
    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); ++i) {
      CHECK_VALUE(data_out, i, val_out);
    }

    if (graph.context()->querypool()) {
      graph.context()->querypool().extract_results();
      graph.context()->querypool().print_results();
    }
  }
}

TEST(VulkanComputeGraphTest, test_simple_shared_objects_with_resize) {
  GraphConfig config;
  config.expect_dynamic_shapes = true;
  ComputeGraph graph(config);
  size_t expected_vma_allocation_count = 0;

  std::vector<int64_t> size_big = {12, 64, 64};
  std::vector<int64_t> size_small = {12, 64, 64};

  // Build graph and regularly check allocation counts

  IOValueRef a = graph.add_input_tensor(
      size_big,
      vkapi::kFloat,
      /*shared_object_idx = */ 2);
  IOValueRef b = graph.add_input_tensor(
      size_small,
      vkapi::kFloat,
      /*shared_object_idx = */ 4);

  // +4: texture_meta_ubo() + staging buffer for each input (2 inputs)
  expected_vma_allocation_count += 4;
  EXPECT_EQ(get_vma_allocation_count(), expected_vma_allocation_count);

  ValueRef c = graph.add_tensor(
      size_big,
      vkapi::kFloat,
      /*shared_object_idx = */ 6);

  auto addFn = VK_GET_OP_FN("aten.add.Tensor");
  addFn(graph, {a.value, b.value, kDummyValueRef, c});

  // +1: meta_ubo() for output tensor c
  expected_vma_allocation_count += 1;
  EXPECT_EQ(get_vma_allocation_count(), expected_vma_allocation_count);

  IOValueRef d = graph.add_input_tensor(
      size_small,
      vkapi::kFloat,
      /*shared_object_idx = */ 2);

  // +2: texture_meta_ubo() + staging buffer for input d
  expected_vma_allocation_count += 2;
  EXPECT_EQ(get_vma_allocation_count(), expected_vma_allocation_count);

  ValueRef e = graph.add_tensor(
      size_big,
      vkapi::kFloat,
      /*shared_object_idx = */ 4);

  auto mulFn = VK_GET_OP_FN("aten.mul.Tensor");
  mulFn(graph, {c, d.value, e});

  // +1: meta_ubo() for output tensor e
  expected_vma_allocation_count += 1;
  EXPECT_EQ(get_vma_allocation_count(), expected_vma_allocation_count);

  IOValueRef out = {};
  out.value = e;
  out.staging = graph.set_output_tensor(out.value);

  // +1: staging buffer (e already has texture_meta_ubo from mul op)
  expected_vma_allocation_count += 1;
  EXPECT_EQ(get_vma_allocation_count(), expected_vma_allocation_count);

  graph.prepare();
  graph.prepack();

  // +3: shared memory allocations for tensors
  expected_vma_allocation_count += 3;
  EXPECT_EQ(get_vma_allocation_count(), expected_vma_allocation_count);

  // Run graph

  std::vector<std::vector<int64_t>> new_sizes_list = {
      {8, 44, 34}, {4, 13, 56}, {8, 12, 64}, {12, 55, 33}, {4, 54, 10}};

  for (auto& new_sizes : new_sizes_list) {
    graph.virtual_resize(a.value, new_sizes);
    graph.virtual_resize(b.value, new_sizes);
    graph.virtual_resize(d.value, new_sizes);
    graph.propagate_resize();

    float val_a = new_sizes[1] + 4.0f;
    float val_b = new_sizes[2] + 1.5f;
    float val_d = new_sizes[0] + 2.0f;
    float val_out = (val_a + val_b) * val_d;

    fill_vtensor(graph, a, val_a);
    fill_vtensor(graph, b, val_b);
    fill_vtensor(graph, d, val_d);

    // Execute graph
    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); i++) {
      CHECK_VALUE(data_out, i, val_out);
    }
  }

  std::vector<std::vector<int64_t>> new_sizes_list_2 = {
      {8, 44, 34}, {4, 13, 56}, {8, 12, 64}, {12, 55, 33}, {4, 54, 10}};

  for (auto& new_sizes : new_sizes_list_2) {
    graph.resize_input(0, new_sizes);
    graph.resize_input(1, new_sizes);
    graph.resize_input(2, new_sizes);
    graph.propagate_resize();

    // Check output shape
    EXPECT_TRUE(graph.sizes_of(out.value) == new_sizes);

    float val_a = new_sizes[1] + 6.0f;
    float val_b = new_sizes[2] + 2.5f;
    float val_d = new_sizes[0] + 4.0f;
    float val_out = (val_a + val_b) * val_d;

    fill_vtensor(graph, a, val_a);
    fill_vtensor(graph, b, val_b);
    fill_vtensor(graph, d, val_d);

    // Execute graph
    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); i++) {
      CHECK_VALUE(data_out, i, val_out);
    }
  }
}

TEST(VulkanComputeGraphTest, test_simple_graph_with_tmp_tensors) {
  GraphConfig config;
  ComputeGraph graph(config);

  std::vector<int64_t> size_big = {8, 64, 124};
  std::vector<int64_t> size_small = {8, 1, 124};

  // Build graph

  IOValueRef a = graph.add_input_tensor(
      size_big, vkapi::kFloat, /*shared_object_idx = */ 0);
  IOValueRef b = graph.add_input_tensor(
      size_small, vkapi::kFloat, /*shared_object_idx = */ 1);

  IOValueRef out = {};

  out.value =
      graph.add_tensor(size_big, vkapi::kFloat, /*shared_object_idx = */ 2);

  // Perform the following compute
  //
  // a, b, out;
  // {
  //   inter;
  //   {
  //     tmp = a + b
  //     tmp2 = tmp + a
  //     inter = tmp2 + b
  //   }
  //   {
  //     tmp = inter + b;
  //     tmp2 = tmp + a
  //     out = tmp2 + b;
  //   }
  // }
  {
    TmpTensor inter(&graph, size_big, vkapi::kFloat);
    EXPECT_TRUE(inter.sobj_idx == 3);
    {
      TmpTensor tmp(&graph, size_big, vkapi::kFloat);
      EXPECT_TRUE(tmp.sobj_idx == 4);
      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {a, b, kDummyValueRef, tmp});

      TmpTensor tmp2(&graph, size_big, vkapi::kFloat);
      EXPECT_TRUE(tmp2.sobj_idx == 5);
      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {tmp, a, kDummyValueRef, tmp2});

      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {tmp2, b, kDummyValueRef, inter});
    }
    {
      TmpTensor tmp(&graph, size_big, vkapi::kFloat);
      EXPECT_TRUE(tmp.sobj_idx == 4);
      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {inter, b, kDummyValueRef, tmp});

      TmpTensor tmp2(&graph, size_big, vkapi::kFloat);
      EXPECT_TRUE(tmp2.sobj_idx == 5);
      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {tmp, a, kDummyValueRef, tmp2});

      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {tmp2, b, kDummyValueRef, out});
    }
  }

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  // Run graph

  for (float i = 5.0f; i < 30.0f; i += 10.0f) {
    float val_a = i + 2.0f;
    float val_b = i + 1.5f;
    float val_tmp = val_a + val_b;
    float val_tmp2 = val_tmp + val_a;
    float val_inter = val_tmp2 + val_b;
    float val_tmp_2 = val_inter + val_b;
    float val_tmp2_2 = val_tmp_2 + val_a;
    float val_out = val_tmp2_2 + val_b;

    fill_vtensor(graph, a, val_a);
    fill_vtensor(graph, b, val_b);

    graph.execute();

    EXTRACT_TENSOR(out);

    // Sanity check that the values are correct
    for (size_t i = 0; i < graph.numel_of(out.value); ++i) {
      CHECK_VALUE(data_out, i, val_out);
    }
  }
}

TEST(VulkanComputeGraphTest, test_large_graph) {
  auto build_start_time = std::chrono::system_clock::now();
  GraphConfig config;
  config.expect_dynamic_shapes = true;
  ComputeGraph graph(config);

  int64_t input_w = 256;
  int64_t input_h = 256;
  int64_t input_c = 8;

  std::vector<int64_t> size_big = {input_c, input_h, input_w};
  std::vector<int64_t> size_small = {input_c, input_h, 1};

  std::vector<int64_t> size_big_alt = {input_c / 2, input_h / 2, input_w / 2};
  std::vector<int64_t> size_small_alt = {input_c / 2, input_h / 2, 1};

  // Build graph

  IOValueRef a = graph.add_input_tensor(size_big, vkapi::kFloat, 2);
  IOValueRef b = graph.add_input_tensor(size_small, vkapi::kFloat, 4);

  ValueRef c = graph.add_tensor(size_big, vkapi::kFloat, 6);

  auto addFn = VK_GET_OP_FN("aten.add.Tensor");
  addFn(graph, {a.value, b.value, kDummyValueRef, c});

  int n = 100;

  for (int i = 0; i < n; i++) {
    addFn(graph, {c, b.value, kDummyValueRef, a.value});

    addFn(graph, {a.value, b.value, kDummyValueRef, c});
  }

  IOValueRef out = {};
  out.value = c;
  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  auto build_end_time = std::chrono::system_clock::now();

  auto build_time = std::chrono::duration_cast<std::chrono::microseconds>(
      build_end_time - build_start_time);

  std::stringstream ss;
  for (int i = 0; i < 10; i++) {
    auto resize_start_time = std::chrono::system_clock::now();
    if (i % 2 == 0) {
      graph.resize_input(0, size_big_alt);
      graph.resize_input(1, size_small_alt);
    } else {
      graph.resize_input(0, size_big);
      graph.resize_input(1, size_small);
    }
    graph.propagate_resize();
    auto resize_end_time = std::chrono::system_clock::now();

    auto resize_time = std::chrono::duration_cast<std::chrono::microseconds>(
        resize_end_time - resize_start_time);

    float val_a = 1.0f;
    float val_b = 2.0f;

    float val_e = val_a + val_b * (2 * n + 1);

    auto inference_start_time = std::chrono::system_clock::now();

    fill_vtensor(graph, a, val_a);
    fill_vtensor(graph, b, val_b);

    graph.execute();

    EXTRACT_TENSOR(out);

    auto inference_end_time = std::chrono::system_clock::now();

    auto inference_time = std::chrono::duration_cast<std::chrono::microseconds>(
        inference_end_time - inference_start_time);

    for (int i = 0; i < graph.numel_of(out.value); i++) {
      CHECK_VALUE(data_out, i, val_e);
    }

    ss << "[          ] Resize:    " << std::setw(10) << std::right
       << resize_time.count() << " us" << std::endl;
    ss << "[          ] Inference: " << std::setw(10) << std::right
       << inference_time.count() << " us" << std::endl;
  }
  ss << "[          ] Model Load:" << std::setw(10) << std::right
     << build_time.count() << " us" << std::endl;
  std::cout << ss.str();
}

void test_clone(
    std::vector<int64_t> sizes,
    utils::StorageType src_storage,
    utils::GPUMemoryLayout src_layout,
    utils::StorageType dst_storage,
    utils::GPUMemoryLayout dst_layout) {
  GraphConfig config;
  ComputeGraph graph(config);

  IOValueRef a =
      graph.add_input_tensor(sizes, vkapi::kFloat, src_storage, src_layout);

  IOValueRef out = {};
  out.value = graph.add_tensor(sizes, vkapi::kFloat, dst_storage, dst_layout);

  auto copyFn = VK_GET_OP_FN("aten.clone.default");
  copyFn(graph, {a.value, kDummyValueRef, out.value});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();
  graph.prepack();

  fill_vtensor(graph, a, 0.0f, /*iota = */ true);

  graph.propagate_resize();
  graph.execute();

  EXTRACT_TENSOR(out);
  EXTRACT_TENSOR(a);

  for (int i = 0; i < graph.numel_of(a.value); ++i) {
    EXPECT_TRUE(data_out[i] == data_a[i]);
  }
}

TEST(VulkanComputeGraphTest, test_clone) {
  std::vector<std::pair<utils::GPUMemoryLayout, utils::GPUMemoryLayout>> cases{
      {utils::kWidthPacked, utils::kWidthPacked},
      {utils::kWidthPacked, utils::kChannelsPacked},
      {utils::kChannelsPacked, utils::kChannelsPacked},
  };

  for (std::vector<int64_t> sizes : standard_sizes_to_test) {
    for (auto& [src_layout, dst_layout] : cases) {
      test_clone(
          sizes, utils::kTexture3D, src_layout, utils::kBuffer, dst_layout);
      test_clone(
          sizes, utils::kBuffer, src_layout, utils::kTexture3D, dst_layout);
      test_clone(
          sizes, utils::kTexture3D, src_layout, utils::kTexture3D, dst_layout);
    }
  }
}

TEST(VulkanComputeGraphTest, test_view_change_packing) {
  std::vector<std::pair<utils::GPUMemoryLayout, utils::GPUMemoryLayout>>
      layout_pairs = {
          {utils::kWidthPacked, utils::kChannelsPacked},
          {utils::kWidthPacked, utils::kHeightPacked},
          {utils::kWidthPacked, utils::kWidthPacked},
          {utils::kHeightPacked, utils::kChannelsPacked},
          {utils::kHeightPacked, utils::kHeightPacked},
          {utils::kHeightPacked, utils::kHeightPacked},
          {utils::kChannelsPacked, utils::kChannelsPacked},
          {utils::kChannelsPacked, utils::kHeightPacked},
          {utils::kChannelsPacked, utils::kHeightPacked},
      };

  int64_t n = 3;
  int64_t c = 2;
  int64_t h = 2;
  int64_t w = 5;
  std::vector<int64_t> size = {n, c, h, w};

  for (auto layout_pair : layout_pairs) {
    GraphConfig config;
    ComputeGraph graph(config);

    IOValueRef in =
        graph.add_input_tensor(size, vkapi::kFloat, layout_pair.first);

    IOValueRef out = {};
    out.value = graph.add_tensor(size, vkapi::kFloat, layout_pair.second);

    auto viewFn = VK_GET_OP_FN("aten.view_copy.default");
    viewFn(graph, {in.value, graph.add_none(), out.value});

    out.staging = graph.set_output_tensor(out.value);

    graph.prepare();
    graph.prepack();

    fill_vtensor(graph, in, 0.0, true);

    graph.execute();

    EXTRACT_TENSOR(out);

    // The extracted data is a flattened nchw buffer. Hence, should expect the
    // all elements inside the out array to match the index.
    for (int i = 0; i < graph.numel_of(out.value); i++) {
      CHECK_VALUE(data_out, i, i);
    }
  }
}

TEST(VulkanComputeGraphTest, direct_copy_prepack_preserves_padded_rows) {
  for (const std::vector<int64_t>& sizes :
       {std::vector<int64_t>{2, 3}, {2, 4}}) {
    SCOPED_TRACE(::testing::Message() << ::testing::PrintToString(sizes));
    std::vector<float> data(utils::multiply_integers(sizes));
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = float(i + 1);
    }
    ComputeGraph graph(GraphConfig{});
    const auto input = graph.add_tensorref(sizes, vkapi::kFloat, data.data());
    const auto out = prepack_direct_copy_buffer(graph, input);
    const auto staging = graph.set_output_tensor(out);
    graph.prepare();
    graph.prepack();
    graph.execute();
    std::vector<float> output(data.size());
    graph.maybe_cast_and_copy_from_staging(
        staging, output.data(), output.size(), vkapi::kFloat);
    EXPECT_EQ(output, data);
  }
}

TEST(VulkanComputeGraphTest, buffer_copy_convert_preserves_order_after_resize) {
  for (const auto in_layout :
       {utils::kWidthPacked, utils::kHeightPacked, utils::kChannelsPacked}) {
    for (const auto out_layout :
         {utils::kWidthPacked, utils::kHeightPacked, utils::kChannelsPacked}) {
      for (const auto dtype : {vkapi::kFloat, vkapi::kHalf}) {
        SCOPED_TRACE(
            ::testing::Message() << "in_layout=" << in_layout << " out_layout="
                                 << out_layout << " dtype=" << dtype);
        ComputeGraph graph(GraphConfig{});
        const auto input = graph.add_input_tensor(
            {2, 3, 4}, vkapi::kFloat, utils::kBuffer, in_layout);
        const auto out =
            graph.add_tensor({2, 3, 4}, dtype, utils::kBuffer, out_layout);
        const auto none = graph.add_none();
        VK_GET_OP_FN("dim_order_ops._to_dim_order_copy.default")
        (graph, {input.value, none, none, none, none, none, none, out});
        const auto staging = graph.set_output_tensor(out);
        graph.prepare();
        graph.prepack();
        for (const std::vector<int64_t>& sizes :
             {std::vector<int64_t>{2, 3, 4}, {2, 3, 3}, {2, 2, 3}}) {
          graph.resize_input(0, sizes);
          graph.propagate_resize();
          std::vector<float> data(utils::multiply_integers(sizes));
          for (size_t i = 0; i < data.size(); ++i) {
            data[i] = float(i + 1);
          }
          graph.maybe_cast_and_copy_into_staging(
              input.staging, data.data(), data.size(), vkapi::kFloat);
          graph.execute();
          if (dtype == vkapi::kHalf) {
            std::vector<executorch::aten::Half> output(data.size());
            graph.maybe_cast_and_copy_from_staging(
                staging, output.data(), output.size(), dtype);
            for (size_t i = 0; i < data.size(); ++i) {
              EXPECT_EQ(float(output[i]), data[i]);
            }
          } else {
            std::vector<float> output(data.size());
            graph.maybe_cast_and_copy_from_staging(
                staging, output.data(), output.size(), vkapi::kFloat);
            EXPECT_EQ(output, data);
          }
        }
      }
    }
  }
}

TEST(VulkanComputeGraphTest, buffer_implicit_packed_dim_is_innermost) {
  struct TestCase {
    std::vector<int64_t> sizes;
    utils::GPUMemoryLayout layout;
    // A view of the tensor whose packed dim is explicit and innermost.
    std::vector<int64_t> padded_sizes;
    std::vector<int64_t> padded_dim_order;
  };
  for (const auto& test_case : std::vector<TestCase>{
           {{7}, utils::kChannelsPacked, {1, 4, 1, 7}, {0, 2, 3, 1}},
           {{3, 5}, utils::kChannelsPacked, {1, 4, 3, 5}, {0, 2, 3, 1}},
           {{7}, utils::kHeightPacked, {1, 1, 4, 7}, {0, 1, 3, 2}}}) {
    SCOPED_TRACE(
        ::testing::Message() << ::testing::PrintToString(test_case.sizes)
                             << " layout=" << test_case.layout);
    ComputeGraph graph(GraphConfig{});
    const auto input = graph.add_input_tensor(
        test_case.sizes, vkapi::kFloat, utils::kBuffer, test_case.layout);
    EXPECT_FALSE(graph.is_contiguous(input.value));
    const auto padded = graph.add_tensor_view(
        input.value, test_case.padded_sizes, test_case.padded_dim_order);
    const auto staging = graph.set_output_tensor(padded);
    graph.prepare();
    graph.prepack();

    std::vector<float> data(utils::multiply_integers(test_case.sizes));
    std::iota(data.begin(), data.end(), 1.0f);
    graph.maybe_cast_and_copy_into_staging(
        input.staging, data.data(), data.size(), vkapi::kFloat);
    graph.execute();

    // Index 0 of the packed dim holds the data; the rest is zero padding.
    std::vector<float> output(utils::multiply_integers(test_case.padded_sizes));
    graph.maybe_cast_and_copy_from_staging(
        staging, output.data(), output.size(), vkapi::kFloat);
    std::vector<float> expected(output.size(), 0.0f);
    std::copy(data.begin(), data.end(), expected.begin());
    EXPECT_EQ(output, expected);
  }
}

// The input arrives with NaN in the padding of its last K vec4, as when the op
// that produces it leaves padding unwritten. Only the logical K may be read.
TEST(VulkanComputeGraphTest, dynamic_clamp_zeroes_output_padding) {
  // Width-packed [3, 5] pads its width to 8.
  constexpr int64_t H = 3;
  constexpr int64_t W = 5;
  constexpr int64_t padded_W = 8;
  std::vector<float> input(H * W);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = float(i) * 0.5f - 4.0f;
  }
  const std::vector<float> poison(H * padded_W, 7.0f);
  for (const utils::StorageType storage : {utils::kBuffer, utils::kTexture3D}) {
    SCOPED_TRACE(storage == utils::kBuffer ? "buffer" : "texture3d");
    ComputeGraph graph(GraphConfig{});
    const ValueRef in =
        graph.add_tensor({H, W}, vkapi::kFloat, storage, utils::kWidthPacked);
    const ValueRef staging_in = graph.set_input_tensor(in);
    const ValueRef out =
        graph.add_tensor({H, W}, vkapi::kFloat, storage, utils::kWidthPacked);
    // A view of the output's physical texels writes poison into its padding
    // before the clamp runs, and reads the padding back after.
    const ValueRef padded = graph.add_tensor_view(out, {H, padded_W}, {0, 1});
    const ValueRef staging_poison = graph.set_input_tensor(padded);
    const ValueRef low = graph.add_symint(0);
    const ValueRef high = graph.add_symint(0);
    VK_GET_OP_FN("aten.clamp.default")(graph, {in, low, high, out});
    const ValueRef staging_out = graph.set_output_tensor(out);
    const ValueRef staging_padded = graph.set_output_tensor(padded);
    graph.prepare();
    graph.prepack();

    // Neither bound range contains zero, so the padding must be masked.
    for (const auto& [low_val, high_val] :
         {std::pair<int32_t, int32_t>{1, 2}, {-3, -1}}) {
      SCOPED_TRACE(low_val);
      graph.set_symint(low, low_val);
      graph.set_symint(high, high_val);
      graph.maybe_cast_and_copy_into_staging(
          staging_in, input.data(), input.size(), vkapi::kFloat);
      graph.maybe_cast_and_copy_into_staging(
          staging_poison, poison.data(), poison.size(), vkapi::kFloat);
      graph.execute();

      std::vector<float> output(H * W);
      graph.maybe_cast_and_copy_from_staging(
          staging_out, output.data(), output.size(), vkapi::kFloat);
      std::vector<float> physical(H * padded_W);
      graph.maybe_cast_and_copy_from_staging(
          staging_padded, physical.data(), physical.size(), vkapi::kFloat);
      for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(
            output[i], std::clamp(input[i], float(low_val), float(high_val)))
            << "i=" << i;
      }
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = W; w < padded_W; ++w) {
          EXPECT_EQ(physical[h * padded_W + w], 0.0f)
              << "h=" << h << " w=" << w;
        }
      }
    }
  }
}

TEST(VulkanComputeGraphTest, gemm_ignores_buffer_k_padding) {
  constexpr int64_t B = 2;
  constexpr int64_t M = 3;
  constexpr int64_t K = 7;
  constexpr int64_t N = 5;
  constexpr int64_t padded_K = 8;
  for (const std::string op :
       {"aten.linear.default", "aten.mm.default", "aten.bmm.default"}) {
    SCOPED_TRACE(op);
    const bool linear = op == "aten.linear.default";
    const int64_t batches = op == "aten.bmm.default" ? B : 1;
    const auto batched = [&](std::vector<int64_t> sizes) {
      if (batches > 1) {
        sizes.insert(sizes.begin(), batches);
      }
      return sizes;
    };

    std::vector<float> x(batches * M * padded_K);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = i % padded_K == K ? NAN : float(i % 7) * 0.25f - 0.75f;
    }
    // [N, K] for linear, otherwise [K, N] per batch.
    std::vector<float> w(batches * K * N);
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = float(i % 5) * 0.5f - 1.0f;
    }

    ComputeGraph graph(GraphConfig{});
    // The input is a view of a buffer that holds its row padding explicitly.
    const IOValueRef padded = graph.add_input_tensor(
        batched({M, padded_K}), vkapi::kFloat, utils::kBuffer);
    const std::vector<int64_t> input_sizes = batched({M, K});
    std::vector<int64_t> dim_order(input_sizes.size());
    std::iota(dim_order.begin(), dim_order.end(), 0);
    const ValueRef input =
        graph.add_tensor_view(padded.value, input_sizes, dim_order);
    const ValueRef out =
        graph.add_tensor(batched({M, N}), vkapi::kFloat, utils::kBuffer);
    IOValueRef weight{};
    if (linear) {
      weight.value = graph.add_tensorref({N, K}, vkapi::kFloat, w.data());
      VK_GET_OP_FN(op)(graph, {input, weight.value, graph.add_none(), out});
    } else {
      weight = graph.add_input_tensor(
          batched({K, N}), vkapi::kFloat, utils::kBuffer);
      VK_GET_OP_FN(op)(graph, {input, weight.value, out});
    }
    const ValueRef staging_out = graph.set_output_tensor(out);
    graph.prepare();
    graph.prepack();

    graph.maybe_cast_and_copy_into_staging(
        padded.staging, x.data(), x.size(), vkapi::kFloat);
    if (!linear) {
      graph.maybe_cast_and_copy_into_staging(
          weight.staging, w.data(), w.size(), vkapi::kFloat);
    }
    graph.execute();

    std::vector<float> output(batches * M * N);
    graph.maybe_cast_and_copy_from_staging(
        staging_out, output.data(), output.size(), vkapi::kFloat);
    for (int64_t b = 0; b < batches; ++b) {
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          float expected = 0.0f;
          for (int64_t k = 0; k < K; ++k) {
            const float w_kn = linear ? w[n * K + k] : w[(b * K + k) * N + n];
            expected += x[(b * M + m) * padded_K + k] * w_kn;
          }
          EXPECT_NEAR(output[(b * M + m) * N + n], expected, 1e-4f)
              << "b=" << b << " m=" << m << " n=" << n;
        }
      }
    }
  }
}

TEST(VulkanComputeGraphTest, buffer_view_preserves_highdim_outer_order) {
  ComputeGraph graph(GraphConfig{});
  const std::vector<int64_t> sizes = {2, 2, 2, 2, 1, 1, 3, 4};
  const auto input = graph.add_input_tensor(
      sizes, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  graph.virtual_transpose(input.value, 0, 1);
  IOValueRef out;
  out.value = graph.add_tensor(
      sizes, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  VK_GET_OP_FN("aten.view_copy.default")
  (graph, {input.value, graph.add_none(), out.value});
  out.staging = graph.set_output_tensor(out.value);
  graph.prepare();
  graph.prepack();
  fill_vtensor(graph, input, 0.0, true);
  graph.execute();
  EXTRACT_TENSOR(out);
  for (int i = 0; i < graph.numel_of(out.value); ++i) {
    CHECK_VALUE(data_out, i, i);
  }
}

TEST(VulkanComputeGraphTest, unary_preserves_shape_after_resize) {
  // Vulkan bounds sin and cos to 2^-11 absolute error and derives tan's
  // precision from sin(x) / cos(x); this is that quotient's worst-case error.
  const auto tan_tolerance = [](float x) {
    constexpr float sin_cos_error = 1.0f / 2048.0f;
    const float c = std::abs(std::cos(x));
    return sin_cos_error * (c + std::abs(std::sin(x))) /
        (c * (c - sin_cos_error));
  };
  for (const auto storage : {utils::kBuffer, utils::kTexture3D}) {
    for (const auto layout :
         {utils::kWidthPacked, utils::kHeightPacked, utils::kChannelsPacked}) {
      for (const bool use_tan : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << "storage=" << storage << " layout="
                                 << layout << " use_tan=" << use_tan);
        ComputeGraph graph(GraphConfig{});
        const auto input =
            graph.add_input_tensor({2, 3, 4}, vkapi::kFloat, storage, layout);
        const auto out =
            graph.add_tensor({2, 3, 4}, vkapi::kFloat, storage, layout);
        VK_GET_OP_FN(use_tan ? "aten.tan.default" : "aten.neg.default")
        (graph, {input.value, out});
        const auto staging = graph.set_output_tensor(out);
        graph.prepare();
        graph.prepack();
        for (const std::vector<int64_t>& sizes :
             {std::vector<int64_t>{2, 3, 4}, {2, 3, 3}, {2, 2, 3}}) {
          graph.resize_input(0, sizes);
          graph.propagate_resize();
          EXPECT_EQ(graph.sizes_of(out), sizes);
          std::vector<float> data(utils::multiply_integers(sizes));
          for (size_t i = 0; i < data.size(); ++i) {
            data[i] = 0.125f * float(i % 7 + 1);
          }
          graph.maybe_cast_and_copy_into_staging(
              input.staging, data.data(), data.size(), vkapi::kFloat);
          graph.execute();
          std::vector<float> output(data.size());
          graph.maybe_cast_and_copy_from_staging(
              staging, output.data(), output.size(), vkapi::kFloat);
          for (size_t i = 0; i < data.size(); ++i) {
            EXPECT_NEAR(
                output[i],
                use_tan ? std::tan(data[i]) : -data[i],
                use_tan ? tan_tolerance(data[i]) : 1e-5);
          }
        }
      }
    }
  }
}

TEST(VulkanComputeGraphTest, binary_packed_dim_broadcast_after_resize) {
  const std::vector<int64_t> a_sizes = {2, 3, 5};
  for (const auto storage : {utils::kBuffer, utils::kTexture3D}) {
    for (const auto layout :
         {utils::kWidthPacked, utils::kHeightPacked, utils::kChannelsPacked}) {
      SCOPED_TRACE(
          ::testing::Message()
          << "storage=" << storage << " layout=" << layout);
      ComputeGraph graph(GraphConfig{});
      const auto a =
          graph.add_input_tensor(a_sizes, vkapi::kFloat, storage, layout);
      const auto b =
          graph.add_input_tensor(a_sizes, vkapi::kFloat, storage, layout);
      const auto out =
          graph.add_tensor(a_sizes, vkapi::kFloat, storage, layout);
      VK_GET_OP_FN("aten.add.Tensor")
      (graph, {a.value, b.value, kDummyValueRef, out});
      const auto staging = graph.set_output_tensor(out);
      graph.prepare();
      graph.prepack();

      // Toggle whether b broadcasts along the packed dim after the graph is
      // built.
      const int64_t packed_dim = 2 - graph.packed_dim_of(out);
      std::vector<int64_t> b_broadcast_sizes = a_sizes;
      b_broadcast_sizes[packed_dim] = 1;
      for (const std::vector<int64_t>& b_sizes :
           {b_broadcast_sizes, a_sizes, b_broadcast_sizes}) {
        graph.resize_input(1, b_sizes);
        graph.propagate_resize();
        ASSERT_EQ(graph.sizes_of(out), a_sizes);

        std::vector<float> a_data(utils::multiply_integers(a_sizes));
        std::iota(a_data.begin(), a_data.end(), 1.0f);
        std::vector<float> b_data(utils::multiply_integers(b_sizes));
        std::iota(b_data.begin(), b_data.end(), 100.0f);
        graph.maybe_cast_and_copy_into_staging(
            a.staging, a_data.data(), a_data.size(), vkapi::kFloat);
        graph.maybe_cast_and_copy_into_staging(
            b.staging, b_data.data(), b_data.size(), vkapi::kFloat);
        graph.execute();

        std::vector<float> output(a_data.size());
        graph.maybe_cast_and_copy_from_staging(
            staging, output.data(), output.size(), vkapi::kFloat);
        for (int64_t c = 0; c < a_sizes[0]; ++c) {
          for (int64_t h = 0; h < a_sizes[1]; ++h) {
            for (int64_t w = 0; w < a_sizes[2]; ++w) {
              const int64_t b_idx = (std::min(c, b_sizes[0] - 1) * b_sizes[1] +
                                     std::min(h, b_sizes[1] - 1)) *
                      b_sizes[2] +
                  std::min(w, b_sizes[2] - 1);
              const int64_t out_idx = (c * a_sizes[1] + h) * a_sizes[2] + w;
              EXPECT_EQ(output[out_idx], a_data[out_idx] + b_data[b_idx]);
            }
          }
        }
      }
    }
  }
}

class VulkanToFromGPUShaderTest : public ::testing::Test {
 public:
  void SetUp() override {
    // Make sure we are starting with a clean slate
    EXPECT_TRUE(get_vma_allocation_count() == 0);
  }

  void TearDown() override {
    context()->flush();

    // Make sure we are ending with a clean slate
    EXPECT_TRUE(get_vma_allocation_count() == 0);
  }
};

template <typename T>
void run_from_gpu_test(
    std::vector<int64_t>& sizes,
    utils::GPUMemoryLayout memory_layout =
        utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED,
    vkapi::ScalarType dtype = vkapi::kFloat,
    utils::StorageType storage_type = utils::StorageType::TEXTURE_3D) {
  vTensor vten = vTensor(context(), sizes, dtype, storage_type, memory_layout);

  std::string kernel_name("idx_fill_texture");
  add_dtype_suffix(kernel_name, vten.dtype());

  int32_t offset = -50;

  {
    vkapi::PipelineBarrier pipeline_barrier{};
    context()->submit_compute_job(
        VK_KERNEL_FROM_STR(kernel_name),
        pipeline_barrier,
        GlobalWorkGrid(
            utils::make_uvec3(vten.logical_limits()), kTextureExtentsWorkGrid),
        LocalWorkGroup(4u, 4u, 4u),
        {vten.packed_dim(), offset},
        VK_NULL_HANDLE,
        0,
        vten.image(
            pipeline_barrier,
            vkapi::PipelineStage::COMPUTE,
            vkapi::MemoryAccessType::WRITE),
        vten.sizes_ubo());
  }

  StagingBuffer staging_buffer(
      context(),
      dtype,
      vten.staging_buffer_numel(),
      vkapi::CopyDirection::DEVICE_TO_HOST);

  if (dtype == vkapi::kChar &&
      !context()->adapter_ptr()->has_full_int8_buffers_support()) {
    record_bitw8_image_to_nchw_nobitw8buffer_op(
        context(), vten, staging_buffer);
  } else {
    record_image_to_nchw_op(context(), vten, staging_buffer.buffer());
  }

  submit_to_gpu();

  std::vector<T> data_out(vten.staging_buffer_numel());

  if (dtype == vkapi::kHalf && staging_buffer.dtype() == vkapi::kFloat) {
    staging_buffer.cast_float_to_half_and_copy_to(
        reinterpret_cast<uint16_t*>(data_out.data()), data_out.size());
  } else {
    VK_CHECK_COND(dtype == staging_buffer.dtype());
    staging_buffer.copy_to(data_out.data(), staging_buffer.nbytes());
  }

  for (int i = 0; i < vten.numel(); i++) {
    CHECK_VALUE(data_out, i, i + offset);
  }
}

template <typename T>
void round_trip_test(
    std::vector<int64_t>& sizes,
    utils::GPUMemoryLayout memory_layout =
        utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED,
    vkapi::ScalarType dtype = vkapi::kFloat,
    utils::StorageType storage_type = utils::StorageType::TEXTURE_3D) {
  vTensor vten = vTensor(context(), sizes, dtype, storage_type, memory_layout);

  // Create and fill input staging buffer
  StagingBuffer staging_buffer_in(
      context(),
      dtype,
      vten.staging_buffer_numel(),
      vkapi::CopyDirection::HOST_TO_DEVICE);

  std::vector<T> data_in(vten.staging_buffer_numel());
  for (int i = 0; i < data_in.size(); i++) {
    data_in[i] = T(i * -1);
  }
  // When float16 buffers are not supported, staging buffer uses float32
  // storage. Use conversion methods to properly copy half data.
  if (dtype == vkapi::kHalf && staging_buffer_in.dtype() == vkapi::kFloat) {
    staging_buffer_in.cast_half_to_float_and_copy_from(
        reinterpret_cast<const uint16_t*>(data_in.data()), data_in.size());
  } else {
    staging_buffer_in.copy_from(data_in.data(), vten.staging_buffer_nbytes());
  }

  // Output staging buffer
  StagingBuffer staging_buffer_out(
      context(),
      dtype,
      vten.staging_buffer_numel(),
      vkapi::CopyDirection::DEVICE_TO_HOST);

  record_nchw_to_image_op(context(), staging_buffer_in.buffer(), vten);

  // Copy data in and out of the tensor
  if (dtype == vkapi::kChar &&
      !context()->adapter_ptr()->has_full_int8_buffers_support()) {
    record_bitw8_image_to_nchw_nobitw8buffer_op(
        context(), vten, staging_buffer_out);
  } else {
    record_image_to_nchw_op(context(), vten, staging_buffer_out.buffer());
  }

  // Execute command buffer
  submit_to_gpu();

  // Extract data from output staging buffer
  std::vector<T> data_out(vten.staging_buffer_numel());
  // When float16 buffers are not supported, staging buffer uses float32
  // storage. Use conversion methods to properly copy out to half data.
  if (dtype == vkapi::kHalf && staging_buffer_out.dtype() == vkapi::kFloat) {
    staging_buffer_out.cast_float_to_half_and_copy_to(
        reinterpret_cast<uint16_t*>(data_out.data()), data_out.size());
  } else {
    staging_buffer_out.copy_to(data_out.data(), staging_buffer_out.nbytes());
  }

  // All indices should be equal to the input data
  for (int i = 0; i < vten.numel(); i++) {
    CHECK_VALUE(data_out, i, data_in[i]);
  }
}

template <typename T>
void compute_graph_round_trip_test(
    std::vector<int64_t>& sizes,
    utils::GPUMemoryLayout memory_layout =
        utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED,
    vkapi::ScalarType dtype = vkapi::kFloat,
    utils::StorageType storage_type = utils::StorageType::TEXTURE_3D) {
  GraphConfig config;
  ComputeGraph graph(config);

  ValueRef r_tensor =
      graph.add_tensor(sizes, dtype, storage_type, memory_layout);
  ValueRef r_staging_in = graph.set_input_tensor(r_tensor);
  ValueRef r_staging_out = graph.set_output_tensor(r_tensor);

  graph.prepare();
  graph.prepack();

  std::vector<T> data_in(graph.numel_of(r_tensor));
  for (int i = 0; i < data_in.size(); i++) {
    data_in[i] = T(i * -1);
  }
  graph.maybe_cast_and_copy_into_staging(
      r_staging_in, data_in.data(), data_in.size(), dtype);

  graph.execute();

  std::vector<T> data_out(graph.staging_buffer_numel_of(r_tensor));
  graph.maybe_cast_and_copy_from_staging(
      r_staging_out, data_out.data(), data_out.size(), dtype);

  for (int i = 0; i < data_in.size(); i++) {
    CHECK_VALUE(data_out, i, data_in[i]);
  }
}

TEST(VulkanToFromGPUShaderTest, round_trip_tests) {
  // The below tests will fill each texel element with the value of the linear
  // buffer index that corresponds to it. The texel at position (0, 0, 0) will
  // be filled with the values [0, 1, 2, 3], the texel at position (1, 0, 0)
  // will be filled with the values [4, 5, 6, 7], and so forth. The contents of
  // the texture are then written back to the CPU, and to check that the
  // transfer has ben performed correctly the value at each index of the CPU
  // data buffer should be equal to the index.
  //
  // The below test cases should ensure that the total number of elements does
  // not exceed 2048, or else the tests will fail for FP16 textures due to
  // precision issues. Half precision floating point formats can only represent
  // integers from 2048 to 4096 using intervals of 2.
  std::vector<std::vector<int64_t>> to_test = {
      // 2D sizes
      {17, 21},
      {67, 23},
      {55, 33},
      // 3D sizes
      {7, 9, 13},
      {21, 2, 19},
      {17, 17, 5},
      // 4D sizes
      {7, 3, 13, 7},
      {11, 9, 9, 1},
      {3, 3, 3, 3},
      {3, 1, 7, 13},
  };

  // These sizes are set such that the total number of elements is less than
  // 128 which is the maximum representable value for int8.
  std::vector<std::vector<int64_t>> to_test_int8 = {
      // 2D sizes
      {14, 7},
      // 3D sizes
      {3, 7, 5},
      {4, 2, 11},
      // 4D sizes
      {3, 3, 3, 3},
      {7, 1, 6, 3},
  };

#define RUN_TESTS(ctype, dtype)                                      \
  round_trip_test<ctype>(                                            \
      sizes, utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED, dtype); \
  round_trip_test<ctype>(                                            \
      sizes, utils::GPUMemoryLayout::TENSOR_WIDTH_PACKED, dtype);    \
  round_trip_test<ctype>(                                            \
      sizes, utils::GPUMemoryLayout::TENSOR_HEIGHT_PACKED, dtype);   \
  compute_graph_round_trip_test<ctype>(                              \
      sizes, utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED, dtype); \
  compute_graph_round_trip_test<ctype>(                              \
      sizes, utils::GPUMemoryLayout::TENSOR_WIDTH_PACKED, dtype);    \
  compute_graph_round_trip_test<ctype>(                              \
      sizes, utils::GPUMemoryLayout::TENSOR_HEIGHT_PACKED, dtype);

  for (auto& sizes : to_test) {
    RUN_TESTS(float, vkapi::kFloat)
    RUN_TESTS(executorch::aten::Half, vkapi::kHalf)
  }

  for (auto& sizes : to_test_int8) {
    RUN_TESTS(int8_t, vkapi::kChar);
  }

#undef RUN_TESTS
}

//
// Operator Smoke Tests
//

void test_binary_op(
    std::string op_name,
    std::vector<int64_t> sizes_big,
    std::vector<int64_t> sizes_small,
    vkapi::ScalarType dtype,
    utils::GPUMemoryLayout memory_layout) {
  GraphConfig config;
  ComputeGraph graph(config);

  IOValueRef arg2{};

  // Build graph

  IOValueRef arg1 = graph.add_input_tensor(sizes_big, dtype, memory_layout);
  arg2 = graph.add_input_tensor(sizes_small, dtype, memory_layout);

  IOValueRef out;
  out.value = graph.add_tensor(sizes_big, dtype, memory_layout);

  std::stringstream ss;
  ss << "aten.";
  ss << op_name;
  ss << ".Tensor";
  VK_GET_OP_FN(ss.str())
  (graph, {arg1.value, arg2.value, kDummyValueRef, out.value});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();

  graph.prepack();

  for (int i = 1; i < 4; i++) {
    float val_arg1 = i + 1.5;
    float val_arg2 = i - 3.5;

    float val_out = val_arg1 + val_arg2;
    if (op_name == "sub") {
      val_out = val_arg1 - val_arg2;
    }
    if (op_name == "mul") {
      val_out = val_arg1 * val_arg2;
    }
    if (op_name == "div") {
      val_out = val_arg1 / val_arg2;
    }

    execute_graph_and_check_output(graph, {val_arg1, val_arg2}, {val_out});
  }
}

#define CALL_TEST_FN_FORALL_CONDITIONS(_)                   \
  _(vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked)  \
  _(vkapi::kFloat, utils::kTexture3D, utils::kHeightPacked) \
  _(vkapi::kFloat, utils::kTexture3D, utils::kChannelsPacked)

#define CALL_TEST_FN_FOR_W_PACKED(_)                              \
  _(vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked, false) \
  _(vkapi::kFloat, utils::kTexture3D, utils::kWidthPacked, true)  \
  _(vkapi::kFloat, utils::kBuffer, utils::kWidthPacked, false)    \
  _(vkapi::kFloat, utils::kBuffer, utils::kWidthPacked, true)

#define CALL_TEST_FN_FOR_C_PACKED(_)                                 \
  _(vkapi::kFloat, utils::kTexture3D, utils::kChannelsPacked, false) \
  _(vkapi::kFloat, utils::kTexture3D, utils::kChannelsPacked, true)  \
  _(vkapi::kFloat, utils::kBuffer, utils::kChannelsPacked, false)    \
  _(vkapi::kFloat, utils::kBuffer, utils::kChannelsPacked, true)

TEST(VulkanComputeGraphOpsTest, add_smoke_test) {
#define RUN_TESTS(dtype, storage, layout)                         \
  test_binary_op("add", {17, 21}, {17, 21}, dtype, layout);       \
  test_binary_op("add", {17, 21}, {1, 1}, dtype, layout);         \
  test_binary_op("sub", {11, 22}, {11, 22}, dtype, layout);       \
  test_binary_op("sub", {11, 22}, {11, 1}, dtype, layout);        \
  test_binary_op("add", {7, 17, 17}, {7, 17, 17}, dtype, layout); \
  test_binary_op("add", {7, 17, 17}, {7, 1, 17}, dtype, layout);  \
  test_binary_op("sub", {9, 9, 7}, {9, 9, 7}, dtype, layout);     \
  test_binary_op("sub", {9, 9, 7}, {9, 1, 1}, dtype, layout);

  CALL_TEST_FN_FORALL_CONDITIONS(RUN_TESTS);

#undef RUN_TESTS
}

void test_mm(
    int B,
    int M,
    int K,
    int N,
    vkapi::ScalarType dtype,
    utils::StorageType storage_type,
    utils::GPUMemoryLayout memory_layout,
    bool prepack = true) {
  std::vector<int64_t> mat2_size = {B, K, N};

  std::vector<float> mat2_data(utils::multiply_integers(mat2_size));
  std::fill(mat2_data.begin(), mat2_data.end(), 2.0f);
  ComputeGraph graph = build_mm_graph(
      B, M, K, N, dtype, storage_type, memory_layout, mat2_data, prepack);

  graph.prepare();
  graph.prepack();

  for (int i = 1; i < 4; i++) {
    if (prepack) {
      float val_mat1 = i;
      float val_out = K * (val_mat1 * 2.0f);
      execute_graph_and_check_output(graph, {val_mat1}, {val_out});
    } else {
      float val_mat1 = i;
      float val_mat2 = i + 1;
      float val_out = K * (val_mat1 * val_mat2);
      execute_graph_and_check_output(graph, {val_mat1, val_mat2}, {val_out});
    }
  }
}

TEST(VulkanComputeGraphOpsTest, mm_smoke_test) {
#define RUN_TESTS(dtype, storage_type, layout, prepack) \
  test_mm(                                              \
      /*B = */ 1,                                       \
      /*M = */ 31,                                      \
      /*K = */ 127,                                     \
      /*N = */ 23,                                      \
      dtype,                                            \
      storage_type,                                     \
      layout,                                           \
      prepack);                                         \
  test_mm(                                              \
      /*B = */ 5,                                       \
      /*M = */ 31,                                      \
      /*K = */ 127,                                     \
      /*N = */ 23,                                      \
      dtype,                                            \
      storage_type,                                     \
      layout,                                           \
      prepack);                                         \
  test_mm(                                              \
      /*B = */ 7,                                       \
      /*M = */ 13,                                      \
      /*K = */ 89,                                      \
      /*N = */ 17,                                      \
      dtype,                                            \
      storage_type,                                     \
      layout,                                           \
      prepack);                                         \
  test_mm(                                              \
      /*B = */ 1,                                       \
      /*M = */ 13,                                      \
      /*K = */ 89,                                      \
      /*N = */ 17,                                      \
      dtype,                                            \
      storage_type,                                     \
      layout,                                           \
      prepack);

  CALL_TEST_FN_FOR_W_PACKED(RUN_TESTS);

#undef RUN_TESTS
}

TEST(VulkanComputeGraphOpsTest, legacy_qdq_preserves_padded_buffers) {
  for (const auto layout :
       {utils::kWidthPacked, utils::kHeightPacked, utils::kChannelsPacked}) {
    SCOPED_TRACE(::testing::Message() << "layout=" << layout);
    ComputeGraph graph(GraphConfig{});
    const std::vector<int64_t> sizes = {1, 3, 5, 7};
    const auto input =
        graph.add_input_tensor(sizes, vkapi::kFloat, utils::kBuffer, layout);
    const auto out =
        graph.add_input_tensor(sizes, vkapi::kFloat, utils::kBuffer, layout);
    const auto packed = graph.add_tensor(
        sizes, vkapi::kInt8x4, utils::kBuffer, utils::kPackedInt8_4W4C);
    const auto scale = graph.add_scalar(0.25);
    const auto zero_point = graph.add_scalar(int64_t(0));
    add_quantize_and_pack_4w4c_node(
        graph, input.value, scale, zero_point, packed);
    add_unpack_4w4c_and_dequantize_node(
        graph, packed, scale, zero_point, out.value);
    graph.set_output_tensor(out.value);
    graph.prepare();
    graph.prepack();
    execute_graph_and_check_output(graph, {1.0f, 0.0f}, {1.0f});
  }
}

TEST(VulkanComputeGraphOpsTest, gemm_ignores_nonfinite_padding) {
  for (const auto dtype : {vkapi::kFloat, vkapi::kHalf}) {
    for (const bool linear : {false, true}) {
      for (const int64_t K : {1, 2, 3, 5}) {
        SCOPED_TRACE(
            ::testing::Message()
            << "dtype=" << dtype << " linear=" << linear << " K=" << K);
        GraphConfig config;
        ComputeGraph graph(config);
        const auto input = graph.add_input_tensor(
            {2, K}, dtype, utils::kBuffer, utils::kWidthPacked);
        const auto activation = graph.add_tensor(
            {2, K}, dtype, utils::kBuffer, utils::kWidthPacked);
        VK_GET_OP_FN("aten.rsqrt.default")
        (graph, {input.value, activation});

        const std::vector<int64_t> weight_sizes =
            linear ? std::vector<int64_t>{3, K} : std::vector<int64_t>{K, 3};
        const std::vector<float> weights(3 * K, 1.0f);
        const std::vector<uint16_t> half_weights(3 * K, 0x3C00);
        const void* weight_data = dtype == vkapi::kHalf
            ? static_cast<const void*>(half_weights.data())
            : static_cast<const void*>(weights.data());
        const auto weight =
            graph.add_tensorref(weight_sizes, dtype, weight_data);
        const auto out = graph.add_tensor(
            {2, 3}, dtype, utils::kBuffer, utils::kWidthPacked);
        if (linear) {
          VK_GET_OP_FN("aten.linear.default")
          (graph, {activation, weight, graph.add_none(), out});
        } else {
          VK_GET_OP_FN("aten.mm.default")
          (graph, {activation, weight, out});
        }
        const auto staging_out = graph.set_output_tensor(out);
        graph.prepare();
        graph.prepack();
        if (dtype == vkapi::kHalf) {
          const std::vector<executorch::aten::Half> data(2 * K, 1.0f);
          graph.maybe_cast_and_copy_into_staging(
              input.staging, data.data(), data.size(), dtype);
          graph.execute();
          std::vector<executorch::aten::Half> output(6);
          graph.maybe_cast_and_copy_from_staging(
              staging_out, output.data(), output.size(), dtype);
          for (const auto value : output) {
            EXPECT_EQ(float(value), float(K));
          }
        } else {
          execute_graph_and_check_output(graph, {1.0f}, {float(K)});
        }
      }
    }
  }
}

void test_mm_with_resize_reencode(
    int B,
    int M,
    int K,
    int N,
    vkapi::ScalarType dtype,
    utils::StorageType storage_type,
    utils::GPUMemoryLayout memory_layout) {
  ASSERT_TRUE(M > 1);

  std::vector<int64_t> mat2_size = {B, K, N};
  std::vector<float> mat2_data(utils::multiply_integers(mat2_size));
  std::fill(mat2_data.begin(), mat2_data.end(), 2.0f);

  ComputeGraph graph = build_mm_graph(
      B, M, K, N, dtype, storage_type, memory_layout, mat2_data, false);

  graph.prepare();
  graph.prepack();

  for (int i = 1; i < 4; i++) {
    float val_mat1 = i;
    float val_mat2 = i + 1;
    float val_out = K * (val_mat1 * val_mat2);
    execute_graph_and_check_output(graph, {val_mat1, val_mat2}, {val_out});
  }

  // Switch to GEMV mode
  int new_K = K / 2;
  std::vector<int64_t> new_mat1_size = {1, new_K};
  std::vector<int64_t> new_mat2_size = {new_K, N};
  graph.resize_input(0, new_mat1_size);
  graph.resize_input(1, new_mat2_size);
  graph.propagate_resize();

  for (int i = 1; i < 4; i++) {
    float val_mat1 = i;
    float val_mat2 = i + 1;
    float val_out = new_K * (val_mat1 * val_mat2);
    execute_graph_and_check_output(graph, {val_mat1, val_mat2}, {val_out});
  }
}

TEST(VulkanComputeGraphOpsTest, test_graph_resize_reencode) {
  test_mm_with_resize_reencode(
      /*B = */ 1,
      /*M = */ 31,
      /*K = */ 127,
      /*N = */ 23,
      vkapi::kFloat,
      utils::kTexture3D,
      utils::kWidthPacked);
}

void test_grid_priors(
    std::vector<int64_t> input_sizes,
    std::vector<int64_t> output_sizes,
    int stride,
    double offset,
    const std::vector<float>& data_out_expected) {
  GraphConfig config;
  ComputeGraph graph(config);

  // Build graph
  IOValueRef in = graph.add_input_tensor(
      input_sizes,
      vkapi::kFloat,
      utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED);
  IOValueRef out;
  out.value = graph.add_tensor(
      output_sizes,
      vkapi::kFloat,
      utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED);

  VK_GET_OP_FN("et_vk.grid_priors.default")
  (graph,
   {in.value,
    graph.add_scalar<int64_t>(stride),
    graph.add_scalar<double>(offset),
    out.value});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();

  graph.prepack();

  // Resize input
  graph.propagate_resize();

  // run graph
  graph.execute();

  std::vector<float> output_data(graph.staging_buffer_numel_of(out.value));
  graph.maybe_cast_and_copy_from_staging(
      out.staging, output_data.data(), output_data.size(), vkapi::kFloat);

  // check results
  std::vector<int64_t> out_sizes = graph.sizes_of(out.value);
  int h_out = utils::val_at(-2, out_sizes);
  int w_out = utils::val_at(-1, out_sizes);
  for (size_t i = 0; i < h_out; ++i) {
    for (size_t j = 0; j < w_out; ++j) {
      size_t idx_out = i * w_out + j;
      CHECK_VALUE(output_data, idx_out, data_out_expected[idx_out]);
    }
  }
}

TEST(VulkanComputeGraphOpsTest, grid_priors_test) {
  test_grid_priors(
      /*input size = */ {1, 5, 2, 3},
      /*output size = */ {6, 2},
      /*stride = */ 1,
      /*offset = */ 0.0,
      /*data_out_expected = */ {0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1});

  test_grid_priors(
      /*input size = */ {1, 5, 2, 3},
      /*output size = */ {6, 2},
      /*stride = */ 8,
      /*offset = */ 0.5,
      /*data_out_expected = */ {4, 4, 12, 4, 20, 4, 4, 12, 12, 12, 20, 12});
}

void test_to_copy() {
  GraphConfig config;
  config.set_storage_type_override(utils::kTexture3D);
  ComputeGraph graph(config);
  int M = 8;
  int N = 8;
  int K = 8;
  // Build graph
  IOValueRef in = graph.add_input_tensor(
      {1, M, N, K},
      vkapi::kFloat,
      utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED);

  std::vector<float> data_in =
      create_random_float_buffer(M * N * K, -1024, 1024);
  graph.maybe_cast_and_copy_into_staging(
      in.staging, data_in.data(), data_in.size(), vkapi::kFloat);

  IOValueRef out;
  out.value = graph.add_tensor(
      {1, M, N, K},
      vkapi::kHalf,
      utils::GPUMemoryLayout::TENSOR_CHANNELS_PACKED);

  auto op = VK_GET_OP_FN("aten._to_copy.default");
  op(graph,
     {in.value,
      graph.add_none(),
      graph.add_none(),
      graph.add_none(),
      graph.add_none(),
      graph.add_none(),
      graph.add_none(),
      out.value});

  out.staging = graph.set_output_tensor(out.value);

  graph.prepare();

  graph.prepack();
  graph.propagate_resize();
  graph.execute();

  std::vector<torch::executor::Half> output_data(graph.numel_of(out.value));
  graph.maybe_cast_and_copy_from_staging(
      out.staging, output_data.data(), output_data.size(), vkapi::kHalf);

  EXPECT_EQ(data_in.size(), output_data.size());

#ifdef VULKAN_DEBUG
  float mse_ex = 0.0f;
  float mse_vk = 0.0f;
#endif

  // check results
  for (size_t i = 0; i < output_data.size(); ++i) {
    float input = data_in[i];
    torch::executor::Half expected_output =
        static_cast<torch::executor::Half>(input);
    uint16_t* expected_bits = reinterpret_cast<uint16_t*>(&expected_output);
    torch::executor::Half output = output_data[i];
    uint16_t* output_bits = reinterpret_cast<uint16_t*>(&output);

#ifdef VULKAN_DEBUG
    std::string msg;
    msg.reserve(64);
    msg = "input = " + std::to_string(input) + "(0b" +
        std::bitset<32>(*reinterpret_cast<uint32_t*>(&input)).to_string() +
        "), expected output = " + std::to_string(expected_output) + "(0b" +
        std::bitset<16>(*expected_bits).to_string() +
        "), received output = " + std::to_string(output) + "(0b" +
        std::bitset<16>(*output_bits).to_string() + ")";

    std::cout << msg << std::endl;

    mse_ex += std::pow(expected_output - input, 2);
    mse_vk += std::pow(output - input, 2);
#endif

    // Note: Torch executor half "rounds up" when converting to fp16 whereas
    // most driver implementations of Vulkan's opFConvert() just truncates the
    // extra bits for performance (rounding introduces conditional).
    // Example:
    // INPUT F32 = 25.248 (sign{0b0}, exp{0b10000011},
    // mantissa{0b10010011111101111100111}),
    // TORCH HALF OUTPUT F16 = 25.25 (sign{0b0}, exp{0b10011},
    // mantissa{0b1001010000}),
    // VULKAN OUTPUT F16 = 25.2344 (sign{0b0}, exp{0b10011},
    // mantissa{0b1001001111})
    // Note:
    // The vulkan mantissa exactly matches the first 10
    // bits of the input 23 bit mantissa. But since the 11th bit is 1, the
    // torch half output is rounded up (essentially adding a 1).
    // Vulkan mantissa{0b1001001111} + 1 = Torch half mantissa{0b1001010000}

    EXPECT_TRUE(
        (*output_bits == *expected_bits) ||
        /*rounding error*/ ((*output_bits + 1u) == *expected_bits));
  }

#ifdef VULKAN_DEBUG
  mse_ex /= output_data.size();
  mse_vk /= output_data.size();

  std::cout << "========================================================="
            << std::endl;
  std::cout << "mse_ex = " << mse_ex << ", mse_vk = " << mse_vk << std::endl;
#endif
}

TEST(VulkanComputeGraphOpsTest, test_to_copy) {
  test_to_copy();
}

vkapi::ShaderInfo pick_dynamic_dispatch_shader(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& additional_args) {
  const ValueRef mat1 = args[1].refs[0];

  std::string kernel_name = "dynamic_dispatch_test";
  if (graph->size_at<int32_t>(-2, mat1) == 1) {
    kernel_name += "_var1";
  } else {
    kernel_name += "_var2";
  }
  return VK_KERNEL_FROM_STR(kernel_name);
}

GlobalWorkGrid pick_dynamic_dispatch_gwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)shader;
  const ValueRef out = args[0].refs[0];
  return GlobalWorkGrid(
      utils::make_uvec3(graph->logical_limits_of(out)),
      kTextureExtentsWorkGrid);
}

LocalWorkGroup pick_dynamic_dispatch_lwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)graph;
  (void)shader;
  (void)gwg;
  return LocalWorkGroup(64u, 1u, 1u);
}

void resize_dynamic_dispatch_node(
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& additional_args) {
  const ValueRef out = args[0].refs[0];
  const ValueRef mat1 = args[1].refs[0];

  std::vector<int64_t> out_sizes = graph->sizes_of(mat1);
  out_sizes.at(out_sizes.size() - 2) = 1;

  graph->virtual_resize(out, out_sizes);
}

void add_dynamic_dispatch_test_node(
    ComputeGraph& graph,
    const ValueRef mat1,
    const ValueRef mat2,
    const ValueRef out) {
  graph.execute_nodes().emplace_back(new DynamicDispatchNode(
      graph,
      pick_dynamic_dispatch_shader,
      pick_dynamic_dispatch_gwg,
      pick_dynamic_dispatch_lwg,
      // Inputs and Outputs
      {{out, vkapi::kWrite}, {{mat1, mat2}, vkapi::kRead}},
      // Shader params buffers
      {},
      // Push Constants
      {graph.sizes_pc_of(out),
       graph.sizes_pc_of(mat1),
       graph.sizes_pc_of(mat2)},
      // Specialization constants
      {},
      // Resize Logic
      {},
      resize_dynamic_dispatch_node));
}

vkcompute::ComputeGraph build_dynamic_dispatch_test_graph(int M, int N) {
  using namespace vkcompute;
  GraphConfig config;
  config.expect_dynamic_shapes = true;
  ComputeGraph graph(config);

  vkapi::ScalarType dtype = vkapi::kFloat;
  utils::StorageType in_out_stype = utils::kTexture3D;
  utils::GPUMemoryLayout memory_layout = utils::kWidthPacked;

  std::vector<int64_t> mat1_size = {M, N};
  std::vector<int64_t> mat2_size = {M, N};
  std::vector<int64_t> out_size = {1, N};

  IOValueRef mat1 =
      graph.add_input_tensor(mat1_size, dtype, in_out_stype, memory_layout);
  IOValueRef mat2{};

  mat2.value = graph.add_tensor(mat2_size, dtype, in_out_stype, memory_layout);
  mat2.staging = graph.set_input_tensor(mat2.value);

  IOValueRef out;
  out.value = graph.add_tensor(out_size, dtype, in_out_stype, memory_layout);

  add_dynamic_dispatch_test_node(graph, mat1, mat2, out);

  out.staging = graph.set_output_tensor(out.value);

  return graph;
}

void test_dynamic_dispatch(int M, int N) {
  ComputeGraph graph = build_dynamic_dispatch_test_graph(M, N);

  graph.prepare();
  graph.prepack();

  for (int i = 1; i < 4; i++) {
    float val_mat1 = i;
    float val_mat2 = i + 1;
    // 5.3 is a hardcoded offset in the compute shader
    float val_out = M * (val_mat1 * val_mat2) + 5.5;
    execute_graph_and_check_output(graph, {val_mat1, val_mat2}, {val_out});
  }

  // Switch to GEMV mode
  int new_N = N / 2;
  std::vector<int64_t> new_mat1_size = {1, new_N};
  std::vector<int64_t> new_mat2_size = {1, new_N};
  graph.resize_input(0, new_mat1_size);
  graph.resize_input(1, new_mat2_size);
  graph.propagate_resize();

  for (int i = 1; i < 4; i++) {
    float val_mat1 = i;
    float val_mat2 = i + 1;
    float val_out = (val_mat1 * val_mat2) + 2.25;
    execute_graph_and_check_output(graph, {val_mat1, val_mat2}, {val_out});
  }
}

TEST(VulkanComputeGraphOpsTest, test_dynamic_dispatch_graph) {
  test_dynamic_dispatch(128, 128);
}

//
// Int8x4 Staging Tests
//

void test_int8x4_staging_round_trip(
    const std::vector<int64_t>& sizes,
    const utils::GPUMemoryLayout layout) {
  GraphConfig config;
  ComputeGraph graph(config);

  const int32_t numel = utils::multiply_integers(sizes);

  // Build graph:
  // staging_in (kInt8x4) -> [execute: nchw_to_int8x4_buffer] -> tensor
  // (kInt8x4)
  //                      -> [execute: int8x4_buffer_to_nchw] -> staging_out
  ValueRef tensor =
      graph.add_tensor(sizes, vkapi::kInt8x4, utils::kBuffer, layout);

  ValueRef staging_in = graph.set_input_tensor(tensor);
  ValueRef staging_out = graph.set_output_tensor(tensor);

  // staging_buffer_numel_of returns padded_numel / 4 (number of int32
  // elements). Multiply by 4 to get the byte count, which is used to zero-pad
  // the input.
  const size_t staging_numel = graph.staging_buffer_numel_of(tensor);
  // Create NCHW int8 input data zero-padded to the full staging buffer size.
  std::vector<int8_t> data_in(staging_numel * 4, 0);
  for (int32_t i = 0; i < numel; ++i) {
    data_in[i] = static_cast<int8_t>(static_cast<uint8_t>(i * 37 + 13));
  }

  graph.prepare();
  // prepack() allocates Vulkan memory for all tensors even when there are no
  // prepack nodes; it must be called before execute().
  graph.prepack();

  // Copy NCHW int8 data into the input staging buffer. The staging buffer has
  // kInt8x4 dtype (staging_numel int32 elements), so reinterpret the int8 data
  // as int32 for the copy call.
  graph.maybe_cast_and_copy_into_staging(
      staging_in,
      reinterpret_cast<const int32_t*>(data_in.data()),
      staging_numel,
      vkapi::kInt8x4);

  graph.execute();

  // Read back packed int32s from staging. The staging dtype is kInt8x4 (4
  // bytes per element = one packed int32 holding 4 int8 values).
  std::vector<int32_t> data_out_packed(staging_numel);
  graph.maybe_cast_and_copy_from_staging(
      staging_out, data_out_packed.data(), staging_numel, vkapi::kInt8x4);

  // Verify each int8 element matches the round-trip
  for (int32_t i = 0; i < numel; ++i) {
    const uint8_t byte = static_cast<uint8_t>(
        static_cast<uint32_t>(data_out_packed[i / 4]) >> ((i % 4) * 8));
    const int8_t actual = static_cast<int8_t>(byte);
    EXPECT_EQ(actual, data_in[i])
        << "Mismatch at nchw index " << i << " for sizes [" << sizes[0]
        << (sizes.size() > 1 ? ", " + std::to_string(sizes[1]) : "")
        << (sizes.size() > 2 ? ", " + std::to_string(sizes[2]) : "")
        << (sizes.size() > 3 ? ", " + std::to_string(sizes[3]) : "")
        << "] layout " << layout;
  }
}

TEST(VulkanComputeGraphTest, test_int8x4_staging_round_trip) {
  const std::vector<utils::GPUMemoryLayout> layouts = {
      utils::kPackedInt8_4C,
      utils::kPackedInt8_4W,
      utils::kPackedInt8_4W4C,
      utils::kPackedInt8_4C1W,
  };
  for (const auto& sizes : standard_sizes_to_test) {
    for (const auto layout : layouts) {
      test_int8x4_staging_round_trip(sizes, layout);
    }
  }
}

TEST(VulkanComputeGraphTest, test_int8x4_staging_byte_dtype_round_trip) {
  const std::vector<utils::GPUMemoryLayout> layouts = {
      utils::kPackedInt8_4C,
      utils::kPackedInt8_4W,
      utils::kPackedInt8_4W4C,
      utils::kPackedInt8_4C1W,
  };
  const std::vector<std::vector<int64_t>> shapes = {
      {7}, {7, 11}, {2, 9, 7}, {2, 3, 5, 7}, {1, 4, 8, 8}};
  for (const auto& sizes : shapes) {
    for (const auto layout : layouts) {
      for (const auto dtype : {vkapi::kChar, vkapi::kByte}) {
        SCOPED_TRACE(
            ::testing::Message() << "layout " << layout << " dtype " << dtype);
        GraphConfig config;
        ComputeGraph graph(config);
        const ValueRef tensor =
            graph.add_tensor(sizes, vkapi::kInt8x4, utils::kBuffer, layout);
        const ValueRef staging_in = graph.set_input_tensor(tensor, dtype);
        const ValueRef staging_out = graph.set_output_tensor(tensor, dtype);
        const size_t numel = utils::multiply_integers(sizes);

        EXPECT_GE(graph.get_staging(staging_in)->nbytes(), numel);
        EXPECT_GE(graph.get_staging(staging_out)->nbytes(), numel);
        std::vector<uint8_t> data_in(numel);
        for (size_t i = 0; i < numel; ++i) {
          data_in[i] = static_cast<uint8_t>(i * 37 + 13);
        }
        std::vector<uint8_t> data_out(numel);

        graph.prepare();
        graph.prepack();
        graph.maybe_cast_and_copy_into_staging(
            staging_in, data_in.data(), numel, dtype);
        graph.execute();
        graph.maybe_cast_and_copy_from_staging(
            staging_out, data_out.data(), numel, dtype);
        EXPECT_EQ(data_out, data_in);
      }
    }
  }
}

TEST(VulkanWorkGroupSizeTest, lwg) {
  const LocalWorkGroup lwg(64u, 2u, 1u);

  EXPECT_EQ(lwg.x(), 64u);
  EXPECT_EQ(lwg.y(), 2u);
  EXPECT_EQ(lwg.z(), 1u);
  EXPECT_TRUE(lwg.is_valid());
  EXPECT_EQ(lwg.nthreads(), 128u);
  EXPECT_EQ(lwg.target_total_nthreads(), 64u);
  EXPECT_EQ(static_cast<utils::uvec3>(lwg), utils::uvec3({64u, 2u, 1u}));

  const LocalWorkGroup targeted_lwg(8u, 4u, 1u, 128u);
  EXPECT_EQ(targeted_lwg.target_total_nthreads(), 128u);
  EXPECT_EQ(targeted_lwg, LocalWorkGroup(8u, 4u, 1u, 64u));
  EXPECT_EQ(LocalWorkGroup(kLinearLwg, 1u), LocalWorkGroup(kCubeLwg, 1u));

  const LocalWorkGroup large_z_lwg(1u, 1u, 1024u);
  EXPECT_EQ(large_z_lwg.z(), 1024u);

  EXPECT_FALSE(LocalWorkGroup().is_valid());
}

TEST(VulkanWorkGroupSizeTest, lwg_validation) {
  const utils::uvec3 max_lwg{1024u, 1024u, 64u};
  const LocalWorkGroup lwg(8u, 8u, 1u);

  EXPECT_NO_THROW(lwg.validate(max_lwg, 64u));
  EXPECT_THROW(LocalWorkGroup().validate(max_lwg, 64u), vkapi::Error);
  EXPECT_THROW(
      LocalWorkGroup(128u, 1u, 1u).validate({64u, 1024u, 64u}, 128u),
      vkapi::Error);
  EXPECT_THROW(lwg.validate(max_lwg, 32u), vkapi::Error);
}

TEST(VulkanWorkGroupSizeTest, lwg_shape) {
  EXPECT_EQ(
      static_cast<utils::uvec3>(LocalWorkGroup(kLinearLwg, 64u)),
      utils::uvec3({64u, 1u, 1u}));
  EXPECT_EQ(
      static_cast<utils::uvec3>(LocalWorkGroup(kSquareLwg, 64u)),
      utils::uvec3({8u, 8u, 1u}));
  EXPECT_EQ(
      static_cast<utils::uvec3>(LocalWorkGroup(kCubeLwg, 64u)),
      utils::uvec3({4u, 4u, 4u}));
  EXPECT_EQ(
      static_cast<utils::uvec3>(LocalWorkGroup(kSquareLwg, 128u)),
      utils::uvec3({16u, 8u, 1u}));
  EXPECT_EQ(
      static_cast<utils::uvec3>(LocalWorkGroup(kCubeLwg, 128u)),
      utils::uvec3({8u, 4u, 4u}));
  EXPECT_EQ(
      static_cast<utils::uvec3>(LocalWorkGroup(LwgShape{4u, 2u, 1u}, 64u)),
      utils::uvec3({16u, 4u, 1u}));

  EXPECT_THROW(LocalWorkGroup(kSquareLwg, 48u), vkapi::Error);
  EXPECT_THROW(LocalWorkGroup(8u, 4u, 1u, 48u), vkapi::Error);
  EXPECT_THROW(LocalWorkGroup(LwgShape{}, 64u), vkapi::Error);
}

TEST(VulkanWorkGroupSizeTest, fit_to_global) {
  const LocalWorkGroup cube(kCubeLwg, 64u);
  const GlobalWorkGrid gwg({1024u, 4u, 2u}, kExplicitWorkGrid);

  auto fitted = cube;
  fitted.fit_to_global(gwg);

  EXPECT_EQ(static_cast<utils::uvec3>(fitted), utils::uvec3({4u, 4u, 4u}));
  EXPECT_EQ(fitted.target_total_nthreads(), 64u);

  const LocalWorkGroup square(kSquareLwg, 64u);
  const GlobalWorkGrid shallow_gwg({1024u, 4u, 1u}, kExplicitWorkGrid);
  auto shallow_fitted = square;
  shallow_fitted.fit_to_global(shallow_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(shallow_fitted), utils::uvec3({16u, 4u, 1u}));

  const GlobalWorkGrid permuted_gwg({4u, 1024u, 2u}, kExplicitWorkGrid);
  auto permuted_fitted = cube;
  permuted_fitted.fit_to_global(permuted_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(permuted_fitted), utils::uvec3({4u, 4u, 4u}));

  const LocalWorkGroup linear(kLinearLwg, 64u);
  const GlobalWorkGrid square_gwg({8u, 8u, 1u}, kExplicitWorkGrid);
  auto square_fitted = linear;
  square_fitted.fit_to_global(square_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(square_fitted), utils::uvec3({8u, 8u, 1u}));

  const GlobalWorkGrid large_gwg({1024u, 1024u, 1u}, kExplicitWorkGrid);
  square_fitted.fit_to_global(large_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(square_fitted), utils::uvec3({8u, 8u, 1u}));

  const GlobalWorkGrid wide_gwg({4u, 1024u, 2u}, kExplicitWorkGrid);
  auto wide_fitted = linear;
  wide_fitted.fit_to_global(wide_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(wide_fitted), utils::uvec3({4u, 16u, 1u}));

  const GlobalWorkGrid small_gwg({3u, 3u, 1u}, kExplicitWorkGrid);
  auto small_fitted = square;
  small_fitted.fit_to_global(small_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(small_fitted), utils::uvec3({4u, 4u, 1u}));

  auto explicit_linear = LocalWorkGroup(64u, 1u, 1u);
  explicit_linear.fit_to_global(square_gwg);
  EXPECT_EQ(
      static_cast<utils::uvec3>(explicit_linear), utils::uvec3({64u, 1u, 1u}));
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_at_x_limit) {
  const LocalWorkGroup lwg(64u, 1u, 1u);
  const utils::uvec3 max_wg_count{65536u, 65536u, 65536u};
  GlobalWorkGrid gwg({65536u * 64u, 1u, 1u}, kLinearWorkGrid);
  EXPECT_FALSE(gwg.required_lwg_size().is_valid());
  gwg.wrap_linear_dispatch(max_wg_count);

  EXPECT_EQ(gwg.extents(), utils::uvec3({65536u * 64u, 1u, 1u}));
  EXPECT_EQ(gwg.required_lwg_size(), lwg);
  EXPECT_TRUE(gwg.is_linear());
  EXPECT_EQ(gwg.intent(), kLinearWorkGrid);
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_wraps_across_xy) {
  const LocalWorkGroup lwg(64u, 1u, 1u);
  const utils::uvec3 max_wg_count{65536u, 65536u, 65536u};
  GlobalWorkGrid gwg({65537u * 64u, 1u, 1u}, kLinearWorkGrid);
  gwg.wrap_linear_dispatch(max_wg_count, 64u);

  EXPECT_EQ(gwg.extents(), utils::uvec3({257u * 64u, 256u, 1u}));
  EXPECT_EQ(gwg.required_lwg_size(), lwg);
  EXPECT_TRUE(gwg.is_linear());
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_allows_cooperative_z_lanes) {
  const LocalWorkGroup lwg(1u, 1u, 64u);
  const utils::uvec3 max_wg_count{65536u, 65536u, 65536u};
  GlobalWorkGrid gwg({65537u, 1u, 1u}, kLinearWorkGrid);
  gwg.wrap_linear_dispatch(max_wg_count, lwg);

  EXPECT_EQ(gwg.extents(), utils::uvec3({257u, 256u, 1u}));
  EXPECT_EQ(gwg.required_lwg_size(), lwg);
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_allows_xy_cooperation) {
  const LocalWorkGroup lwg(1u, 8u, 8u);
  const utils::uvec3 max_wg_count{65536u, 65536u, 65536u};
  GlobalWorkGrid gwg({65537u * 8u, 1u, 1u}, kLinearWorkGrid);
  gwg.wrap_linear_dispatch(max_wg_count, lwg);

  EXPECT_EQ(gwg.extents(), utils::uvec3({257u, 2048u, 1u}));
  EXPECT_EQ(gwg.required_lwg_size(), lwg);
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_rejects_insufficient_y) {
  const utils::uvec3 max_wg_count{2u, 1u, 1u};
  GlobalWorkGrid gwg({3u * 64u, 1u, 1u}, kLinearWorkGrid);

  EXPECT_THROW(gwg.wrap_linear_dispatch(max_wg_count, 64u), vkapi::Error);
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_uses_available_x_capacity) {
  const LocalWorkGroup lwg(64u, 1u, 1u);
  const utils::uvec3 max_wg_count{4u, 2u, 1u};
  GlobalWorkGrid gwg({7u * 64u, 1u, 1u}, kLinearWorkGrid);
  gwg.wrap_linear_dispatch(max_wg_count, lwg);

  EXPECT_EQ(gwg.extents(), utils::uvec3({4u * 64u, 2u, 1u}));
}

TEST(VulkanWorkGroupSizeTest, explicit_gwg_preserves_extents) {
  const GlobalWorkGrid gwg({31u, 17u, 5u}, kExplicitWorkGrid);

  EXPECT_EQ(gwg.extents(), utils::uvec3({31u, 17u, 5u}));
  EXPECT_FALSE(gwg.required_lwg_size().is_valid());
  EXPECT_FALSE(gwg.is_linear());
  EXPECT_EQ(gwg.intent(), kExplicitWorkGrid);
}

TEST(VulkanWorkGroupSizeTest, gwg_intents) {
  const utils::uvec3 extents{32u, 24u, 8u};

  EXPECT_EQ(
      GlobalWorkGrid(extents, kTextureExtentsWorkGrid).intent(),
      kTextureExtentsWorkGrid);
  EXPECT_EQ(GlobalWorkGrid(extents, kTiledWorkGrid).intent(), kTiledWorkGrid);

  GlobalWorkGrid texture_grid(extents, kTextureExtentsWorkGrid);
  texture_grid.wrap_linear_dispatch({1u, 1u, 1u}, 64u);
  EXPECT_EQ(texture_grid.extents(), extents);
  EXPECT_FALSE(texture_grid.required_lwg_size().is_valid());
}

TEST(VulkanWorkGroupSizeTest, required_lwg_picker) {
  const LocalWorkGroup required_lwg(1u, 64u, 1u);
  const GlobalWorkGrid gwg({32u, 16u, 1u}, kTiledWorkGrid, required_lwg);

  EXPECT_EQ(gwg.required_lwg_size(), required_lwg);
  EXPECT_EQ(
      pick_required_lwg(nullptr, vkapi::ShaderInfo{}, gwg, {}, {}),
      required_lwg);
}

TEST(VulkanWorkGroupSizeTest, required_lwg_picker_rejects_missing_lwg) {
  const GlobalWorkGrid gwg({32u, 16u, 1u}, kTiledWorkGrid);

  EXPECT_THROW(
      pick_required_lwg(nullptr, vkapi::ShaderInfo{}, gwg, {}, {}),
      vkapi::Error);
}

TEST(VulkanWorkGroupSizeTest, explicit_gwg_rejects_excess_workgroups) {
  const LocalWorkGroup lwg(2u, 1u, 1u);
  const GlobalWorkGrid gwg({5u, 1u, 1u}, kExplicitWorkGrid);

  EXPECT_THROW(gwg.validate(lwg, {2u, 1u, 1u}), vkapi::Error);
}

TEST(VulkanWorkGroupSizeTest, linear_gwg_requires_its_local_hint) {
  const LocalWorkGroup lwg(64u, 1u, 1u);
  GlobalWorkGrid gwg({100u, 1u, 1u}, kLinearWorkGrid);
  gwg.wrap_linear_dispatch({65536u, 65536u, 65536u}, lwg);

  EXPECT_THROW(
      gwg.validate(LocalWorkGroup(32u, 1u, 1u), {65536u, 65536u, 65536u}),
      vkapi::Error);
}

TEST(VulkanWorkGroupSizeTest, adapter_dispatch_recommendations) {
  if (!api::available()) {
    GTEST_SKIP();
  }
  api::Context* const context = api::context();
  const auto* const adapter = context->adapter_ptr();
  const utils::uvec3 max_wg_count = adapter->max_compute_workgroup_count();
  const utils::uvec3 max_lwg = adapter->max_compute_workgroup_size();

  EXPECT_GT(max_wg_count[0], 0u);
  EXPECT_GT(max_wg_count[1], 0u);
  EXPECT_GT(max_wg_count[2], 0u);
  EXPECT_GT(max_lwg[0], 0u);
  EXPECT_GT(adapter->max_compute_workgroup_invocations(), 0u);
  EXPECT_EQ(adapter->recommended_lwg_nthreads(), 64u);
}

TEST(VulkanWorkGroupSizeTest, compute_graph_preserves_dispatch_intent) {
  if (!api::available()) {
    GTEST_SKIP();
  }
  GraphConfig config;
  ComputeGraph graph(config);

  const ValueRef buffer = graph.add_tensor(
      {257}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  const ValueRef texture = graph.add_tensor(
      {1, 2, 3, 4}, vkapi::kFloat, utils::kTexture3D, utils::kChannelsPacked);

  const GlobalWorkGrid buffer_gwg = graph.create_gwg(buffer);
  const GlobalWorkGrid texture_gwg = graph.create_gwg(texture);

  EXPECT_TRUE(buffer_gwg.is_linear());
  EXPECT_EQ(graph.create_lwg(buffer_gwg), buffer_gwg.required_lwg_size());
  EXPECT_FALSE(texture_gwg.is_linear());
}

class VulkanSwiGLUTest : public ::testing::TestWithParam<std::tuple<
                             utils::StorageType,
                             vkapi::ScalarType,
                             utils::GPUMemoryLayout,
                             int64_t,
                             bool>> {};

TEST_P(VulkanSwiGLUTest, MatchesUnfusedAcrossResizes) {
  if (!api::available()) {
    GTEST_SKIP();
  }
  const auto storage = std::get<0>(GetParam());
  const auto dtype = std::get<1>(GetParam());
  const auto layout = std::get<2>(GetParam());
  const auto width = std::get<3>(GetParam());
  const auto broadcast = std::get<4>(GetParam());
  GraphConfig config;
  config.set_storage_type_override(storage);
  config.set_memory_layout_override(layout);
  ComputeGraph graph(config);
  const std::vector<int64_t> max_shape = {2, 63, width};
  const std::vector<int64_t> up_shape =
      broadcast ? std::vector<int64_t>{1, 1, width} : max_shape;
  const IOValueRef gate = graph.add_input_tensor(max_shape, dtype);
  const IOValueRef up = graph.add_input_tensor(up_shape, dtype);
  const ValueRef sigmoid = graph.add_tensor(max_shape, dtype);
  const ValueRef silu = graph.add_tensor(max_shape, dtype);
  const ValueRef unfused = graph.add_tensor(max_shape, dtype);
  const ValueRef fused = graph.add_tensor(max_shape, dtype);
  VK_GET_OP_FN("aten.sigmoid.default")(graph, {gate.value, sigmoid});
  VK_GET_OP_FN("aten.mul.Tensor")(graph, {gate.value, sigmoid, silu});
  VK_GET_OP_FN("aten.mul.Tensor")(graph, {silu, up.value, unfused});
  VK_GET_OP_FN("et_vk.swiglu.default")(graph, {gate.value, up.value, fused});
  const ValueRef unfused_staging = graph.set_output_tensor(unfused);
  const ValueRef fused_staging = graph.set_output_tensor(fused);
  graph.prepare();
  graph.prepack();

  auto check_resizes = [&](auto scalar) {
    using T = decltype(scalar);
    for (const int64_t rows : {1, 7, 63, 1}) {
      SCOPED_TRACE(rows);
      const std::vector<int64_t> shape = {2, rows, width};
      graph.resize_input(0, shape);
      if (!broadcast) {
        graph.resize_input(1, shape);
      }
      graph.propagate_resize();
      ASSERT_EQ(graph.sizes_of(fused), shape);
      const size_t count = 2 * rows * width;
      std::vector<T> gate_data(count);
      std::vector<T> up_data(broadcast ? width : count);
      for (size_t i = 0; i < gate_data.size(); ++i) {
        gate_data[i] = 20.0f * std::sin(static_cast<float>(i));
      }
      for (size_t i = 0; i < up_data.size(); ++i) {
        up_data[i] = 2.0f * std::cos(static_cast<float>(i));
      }
      graph.maybe_cast_and_copy_into_staging(
          gate.staging, gate_data.data(), gate_data.size(), dtype);
      graph.maybe_cast_and_copy_into_staging(
          up.staging, up_data.data(), up_data.size(), dtype);
      graph.execute();
      std::vector<T> expected(count);
      std::vector<T> actual(count);
      graph.maybe_cast_and_copy_from_staging(
          unfused_staging, expected.data(), count, dtype);
      graph.maybe_cast_and_copy_from_staging(
          fused_staging, actual.data(), count, dtype);
      for (size_t i = 0; i < count; ++i) {
        const float x = float(gate_data[i]);
        const float y = float(up_data[broadcast ? i % width : i]);
        const float reference = (x / (1.0f + std::exp(-x))) * y;
        if (dtype == vkapi::kHalf) {
          constexpr float fp16_min_normal = 0x1p-14f;
          constexpr float unfused_rtol = 3e-3f;
          ASSERT_NEAR(
              float(actual[i]),
              reference,
              1e-3f * std::abs(reference) + fp16_min_normal)
              << "element " << i;
          const float sigmoid_reference = 1.0f / (1.0f + std::exp(-x));
          const auto is_subnormal = [](const float value) {
            return value != 0.0f && std::abs(value) < fp16_min_normal;
          };
          const auto may_underflow = [](const float value) {
            return value != 0.0f &&
                std::abs(value) < fp16_min_normal * (1.0f + unfused_rtol);
          };
          float atol = 6e-8f * (std::abs(x * y) + std::abs(y) + 1.0f);
          if (is_subnormal(x) || is_subnormal(y) ||
              may_underflow(sigmoid_reference) ||
              may_underflow(x * sigmoid_reference) ||
              may_underflow(reference)) {
            // Flushing the unfused path to zero can lose the full reference
            // magnitude. Its relative tolerance then vanishes, so the extra
            // 1e-3 covers the fused result's relative error.
            atol += (1.0f + 1e-3f) * std::abs(reference);
          }
          ASSERT_NEAR(
              float(actual[i]),
              float(expected[i]),
              unfused_rtol * std::abs(float(expected[i])) + atol)
              << "element " << i;
        } else {
          ASSERT_NEAR(
              float(actual[i]), reference, 2e-6f * std::abs(reference) + 1e-7f)
              << "element " << i;
          ASSERT_NEAR(
              float(actual[i]),
              float(expected[i]),
              2e-6f * std::abs(float(expected[i])) + 1e-7f)
              << "element " << i;
        }
      }
    }
  };
  if (dtype == vkapi::kHalf) {
    check_resizes(executorch::aten::Half{});
  } else {
    check_resizes(float{});
  }
}

INSTANTIATE_TEST_SUITE_P(
    StorageDtypeLayoutWidthBroadcast,
    VulkanSwiGLUTest,
    ::testing::Combine(
        ::testing::Values(utils::kBuffer, utils::kTexture3D),
        ::testing::Values(vkapi::kFloat, vkapi::kHalf),
        ::testing::Values(
            utils::kWidthPacked,
            utils::kHeightPacked,
            utils::kChannelsPacked),
        ::testing::Values(int64_t(13), int64_t(1023)),
        ::testing::Bool()));

INSTANTIATE_TEST_SUITE_P(
    LlmHiddenSize,
    VulkanSwiGLUTest,
    ::testing::Combine(
        ::testing::Values(utils::kBuffer, utils::kTexture3D),
        ::testing::Values(vkapi::kFloat, vkapi::kHalf),
        ::testing::Values(utils::kWidthPacked),
        ::testing::Values(int64_t(3072)),
        ::testing::Bool()));

namespace {

// A 1x1 convolution graph built through conv2d_pw_impl with a kernel request.
// Weights are uniform in [-1/sqrt(K), 1/sqrt(K)], inputs and bias in [-1, 1].
class PointwiseConvGraph final {
 public:
  PointwiseConvGraph(
      const vkapi::ScalarType dtype,
      const int64_t K,
      const int64_t N,
      const int64_t H,
      const int64_t W,
      const int64_t stride,
      const Conv2dPwRequest& request,
      const int64_t initial_hw = 0)
      : dtype_(dtype), K_(K), N_(N), stride_(stride), graph_(make_config()) {
    std::mt19937 rng(1531);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    weight_.resize(N * K);
    for (float& v : weight_) {
      v = unit(rng) / std::sqrt(float(K));
    }
    bias_.resize(N);
    for (float& v : bias_) {
      v = unit(rng);
    }
    // Constants are rounded to the graph dtype first, so the reference uses
    // the values the GPU sees.
    round_to_dtype(weight_);
    round_to_dtype(bias_);
    weight_half_.assign(weight_.begin(), weight_.end());
    bias_half_.assign(bias_.begin(), bias_.end());
    const bool half = dtype == vkapi::kHalf;
    input_ = graph_.add_input_tensor(
        {1, K, H, W}, dtype, utils::kTexture3D, utils::kChannelsPacked);
    out_ = graph_.add_tensor(
        {1, N, out_size(H), out_size(W)},
        dtype,
        utils::kTexture3D,
        utils::kChannelsPacked);
    // Tensors allocated for H x W with a smaller logical plane when the graph
    // is built.
    if (initial_hw > 0) {
      graph_.virtual_resize(input_.value, {1, K, initial_hw, initial_hw});
      graph_.virtual_resize(
          out_, {1, N, out_size(initial_hw), out_size(initial_hw)});
    }
    conv2d_pw_impl(
        graph_,
        input_.value,
        half ? graph_.add_tensorref({N, K, 1, 1}, dtype, weight_half_.data())
             : graph_.add_tensorref({N, K, 1, 1}, dtype, weight_.data()),
        half ? graph_.add_tensorref({N}, dtype, bias_half_.data())
             : graph_.add_tensorref({N}, dtype, bias_.data()),
        graph_.add_scalar_list<int64_t>({stride, stride}),
        graph_.add_scalar_list<int64_t>({0, 0}),
        out_,
        /*transposed_val=*/false,
        Conv2dEpilogue{},
        request);
    out_staging_ = graph_.set_output_tensor(out_);
    graph_.prepare();
    graph_.prepack();
  }

  ComputeGraph& graph() {
    return graph_;
  }

  void resize(const int64_t H, const int64_t W) {
    graph_.resize_input(0, {1, K_, H, W});
    graph_.propagate_resize();
  }

  // Executes on random inputs, checks the output against a CPU reference at
  // the FP16 convolution tolerance of benchmark_v2 (atol 0.1, rtol 0.01), and
  // returns the dispatched kernel names.
  std::vector<std::string> execute_and_check() {
    const std::vector<int64_t> in_sizes = graph_.sizes_of(input_.value);
    const std::vector<int64_t> out_sizes = graph_.sizes_of(out_);
    const int64_t H = in_sizes[2], W = in_sizes[3];
    const int64_t Ho = out_sizes[2], Wo = out_sizes[3];
    EXPECT_EQ(Ho, out_size(H));
    EXPECT_EQ(Wo, out_size(W));
    std::mt19937 rng(7 + H * 131 + W);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(K_ * H * W);
    for (float& v : x) {
      v = unit(rng);
    }
    round_to_dtype(x);
    std::vector<float> y(N_ * Ho * Wo);
    if (dtype_ == vkapi::kHalf) {
      std::vector<executorch::aten::Half> xh(x.begin(), x.end());
      graph_.maybe_cast_and_copy_into_staging(
          input_.staging, xh.data(), xh.size(), dtype_);
      graph_.execute();
      std::vector<executorch::aten::Half> yh(y.size());
      graph_.maybe_cast_and_copy_from_staging(
          out_staging_, yh.data(), yh.size(), dtype_);
      y.assign(yh.begin(), yh.end());
    } else {
      graph_.maybe_cast_and_copy_into_staging(
          input_.staging, x.data(), x.size(), dtype_);
      graph_.execute();
      graph_.maybe_cast_and_copy_from_staging(
          out_staging_, y.data(), y.size(), dtype_);
    }
    size_t mismatches = 0;
    for (int64_t n = 0; n < N_; ++n) {
      for (int64_t oy = 0; oy < Ho; ++oy) {
        for (int64_t ox = 0; ox < Wo; ++ox) {
          double expected = bias_[n];
          for (int64_t k = 0; k < K_; ++k) {
            expected += double(weight_[n * K_ + k]) *
                x[(k * H + oy * stride_) * W + ox * stride_];
          }
          const double actual = y[(n * Ho + oy) * Wo + ox];
          mismatches +=
              std::abs(actual - expected) > 0.1 + 0.01 * std::abs(expected);
        }
      }
    }
    EXPECT_EQ(mismatches, 0u);
    std::vector<std::string> kernels;
    graph_.context()->querypool().extract_results();
    for (const auto& result :
         graph_.context()->querypool().get_shader_timestamp_data()) {
      kernels.push_back(result.kernel_name);
    }
    return kernels;
  }

 private:
  static GraphConfig make_config() {
    GraphConfig config;
    config.expect_dynamic_shapes = true;
    config.enable_querypool = true;
    return config;
  }

  int64_t out_size(const int64_t in) const {
    return (in - 1) / stride_ + 1;
  }

  void round_to_dtype(std::vector<float>& values) const {
    if (dtype_ == vkapi::kHalf) {
      for (float& v : values) {
        v = float(executorch::aten::Half(v));
      }
    }
  }

  const vkapi::ScalarType dtype_;
  const int64_t K_;
  const int64_t N_;
  const int64_t stride_;
  std::vector<float> weight_;
  std::vector<float> bias_;
  std::vector<executorch::aten::Half> weight_half_;
  std::vector<executorch::aten::Half> bias_half_;
  ComputeGraph graph_;
  IOValueRef input_;
  ValueRef out_;
  ValueRef out_staging_;
};

bool dispatched(
    const std::vector<std::string>& kernels,
    const std::string& name) {
  return std::find(kernels.begin(), kernels.end(), name) != kernels.end();
}

bool dispatched_prefix(
    const std::vector<std::string>& kernels,
    const std::string& prefix) {
  return std::any_of(kernels.begin(), kernels.end(), [&](const auto& k) {
    return k.rfind(prefix, 0) == 0;
  });
}

// A variant the device can run, preferring the Xe2 32x64 tile.
const Conv2dPwCoopmatVariant* runnable_pw_coopmat_variant() {
  ComputeGraph graph{GraphConfig()};
  if (!graph.float16_buffers_enabled()) {
    return nullptr;
  }
  const Conv2dPwCoopmatVariant* preferred =
      find_conv2d_pw_coopmat_variant("conv2d_pw_coopmat_xe2_t32x64_f16_half");
  if (conv2d_pw_coopmat_device_supports(graph, *preferred)) {
    return preferred;
  }
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (!v.diagnostic() && conv2d_pw_coopmat_device_supports(graph, v)) {
      return &v;
    }
  }
  return nullptr;
}

} // namespace

namespace {

// Bytes of the Workgroup-storage variables a SPIR-V module declares (arrays of
// scalars and vectors of 32-bit or 16-bit components).
uint32_t spirv_workgroup_bytes(const vkapi::ShaderInfo& shader) {
  const uint32_t* const words = shader.src_code.bin;
  const uint32_t count = shader.src_code.size / 4u;
  std::map<uint32_t, uint32_t> type_bytes;
  std::map<uint32_t, uint32_t> constants;
  std::map<uint32_t, uint32_t> workgroup_pointee;
  uint32_t total = 0;
  for (uint32_t i = 5; i < count;) {
    const uint32_t op = words[i] & 0xFFFFu;
    const uint32_t n = words[i] >> 16;
    const uint32_t* const w = words + i;
    if (op == 21 || op == 22) { // OpTypeInt, OpTypeFloat
      type_bytes[w[1]] = w[2] / 8u;
    } else if (op == 23) { // OpTypeVector
      type_bytes[w[1]] = type_bytes[w[2]] * w[3];
    } else if (op == 43) { // OpConstant
      constants[w[2]] = w[3];
    } else if (op == 28) { // OpTypeArray
      type_bytes[w[1]] = type_bytes[w[2]] * constants[w[3]];
    } else if (op == 32 && w[2] == 4u) { // OpTypePointer Workgroup
      workgroup_pointee[w[1]] = w[3];
    } else if (op == 59 && w[3] == 4u) { // OpVariable Workgroup
      total += type_bytes[workgroup_pointee[w[1]]];
    }
    i += n;
  }
  return total;
}

} // namespace

TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_variants_are_registered) {
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    SCOPED_TRACE(v.name);
    ASSERT_TRUE(api::shader_registry().has_shader(v.name));
    const vkapi::ShaderInfo shader = VK_KERNEL_FROM_STR(v.name);
    EXPECT_EQ(shader.required_subgroup_size, v.subgroup_size);
    // The descriptor's shared memory size is what the eligibility check
    // compares with the device limit; it must be the shader's.
    EXPECT_EQ(v.shared_bytes(), spirv_workgroup_bytes(shader));
    EXPECT_LE(v.shared_bytes(), 48u * 1024u);
  }
}

TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_workgroup_split) {
  const Conv2dPwCoopmatVariant* const variant =
      find_conv2d_pw_coopmat_variant("conv2d_pw_coopmat_xe2_t16x32_f16_half");
  ComputeGraph graph{GraphConfig()};
  const uint32_t max_y =
      graph.context()->adapter_ptr()->max_compute_workgroup_count()[1];
  // One more pixel tile than fits in y.
  const utils::uvec3 grid = conv2d_pw_coopmat_workgroups(
      graph, *variant, 8u, (max_y + 1u) * variant->tile_m);
  EXPECT_EQ(grid[0], 1u);
  EXPECT_EQ(grid[1], max_y);
  EXPECT_EQ(grid[2], 2u);
  const utils::uvec3 small =
      conv2d_pw_coopmat_workgroups(graph, *variant, 8u, 49u);
  EXPECT_EQ(small[1], 4u);
  EXPECT_EQ(small[2], 1u);
}

TEST(VulkanComputeGraphTest, conv2d_pw_request_dispatch) {
  const Conv2dPwCoopmatVariant* const variant = runnable_pw_coopmat_variant();
  if (variant == nullptr) {
    GTEST_SKIP() << "no conv2d_pw_coopmat variant runs on this device";
  }
  const Conv2dPwRequest coopmat{Conv2dPwRequest::Kind::kCoopmat, variant};
  {
    SCOPED_TRACE("(196, 96, 576) with the variant requested");
    PointwiseConvGraph g(vkapi::kHalf, 576, 96, 14, 14, 1, coopmat);
    EXPECT_TRUE(dispatched(g.execute_and_check(), variant->name));
  }
  // An explicit request for a convolution the variant cannot run is refused
  // when the graph is built.
  EXPECT_ANY_THROW(
      PointwiseConvGraph(vkapi::kFloat, 576, 96, 14, 14, 1, coopmat));
  EXPECT_ANY_THROW(
      PointwiseConvGraph(vkapi::kHalf, 576, 96, 28, 28, 2, coopmat));
  {
    SCOPED_TRACE("(49, 96, 576) automatic and forced wide");
    PointwiseConvGraph automatic(vkapi::kHalf, 576, 96, 7, 7, 1, {});
    EXPECT_TRUE(
        dispatched(automatic.execute_and_check(), "conv2d_pw_tiled_bufw_half"));
    PointwiseConvGraph wide(
        vkapi::kHalf, 576, 96, 7, 7, 1, {Conv2dPwRequest::Kind::kTiledWide});
    EXPECT_TRUE(
        dispatched(wide.execute_and_check(), "conv2d_pw_tiled_4x8_bufw_half"));
  }
}

// A 1025 x 1024 output plane has 65600 pixel tiles of 16 pixels, more than the
// 65535 work groups many devices allow in y.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_dispatch_limit) {
  ComputeGraph probe{GraphConfig()};
  const Conv2dPwCoopmatVariant* variant = nullptr;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.tile_m == 16u && probe.float16_buffers_enabled() &&
        conv2d_pw_coopmat_device_supports(probe, v)) {
      variant = &v;
      break;
    }
  }
  if (variant == nullptr) {
    GTEST_SKIP() << "no 16-pixel conv2d_pw_coopmat variant runs on this device";
  }
  const uint32_t max = probe.context()->adapter_ptr()->max_texture3d_dim();
  if (max < 1025u) {
    GTEST_SKIP() << "1025 x 1024 textures exceed the device limit";
  }
  SCOPED_TRACE(variant->name);
  const utils::uvec3 grid =
      conv2d_pw_coopmat_workgroups(probe, *variant, 8u, 1025u * 1024u);
  const utils::uvec3 max_count =
      probe.context()->adapter_ptr()->max_compute_workgroup_count();
  EXPECT_LE(grid[1], max_count[1]);
  EXPECT_EQ(uint64_t(grid[1]) * grid[2] >= 65600u, true);
  PointwiseConvGraph g(
      vkapi::kHalf,
      8,
      8,
      1025,
      1024,
      1,
      {Conv2dPwRequest::Kind::kCoopmat, variant});
  EXPECT_TRUE(dispatched(g.execute_and_check(), variant->name));
}

// 64 * 64 + alpha * residual with residual -4096 and alpha = 1 + 2^-12, which
// fp16 rounds to 1: -1 with the exact alpha (fp32 epilogue), 0 with the rounded
// one (fp16 epilogue: tiled shaders and fp16-accumulation variants). A
// variant-requested graph resized to one pixel runs the tiled fallback with the
// rounded alpha and the fp32 variant again after growing back.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_fp32_epilogue_params) {
  ComputeGraph probe{GraphConfig()};
  const auto runnable = [&](const bool fp32) -> const Conv2dPwCoopmatVariant* {
    for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
      if (v.fp32_accumulation == fp32 && probe.float16_buffers_enabled() &&
          conv2d_pw_coopmat_device_supports(probe, v)) {
        return &v;
      }
    }
    return nullptr;
  };
  const Conv2dPwCoopmatVariant* const f32 = runnable(true);
  const Conv2dPwCoopmatVariant* const f16 = runnable(false);
  if (f32 == nullptr || f16 == nullptr) {
    GTEST_SKIP() << "no conv2d_pw_coopmat variant runs on this device";
  }
  constexpr float kAlpha = 1.000244140625f;
  ASSERT_NE(api::half_to_float(api::float_to_half(kAlpha)), kAlpha);
  const auto run = [&](const Conv2dPwCoopmatVariant* variant,
                       const std::vector<int64_t>& sides,
                       const std::vector<float>& expected) {
    SCOPED_TRACE(variant->name);
    GraphConfig config;
    config.expect_dynamic_shapes = true;
    config.enable_querypool = true;
    ComputeGraph graph(config);
    const std::vector<executorch::aten::Half> weight = {
        executorch::aten::Half(64.0f)};
    const IOValueRef input = graph.add_input_tensor(
        {1, 1, 4, 4}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const IOValueRef residual = graph.add_input_tensor(
        {1, 1, 4, 4}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 1, 4, 4}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    Conv2dEpilogue epilogue;
    epilogue.residual = residual.value;
    epilogue.residual_alpha = kAlpha;
    conv2d_pw_impl(
        graph,
        input.value,
        graph.add_tensorref({1, 1, 1, 1}, vkapi::kHalf, weight.data()),
        graph.add_none(),
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({0, 0}),
        out,
        /*transposed_val=*/false,
        epilogue,
        {Conv2dPwRequest::Kind::kCoopmat, variant});
    const ValueRef staging = graph.set_output_tensor(out);
    graph.prepare();
    graph.prepack();
    for (size_t i = 0; i < sides.size(); ++i) {
      const int64_t side = sides[i];
      SCOPED_TRACE(side);
      graph.resize_input(0, {1, 1, side, side});
      graph.resize_input(1, {1, 1, side, side});
      graph.propagate_resize();
      const size_t numel = size_t(side * side);
      const std::vector<executorch::aten::Half> x(
          numel, executorch::aten::Half(64.0f));
      const std::vector<executorch::aten::Half> r(
          numel, executorch::aten::Half(-4096.0f));
      graph.maybe_cast_and_copy_into_staging(
          input.staging, x.data(), numel, vkapi::kHalf);
      graph.maybe_cast_and_copy_into_staging(
          residual.staging, r.data(), numel, vkapi::kHalf);
      graph.execute();
      std::vector<executorch::aten::Half> y(numel);
      graph.maybe_cast_and_copy_from_staging(
          staging, y.data(), numel, vkapi::kHalf);
      for (const auto& v : y) {
        EXPECT_EQ(float(v), expected[i]);
      }
      graph.context()->querypool().extract_results();
      std::vector<std::string> kernels;
      for (const auto& result :
           graph.context()->querypool().get_shader_timestamp_data()) {
        kernels.push_back(result.kernel_name);
      }
      EXPECT_EQ(dispatched(kernels, variant->name), side > 1);
      EXPECT_EQ(dispatched_prefix(kernels, "conv2d_pw_tiled"), side == 1);
    }
  };
  run(f32, {4, 1, 4}, {-1.0f, 0.0f, -1.0f});
  run(f16, {4}, {0.0f});
}

// The ineligibility reasons name the device limit that is exceeded, and the
// boolean checks agree with them.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_ineligibility_reasons) {
  ComputeGraph graph{GraphConfig()};
  vkapi::Adapter* const adapter = graph.context()->adapter_ptr();
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    EXPECT_EQ(
        conv2d_pw_coopmat_device_supports(graph, v),
        !conv2d_pw_coopmat_device_unsupported(graph, v).has_value());
  }
  const Conv2dPwCoopmatVariant* runnable = nullptr;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (conv2d_pw_coopmat_device_supports(graph, v)) {
      runnable = &v;
      break;
    }
  }
  if (runnable == nullptr) {
    GTEST_SKIP() << "no conv2d_pw_coopmat variant runs on this device";
  }
  const auto reason = [&](const Conv2dPwCoopmatVariant& v) {
    const auto r = conv2d_pw_coopmat_device_unsupported(graph, v);
    return r.value_or("");
  };
  // Too many invocations for one work group: the first limit that is exceeded
  // is reported with its value.
  Conv2dPwCoopmatVariant wide = *runnable;
  wide.sg_grid_x = 4096u / (wide.sg_grid_y * wide.subgroup_size) + 1u;
  const std::string r_wide = reason(wide);
  const bool names_limit =
      r_wide.find(
          "maxComputeWorkGroupInvocations " +
          std::to_string(adapter->max_compute_workgroup_invocations())) !=
          std::string::npos ||
      r_wide.find(
          "maxComputeWorkGroupSize.x " +
          std::to_string(adapter->max_compute_workgroup_size()[0])) !=
          std::string::npos ||
      r_wide.find(
          "maxComputeWorkgroupSubgroups " +
          std::to_string(adapter->max_compute_workgroup_subgroups())) !=
          std::string::npos;
  EXPECT_TRUE(names_limit) << r_wide;
  // Within the invocation limits but more subgroups than a required-size
  // pipeline allows.
  const uint32_t max_subgroups = adapter->max_compute_workgroup_subgroups();
  Conv2dPwCoopmatVariant many = *runnable;
  many.sg_grid_y = 1u;
  const uint64_t max_wg = std::min(
      adapter->max_compute_workgroup_invocations(),
      adapter->max_compute_workgroup_size()[0]);
  if ((uint64_t(max_subgroups) + 1u) * many.subgroup_size <= max_wg) {
    many.sg_grid_x = max_subgroups + 1u;
    EXPECT_NE(
        reason(many).find(
            "maxComputeWorkgroupSubgroups " + std::to_string(max_subgroups)),
        std::string::npos)
        << reason(many);
  } else {
    // No work group can exceed this device's limit (RADV reports UINT32_MAX),
    // so the check runs against a limit of one subgroup.
    many.sg_grid_x = 2u;
    const auto limited = conv2d_pw_coopmat_limits_unsupported(
        many, {many.wg_size(), many.wg_size(), 1u, many.shared_bytes()});
    ASSERT_TRUE(limited.has_value());
    EXPECT_NE(
        limited->find("maxComputeWorkgroupSubgroups 1"), std::string::npos)
        << *limited;
  }
  // More shared memory than the device has.
  Conv2dPwCoopmatVariant big = *runnable;
  big.tile_m = 1024u;
  big.tile_n = 1024u;
  big.sg_grid_x = big.sg_grid_y = 1u;
  EXPECT_NE(
      reason(big).find(
          "maxComputeSharedMemorySize " +
          std::to_string(adapter->max_compute_shared_memory_size())),
      std::string::npos)
      << reason(big);
  // Work group counts.
  const utils::uvec3 max_count = adapter->max_compute_workgroup_count();
  EXPECT_FALSE(
      conv2d_pw_coopmat_grid_unsupported(max_count, max_count).has_value());
  const auto over = conv2d_pw_coopmat_grid_unsupported(
      {1u, 1u, max_count[2] + 1u}, max_count);
  ASSERT_TRUE(over.has_value());
  EXPECT_NE(
      over->find("maxComputeWorkGroupCount.z " + std::to_string(max_count[2])),
      std::string::npos);
}

// Design D1 of conv2d-coopmat-evidence-hardening: the pointwise route refuses
// a transposed input or output view, FP32 or non-constant weights and a
// non-constant, FP32 or wrongly sized bias, each with its reason, before any
// node is registered.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_refuses_operands_and_layouts) {
  const Conv2dPwCoopmatVariant* const variant = runnable_pw_coopmat_variant();
  if (variant == nullptr) {
    GTEST_SKIP() << "no conv2d_pw_coopmat variant runs on this device";
  }
  SCOPED_TRACE(variant->name);
  const std::vector<executorch::aten::Half> w(
      32 * 64, executorch::aten::Half(0.25f));
  const std::vector<float> w32(32 * 64, 0.25f);
  const std::vector<executorch::aten::Half> b(32, executorch::aten::Half(1.0f));
  const std::vector<float> b32(32, 1.0f);
  enum class Case {
    kTransposedInput,
    kTransposedOutput,
    kFp32Weights,
    kTensorWeights,
    kTensorBias,
    kFp32Bias,
    kBiasSize,
    kAccepted,
  };
  for (const Case c :
       {Case::kTransposedInput,
        Case::kTransposedOutput,
        Case::kFp32Weights,
        Case::kTensorWeights,
        Case::kTensorBias,
        Case::kFp32Bias,
        Case::kBiasSize,
        Case::kAccepted}) {
    SCOPED_TRACE(int(c));
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        {1, 64, 6, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 32, 6, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    ValueRef conv_in = in;
    ValueRef conv_out = out;
    // A [1, C, 8, 6] texture viewed as [1, C, 6, 8] with H and W swapped.
    if (c == Case::kTransposedInput || c == Case::kTransposedOutput) {
      const bool input = c == Case::kTransposedInput;
      const ValueRef t = graph.add_tensor(
          {1, input ? 64 : 32, 8, 6},
          vkapi::kHalf,
          utils::kTexture3D,
          utils::kChannelsPacked);
      graph.virtual_transpose(t, 2, 3);
      ASSERT_FALSE(graph.has_standard_axis_map(t));
      ASSERT_EQ(graph.packed_dim_of(t), WHCN::kChannelsDim);
      (input ? conv_in : conv_out) = t;
    }
    const ValueRef weight = c == Case::kFp32Weights
        ? graph.add_tensorref({32, 64, 1, 1}, vkapi::kFloat, w32.data())
        : c == Case::kTensorWeights
        ? graph.add_tensor(
              {32, 64, 1, 1}, vkapi::kHalf, utils::kBuffer, utils::kWidthPacked)
        : graph.add_tensorref({32, 64, 1, 1}, vkapi::kHalf, w.data());
    const ValueRef bias = c == Case::kTensorBias
        ? graph.add_tensor(
              {32}, vkapi::kHalf, utils::kBuffer, utils::kWidthPacked)
        : c == Case::kFp32Bias
        ? graph.add_tensorref({32}, vkapi::kFloat, b32.data())
        : c == Case::kBiasSize
        ? graph.add_tensorref({16}, vkapi::kHalf, b.data())
        : graph.add_tensorref({32}, vkapi::kHalf, b.data());
    const std::string want =
        c == Case::kTransposedInput || c == Case::kTransposedOutput
        ? "nonstandard axis map"
        : c == Case::kFp32Weights ? "the weights are not FP16"
        : c == Case::kTensorWeights
        ? "the weights are not a constant (TensorRef)"
        : c == Case::kTensorBias ? "the bias is not a constant (TensorRef)"
        : c == Case::kFp32Bias   ? "the bias is not FP16"
        : c == Case::kBiasSize
        ? "the bias does not hold one value per output channel"
        : "";
    const ValueRef ones = graph.add_scalar_list<int64_t>({1, 1});
    const ValueRef zeros = graph.add_scalar_list<int64_t>({0, 0});
    const auto reason = conv2d_pw_coopmat_ineligible(
        graph,
        *variant,
        conv_in,
        weight,
        bias,
        utils::kBuffer,
        ones,
        zeros,
        conv_out,
        /*transposed=*/false,
        /*has_bias_or_epilogue=*/true);
    if (c == Case::kAccepted) {
      EXPECT_FALSE(reason.has_value()) << reason.value_or("");
      continue;
    }
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(reason->find(want), std::string::npos) << *reason;
    const size_t prepacks = graph.prepack_nodes().size();
    const size_t nodes = graph.execute_nodes().size();
    try {
      conv2d_pw_impl(
          graph,
          conv_in,
          weight,
          bias,
          ones,
          zeros,
          conv_out,
          /*transposed_val=*/false,
          Conv2dEpilogue{},
          {Conv2dPwRequest::Kind::kCoopmat, variant});
      ADD_FAILURE() << "conv2d_pw_impl accepted the case";
    } catch (const std::exception& e) {
      EXPECT_NE(std::string(e.what()).find(want), std::string::npos)
          << e.what();
    }
    EXPECT_EQ(graph.prepack_nodes().size(), prepacks);
    EXPECT_EQ(graph.execute_nodes().size(), nodes);
  }
}

// Design D2 of conv2d-coopmat-evidence-hardening: a diagnostic variant
// (_diag_once) is refused by every route unless the case allows diagnostics,
// and runs with the flag. The _simt controls are diagnostics too (design D5).
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_diagnostic_needs_flag) {
  int diagnostics = 0;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    const std::string name = v.name;
    EXPECT_EQ(
        v.diagnostic(),
        name.find("_diag_once") != std::string::npos ||
            name.find("_simt") != std::string::npos)
        << v.name;
    diagnostics += v.diagnostic() ? 1 : 0;
  }
  EXPECT_EQ(diagnostics, 16);
  // Raw-shader probes have no descriptor and are diagnostics by name.
  for (const auto& [name, diagnostic] :
       std::vector<std::pair<std::string, bool>>{
           {"conv2d_pw_coopmat_xe2_t128x128_f16_dlprobe_half", true},
           {"conv2d_pw_coopmat_xe2_t128x128_f16_dlctl_half", true},
           {"conv2d_pw_coopmat_amd_t16x32_f16_dlprobe_half", true},
           {"conv2d_pw_coopmat_xe2_t128x128_f16_diag_once_half", true},
           {"conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_alc_dg_simt_half", true},
           {"conv2d_pw_coopmat_xe2_t128x128_f16_alc_half", false},
           {"conv2d_pw_tiled_bufw_half", false}}) {
    EXPECT_EQ(conv2d_pw_coopmat_shader_is_diagnostic(name), diagnostic) << name;
  }
  ComputeGraph probe{GraphConfig()};
  int tested = 0;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (!v.has(Conv2dPwCoopmatVariant::kDiagOnce) ||
        !probe.float16_buffers_enabled() ||
        !conv2d_pw_coopmat_device_supports(probe, v)) {
      continue;
    }
    SCOPED_TRACE(v.name);
    ++tested;
    ComputeGraph graph{GraphConfig()};
    const std::vector<executorch::aten::Half> w(
        96 * 64, executorch::aten::Half(0.25f));
    const ValueRef in = graph.add_tensor(
        {1, 64, 14, 14},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 96, 14, 14},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const ValueRef weight =
        graph.add_tensorref({96, 64, 1, 1}, vkapi::kHalf, w.data());
    const ValueRef none = graph.add_none();
    const ValueRef ones = graph.add_scalar_list<int64_t>({1, 1});
    const ValueRef zeros = graph.add_scalar_list<int64_t>({0, 0});
    const auto refused = conv2d_pw_coopmat_ineligible(
        graph,
        v,
        in,
        weight,
        none,
        utils::kBuffer,
        ones,
        zeros,
        out,
        false,
        false);
    ASSERT_TRUE(refused.has_value());
    EXPECT_NE(refused->find("allow_diagnostic"), std::string::npos) << *refused;
    const auto allowed = conv2d_pw_coopmat_ineligible(
        graph,
        v,
        in,
        weight,
        none,
        utils::kBuffer,
        ones,
        zeros,
        out,
        false,
        false,
        /*allow_diagnostic=*/true);
    EXPECT_FALSE(allowed.has_value()) << allowed.value_or("");
    for (const auto& r :
         {conv2d_im2col_coopmat_ineligible(
              graph, v, in, weight, none, ones, zeros, ones, out, false),
          conv2d_direct_coopmat_ineligible(
              graph, v, in, weight, none, ones, zeros, ones, out, false)}) {
      ASSERT_TRUE(r.has_value());
      EXPECT_NE(r->find("diagnostic"), std::string::npos) << *r;
    }
    EXPECT_ANY_THROW(PointwiseConvGraph(
        vkapi::kHalf,
        64,
        96,
        14,
        14,
        1,
        {Conv2dPwRequest::Kind::kCoopmat, &v}));
    PointwiseConvGraph g(
        vkapi::kHalf,
        64,
        96,
        14,
        14,
        1,
        {Conv2dPwRequest::Kind::kCoopmat, &v, /*allow_diagnostic=*/true});
    g.graph().execute();
    g.graph().context()->querypool().extract_results();
    bool ran = false;
    for (const auto& result :
         g.graph().context()->querypool().get_shader_timestamp_data()) {
      ran = ran || result.kernel_name == v.name;
    }
    EXPECT_TRUE(ran);
  }
  if (tested == 0) {
    GTEST_SKIP() << "no diagnostic variant runs here";
  }
}

// Design D5 of conv2d-coopmat-evidence-hardening: the _simt controls are
// benchmark-only. The predicates the switch calls (without allow_diagnostic)
// refuse every one of them for a convolution its parent runs, and the compiled
// table holds no diagnostic or control variant. Every row names a variant of
// its precision's kernels (change conv2d-all-used-kernels).
TEST(VulkanComputeGraphTest, conv2d_coopmat_switch_refuses_controls) {
  for (const Conv2dCoopmatTableRow& row : kConv2dCoopmatTable) {
    const std::string name = row.variant;
    const std::string precision = row.precision;
    SCOPED_TRACE(precision + " " + name);
    if (name == "conv2d_dw_b1x1") {
      EXPECT_TRUE(precision == "fp16" || precision == "fp32");
    } else if (precision == "int8") {
      EXPECT_TRUE(
          find_q8ta_conv2d_coopmat_variant(name) != nullptr ||
          name == "q8ta_conv2d_dw_w2" || name == "q8ta_conv2d_dw_w1");
    } else if (name.rfind("conv1d_simt_", 0) == 0) {
      const Conv1dSimtVariant* const v = find_conv1d_simt_variant(name);
      ASSERT_NE(v, nullptr);
    } else if (precision == "fp32") {
      EXPECT_NE(find_conv2d_simt_variant(name), nullptr);
    } else {
      ASSERT_EQ(precision, "fp16");
      const Conv2dPwCoopmatVariant* const v =
          find_conv2d_pw_coopmat_variant(row.variant);
      ASSERT_NE(v, nullptr);
      EXPECT_FALSE(v->diagnostic());
    }
  }
  ComputeGraph graph{GraphConfig()};
  const std::vector<executorch::aten::Half> w1(
      128 * 64, executorch::aten::Half(0.25f));
  const std::vector<executorch::aten::Half> w3(
      128 * 64 * 9, executorch::aten::Half(0.25f));
  const std::vector<executorch::aten::Half> b(
      128, executorch::aten::Half(1.0f));
  const ValueRef in = graph.add_tensor(
      {1, 64, 14, 14}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
  const ValueRef out = graph.add_tensor(
      {1, 128, 14, 14},
      vkapi::kHalf,
      utils::kTexture3D,
      utils::kChannelsPacked);
  const ValueRef weight1 =
      graph.add_tensorref({128, 64, 1, 1}, vkapi::kHalf, w1.data());
  const ValueRef weight3 =
      graph.add_tensorref({128, 64, 3, 3}, vkapi::kHalf, w3.data());
  const ValueRef bias = graph.add_tensorref({128}, vkapi::kHalf, b.data());
  const ValueRef ones = graph.add_scalar_list<int64_t>({1, 1});
  const ValueRef zeros = graph.add_scalar_list<int64_t>({0, 0});
  int controls = 0;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (!v.has(Conv2dPwCoopmatVariant::kSimt)) {
      continue;
    }
    SCOPED_TRACE(v.name);
    ++controls;
    const bool direct = v.has(Conv2dPwCoopmatVariant::kDirect);
    const ValueRef weight = direct ? weight3 : weight1;
    const ValueRef padding = direct ? ones : zeros;
    for (const auto& r :
         {conv2d_pw_coopmat_ineligible(
              graph,
              v,
              in,
              weight1,
              bias,
              utils::kBuffer,
              ones,
              zeros,
              out,
              false,
              true),
          conv2d_im2col_coopmat_ineligible(
              graph, v, in, weight, bias, ones, padding, ones, out, false),
          conv2d_direct_coopmat_ineligible(
              graph, v, in, weight, bias, ones, padding, ones, out, false)}) {
      ASSERT_TRUE(r.has_value());
      EXPECT_NE(r->find("diagnostic or control"), std::string::npos) << *r;
    }
    // With the flag, the route of its form accepts it wherever the device
    // runs its parent.
    if (graph.float16_buffers_enabled() &&
        conv2d_pw_coopmat_device_supports(graph, v)) {
      const auto allowed = direct ? conv2d_direct_coopmat_ineligible(
                                        graph,
                                        v,
                                        in,
                                        weight3,
                                        bias,
                                        ones,
                                        ones,
                                        ones,
                                        out,
                                        false,
                                        /*allow_diagnostic=*/true)
                                  : conv2d_pw_coopmat_ineligible(
                                        graph,
                                        v,
                                        in,
                                        weight1,
                                        bias,
                                        utils::kBuffer,
                                        ones,
                                        zeros,
                                        out,
                                        false,
                                        true,
                                        /*allow_diagnostic=*/true);
      EXPECT_FALSE(allowed.has_value()) << allowed.value_or("");
    }
  }
  EXPECT_EQ(controls, 12);
}

// The work group size and subgroup count checks hold for a variant with more
// subgroups than any registered one, against artificially low limits.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_low_limits) {
  uint32_t most_subgroups = 0u;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    most_subgroups = std::max(most_subgroups, v.sg_grid_x * v.sg_grid_y);
  }
  Conv2dPwCoopmatVariant many = *find_conv2d_pw_coopmat_variant(
      "conv2d_pw_coopmat_xe2_t128x128_f16_half");
  many.sg_grid_x = 8u;
  many.sg_grid_y = 4u;
  ASSERT_GT(many.sg_grid_x * many.sg_grid_y, most_subgroups);
  ASSERT_EQ(many.wg_size(), 512u);
  const auto reason = [&](const Conv2dPwCoopmatLimits& limits) {
    return conv2d_pw_coopmat_limits_unsupported(many, limits).value_or("");
  };
  EXPECT_EQ(reason({1024u, 1024u, 64u, 65536u}), "");
  EXPECT_NE(
      reason({256u, 1024u, 64u, 65536u})
          .find("exceeds maxComputeWorkGroupInvocations 256"),
      std::string::npos);
  EXPECT_NE(
      reason({1024u, 256u, 64u, 65536u})
          .find("exceeds maxComputeWorkGroupSize.x 256"),
      std::string::npos);
  EXPECT_NE(
      reason({1024u, 1024u, 16u, 65536u})
          .find("x maxComputeWorkgroupSubgroups 16"),
      std::string::npos)
      << reason({1024u, 1024u, 16u, 65536u});
  EXPECT_NE(
      reason({1024u, 1024u, 64u, 1024u})
          .find("exceeds maxComputeSharedMemorySize 1024"),
      std::string::npos);
  // Exactly at a limit is allowed.
  EXPECT_EQ(reason({512u, 512u, 32u, many.shared_bytes()}), "");
}

// Names are unique and follow the option-suffix rule; a duplicate name or a
// variant without its parent is reported.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_registry_names) {
  const std::vector<std::string> problems =
      conv2d_pw_coopmat_registry_problems(conv2d_pw_coopmat_variants());
  EXPECT_TRUE(problems.empty()) << problems.front();
  std::vector<Conv2dPwCoopmatVariant> table = conv2d_pw_coopmat_variants();
  table.push_back(table.front());
  const std::vector<std::string> dup =
      conv2d_pw_coopmat_registry_problems(table);
  ASSERT_EQ(dup.size(), 1u);
  EXPECT_EQ(dup[0], std::string("duplicate variant name ") + table[0].name);

  Conv2dPwCoopmatVariant v =
      *find_conv2d_pw_coopmat_variant("conv2d_pw_coopmat_xe2_t32x64_f16_half");
  EXPECT_EQ(conv2d_pw_coopmat_option_suffix(v), "");
  v.options = Conv2dPwCoopmatVariant::kAligned |
      Conv2dPwCoopmatVariant::kWideWeightLoad |
      Conv2dPwCoopmatVariant::kNoEpilogue;
  v.k_slices = 2u;
  EXPECT_EQ(conv2d_pw_coopmat_option_suffix(v), "_al_w16_epi0_sk2");
  v.options = Conv2dPwCoopmatVariant::kThreadGrid;
  v.sg_grid_x = 4u;
  v.sg_grid_y = 2u;
  v.k_slices = 1u;
  EXPECT_EQ(conv2d_pw_coopmat_option_suffix(v), "_g4x2");
  // A variant whose parent is not in the table.
  v.name = "conv2d_pw_coopmat_xe2_t32x64_f16_al_w16_half";
  v.options = Conv2dPwCoopmatVariant::kAligned |
      Conv2dPwCoopmatVariant::kWideWeightLoad;
  v.sg_grid_x = 2u;
  v.sg_grid_y = 1u;
  const std::vector<std::string> orphan =
      conv2d_pw_coopmat_registry_problems({v});
  ASSERT_EQ(orphan.size(), 1u);
  EXPECT_NE(orphan[0].find("parent"), std::string::npos) << orphan[0];
  // Every variant of the first change keeps its name and has no option.
  for (const char* family : {"xe2", "amd", "nvidia"}) {
    for (const char* tile :
         {"16x32", "16x64", "32x32", "32x64", "64x32", "64x64", "128x128"}) {
      for (const char* acc : {"f16", "f32"}) {
        const std::string name = std::string("conv2d_pw_coopmat_") + family +
            "_t" + tile + "_" + acc + "_half";
        const Conv2dPwCoopmatVariant* const found =
            find_conv2d_pw_coopmat_variant(name);
        ASSERT_NE(found, nullptr) << name;
        EXPECT_EQ(found->options, 0u) << name;
        EXPECT_EQ(found->k_slices, 1u) << name;
        EXPECT_EQ(VK_KERNEL_FROM_STR(name).kernel_name, name);
      }
    }
  }
}

// An aligned-only variant runs only where K and N are multiples of its K step
// and N tile: elsewhere the node takes the tiled kernel, and the output
// matches the reference either way, including partial pixel tiles and a 1x1
// plane after a resize.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_aligned_only) {
  ComputeGraph probe{GraphConfig()};
  const Conv2dPwCoopmatVariant* variant = nullptr;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.has(Conv2dPwCoopmatVariant::kAligned) && v.tile_n == 32u &&
        probe.float16_buffers_enabled() &&
        conv2d_pw_coopmat_device_supports(probe, v)) {
      variant = &v;
      break;
    }
  }
  if (variant == nullptr) {
    GTEST_SKIP() << "no aligned-only variant with N tile 32 runs here";
  }
  const Conv2dPwRequest request{Conv2dPwRequest::Kind::kCoopmat, variant};
  // Unaligned channels (K = 40, N = 24) are refused when the graph is built.
  // The weights fix K and N, so a resize cannot make an aligned graph
  // unaligned; the resize transition is to a plane the variant cannot run.
  EXPECT_ANY_THROW(
      PointwiseConvGraph(vkapi::kHalf, 40, 96, 14, 14, 1, request));
  EXPECT_ANY_THROW(
      PointwiseConvGraph(vkapi::kHalf, 576, 24, 14, 14, 1, request));
  // Aligned channels (K a multiple of 32 covers every K step): the variant
  // runs on whole and partial pixel tiles; a 1x1 plane takes the tiled kernel.
  PointwiseConvGraph g(vkapi::kHalf, 576, 96, 14, 14, 1, request);
  for (const int64_t size : {14, 7, 5, 1, 2, 14}) {
    SCOPED_TRACE(size);
    g.resize(size, size);
    const auto kernels = g.execute_and_check();
    EXPECT_EQ(dispatched(kernels, variant->name), size != 1);
  }
}

// A clamped-read variant (_alc) runs any N, including N not a multiple of its
// N tile or of four, but only K a multiple of its K step: K = 40 is refused
// when the graph is built. A 1x1 plane after a resize takes the tiled kernel,
// and the variant runs again after growing back; every output matches the
// reference.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_clamped_reads) {
  ComputeGraph probe{GraphConfig()};
  int tested = 0;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (!v.has(Conv2dPwCoopmatVariant::kAlignedClampN) ||
        v.has(Conv2dPwCoopmatVariant::kIm2col) ||
        v.has(Conv2dPwCoopmatVariant::kDirect) ||
        !probe.float16_buffers_enabled() ||
        !conv2d_pw_coopmat_device_supports(probe, v)) {
      continue;
    }
    SCOPED_TRACE(v.name);
    ++tested;
    // The _alc_simt controls too, allowed explicitly.
    const Conv2dPwRequest request{
        Conv2dPwRequest::Kind::kCoopmat,
        &v,
        /*allow_diagnostic=*/v.has(Conv2dPwCoopmatVariant::kSimt)};
    EXPECT_ANY_THROW(
        PointwiseConvGraph(vkapi::kHalf, 40, 96, 14, 14, 1, request));
    const std::string merge =
        v.k_slices > 1u ? conv2d_pw_coopmat_merge_shader(v) : "";
    for (const int64_t N : {24, 30, 160}) {
      SCOPED_TRACE(N);
      PointwiseConvGraph g(vkapi::kHalf, 576, N, 14, 14, 1, request);
      for (const int64_t size : {14, 7, 5, 1, 2, 14}) {
        SCOPED_TRACE(size);
        g.resize(size, size);
        const auto kernels = g.execute_and_check();
        EXPECT_EQ(dispatched(kernels, v.name), size != 1);
        EXPECT_EQ(dispatched_prefix(kernels, "conv2d_pw_tiled"), size == 1);
        if (!merge.empty()) {
          EXPECT_EQ(dispatched(kernels, merge), size != 1);
        }
      }
    }
  }
  if (tested == 0) {
    GTEST_SKIP() << "no clamped-read variant runs here";
  }
}

// The thread-grid variants and the NVIDIA 16x16 tile issue no duplicate
// staging loads: the body's A map skips items past A_ITEMS, and its B map has
// no such test, so every B item count must be a multiple of the thread count.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_no_duplicate_staging_loads) {
  for (const char* name :
       {"conv2d_pw_coopmat_xe2_t64x64_f16_g4x2_half",
        "conv2d_pw_coopmat_xe2_t64x64_f32_g4x2_half",
        "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_half",
        "conv2d_pw_coopmat_xe2_t32x64_f32_g4x2_half",
        "conv2d_pw_coopmat_xe2_t64x64_f16_g4x2_alc_half",
        "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_alc_half",
        "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_alc_sk2_half",
        "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_alc_sk4_half",
        "conv2d_pw_coopmat_nvidia_t16x16_f16_half",
        "conv2d_pw_coopmat_nvidia_t16x16_f32_half"}) {
    SCOPED_TRACE(name);
    const Conv2dPwCoopmatVariant* const v =
        find_conv2d_pw_coopmat_variant(name);
    ASSERT_NE(v, nullptr);
    const uint32_t b_items = v->tile_k * (v->tile_n / 8u);
    EXPECT_EQ(b_items % v->wg_size(), 0u);
    EXPECT_LE(v->shared_bytes(), 49152u);
    // The 1.3 limit checks with the smallest limits of the measured devices.
    EXPECT_FALSE(
        conv2d_pw_coopmat_limits_unsupported(
            *v, {1024u, 1024u, v->wg_size() / v->subgroup_size, 49152u})
            .has_value());
  }
}

// A storage-image input variant (_img) reads the input with imageLoad in
// VK_IMAGE_LAYOUT_GENERAL and matches the reference, also after resizes, when
// it may fall back to the tiled kernel.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_image_input) {
  ComputeGraph probe{GraphConfig()};
  const Conv2dPwCoopmatVariant* variant = nullptr;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.has(Conv2dPwCoopmatVariant::kImageInput) &&
        probe.float16_buffers_enabled() &&
        conv2d_pw_coopmat_device_supports(probe, v)) {
      variant = &v;
      break;
    }
  }
  if (variant == nullptr) {
    GTEST_SKIP() << "no storage-image input variant runs here";
  }
  PointwiseConvGraph g(
      vkapi::kHalf,
      576,
      96,
      14,
      14,
      1,
      {Conv2dPwRequest::Kind::kCoopmat, variant});
  for (const int64_t size : {14, 7, 1, 14}) {
    SCOPED_TRACE(size);
    g.resize(size, size);
    const auto kernels = g.execute_and_check();
    EXPECT_EQ(dispatched(kernels, variant->name), size != 1);
  }
}

// Split-K slices are whole K steps that cover the K loop once, in order, and a
// variant is eligible only with at least two steps in every slice.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_split_k_slices) {
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.k_slices <= 1u) {
      continue;
    }
    SCOPED_TRACE(v.name);
    EXPECT_TRUE(
        api::shader_registry().has_shader(conv2d_pw_coopmat_merge_shader(v)));
    // Expected per K step and slice count: K = 257 gives 17 steps of 16
    // (4 slices: 5, 5, 5, 2) but 9 steps of 32 (4 slices: 3, 3, 3, 0); K = 321
    // gives 21 steps of 16 and 11 of 32 (4 slices: 3, 3, 3, 2); K = 40 gives
    // 3 steps of 16 and 2 of 32.
    const bool k32 = v.tile_k == 32u;
    const std::vector<std::pair<uint32_t, bool>> expected = {
        {257u, !(k32 && v.k_slices == 4u)},
        {321u, true},
        {576u, true},
        {960u, true},
        {40u, false}};
    for (const auto& [K, splits] : expected) {
      SCOPED_TRACE(K);
      const uint32_t steps = (K + v.tile_k - 1u) / v.tile_k;
      const auto slices = conv2d_pw_coopmat_k_slices(v, K);
      ASSERT_EQ(slices.size(), v.k_slices);
      uint32_t next = 0u;
      bool every_slice_has_two = true;
      for (const auto& [begin, end] : slices) {
        EXPECT_EQ(begin, std::min(next, steps));
        EXPECT_LE(begin, end);
        every_slice_has_two = every_slice_has_two && end >= begin + 2u;
        next = end;
      }
      EXPECT_EQ(next, steps);
      EXPECT_EQ(every_slice_has_two, splits);
    }
  }
  const Conv2dPwCoopmatVariant* const sk4 = find_conv2d_pw_coopmat_variant(
      "conv2d_pw_coopmat_xe2_t128x128_f16_sk4_half");
  ASSERT_NE(sk4, nullptr);
  const auto s257 = conv2d_pw_coopmat_k_slices(*sk4, 257u);
  EXPECT_EQ(s257.back(), std::make_pair(15u, 17u));
}

// A split-K graph runs the variant and its merge, takes the tiled kernel alone
// on a 1x1 plane, and returns to split-K, matching the reference throughout,
// with K (321) not a multiple of the K step or of the slice count.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_split_k_resize) {
  ComputeGraph probe{GraphConfig()};
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.k_slices <= 1u || v.has(Conv2dPwCoopmatVariant::kIm2col) ||
        v.has(Conv2dPwCoopmatVariant::kDirect) ||
        !probe.float16_buffers_enabled() ||
        !conv2d_pw_coopmat_device_supports(probe, v)) {
      continue;
    }
    SCOPED_TRACE(v.name);
    const std::string merge = conv2d_pw_coopmat_merge_shader(v);
    // _alc requires K % tile_k == 0: K = 352 is 22 steps of 16 or 11 of 32,
    // at least two in each of 4 slices and not a multiple of the slice count.
    const int64_t K = v.has(Conv2dPwCoopmatVariant::kAlignedClampN) ? 352 : 321;
    PointwiseConvGraph g(
        vkapi::kHalf, K, 96, 14, 14, 1, {Conv2dPwRequest::Kind::kCoopmat, &v});
    for (const int64_t size : {14, 1, 14, 7, 2}) {
      SCOPED_TRACE(size);
      g.resize(size, size);
      const auto kernels = g.execute_and_check();
      if (size == 1) {
        EXPECT_TRUE(dispatched_prefix(kernels, "conv2d_pw_tiled"));
        EXPECT_FALSE(dispatched(kernels, v.name));
        EXPECT_FALSE(dispatched(kernels, merge));
      } else {
        EXPECT_TRUE(dispatched(kernels, v.name));
        EXPECT_TRUE(dispatched(kernels, merge));
        EXPECT_FALSE(dispatched_prefix(kernels, "conv2d_pw_tiled"));
      }
    }
  }
}

// The split-K scratch covers every plane the output's storage can hold: a graph
// built with a 7x7 logical plane over 14x14 textures runs split-K after growing
// to 14x14, falls back on 1x1 and recovers, matching the reference.
TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_split_k_growth) {
  ComputeGraph probe{GraphConfig()};
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.k_slices <= 1u || v.has(Conv2dPwCoopmatVariant::kIm2col) ||
        v.has(Conv2dPwCoopmatVariant::kDirect) ||
        !probe.float16_buffers_enabled() ||
        !conv2d_pw_coopmat_device_supports(probe, v)) {
      continue;
    }
    SCOPED_TRACE(v.name);
    const std::string merge = conv2d_pw_coopmat_merge_shader(v);
    // _alc requires K % tile_k == 0: K = 352 is 22 steps of 16 or 11 of 32,
    // at least two in each of 4 slices and not a multiple of the slice count.
    const int64_t K = v.has(Conv2dPwCoopmatVariant::kAlignedClampN) ? 352 : 321;
    PointwiseConvGraph g(
        vkapi::kHalf,
        K,
        96,
        14,
        14,
        1,
        {Conv2dPwRequest::Kind::kCoopmat, &v},
        /*initial_hw=*/7);
    for (const int64_t size : {7, 14, 1, 14, 9}) {
      SCOPED_TRACE(size);
      g.resize(size, size);
      const auto kernels = g.execute_and_check();
      EXPECT_EQ(dispatched(kernels, v.name), size != 1);
      EXPECT_EQ(dispatched(kernels, merge), size != 1);
    }
  }
}

TEST(VulkanComputeGraphTest, conv2d_pw_coopmat_resize_to_one_pixel) {
  const Conv2dPwCoopmatVariant* const variant = runnable_pw_coopmat_variant();
  if (variant == nullptr) {
    GTEST_SKIP() << "no conv2d_pw_coopmat variant runs on this device";
  }
  PointwiseConvGraph g(
      vkapi::kHalf,
      40,
      24,
      14,
      14,
      1,
      {Conv2dPwRequest::Kind::kCoopmat, variant});
  for (const int64_t size : {14, 1, 14, 7, 1, 2}) {
    SCOPED_TRACE(size);
    g.resize(size, size);
    const auto kernels = g.execute_and_check();
    if (size == 1) {
      EXPECT_TRUE(dispatched_prefix(kernels, "conv2d_pw_tiled"));
      EXPECT_FALSE(dispatched(kernels, variant->name));
    } else {
      EXPECT_TRUE(dispatched(kernels, variant->name));
    }
  }
}

// The buffer packing of route im2col_coopmat holds, for each 4OC x 4IC block,
// the serialized weight at k = (ki * K_w + kj) * align_up_4(C_in) + ci (zero
// past C_out and C_in), and its scratch rows follow the weights.
TEST(VulkanComputeGraphTest, conv2d_gemm_weight_buffer_round_trip) {
  ComputeGraph probe{GraphConfig()};
  if (!probe.float16_buffers_enabled()) {
    GTEST_SKIP() << "16-bit storage buffers are not enabled";
  }
  struct Shape {
    int64_t N, C_in, K_h, K_w;
  };
  for (const Shape& sh :
       {Shape{40, 30, 3, 3},
        Shape{64, 64, 3, 3},
        Shape{36, 256, 3, 3},
        Shape{30, 48, 1, 7}}) {
    SCOPED_TRACE(
        std::to_string(sh.N) + "x" + std::to_string(sh.C_in) + "x" +
        std::to_string(sh.K_h) + "x" + std::to_string(sh.K_w));
    const int64_t Cin_p = utils::align_up_4(sh.C_in);
    const int64_t K = sh.K_h * sh.K_w * Cin_p;
    const int64_t K4 = K / 4, N4 = utils::div_up_4(sh.N);
    const int64_t scratch_rows = 3;
    std::vector<executorch::aten::Half> w(sh.N * sh.C_in * sh.K_h * sh.K_w);
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = executorch::aten::Half(float(int(i % 2039) - 1019) / 1024.0f);
    }
    ComputeGraph graph{GraphConfig()};
    const ValueRef packed = prepack_conv2d_gemm_weight(
        graph,
        graph.add_tensorref(
            {sh.N, sh.C_in, sh.K_h, sh.K_w}, vkapi::kHalf, w.data()),
        utils::kBuffer,
        scratch_rows);
    ASSERT_TRUE(graph.is_buffer_storage(packed));
    EXPECT_EQ(
        graph.sizes_of(packed),
        (std::vector<int64_t>{K4 + scratch_rows, N4 * 16}));
    const ValueRef staging = graph.set_output_tensor(packed);
    graph.prepare();
    graph.prepack();
    graph.execute();
    std::vector<executorch::aten::Half> out((K4 + scratch_rows) * N4 * 16);
    graph.maybe_cast_and_copy_from_staging(
        staging, out.data(), out.size(), vkapi::kHalf);
    size_t mismatches = 0;
    for (int64_t k4 = 0; k4 < K4; ++k4) {
      for (int64_t n4 = 0; n4 < N4; ++n4) {
        for (int64_t dk = 0; dk < 4; ++dk) {
          for (int64_t dn = 0; dn < 4; ++dn) {
            const int64_t n = n4 * 4 + dn, k = k4 * 4 + dk;
            const int64_t ci = k % Cin_p, kk = k / Cin_p;
            const int64_t ki = kk / sh.K_w, kj = kk % sh.K_w;
            const float expected = n < sh.N && ci < sh.C_in
                ? float(w[((n * sh.C_in + ci) * sh.K_h + ki) * sh.K_w + kj])
                : 0.0f;
            mismatches +=
                float(out[((k4 * N4 + n4) * 4 + dk) * 4 + dn]) != expected;
          }
        }
      }
    }
    EXPECT_EQ(mismatches, 0u);
  }
}

namespace {

// An FP16 k x k convolution graph built through conv2d_gemm_impl with an
// _i2c variant (route im2col_coopmat), or through conv2d_direct_coopmat_impl
// with a _dg variant (route direct_coopmat), with a CPU reference.
class Im2colCoopmatConvGraph final {
 public:
  Im2colCoopmatConvGraph(
      const Conv2dPwCoopmatVariant& variant,
      const int64_t C_in,
      const int64_t C_out,
      const int64_t H,
      const int64_t W,
      const int64_t K_h,
      const int64_t K_w,
      const int64_t stride,
      const int64_t pad_h,
      const int64_t pad_w,
      const std::array<int64_t, 3>& stride_w_dilation = {0, 1, 1},
      const std::optional<std::pair<float, float>> clamp = std::nullopt,
      const bool direct = false)
      : C_in_(C_in),
        C_out_(C_out),
        K_h_(K_h),
        K_w_(K_w),
        stride_(stride),
        stride_w_(stride_w_dilation[0] > 0 ? stride_w_dilation[0] : stride),
        pad_h_(pad_h),
        pad_w_(pad_w),
        dil_h_(stride_w_dilation[1]),
        dil_w_(stride_w_dilation[2]),
        clamp_(clamp),
        graph_(make_config()) {
    std::mt19937 rng(2111);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    const float s = 1.0f / std::sqrt(float(C_in * K_h * K_w));
    weight_.resize(C_out * C_in * K_h * K_w);
    for (auto& v : weight_) {
      v = executorch::aten::Half(unit(rng) * s);
    }
    bias_.resize(C_out);
    for (auto& v : bias_) {
      v = executorch::aten::Half(unit(rng));
    }
    input_ = graph_.add_input_tensor(
        {1, C_in, H, W},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    out_ = graph_.add_tensor(
        {1, C_out, out_h(H), out_w(W)},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    Conv2dEpilogue epilogue;
    if (clamp_) {
      epilogue.activation = UnaryOpType::kClamp;
      epilogue.activation_a = clamp_->first;
      epilogue.activation_b = clamp_->second;
    }
    const ValueRef weight = graph_.add_tensorref(
        {C_out, C_in, K_h, K_w}, vkapi::kHalf, weight_.data());
    const ValueRef bias =
        graph_.add_tensorref({C_out}, vkapi::kHalf, bias_.data());
    const ValueRef stride_ref =
        graph_.add_scalar_list<int64_t>({stride_, stride_w_});
    const ValueRef padding_ref =
        graph_.add_scalar_list<int64_t>({pad_h, pad_w});
    const ValueRef dilation_ref =
        graph_.add_scalar_list<int64_t>({dil_h_, dil_w_});
    if (direct) {
      conv2d_direct_coopmat_impl(
          graph_,
          variant,
          input_.value,
          weight,
          bias,
          stride_ref,
          padding_ref,
          dilation_ref,
          out_,
          epilogue,
          /*allow_diagnostic=*/variant.has(Conv2dPwCoopmatVariant::kSimt));
    } else {
      conv2d_gemm_impl(
          graph_,
          input_.value,
          weight,
          bias,
          stride_ref,
          padding_ref,
          dilation_ref,
          out_,
          epilogue,
          utils::kTexture3D,
          &variant);
    }
    out_staging_ = graph_.set_output_tensor(out_);
    graph_.prepare();
    graph_.prepack();
  }

  void resize(const int64_t H, const int64_t W) {
    graph_.resize_input(0, {1, C_in_, H, W});
    graph_.propagate_resize();
  }

  // Executes on random inputs that differ on every call (so an output pixel
  // left from an earlier execution cannot match), checks the output against
  // the CPU reference (atol 0.1, rtol 0.01; any non-finite value fails) and
  // returns the dispatched kernel names.
  std::vector<std::string> execute_and_check() {
    const std::vector<int64_t> in_sizes = graph_.sizes_of(input_.value);
    const int64_t H = in_sizes[2], W = in_sizes[3];
    const int64_t Ho = out_h(H), Wo = out_w(W);
    EXPECT_EQ(graph_.sizes_of(out_), (std::vector<int64_t>{1, C_out_, Ho, Wo}));
    std::mt19937 rng(11 + H * 131 + W + 7919 * executions_++);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<executorch::aten::Half> x(C_in_ * H * W);
    for (auto& v : x) {
      v = executorch::aten::Half(unit(rng));
    }
    graph_.maybe_cast_and_copy_into_staging(
        input_.staging, x.data(), x.size(), vkapi::kHalf);
    graph_.execute();
    std::vector<executorch::aten::Half> y(C_out_ * Ho * Wo);
    graph_.maybe_cast_and_copy_from_staging(
        out_staging_, y.data(), y.size(), vkapi::kHalf);
    size_t mismatches = 0;
    size_t nonfinite = 0;
    for (int64_t n = 0; n < C_out_; ++n) {
      for (int64_t oy = 0; oy < Ho; ++oy) {
        for (int64_t ox = 0; ox < Wo; ++ox) {
          double expected = float(bias_[n]);
          for (int64_t c = 0; c < C_in_; ++c) {
            for (int64_t ki = 0; ki < K_h_; ++ki) {
              const int64_t iy = oy * stride_ - pad_h_ + ki * dil_h_;
              if (iy < 0 || iy >= H) {
                continue;
              }
              for (int64_t kj = 0; kj < K_w_; ++kj) {
                const int64_t ix = ox * stride_w_ - pad_w_ + kj * dil_w_;
                if (ix < 0 || ix >= W) {
                  continue;
                }
                expected +=
                    double(float(
                        weight_[((n * C_in_ + c) * K_h_ + ki) * K_w_ + kj])) *
                    float(x[(c * H + iy) * W + ix]);
              }
            }
          }
          if (clamp_) {
            expected = std::min<double>(
                std::max<double>(expected, clamp_->first), clamp_->second);
          }
          const double actual = float(y[(n * Ho + oy) * Wo + ox]);
          nonfinite += !std::isfinite(actual);
          mismatches += !std::isfinite(actual) ||
              !(std::abs(actual - expected) <= 0.1 + 0.01 * std::abs(expected));
        }
      }
    }
    EXPECT_EQ(nonfinite, 0u);
    EXPECT_EQ(mismatches, 0u);
    std::vector<std::string> kernels;
    graph_.context()->querypool().extract_results();
    for (const auto& result :
         graph_.context()->querypool().get_shader_timestamp_data()) {
      kernels.push_back(result.kernel_name);
    }
    return kernels;
  }

 private:
  static GraphConfig make_config() {
    GraphConfig config;
    config.expect_dynamic_shapes = true;
    config.enable_querypool = true;
    return config;
  }

  int64_t out_h(const int64_t H) const {
    return (H + 2 * pad_h_ - dil_h_ * (K_h_ - 1) - 1) / stride_ + 1;
  }
  int64_t out_w(const int64_t W) const {
    return (W + 2 * pad_w_ - dil_w_ * (K_w_ - 1) - 1) / stride_w_ + 1;
  }

  const int64_t C_in_, C_out_, K_h_, K_w_, stride_, stride_w_, pad_h_, pad_w_,
      dil_h_, dil_w_;
  const std::optional<std::pair<float, float>> clamp_;
  int64_t executions_ = 0;
  std::vector<executorch::aten::Half> weight_;
  std::vector<executorch::aten::Half> bias_;
  ComputeGraph graph_;
  IOValueRef input_;
  ValueRef out_;
  ValueRef out_staging_;
};

std::vector<const Conv2dPwCoopmatVariant*> runnable_im2col_coopmat_variants() {
  ComputeGraph probe{GraphConfig()};
  std::vector<const Conv2dPwCoopmatVariant*> out;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    // A _ck variant runs only as the chunked form of its _i2c variant.
    if (v.has(Conv2dPwCoopmatVariant::kIm2col) &&
        !v.has(Conv2dPwCoopmatVariant::kChunked) &&
        probe.float16_buffers_enabled() &&
        conv2d_pw_coopmat_device_supports(probe, v)) {
      out.push_back(&v);
    }
  }
  return out;
}

} // namespace

// Route im2col_coopmat on a ResNet 3x3 256 -> 256 layer on a 14x14 plane:
// every runnable _i2c variant (and its merge) runs, a resize to a 1x1 plane
// runs conv2d_gemm on the same scratch, and the variant runs again after
// growing back; every output matches the reference. Each execution has new
// inputs, so the second 14x14 pass cannot pass on pixels left from the first.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_resize) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    Im2colCoopmatConvGraph g(*v, 256, 256, 14, 14, 3, 3, 1, 1, 1);
    const std::string merge =
        v->k_slices > 1u ? conv2d_pw_coopmat_merge_shader(*v) : "";
    for (const int64_t size : {14, 1, 14}) {
      SCOPED_TRACE(size);
      g.resize(size, size);
      const auto kernels = g.execute_and_check();
      EXPECT_EQ(dispatched(kernels, v->name), size != 1);
      EXPECT_EQ(dispatched(kernels, "conv2d_gemm_texture3d_half"), size == 1);
      EXPECT_TRUE(dispatched(kernels, "conv2d_im2col_texture3d_half"));
      if (!merge.empty()) {
        EXPECT_EQ(dispatched(kernels, merge), size != 1);
      }
    }
  }
}

// A gather in several row tiles writes every output row once; the pointwise
// route refuses _i2c variants and this route refuses the others.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_row_tiles) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    // K = 576, W_out = 128: 113 output rows per 16 MiB tile, two tiles.
    Im2colCoopmatConvGraph g(*v, 64, 40, 128, 128, 3, 3, 1, 1, 1);
    const auto kernels = g.execute_and_check();
    EXPECT_EQ(
        std::count(kernels.begin(), kernels.end(), std::string(v->name)), 2);
    EXPECT_ANY_THROW(PointwiseConvGraph(
        vkapi::kHalf, 64, 64, 14, 14, 1, {Conv2dPwRequest::Kind::kCoopmat, v}));
  }
  EXPECT_ANY_THROW(Im2colCoopmatConvGraph(
      *find_conv2d_pw_coopmat_variant(
          "conv2d_pw_coopmat_xe2_t128x128_f16_alc_half"),
      64,
      64,
      14,
      14,
      3,
      3,
      1,
      1,
      1));
}

namespace {

// The _i2c variants with a chunked (_ck) form, among the runnable ones (every
// requestable _i2c variant has one).
std::vector<const Conv2dPwCoopmatVariant*> chunkable_im2col_coopmat_variants() {
  std::vector<const Conv2dPwCoopmatVariant*> out;
  for (const Conv2dPwCoopmatVariant* v : runnable_im2col_coopmat_variants()) {
    const std::string name = v->name;
    if (find_conv2d_pw_coopmat_variant(
            name.substr(0, name.size() - 5) + "_ck_half") != nullptr) {
      out.push_back(v);
    }
  }
  return out;
}

// 2048 input channels, doubled until a 3x3 gather is deeper than this device's
// 3D image limit, so that the convolution needs chunks.
int64_t im2col_coopmat_chunked_channels() {
  ComputeGraph probe{GraphConfig()};
  const int64_t max_3d = probe.context()->adapter_ptr()->max_texture3d_dim();
  int64_t C_in = 2048;
  while (9 * C_in / 4 <= max_3d) {
    C_in *= 2;
  }
  return C_in;
}

// The plan of a convolution on `variant` with FP16 operands.
Conv2dIm2colCoopmatPlan im2col_coopmat_plan_of(
    const Conv2dPwCoopmatVariant& variant,
    const std::vector<int64_t>& in_sizes,
    const std::vector<int64_t>& w_sizes,
    const std::vector<int64_t>& out_sizes,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation) {
  ComputeGraph graph{GraphConfig()};
  const ValueRef in = graph.add_tensor(
      in_sizes, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
  const ValueRef out = graph.add_tensor(
      out_sizes, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
  const ValueRef weight = graph.add_tensorref(w_sizes, vkapi::kHalf, nullptr);
  return conv2d_im2col_coopmat_plan(
      graph,
      variant,
      in,
      weight,
      graph.add_scalar_list<int64_t>(std::vector<int64_t>(stride)),
      graph.add_scalar_list<int64_t>(std::vector<int64_t>(padding)),
      graph.add_scalar_list<int64_t>(std::vector<int64_t>(dilation)),
      out);
}

} // namespace

// Dilated 3x3 convolutions on every runnable _i2c variant: dilation 2 (the
// DeepLabV3 backbone layer, 256 channels on 28x28 with padding 2) and
// asymmetric dilation (2, 3); all taps read the input, so the gather is the
// unchanged conv2d_im2col.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_dilation) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    {
      Im2colCoopmatConvGraph g(*v, 256, 256, 28, 28, 3, 3, 1, 2, 2, {0, 2, 2});
      const auto kernels = g.execute_and_check();
      EXPECT_TRUE(dispatched(kernels, v->name));
      EXPECT_TRUE(dispatched(kernels, "conv2d_im2col_texture3d_half"));
      EXPECT_FALSE(dispatched(kernels, "conv2d_im2col_sub_texture3d_half"));
    }
    {
      Im2colCoopmatConvGraph g(*v, 64, 48, 14, 14, 3, 3, 1, 2, 3, {0, 2, 3});
      EXPECT_TRUE(dispatched(g.execute_and_check(), v->name));
    }
    {
      // Stride 2 with dilation 2.
      Im2colCoopmatConvGraph g(*v, 64, 48, 15, 15, 3, 3, 2, 2, 2, {0, 2, 2});
      EXPECT_TRUE(dispatched(g.execute_and_check(), v->name));
    }
  }
}

// Taps that only read padding: dilation 36 on a 28x28 plane (DeepLabV3 ASPP)
// keeps the centre tap only, dilation larger than the plane on the width axis
// keeps the centre column, and stride 2 with an input narrower than the
// dilation keeps an off-centre sub-rectangle; each matches the full
// convolution's reference and runs the sub-rectangle gather.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_dead_taps) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  struct Case {
    int64_t C_in, C_out, H, W, K, stride, pad_h, pad_w, stride_w, d_h, d_w;
    int64_t kh, kw;
  };
  // The gathered K (256 or 384) has at least two K steps of 32 in each of 4
  // split-K slices.
  const Case cases[] = {
      {256, 64, 28, 28, 3, 1, 36, 36, 0, 36, 36, 1, 1},
      {128, 48, 14, 14, 3, 1, 1, 20, 0, 1, 20, 3, 1},
      // Height: H 4, stride 2, dilation 3, padding 3: output rows 0, 1 read
      // input rows -3, -1 (tap 0), 0, 2 (tap 1), 3, 5 (tap 2): taps 1, 2.
      {64, 32, 4, 12, 3, 2, 3, 1, 1, 3, 1, 2, 3},
  };
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    for (const Case& c : cases) {
      SCOPED_TRACE(c.d_w);
      const int64_t sw = c.stride_w > 0 ? c.stride_w : c.stride;
      const int64_t Ho =
          (c.H + 2 * c.pad_h - c.d_h * (c.K - 1) - 1) / c.stride + 1;
      const int64_t Wo = (c.W + 2 * c.pad_w - c.d_w * (c.K - 1) - 1) / sw + 1;
      const Conv2dIm2colCoopmatPlan plan = im2col_coopmat_plan_of(
          *v,
          {1, c.C_in, c.H, c.W},
          {c.C_out, c.C_in, c.K, c.K},
          {1, c.C_out, Ho, Wo},
          {c.stride, sw},
          {c.pad_h, c.pad_w},
          {c.d_h, c.d_w});
      EXPECT_EQ(plan.kh, c.kh);
      EXPECT_EQ(plan.kw, c.kw);
      EXPECT_EQ(plan.chunks, 1);
      Im2colCoopmatConvGraph g(
          *v,
          c.C_in,
          c.C_out,
          c.H,
          c.W,
          c.K,
          c.K,
          c.stride,
          c.pad_h,
          c.pad_w,
          {c.stride_w, c.d_h, c.d_w});
      const auto kernels = g.execute_and_check();
      EXPECT_TRUE(dispatched(kernels, v->name));
      EXPECT_TRUE(dispatched(kernels, "conv2d_im2col_sub_texture3d_half"));
      EXPECT_FALSE(dispatched(kernels, "conv2d_im2col_texture3d_half"));
    }
  }
}

// Without dead taps and with dilation 1 the route dispatches exactly the node
// sequence of change conv2d-gemm-coopmat: conv2d_im2col, the variant and the
// zero-work conv2d_gemm fallback per tile, then the merge for split-K.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_no_dead_taps_unchanged) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    Im2colCoopmatConvGraph g(*v, 256, 256, 14, 14, 3, 3, 1, 1, 1);
    std::vector<std::string> expected = {
        "conv2d_im2col_texture3d_half", v->name};
    if (v->k_slices > 1u) {
      expected.push_back(conv2d_pw_coopmat_merge_shader(*v));
    }
    // Without the input and output staging copies; the fallback conv2d_gemm
    // node dispatches nothing at 14x14.
    std::vector<std::string> kernels = g.execute_and_check();
    kernels.erase(
        std::remove_if(
            kernels.begin(),
            kernels.end(),
            [](const std::string& k) {
              return k.rfind("nchw_to_", 0) == 0 ||
                  k.rfind("image_to_", 0) == 0;
            }),
        kernels.end());
    EXPECT_EQ(kernels, expected);
  }
}

// A convolution none of whose taps reads the input (1x8 output of a 2x1
// kernel with height dilation 4 and padding 2 on a 1-row input) is refused
// with the reason, before any node is registered.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_refuses_all_taps_dead) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        {1, 16, 1, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 16, 1, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const std::vector<executorch::aten::Half> w(16 * 16 * 2, 0.5f);
    const ValueRef weight =
        graph.add_tensorref({16, 16, 2, 1}, vkapi::kHalf, w.data());
    const ValueRef stride = graph.add_scalar_list<int64_t>({1, 1});
    const ValueRef padding = graph.add_scalar_list<int64_t>({2, 0});
    const ValueRef dilation = graph.add_scalar_list<int64_t>({4, 1});
    const auto reason = conv2d_im2col_coopmat_ineligible(
        graph,
        *v,
        in,
        weight,
        graph.add_none(),
        stride,
        padding,
        dilation,
        out,
        /*transposed=*/false);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(reason->find("no kernel tap reads the input"), std::string::npos)
        << *reason;
    const size_t prepacks = graph.prepack_nodes().size();
    const size_t nodes = graph.execute_nodes().size();
    EXPECT_ANY_THROW(conv2d_gemm_impl(
        graph,
        in,
        weight,
        graph.add_none(),
        stride,
        padding,
        dilation,
        out,
        Conv2dEpilogue{},
        utils::kTexture3D,
        v));
    EXPECT_EQ(graph.prepack_nodes().size(), prepacks);
    EXPECT_EQ(graph.execute_nodes().size(), nodes);
  }
}

// The DeepLabV3 ASPP layer with few output channels: 2048 input channels (more
// where K 18432 fits the 3D image limit), 3x3, dilation 12 and padding 12 on
// 28x28 runs in input-channel chunks on the _ck form of each chunkable _i2c
// variant (split-K ones included), with bias and a clamp that partial sums
// exceed, against the CPU reference: bias and clamp are applied once.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_chunks) {
  const auto variants = chunkable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no chunkable _i2c variant runs here";
  }
  const int64_t C_in = im2col_coopmat_chunked_channels();
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    const Conv2dIm2colCoopmatPlan plan = im2col_coopmat_plan_of(
        *v,
        {1, C_in, 28, 28},
        {16, C_in, 3, 3},
        {1, 16, 28, 28},
        {1, 1},
        {12, 12},
        {12, 12});
    ASSERT_NE(plan.multiply, nullptr);
    EXPECT_GT(plan.chunks, 1);
    EXPECT_TRUE(plan.multiply->has(Conv2dPwCoopmatVariant::kChunked));
    Im2colCoopmatConvGraph g(
        *v,
        C_in,
        16,
        28,
        28,
        3,
        3,
        1,
        12,
        12,
        {0, 12, 12},
        std::make_pair(-0.25f, 0.25f));
    const auto kernels = g.execute_and_check();
    EXPECT_EQ(
        std::count(
            kernels.begin(), kernels.end(), std::string(plan.multiply->name)),
        plan.chunks * plan.num_tiles);
    EXPECT_EQ(
        std::count(
            kernels.begin(),
            kernels.end(),
            std::string("conv2d_im2col_sub_texture3d_half")),
        plan.chunks * plan.num_tiles);
    EXPECT_TRUE(dispatched(
        kernels,
        std::string("conv2d_pw_coopmat_skn_merge_") +
            (v->fp32_accumulation ? "f32" : "f16") + "_half"));
    EXPECT_FALSE(dispatched(kernels, "conv2d_gemm_texture3d_half"));
  }
}

// Every requestable _i2c variant has a chunked form.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_every_variant_chunks) {
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.has(Conv2dPwCoopmatVariant::kIm2col) &&
        !v.has(Conv2dPwCoopmatVariant::kChunked)) {
      const std::string name = v.name;
      EXPECT_NE(
          find_conv2d_pw_coopmat_variant(
              name.substr(0, name.size() - 5) + "_ck_half"),
          nullptr)
          << name;
    }
  }
}

// A convolution that needs chunks computes a single-pixel output: 2048 (or
// more, see im2col_coopmat_chunked_channels) -> 16, 3x3, dilation 2, no padding
// on 5x5 (output 1x1) built at that size, and built at 6x6 (output 2x2) then
// resized to 5x5 and back. The chunked multiplies and the merge run at 1x1;
// there is no conv2d_gemm.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_chunks_one_pixel) {
  const auto variants = chunkable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no chunkable _i2c variant runs here";
  }
  const int64_t C_in = im2col_coopmat_chunked_channels();
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    const std::string ck =
        std::string(v->name).substr(0, std::strlen(v->name) - 5) + "_ck_half";
    const std::string merge = std::string("conv2d_pw_coopmat_skn_merge_") +
        (v->fp32_accumulation ? "f32" : "f16") + "_half";
    const Conv2dIm2colCoopmatPlan plan = im2col_coopmat_plan_of(
        *v,
        {1, C_in, 5, 5},
        {16, C_in, 3, 3},
        {1, 16, 1, 1},
        {1, 1},
        {0, 0},
        {2, 2});
    EXPECT_GT(plan.chunks, 1);
    {
      Im2colCoopmatConvGraph g(*v, C_in, 16, 5, 5, 3, 3, 1, 0, 0, {0, 2, 2});
      const auto kernels = g.execute_and_check();
      EXPECT_EQ(std::count(kernels.begin(), kernels.end(), ck), plan.chunks);
      EXPECT_TRUE(dispatched(kernels, merge));
      EXPECT_FALSE(dispatched(kernels, "conv2d_gemm_texture3d_half"));
    }
    Im2colCoopmatConvGraph g(*v, C_in, 16, 6, 6, 3, 3, 1, 0, 0, {0, 2, 2});
    for (const int64_t size : {6, 5, 6}) {
      SCOPED_TRACE(size);
      g.resize(size, size);
      const auto kernels = g.execute_and_check();
      EXPECT_TRUE(dispatched(kernels, ck));
      EXPECT_TRUE(dispatched(kernels, merge));
      EXPECT_FALSE(dispatched(kernels, "conv2d_gemm_texture3d_half"));
    }
  }
}

// The route keeps the smallest rectangle holding every tap that reads the
// input; a dead row inside it stays and reads zeros. 3x1 kernel, height
// stride 2 and padding 2 on a 1-row input: output row 0 reads input row 0
// through kernel row 2, output row 1 through kernel row 0, kernel row 1 reads
// rows -1 and 1 (padding only). All three rows are computed (the full kernel:
// the unchanged gather) and the output matches the reference.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_interior_dead_row) {
  const auto variants = runnable_im2col_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _i2c variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    const Conv2dIm2colCoopmatPlan plan = im2col_coopmat_plan_of(
        *v,
        {1, 128, 1, 8},
        {32, 128, 3, 1},
        {1, 32, 2, 8},
        {2, 1},
        {2, 0},
        {1, 1});
    EXPECT_EQ(plan.ki0, 0);
    EXPECT_EQ(plan.kh, 3);
    EXPECT_EQ(plan.kw, 1);
    EXPECT_EQ(plan.chunks, 1);
    Im2colCoopmatConvGraph g(*v, 128, 32, 1, 8, 3, 1, 2, 2, 0, {1, 1, 1});
    const auto kernels = g.execute_and_check();
    EXPECT_TRUE(dispatched(kernels, v->name));
    EXPECT_TRUE(dispatched(kernels, "conv2d_im2col_texture3d_half"));
  }
}

// A request with FP16 input and output but FP32 weights is refused with its
// reason before any prepack node is registered (there is no FP32 buffer
// packing of the gathered weights).
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_refuses_fp32_weights) {
  const Conv2dPwCoopmatVariant* const variant = find_conv2d_pw_coopmat_variant(
      "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_i2c_half");
  ASSERT_NE(variant, nullptr);
  ComputeGraph graph{GraphConfig()};
  const ValueRef in = graph.add_tensor(
      {1, 16, 8, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
  const ValueRef out = graph.add_tensor(
      {1, 32, 8, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
  const std::vector<float> w(32 * 16 * 3 * 3, 0.5f);
  const std::vector<float> b(32, 0.0f);
  const ValueRef weight =
      graph.add_tensorref({32, 16, 3, 3}, vkapi::kFloat, w.data());
  const ValueRef dilation = graph.add_scalar_list<int64_t>({1, 1});
  const auto reason = conv2d_im2col_coopmat_ineligible(
      graph,
      *variant,
      in,
      weight,
      graph.add_none(),
      graph.add_scalar_list<int64_t>({1, 1}),
      graph.add_scalar_list<int64_t>({1, 1}),
      dilation,
      out,
      /*transposed=*/false);
  ASSERT_TRUE(reason.has_value());
  EXPECT_EQ(*reason, "the weights are not FP16");
  const size_t prepacks = graph.prepack_nodes().size();
  const size_t nodes = graph.execute_nodes().size();
  try {
    conv2d_gemm_impl(
        graph,
        in,
        weight,
        graph.add_tensorref({32}, vkapi::kFloat, b.data()),
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({1, 1}),
        dilation,
        out,
        Conv2dEpilogue{},
        utils::kTexture3D,
        variant);
    ADD_FAILURE() << "conv2d_gemm_impl accepted FP32 weights";
  } catch (const std::exception& e) {
    EXPECT_NE(
        std::string(e.what()).find("the weights are not FP16"),
        std::string::npos)
        << e.what();
  }
  EXPECT_EQ(graph.prepack_nodes().size(), prepacks);
  EXPECT_EQ(graph.execute_nodes().size(), nodes);
}

namespace {

// Builds an FP16 3x3 convolution with FP16 weights through conv2d_gemm_impl
// with an _i2c variant, and returns the exception message, or "" if the graph
// was built. No prepack or execute node may be registered on refusal.
std::string im2col_coopmat_build_error(
    ComputeGraph& graph,
    const ValueRef bias,
    const Conv2dEpilogue& epilogue,
    const ValueRef in,
    const ValueRef weight,
    const ValueRef out) {
  const Conv2dPwCoopmatVariant* const variant = find_conv2d_pw_coopmat_variant(
      "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_i2c_half");
  const ValueRef params = graph.add_scalar_list<int64_t>({1, 1});
  const size_t prepacks = graph.prepack_nodes().size();
  const size_t nodes = graph.execute_nodes().size();
  std::string error;
  try {
    conv2d_gemm_impl(
        graph,
        in,
        weight,
        bias,
        params,
        params,
        params,
        out,
        epilogue,
        utils::kTexture3D,
        variant);
  } catch (const std::exception& e) {
    error = e.what();
  }
  EXPECT_EQ(graph.prepack_nodes().size(), prepacks);
  EXPECT_EQ(graph.execute_nodes().size(), nodes);
  return error;
}

} // namespace

// prepack_biases stages the bias and the residual scale with the weight's
// dtype, so an FP32 bias or scale beside FP16 weights is refused before any
// node is registered (an FP32 bias was read as FP16 data and gave wrong
// channels).
TEST(
    VulkanComputeGraphTest,
    conv2d_im2col_coopmat_refuses_fp32_bias_and_scale) {
  const std::vector<executorch::aten::Half> w(
      16 * 16 * 3 * 3, executorch::aten::Half(0.0f));
  const std::vector<float> ones(16, 1.0f);
  {
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef weight =
        graph.add_tensorref({16, 16, 3, 3}, vkapi::kHalf, w.data());
    const ValueRef bias = graph.add_tensorref({16}, vkapi::kFloat, ones.data());
    const auto reason = conv2d_im2col_coopmat_ineligible(
        graph,
        *find_conv2d_pw_coopmat_variant(
            "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_i2c_half"),
        in,
        weight,
        bias,
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({1, 1}),
        out,
        /*transposed=*/false);
    ASSERT_TRUE(reason.has_value());
    EXPECT_EQ(*reason, "the bias is not FP16");
    const std::string error =
        im2col_coopmat_build_error(graph, bias, {}, in, weight, out);
    EXPECT_NE(error.find("the bias is not FP16"), std::string::npos) << error;
  }
  {
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef weight =
        graph.add_tensorref({16, 16, 3, 3}, vkapi::kHalf, w.data());
    Conv2dEpilogue epilogue;
    epilogue.residual = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    epilogue.scale =
        graph.add_tensorref({1, 16, 1, 1}, vkapi::kFloat, ones.data());
    const std::string error = im2col_coopmat_build_error(
        graph, graph.add_none(), epilogue, in, weight, out);
    EXPECT_NE(
        error.find("conv2d residual scale must be a [1, C, 1, 1] or [C, 1, 1] "
                   "tensor with the weight's dtype"),
        std::string::npos)
        << error;
  }
}

// The gather and the multiply address texels as (w, h, c4): an input or output
// view with a nonstandard axis map (a spatially transposed view) is refused
// with the layout reason before any node is registered. Before the check, a
// transposed output view was accepted and a third of the outputs were wrong.
TEST(
    VulkanComputeGraphTest,
    conv2d_im2col_coopmat_refuses_nonstandard_axis_map) {
  const std::vector<executorch::aten::Half> w(
      16 * 16 * 3 * 3, executorch::aten::Half(0.0f));
  const std::vector<executorch::aten::Half> b(16, executorch::aten::Half(1.0f));
  const std::string want = "nonstandard axis map";
  for (const bool transpose_input : {true, false}) {
    SCOPED_TRACE(transpose_input ? "transposed input" : "transposed output");
    ComputeGraph graph{GraphConfig()};
    // A [1, 16, 3, 2] texture viewed as [1, 16, 2, 3] with H and W swapped.
    const ValueRef in = graph.add_tensor(
        transpose_input ? std::vector<int64_t>{1, 16, 3, 2}
                        : std::vector<int64_t>{1, 16, 2, 3},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        transpose_input ? std::vector<int64_t>{1, 16, 2, 3}
                        : std::vector<int64_t>{1, 16, 3, 2},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const ValueRef view = transpose_input ? in : out;
    graph.virtual_transpose(view, 2, 3);
    ASSERT_FALSE(graph.has_standard_axis_map(view));
    ASSERT_EQ(graph.sizes_of(view), (std::vector<int64_t>{1, 16, 2, 3}));
    ASSERT_EQ(graph.packed_dim_of(view), WHCN::kChannelsDim);
    const ValueRef weight =
        graph.add_tensorref({16, 16, 3, 3}, vkapi::kHalf, w.data());
    const ValueRef bias = graph.add_tensorref({16}, vkapi::kHalf, b.data());
    const auto reason = conv2d_im2col_coopmat_ineligible(
        graph,
        *find_conv2d_pw_coopmat_variant(
            "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_i2c_half"),
        in,
        weight,
        bias,
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({1, 1}),
        out,
        /*transposed=*/false);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(reason->find(want), std::string::npos) << *reason;
    const std::string error =
        im2col_coopmat_build_error(graph, bias, {}, in, weight, out);
    EXPECT_NE(error.find(want), std::string::npos) << error;
  }
}

// Weights and bias must be constants (TensorRef): both packings read them on
// the host. A tensor weight or bias is refused with its operand named before
// any prepack or execute node is registered (a tensor bias used to leave two
// weight prepack nodes behind).
TEST(
    VulkanComputeGraphTest,
    conv2d_im2col_coopmat_refuses_nonconstant_operands) {
  const std::vector<executorch::aten::Half> w(
      16 * 16 * 3 * 3, executorch::aten::Half(0.0f));
  const std::vector<executorch::aten::Half> b(16, executorch::aten::Half(1.0f));
  for (const bool tensor_bias : {true, false}) {
    SCOPED_TRACE(tensor_bias ? "tensor bias" : "tensor weights");
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 16, 2, 3}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef weight = tensor_bias
        ? graph.add_tensorref({16, 16, 3, 3}, vkapi::kHalf, w.data())
        : graph.add_tensor(
              {16, 16, 3, 3},
              vkapi::kHalf,
              utils::kBuffer,
              utils::kWidthPacked);
    const ValueRef bias = tensor_bias
        ? graph.add_tensor(
              {16}, vkapi::kHalf, utils::kBuffer, utils::kWidthPacked)
        : graph.add_tensorref({16}, vkapi::kHalf, b.data());
    const std::string want = tensor_bias
        ? "the bias is not a constant (TensorRef)"
        : "the weights are not a constant (TensorRef)";
    const ValueRef ones = graph.add_scalar_list<int64_t>({1, 1});
    const auto reason = conv2d_im2col_coopmat_ineligible(
        graph,
        *find_conv2d_pw_coopmat_variant(
            "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_i2c_half"),
        in,
        weight,
        bias,
        ones,
        ones,
        ones,
        out,
        /*transposed=*/false);
    ASSERT_TRUE(reason.has_value());
    EXPECT_EQ(*reason, want);
    const std::string error =
        im2col_coopmat_build_error(graph, bias, {}, in, weight, out);
    EXPECT_NE(error.find(want), std::string::npos) << error;
  }
}

// conv2d_im2col.glsl evaluates in + 2 p and the input coordinates in int32: a
// stride and padding of 2^30 on one axis (a valid 2x3 output) is refused with
// the axis named instead of gathering wrong texels; the other axis alike.
TEST(VulkanComputeGraphTest, conv2d_im2col_coopmat_refuses_int32_overflow) {
  const std::vector<executorch::aten::Half> w(
      4 * 4 * 3, executorch::aten::Half(0.0f));
  const int64_t big = int64_t(1) << 30;
  for (const bool width : {true, false}) {
    SCOPED_TRACE(width ? "width" : "height");
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        width ? std::vector<int64_t>{1, 4, 2, 3}
              : std::vector<int64_t>{1, 4, 3, 2},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        width ? std::vector<int64_t>{1, 4, 2, 3}
              : std::vector<int64_t>{1, 4, 3, 2},
        vkapi::kHalf,
        utils::kTexture3D,
        utils::kChannelsPacked);
    const ValueRef weight = graph.add_tensorref(
        width ? std::vector<int64_t>{4, 4, 1, 3}
              : std::vector<int64_t>{4, 4, 3, 1},
        vkapi::kHalf,
        w.data());
    const ValueRef stride = graph.add_scalar_list<int64_t>(
        width ? std::vector<int64_t>{1, big} : std::vector<int64_t>{big, 1});
    const ValueRef padding = graph.add_scalar_list<int64_t>(
        width ? std::vector<int64_t>{0, big} : std::vector<int64_t>{big, 0});
    const std::string want =
        std::string("cannot represent the ") + (width ? "width" : "height");
    const auto reason = conv2d_im2col_coopmat_ineligible(
        graph,
        *find_conv2d_pw_coopmat_variant(
            "conv2d_pw_coopmat_xe2_t32x64_f16_g4x2_i2c_half"),
        in,
        weight,
        graph.add_none(),
        stride,
        padding,
        graph.add_scalar_list<int64_t>({1, 1}),
        out,
        /*transposed=*/false);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(reason->find(want), std::string::npos) << *reason;
  }
}

// The packed weights of route direct_coopmat: the im2col K order of
// prepack_conv2d_gemm_weight, zero up to packed_k4 rows (whole K steps of 16
// and of 32), against a CPU packing.
TEST(VulkanComputeGraphTest, conv2d_direct_coopmat_weight_packing) {
  ComputeGraph probe{GraphConfig()};
  if (!probe.float16_buffers_enabled()) {
    GTEST_SKIP() << "16-bit storage buffers are not enabled";
  }
  for (const int64_t C_in : {3, 24, 64, 120}) {
    for (const std::pair<int64_t, int64_t> kernel :
         {std::pair<int64_t, int64_t>{1, 1}, {3, 3}, {1, 7}}) {
      for (const int64_t k_step : {16, 32}) {
        const int64_t N = 40, K_h = kernel.first, K_w = kernel.second;
        SCOPED_TRACE(
            std::to_string(C_in) + " " + std::to_string(K_h) + "x" +
            std::to_string(K_w) + " step " + std::to_string(k_step));
        const int64_t Cin_p = utils::align_up_4(C_in);
        const int64_t K = K_h * K_w * Cin_p;
        const int64_t packed_k4 = utils::align_up(K, k_step) / 4;
        const int64_t N4 = utils::div_up_4(N);
        const int64_t scratch_rows = 3;
        std::vector<executorch::aten::Half> w(N * C_in * K_h * K_w);
        for (size_t i = 0; i < w.size(); ++i) {
          w[i] = executorch::aten::Half(float(int(i % 2039) - 1019) / 1024.0f);
        }
        ComputeGraph graph{GraphConfig()};
        const ValueRef packed = prepack_conv2d_gemm_weight(
            graph,
            graph.add_tensorref({N, C_in, K_h, K_w}, vkapi::kHalf, w.data()),
            utils::kBuffer,
            scratch_rows,
            packed_k4);
        ASSERT_EQ(
            graph.sizes_of(packed),
            (std::vector<int64_t>{packed_k4 + scratch_rows, N4 * 16}));
        const ValueRef staging = graph.set_output_tensor(packed);
        graph.prepare();
        graph.prepack();
        graph.execute();
        std::vector<executorch::aten::Half> out(
            (packed_k4 + scratch_rows) * N4 * 16);
        graph.maybe_cast_and_copy_from_staging(
            staging, out.data(), out.size(), vkapi::kHalf);
        size_t mismatches = 0;
        for (int64_t k4 = 0; k4 < packed_k4; ++k4) {
          for (int64_t n4 = 0; n4 < N4; ++n4) {
            for (int64_t dk = 0; dk < 4; ++dk) {
              for (int64_t dn = 0; dn < 4; ++dn) {
                const int64_t n = n4 * 4 + dn, k = k4 * 4 + dk;
                const int64_t ci = k % Cin_p, tap = k / Cin_p;
                const float expected = n < N && k < K && ci < C_in
                    ? float(
                          w[((n * C_in + ci) * K_h + tap / K_w) * K_w +
                            tap % K_w])
                    : 0.0f;
                mismatches +=
                    float(out[((k4 * N4 + n4) * 4 + dk) * 4 + dn]) != expected;
              }
            }
          }
        }
        EXPECT_EQ(mismatches, 0u);
      }
    }
  }
}

// More packed rows than 16 x maxComputeWorkGroupCount.y: the _padk prepack
// continues the rows in z; every row matches a CPU packing (1x1 kernel, the
// rows past the weights zero).
TEST(VulkanComputeGraphTest, conv2d_direct_coopmat_weight_packing_wraps_rows) {
  ComputeGraph probe{GraphConfig()};
  if (!probe.float16_buffers_enabled()) {
    GTEST_SKIP() << "16-bit storage buffers are not enabled";
  }
  const int64_t max_y =
      probe.context()->adapter_ptr()->max_compute_workgroup_count()[1];
  const int64_t N = 4, C_in = 4 * (16 * max_y + 1000);
  const int64_t K4 = C_in / 4, packed_k4 = K4 + 40;
  std::vector<executorch::aten::Half> w(N * C_in);
  for (size_t i = 0; i < w.size(); ++i) {
    w[i] = executorch::aten::Half(float(int(i % 2039) - 1019) / 1024.0f);
  }
  ComputeGraph graph{GraphConfig()};
  const ValueRef packed = prepack_conv2d_gemm_weight(
      graph,
      graph.add_tensorref({N, C_in, 1, 1}, vkapi::kHalf, w.data()),
      utils::kBuffer,
      0,
      packed_k4);
  const ValueRef staging = graph.set_output_tensor(packed);
  graph.prepare();
  graph.prepack();
  graph.execute();
  std::vector<executorch::aten::Half> out(packed_k4 * 16);
  graph.maybe_cast_and_copy_from_staging(
      staging, out.data(), out.size(), vkapi::kHalf);
  size_t mismatches = 0;
  for (int64_t k = 0; k < packed_k4 * 4; ++k) {
    for (int64_t n = 0; n < N; ++n) {
      const float expected = k < C_in ? float(w[n * C_in + k]) : 0.0f;
      mismatches += float(out[k * 4 + n]) != expected;
    }
  }
  EXPECT_EQ(mismatches, 0u);
}

namespace {

// With `controls`, also the _dg_simt controls (the test graphs allow them).
std::vector<const Conv2dPwCoopmatVariant*> runnable_direct_coopmat_variants(
    const bool controls = false) {
  ComputeGraph probe{GraphConfig()};
  std::vector<const Conv2dPwCoopmatVariant*> out;
  for (const Conv2dPwCoopmatVariant& v : conv2d_pw_coopmat_variants()) {
    if (v.has(Conv2dPwCoopmatVariant::kDirect) &&
        (controls || !v.has(Conv2dPwCoopmatVariant::kSimt)) &&
        probe.float16_buffers_enabled() &&
        conv2d_pw_coopmat_device_supports(probe, v)) {
      out.push_back(&v);
    }
  }
  return out;
}

// Checks that the direct route ran the variant (and, for split-K, the
// run-time slice count merge) and no im2col or GEMM shader.
void expect_direct_coopmat_dispatch(
    const std::vector<std::string>& kernels,
    const Conv2dPwCoopmatVariant& v) {
  EXPECT_EQ(std::count(kernels.begin(), kernels.end(), std::string(v.name)), 1);
  EXPECT_EQ(
      dispatched(
          kernels,
          std::string("conv2d_pw_coopmat_skn_merge_") +
              (v.fp32_accumulation ? "f32" : "f16") + "_half"),
      v.k_slices > 1u);
  EXPECT_FALSE(dispatched_prefix(kernels, "conv2d_im2col"));
  EXPECT_FALSE(dispatched_prefix(kernels, "conv2d_gemm"));
}

} // namespace

// Route direct_coopmat on every runnable _dg variant against the CPU
// reference (bias in every case, a clamp after it in some): the edsr 3x3
// 64 -> 64 layer on a 224x224 plane, stride 2, asymmetric padding, dilation 2
// and (2, 3), dilation above the plane (only some taps live), 2048 input
// channels with dilation 12, 3, 24 and 120 input channels, one-pixel outputs
// (1x1 on a 1x1 plane, 3x3 without padding on 3x3) and 1x1 with stride 2.
// Every _dg variant, the _dg_simt controls included.
TEST(VulkanComputeGraphTest, conv2d_direct_coopmat_shapes) {
  const auto variants = runnable_direct_coopmat_variants(/*controls=*/true);
  if (variants.empty()) {
    GTEST_SKIP() << "no _dg variant runs here";
  }
  struct Case {
    const char* what;
    int64_t C_in, C_out, H, W, K_h, K_w, stride, pad_h, pad_w;
    std::array<int64_t, 3> stride_w_dilation;
    bool clamp;
  };
  // clang-format off
  const Case cases[] = {
      {"3x3 64-64 224x224", 64, 64, 224, 224, 3, 3, 1, 1, 1, {0, 1, 1}, false},
      {"3x3 s2 64-48 15x15", 64, 48, 15, 15, 3, 3, 2, 1, 1, {0, 1, 1}, true},
      {"3x3 p(2,0) 32-40 13x17", 32, 40, 13, 17, 3, 3, 1, 2, 0, {0, 1, 1}, false},
      {"3x3 d2 256-256 28x28", 256, 256, 28, 28, 3, 3, 1, 2, 2, {0, 2, 2}, false},
      {"3x3 d(2,3) 64-48 14x14", 64, 48, 14, 14, 3, 3, 1, 2, 3, {0, 2, 3}, true},
      {"3x3 s2 d2 64-48 15x15", 64, 48, 15, 15, 3, 3, 2, 2, 2, {0, 2, 2}, false},
      {"3x3 d36 256-64 28x28", 256, 64, 28, 28, 3, 3, 1, 36, 36, {0, 36, 36}, false},
      {"3x3 d(1,20) 64-40 9x9", 64, 40, 9, 9, 3, 3, 1, 1, 20, {0, 1, 20}, true},
      {"3x3 d12 2048-40 28x28", 2048, 40, 28, 28, 3, 3, 1, 12, 12, {0, 12, 12}, true},
      {"3x3 s2 3-32 33x33", 3, 32, 33, 33, 3, 3, 2, 1, 1, {0, 1, 1}, false},
      {"7x7 s2 3-64 64x64", 3, 64, 64, 64, 7, 7, 2, 3, 3, {0, 1, 1}, false},
      {"3x3 24-40 20x20", 24, 40, 20, 20, 3, 3, 1, 1, 1, {0, 1, 1}, false},
      {"3x3 120-40 14x14", 120, 40, 14, 14, 3, 3, 1, 1, 1, {0, 1, 1}, true},
      {"1x7 120-24 9x9", 120, 24, 9, 9, 1, 7, 1, 0, 3, {0, 1, 1}, false},
      {"1x1 64-96 1x1", 64, 96, 1, 1, 1, 1, 1, 0, 0, {0, 1, 1}, false},
      {"3x3 p0 256-64 3x3", 256, 64, 3, 3, 3, 3, 1, 0, 0, {0, 1, 1}, true},
      {"1x1 s2 64-128 28x28", 64, 128, 28, 28, 1, 1, 2, 0, 0, {0, 1, 1}, false},
      {"1x1 s2 3-24 15x15", 3, 24, 15, 15, 1, 1, 2, 0, 0, {0, 1, 1}, false},
  };
  // clang-format on
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    int ran = 0;
    int refused_channels = 0;
    for (const Case& c : cases) {
      SCOPED_TRACE(c.what);
      std::optional<Im2colCoopmatConvGraph> g;
      try {
        g.emplace(
            *v,
            c.C_in,
            c.C_out,
            c.H,
            c.W,
            c.K_h,
            c.K_w,
            c.stride,
            c.pad_h,
            c.pad_w,
            c.stride_w_dilation,
            c.clamp ? std::make_optional(std::make_pair(-0.25f, 0.25f))
                    : std::nullopt,
            /*direct=*/true);
      } catch (const vkapi::Error& e) {
        // The refusals a case may get: too few K steps for the slices, and
        // input channels that a _tu or _ti gather does not take.
        const std::string what = e.what();
        const bool channels =
            (v->has(Conv2dPwCoopmatVariant::kTapUniform) &&
             c.C_in % int64_t(v->tile_k) != 0 &&
             what.find("which _tu requires") != std::string::npos) ||
            (v->has(Conv2dPwCoopmatVariant::kTapItem) && c.C_in % 8 != 0 &&
             what.find("which _ti requires") != std::string::npos);
        EXPECT_TRUE(
            channels ||
            (v->k_slices > 1u &&
             what.find("fewer than two K steps") != std::string::npos))
            << what;
        refused_channels += channels ? 1 : 0;
        continue;
      }
      expect_direct_coopmat_dispatch(g->execute_and_check(), *v);
      ++ran;
    }
    EXPECT_GE(
        ran,
        (v->k_slices > 1u ? 10 : int(std::size(cases))) - refused_channels);
  }
}

// A _dg variant keeps running on resizes, a one-pixel plane included (no
// fallback kernel), with the taps of the build-time sizes.
TEST(VulkanComputeGraphTest, conv2d_direct_coopmat_resize) {
  const auto variants = runnable_direct_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _dg variant runs here";
  }
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    Im2colCoopmatConvGraph g(
        *v,
        256,
        256,
        14,
        14,
        3,
        3,
        1,
        1,
        1,
        {0, 1, 1},
        std::nullopt,
        /*direct=*/true);
    for (const int64_t size : {14, 1, 9, 14}) {
      SCOPED_TRACE(size);
      g.resize(size, size);
      expect_direct_coopmat_dispatch(g.execute_and_check(), *v);
    }
  }
}

// The route refuses variants without _dg, every _dg variant is refused by
// the pointwise and im2col routes, and a convolution whose taps all read
// padding is refused.
TEST(VulkanComputeGraphTest, conv2d_direct_coopmat_refusals) {
  const auto variants = runnable_direct_coopmat_variants();
  if (variants.empty()) {
    GTEST_SKIP() << "no _dg variant runs here";
  }
  EXPECT_ANY_THROW(Im2colCoopmatConvGraph(
      *find_conv2d_pw_coopmat_variant(
          "conv2d_pw_coopmat_xe2_t128x128_f16_alc_half"),
      64,
      64,
      14,
      14,
      3,
      3,
      1,
      1,
      1,
      {0, 1, 1},
      std::nullopt,
      /*direct=*/true));
  for (const Conv2dPwCoopmatVariant* v : variants) {
    SCOPED_TRACE(v->name);
    EXPECT_ANY_THROW(PointwiseConvGraph(
        vkapi::kHalf, 64, 64, 14, 14, 1, {Conv2dPwRequest::Kind::kCoopmat, v}));
    EXPECT_ANY_THROW(Im2colCoopmatConvGraph(*v, 64, 64, 14, 14, 3, 3, 1, 1, 1));
    // A 2x1 kernel with padding (2, 0) and dilation (4, 1) on a 1x8 plane:
    // both taps read padding only.
    ComputeGraph graph{GraphConfig()};
    const ValueRef in = graph.add_tensor(
        {1, 16, 1, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const ValueRef out = graph.add_tensor(
        {1, 16, 1, 8}, vkapi::kHalf, utils::kTexture3D, utils::kChannelsPacked);
    const std::vector<executorch::aten::Half> w(16 * 16 * 2, 0.5f);
    const auto reason = conv2d_direct_coopmat_ineligible(
        graph,
        *v,
        in,
        graph.add_tensorref({16, 16, 2, 1}, vkapi::kHalf, w.data()),
        graph.add_none(),
        graph.add_scalar_list<int64_t>({1, 1}),
        graph.add_scalar_list<int64_t>({2, 0}),
        graph.add_scalar_list<int64_t>({4, 1}),
        out,
        /*transposed=*/false);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(reason->find("no kernel tap reads the input"), std::string::npos)
        << *reason;
  }
}

namespace {

// The opt-in switch ETVK_CONV2D_COOPMAT (change conv2d-coopmat-model-switch)
// is read once per process: the _off tests run without it, the _on tests with
// ETVK_CONV2D_COOPMAT=1, each skipping in the other setting.
bool conv2d_coopmat_switch_set() {
  const char* value = std::getenv("ETVK_CONV2D_COOPMAT");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// A 2D convolution built by automatic routing (aten.convolution.default) in
// FP16 or FP32, checked against a CPU reference (atol 0.1, rtol 0.01).
class AutoConv2dGraph final {
 public:
  AutoConv2dGraph(
      const vkapi::ScalarType dtype,
      const int64_t C_in,
      const int64_t C_out,
      const int64_t H,
      const int64_t W,
      const int64_t K_h,
      const int64_t K_w,
      const std::array<int64_t, 2> stride,
      const std::array<int64_t, 2> pad,
      const std::array<int64_t, 2> dil,
      const bool transposed_input_view = false)
      : dtype_(dtype),
        C_in_(C_in),
        C_out_(C_out),
        H_(H),
        W_(W),
        K_h_(K_h),
        K_w_(K_w),
        stride_(stride),
        pad_(pad),
        dil_(dil),
        transposed_input_view_(transposed_input_view),
        Ho_((H + 2 * pad[0] - dil[0] * (K_h - 1) - 1) / stride[0] + 1),
        Wo_((W + 2 * pad[1] - dil[1] * (K_w - 1) - 1) / stride[1] + 1),
        graph_(make_config()) {
    std::mt19937 rng(4099);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    const float s = 1.0f / std::sqrt(float(C_in * K_h * K_w));
    weight_.resize(C_out * C_in * K_h * K_w);
    for (float& v : weight_) {
      v = round(unit(rng) * s);
    }
    bias_.resize(C_out);
    for (float& v : bias_) {
      v = round(unit(rng));
    }
    weight_half_.assign(weight_.begin(), weight_.end());
    bias_half_.assign(bias_.begin(), bias_.end());
    const bool half = dtype == vkapi::kHalf;
    input_ = graph_.add_input_tensor(
        {1, C_in, H, W}, dtype, utils::kTexture3D, utils::kChannelsPacked);
    // The convolution reads a view of the input with H and W swapped by its
    // axis map (square planes only): element (c, h, w) is input (c, w, h).
    ValueRef conv_in = input_.value;
    if (transposed_input_view) {
      VK_CHECK_COND(H == W);
      conv_in = graph_.add_tensor_view(input_.value);
      graph_.virtual_transpose(conv_in, 2, 3);
      VK_CHECK_COND(!graph_.has_standard_axis_map(conv_in));
    }
    out_ = graph_.add_tensor(
        {1, C_out, Ho_, Wo_}, dtype, utils::kTexture3D, utils::kChannelsPacked);
    const std::vector<int64_t> w_sizes = {C_out, C_in, K_h, K_w};
    VK_GET_OP_FN("aten.convolution.default")
    (graph_,
     {conv_in,
      half ? graph_.add_tensorref(w_sizes, dtype, weight_half_.data())
           : graph_.add_tensorref(w_sizes, dtype, weight_.data()),
      half ? graph_.add_tensorref({C_out}, dtype, bias_half_.data())
           : graph_.add_tensorref({C_out}, dtype, bias_.data()),
      graph_.add_scalar_list<int64_t>({stride[0], stride[1]}),
      graph_.add_scalar_list<int64_t>({pad[0], pad[1]}),
      graph_.add_scalar_list<int64_t>({dil[0], dil[1]}),
      graph_.add_scalar<bool>(false),
      graph_.add_scalar_list<int64_t>({0, 0}),
      graph_.add_scalar<int64_t>(1),
      out_});
    out_staging_ = graph_.set_output_tensor(out_);
    graph_.prepare();
    graph_.prepack();
  }

  // `view_reference`: with a transposed input view, compare with the
  // convolution of the view (true) or of the input as stored (false).
  std::vector<std::string> execute_and_check(const bool view_reference = true) {
    const bool transposed_reference = transposed_input_view_ && view_reference;
    std::mt19937 rng(13 + H_ * 131 + W_);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(C_in_ * H_ * W_);
    for (float& v : x) {
      v = round(unit(rng));
    }
    std::vector<float> y(C_out_ * Ho_ * Wo_);
    if (dtype_ == vkapi::kHalf) {
      std::vector<executorch::aten::Half> xh(x.begin(), x.end());
      graph_.maybe_cast_and_copy_into_staging(
          input_.staging, xh.data(), xh.size(), dtype_);
      graph_.execute();
      std::vector<executorch::aten::Half> yh(y.size());
      graph_.maybe_cast_and_copy_from_staging(
          out_staging_, yh.data(), yh.size(), dtype_);
      y.assign(yh.begin(), yh.end());
    } else {
      graph_.maybe_cast_and_copy_into_staging(
          input_.staging, x.data(), x.size(), dtype_);
      graph_.execute();
      graph_.maybe_cast_and_copy_from_staging(
          out_staging_, y.data(), y.size(), dtype_);
    }
    size_t mismatches = 0;
    for (int64_t n = 0; n < C_out_; ++n) {
      for (int64_t oy = 0; oy < Ho_; ++oy) {
        for (int64_t ox = 0; ox < Wo_; ++ox) {
          double expected = bias_[n];
          for (int64_t c = 0; c < C_in_; ++c) {
            for (int64_t ki = 0; ki < K_h_; ++ki) {
              const int64_t iy = oy * stride_[0] - pad_[0] + ki * dil_[0];
              if (iy < 0 || iy >= H_) {
                continue;
              }
              for (int64_t kj = 0; kj < K_w_; ++kj) {
                const int64_t ix = ox * stride_[1] - pad_[1] + kj * dil_[1];
                if (ix >= 0 && ix < W_) {
                  expected +=
                      double(
                          weight_[((n * C_in_ + c) * K_h_ + ki) * K_w_ + kj]) *
                      (transposed_reference ? x[(c * H_ + ix) * W_ + iy]
                                            : x[(c * H_ + iy) * W_ + ix]);
                }
              }
            }
          }
          const double actual = y[(n * Ho_ + oy) * Wo_ + ox];
          mismatches += !std::isfinite(actual) ||
              !(std::abs(actual - expected) <= 0.1 + 0.01 * std::abs(expected));
        }
      }
    }
    EXPECT_EQ(mismatches, 0u);
    std::vector<std::string> kernels;
    graph_.context()->querypool().extract_results();
    for (const auto& result :
         graph_.context()->querypool().get_shader_timestamp_data()) {
      kernels.push_back(result.kernel_name);
    }
    return kernels;
  }

 private:
  static GraphConfig make_config() {
    GraphConfig config;
    config.enable_querypool = true;
    return config;
  }

  float round(const float v) const {
    return dtype_ == vkapi::kHalf ? float(executorch::aten::Half(v)) : v;
  }

  const vkapi::ScalarType dtype_;
  const int64_t C_in_, C_out_, H_, W_, K_h_, K_w_;
  const std::array<int64_t, 2> stride_, pad_, dil_;
  const bool transposed_input_view_;
  const int64_t Ho_, Wo_;
  std::vector<float> weight_;
  std::vector<float> bias_;
  std::vector<executorch::aten::Half> weight_half_;
  std::vector<executorch::aten::Half> bias_half_;
  ComputeGraph graph_;
  IOValueRef input_;
  ValueRef out_;
  ValueRef out_staging_;
};

// A fixture of the switch tests and the shaders automatic routing dispatched
// for it at commit 1370896300 (before the switch) on Arc B580, recorded with
// etvk_ops_bench route auto; staging copies excluded.
struct SwitchFixture final {
  vkapi::ScalarType dtype;
  int64_t C_in, C_out, H, W, K, stride, pad, dil;
  std::vector<std::string> legacy_b580;

  AutoConv2dGraph build(const bool transposed_input_view = false) const {
    return AutoConv2dGraph(
        dtype,
        C_in,
        C_out,
        H,
        W,
        K,
        K,
        {stride, stride},
        {pad, pad},
        {dil, dil},
        transposed_input_view);
  }
};

const SwitchFixture kOff1x1 =
    {vkapi::kHalf, 64, 96, 14, 14, 1, 1, 0, 1, {"conv2d_pw_tiled_bufw_half"}};
const SwitchFixture kOff3x3 = {
    vkapi::kHalf,
    64,
    128,
    14,
    14,
    3,
    1,
    1,
    1,
    {"conv2d_im2col_texture2d_half", "conv2d_gemm_texture2d_half"}};
const SwitchFixture kOffDilated =
    {vkapi::kHalf, 64, 64, 28, 28, 3, 1, 2, 2, {"conv2d_2x2x8_border_half"}};
// No table row on any device.
const SwitchFixture kMiss =
    {vkapi::kHalf, 64, 96, 13, 13, 1, 1, 0, 1, {"conv2d_pw_tiled_bufw_half"}};
// Configurations with a B580 table row, in FP16 (the row's dtype) and in FP32,
// which both routes refuse.
const SwitchFixture kRow1x1 =
    {vkapi::kHalf, 96, 40, 14, 14, 1, 1, 0, 1, {"conv2d_pw_tiled_bufw_half"}};
const SwitchFixture kRow1x1Fp32 = {
    vkapi::kFloat,
    96,
    40,
    14,
    14,
    1,
    1,
    0,
    1,
    {"conv2d_pw_tiled_4x8_bufw_float"}};
const SwitchFixture kRow3x3 =
    {vkapi::kHalf, 192, 48, 7, 7, 3, 1, 1, 1, {"conv2d_1x1x4_half"}};
const SwitchFixture kRow3x3Fp32 =
    {vkapi::kFloat, 192, 48, 7, 7, 3, 1, 1, 1, {"conv2d_1x1x4_float"}};

VkPhysicalDeviceProperties device_properties() {
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(
      api::context()->adapter_ptr()->physical_handle(), &props);
  return props;
}

bool device_is_b580() {
  const VkPhysicalDeviceProperties props = device_properties();
  return props.vendorID == 0x8086 && props.deviceID == 0xe20b;
}

// The table row of the running device for the fixture's configuration and
// precision.
const Conv2dCoopmatTableRow* table_row(const SwitchFixture& f) {
  const VkPhysicalDeviceProperties props = device_properties();
  const char* const precision = f.dtype == vkapi::kHalf ? "fp16" : "fp32";
  for (const Conv2dCoopmatTableRow& r : kConv2dCoopmatTable) {
    if (r.vendor_id == props.vendorID && r.device_id == props.deviceID &&
        std::strcmp(r.precision, precision) == 0 && r.c_in == f.C_in &&
        r.c_out == f.C_out && r.in_h == f.H && r.in_w == f.W && r.k_h == f.K &&
        r.k_w == f.K && r.stride_h == f.stride && r.stride_w == f.stride &&
        r.padding_h == f.pad && r.padding_w == f.pad && r.dilation_h == f.dil &&
        r.dilation_w == f.dil) {
      return &r;
    }
  }
  return nullptr;
}

// Builds and runs the fixture (output checked against the CPU reference) and
// checks it dispatches no cooperative-matrix shader and, on B580, exactly the
// shaders of automatic routing at 1370896300.
// With `transposed_input_view` the input is a view with H and W swapped, and
// the output is checked against the convolution of the input as stored (what
// the stock kernels compute).
void expect_legacy_dispatch(
    const SwitchFixture& f,
    const bool transposed_input_view = false) {
  SCOPED_TRACE(
      std::to_string(f.C_in) + "-" + std::to_string(f.C_out) + " k" +
      std::to_string(f.K) + " " + std::to_string(f.H) + "x" +
      std::to_string(f.W) + (f.dtype == vkapi::kHalf ? " fp16" : " fp32") +
      (transposed_input_view ? " transposed view" : ""));
  AutoConv2dGraph g = f.build(transposed_input_view);
  std::vector<std::string> kernels =
      g.execute_and_check(/*view_reference=*/!transposed_input_view);
  kernels.erase(
      std::remove_if(
          kernels.begin(),
          kernels.end(),
          [](const std::string& k) {
            return k.rfind("nchw_to_", 0) == 0 || k.rfind("image_to_", 0) == 0;
          }),
      kernels.end());
  EXPECT_FALSE(dispatched_prefix(kernels, "conv2d_pw_coopmat"));
  if (device_is_b580()) {
    EXPECT_EQ(kernels, f.legacy_b580);
  }
}

} // namespace

// Switch off: automatic routing dispatches the shaders it dispatched before the
// switch existed, also for configurations that have a table row on this
// device.
TEST(VulkanComputeGraphTest, conv2d_coopmat_switch_off) {
  if (conv2d_coopmat_switch_set()) {
    GTEST_SKIP() << "ETVK_CONV2D_COOPMAT=1";
  }
  for (const SwitchFixture* f :
       {&kOff1x1, &kOff3x3, &kOffDilated, &kMiss, &kRow1x1, &kRow3x3}) {
    expect_legacy_dispatch(*f);
  }
  expect_legacy_dispatch(kRow1x1, /*transposed_input_view=*/true);
}

// Switch on: a table configuration dispatches the row's variant; a
// configuration without a row dispatches the switch-off shaders; the same
// configuration in FP32 dispatches the switch-off shaders, or the variant of
// its own fp32 row where it has one; every output matches the CPU reference.
TEST(VulkanComputeGraphTest, conv2d_coopmat_switch_on) {
  if (!conv2d_coopmat_switch_set()) {
    GTEST_SKIP() << "needs ETVK_CONV2D_COOPMAT=1";
  }
  expect_legacy_dispatch(kMiss);
  bool any_row = false;
  for (const auto& [hit, refused] :
       {std::pair{&kRow1x1, &kRow1x1Fp32}, std::pair{&kRow3x3, &kRow3x3Fp32}}) {
    const Conv2dCoopmatTableRow* row = table_row(*hit);
    if (row == nullptr) {
      continue;
    }
    any_row = true;
    SCOPED_TRACE(row->variant);
    {
      AutoConv2dGraph g = hit->build();
      const auto kernels = g.execute_and_check();
      EXPECT_TRUE(
          dispatched(kernels, row->variant) ||
          dispatched(
              kernels,
              std::string(row->variant)
                      .substr(0, std::strlen(row->variant) - 5) +
                  "_ck_half"));
    }
    if (const Conv2dCoopmatTableRow* fp32_row = table_row(*refused)) {
      SCOPED_TRACE(fp32_row->variant);
      AutoConv2dGraph g = refused->build();
      EXPECT_TRUE(dispatched(g.execute_and_check(), fp32_row->variant));
    } else {
      expect_legacy_dispatch(*refused);
    }
  }
  if (!any_row) {
    GTEST_SKIP() << "the fixtures have no table row on this device";
  }
}

// Switch on, a pointwise configuration with a table row whose input is a view
// with H and W swapped by its axis map: the pointwise route refuses it
// (design D1 of conv2d-coopmat-evidence-hardening) and the stock route runs it
// with the switch-off shaders. The stock 1x1 kernel also reads texels (w, h,
// c4) directly, so its output is the convolution of the input as stored, not
// of the view, as with the switch off.
TEST(VulkanComputeGraphTest, conv2d_coopmat_switch_on_refuses_transposed_view) {
  if (!conv2d_coopmat_switch_set()) {
    GTEST_SKIP() << "needs ETVK_CONV2D_COOPMAT=1";
  }
  const Conv2dCoopmatTableRow* row = table_row(kRow1x1);
  if (row == nullptr) {
    GTEST_SKIP() << "the fixture has no table row on this device";
  }
  SCOPED_TRACE(row->variant);
  {
    AutoConv2dGraph g = kRow1x1.build();
    EXPECT_TRUE(dispatched(g.execute_and_check(), row->variant));
  }
  expect_legacy_dispatch(kRow1x1, /*transposed_input_view=*/true);
}
