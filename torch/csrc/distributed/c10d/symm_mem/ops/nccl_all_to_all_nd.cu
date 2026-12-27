#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include <c10/cuda/CUDAGuard.h>
#include <c10/macros/Macros.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/distributed/c10d/NCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#include <c10/util/SmallVector.h>
#include <c10/util/irange.h>
#include <torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.hpp>

// Permute-free all-to-all for Ulysses-style sequence parallelism.
//
// (scatter_dim=1, gather_dim=0): input [rows, p*local_cols] or [rows, p, local_cols];
//   out [p, rows, local_cols] or [p*rows, local_cols].
//   Each rank r reads column block r from every peer's window.
//
// (scatter_dim=0, gather_dim=1): input [p*local_rows, cols] or [p, local_rows, cols];
//   out [local_rows, p, cols] or [local_rows, p*cols].
//   Each rank r reads row block r from every peer's window into the gather-dim slice for that peer.
//
// Synchronization uses per-CTA LSA barriers (same as nccl_reduce_scatter_columns)
// so all ranks must launch the same grid shape.

namespace c10d::nccl_extension {

using namespace c10d::symmetric_memory;

#ifdef NCCL_HAS_DEVCOMM

namespace {

// Caller must ensure 16-byte aligned addresses and nbytes divisible by 16.
__device__ inline void copy_bytes_vec16_aligned(
    const char* src,
    char* dst,
    size_t nbytes,
    size_t tid,
    size_t stride) {
  const size_t n_vec = nbytes / 16;
  constexpr int kUnroll = 4;
  size_t vec_idx = tid;
  for (; vec_idx + static_cast<size_t>(kUnroll - 1) * stride < n_vec;
       vec_idx += static_cast<size_t>(kUnroll) * stride) {
    at::native::memory::Vec<16> chunk[kUnroll];
#pragma unroll 4
    for (const auto u : c10::irange(kUnroll)) {
      const size_t i = vec_idx + static_cast<size_t>(u) * stride;
      chunk[u] = at::native::memory::ld_vec<16>(src + i * 16);
    }
#pragma unroll 4
    for (const auto u : c10::irange(kUnroll)) {
      const size_t i = vec_idx + static_cast<size_t>(u) * stride;
      at::native::memory::st_vec<16>(dst + i * 16, chunk[u]);
    }
  }
  for (; vec_idx < n_vec; vec_idx += stride) {
    const char* src_ptr = src + vec_idx * 16;
    char* dst_ptr = dst + vec_idx * 16;
    auto v = at::native::memory::ld_vec<16>(src_ptr);
    at::native::memory::st_vec<16>(dst_ptr, v);
  }
}

} // namespace

constexpr int A2A_MAX_SLOTS = 64;           // max group size (p)
constexpr int A2A_MAX_CTAS_PER_SLOT = 16;   // max CTAs assigned to one slot's rows
constexpr int A2A_THREADS_PER_CTA = 128;
constexpr int A2A_MAX_CTA_COUNT = A2A_MAX_SLOTS * A2A_MAX_CTAS_PER_SLOT;

// Grid: dim3(p, ctas_per_slot).
//   blockIdx.x = peer_idx — LSA peer to read from (matches output slot index)
//   blockIdx.y           — row tile within that peer's slot
//
// Each CTA holds a dedicated LSA barrier so all ranks synchronize per-CTA.
// The acquire ensures the peer has written its data; the release signals that
// this rank is done reading that peer's window memory.
//
// (scatter_dim=1, gather_dim=0): base_src_byte_offset = tensor_leading_offset +
//   my_rank*local_cols*element_size; src_row_stride_bytes = total_cols*esize;
//   copy_row_bytes = local_cols*esize; peer_stride_bytes = rows*local_cols*esize;
//   dst_row_stride_bytes = local_cols*esize; num_rows = rows.
// (scatter_dim=0, gather_dim=1): base_src_byte_offset = tensor_leading_offset +
//   my_rank*local_rows*cols*esize; src_row_stride_bytes = cols*esize;
//   copy_row_bytes = cols*esize; peer_stride_bytes = cols*esize;
//   dst_row_stride_bytes = p*cols*esize; num_rows = local_rows.
__global__ void all_to_all_lsa_kernel(
    ncclWindow_t window,
    size_t base_src_byte_offset, // first source row for this rank (byte offset in window)
    unsigned char* out, // contiguous output
    int num_rows,
    size_t src_row_stride_bytes, // bytes between consecutive source rows
    size_t copy_row_bytes, // bytes per row (vectorized copy width)
    size_t peer_stride_bytes, // bytes between consecutive peer slots in out
    size_t dst_row_stride_bytes, // bytes between consecutive rows within one peer slot
    ncclDevComm devComm) {
  const int peer_idx = blockIdx.x;
  const int local_block = blockIdx.y;
  const ncclCoopCta coop{};

  ncclLsaBarrierSession<ncclCoopCta> bar{
      coop,
      devComm,
      ncclTeamLsa(devComm),
      devComm.lsaBarrier,
      blockIdx.x * gridDim.y + blockIdx.y};
  bar.sync(coop, cuda::memory_order_acquire);

  unsigned char* dst_peer_base =
      out + static_cast<size_t>(peer_idx) * peer_stride_bytes;

  CUDA_KERNEL_ASSERT((base_src_byte_offset & 15) == 0);
  CUDA_KERNEL_ASSERT((reinterpret_cast<uintptr_t>(dst_peer_base) & 15) == 0);

  for (int i = local_block; i < num_rows; i += gridDim.y) {
    const size_t row_byte_offset =
        base_src_byte_offset + static_cast<size_t>(i) * src_row_stride_bytes;
    const void* src_row = ncclGetLsaPointer(window, row_byte_offset, peer_idx);
    unsigned char* dst_row =
        dst_peer_base + static_cast<size_t>(i) * dst_row_stride_bytes;

    copy_bytes_vec16_aligned(
        reinterpret_cast<const char*>(src_row),
        reinterpret_cast<char*>(dst_row),
        copy_row_bytes,
        coop.thread_rank(),
        coop.size());
  }

  bar.sync(coop, cuda::memory_order_release);
}

namespace {

constexpr int kMaxGeneralDimensions = 8;

// Local extents describe a single peer's contribution to the output. The
// innermost axes below both exchanged axes are represented as one byte run.
struct AllToAllAxesPlan {
  int dimensions = 0;
  uint64_t extents[kMaxGeneralDimensions]{};
  uint64_t src_strides[kMaxGeneralDimensions]{};
  uint64_t dst_strides[kMaxGeneralDimensions]{};
  uint64_t run_bytes = 0;
  uint64_t payload_bytes = 0;
  uint64_t largest_payload_bytes = 0;
  uint64_t peer_stride_bytes = 0;
  uint64_t rank_offset_bytes = 0;
};

void check_axes_storage(
    const at::Tensor& tensor, uint64_t buffer_bytes, const char* role) {
  TORCH_CHECK(
      !tensor.is_conj() && !tensor.is_neg(),
      "nccl_all_to_all_nd: ", role, " must use untransformed storage");
  if (tensor.numel() == 0) {
    return;
  }

  // Sort the active axes by physical stride. This accepts dense
  // transposes and common stepped views while rejecting broadcasts and
  // layouts for which non-overlap cannot be proved.
  c10::SmallVector<int, kMaxGeneralDimensions> axes;
  for (const auto dim : c10::irange(tensor.dim())) {
    if (tensor.size(dim) > 1) {
      axes.push_back(static_cast<int>(dim));
    }
  }
  std::sort(axes.begin(), axes.end(), [&](int lhs, int rhs) {
    return tensor.stride(lhs) < tensor.stride(rhs);
  });

  const uint64_t elements = buffer_bytes / tensor.element_size();
  const uint64_t offset = tensor.storage_offset();
  TORCH_CHECK(
      offset < elements,
      "nccl_all_to_all_nd: ", role, " starts outside its storage");
  const uint64_t capacity = elements - offset;
  uint64_t span = 1;
  for (const int dim : axes) {
    const int64_t step = tensor.stride(dim);
    TORCH_CHECK(
        step > 0 && static_cast<uint64_t>(step) >= span,
        "nccl_all_to_all_nd: ", role,
        " must be a non-overlapping positive-stride view");
    const auto stride = static_cast<uint64_t>(step);
    const auto last = static_cast<uint64_t>(tensor.size(dim) - 1);
    TORCH_CHECK(
        last <= (capacity - span) / stride,
        "nccl_all_to_all_nd: ", role, " exceeds its storage span");
    span += last * stride;
  }
}

struct ScatterSlice {
  int64_t offset;
  int64_t length;
  int64_t largest;
};

ScatterSlice resolve_scatter_slice(
    int64_t extent, int rank, int ranks,
    std::optional<at::IntArrayRef> scatter_sizes) {
  if (!scatter_sizes) {
    TORCH_CHECK(
        extent % ranks == 0,
        "nccl_all_to_all_nd: scatter dimension must be divisible by group size");
    const auto length = extent / ranks;
    return {rank * length, length, length};
  }

  TORCH_CHECK(
      scatter_sizes->size() == static_cast<size_t>(ranks),
      "nccl_all_to_all_nd: scatter_sizes must give one extent per rank");
  ScatterSlice slice{};
  int64_t total = 0;
  for (int peer = 0; peer < ranks; ++peer) {
    const int64_t length = (*scatter_sizes)[peer];
    TORCH_CHECK(
        length >= 0 && length <= extent - total,
        "nccl_all_to_all_nd: scatter_sizes must be nonnegative and fit the scatter extent");
    if (peer == rank) {
      slice.offset = total;
      slice.length = length;
    }
    total += length;
    slice.largest = std::max(slice.largest, length);
  }
  TORCH_CHECK(
      total == extent,
      "nccl_all_to_all_nd: scatter_sizes must sum to the scatter extent");
  return slice;
}

AllToAllAxesPlan make_axes_plan(
    const at::Tensor& input, const at::Tensor& output, int scatter_dim,
    int gather_dim, int rank, int ranks, size_t buffer_size,
    std::optional<at::IntArrayRef> scatter_sizes) {
  TORCH_CHECK(input.dim() == output.dim() && input.dim() <= kMaxGeneralDimensions,
              "nccl_all_to_all_nd: general axes require equal input and output ranks up to 8");
  TORCH_CHECK(!input.is_alias_of(output),
              "nccl_all_to_all_nd: input and output storage must not alias");
  TORCH_CHECK(input.size(gather_dim) <= std::numeric_limits<int64_t>::max() / ranks,
              "nccl_all_to_all_nd: gather dimension overflows");
  const auto slice = resolve_scatter_slice(input.size(scatter_dim), rank, ranks, scatter_sizes);
  const int64_t local_scatter = slice.length;
  for (const auto dim : c10::irange(input.dim())) {
    const auto extent = dim == scatter_dim
        ? local_scatter
        : dim == gather_dim ? input.size(dim) * ranks : input.size(dim);
    TORCH_CHECK(output.size(dim) == extent,
                "nccl_all_to_all_nd: wrong output extent on axis ", dim,
                " (expected ", extent, ", got ", output.size(dim), ")");
  }

  AllToAllAxesPlan plan;
  if (input.numel() == 0) {
    return plan;
  }
  const size_t element_bytes = input.element_size();
  check_axes_storage(input, buffer_size, "input");
  if (local_scatter != 0) {
    check_axes_storage(output, output.storage().nbytes(), "output");
  }

  // Fold a trailing axis only if a full run is contiguous in both
  // operands. A transposed or stepped suffix remains a separate axis.
  plan.dimensions = input.dim();
  uint64_t run_elements = 1;
  const int first_suffix_axis = std::max(scatter_dim, gather_dim) + 1;
  while (plan.dimensions > first_suffix_axis) {
    const int axis = plan.dimensions - 1;
    const uint64_t extent = input.size(axis);
    if (extent > 1 &&
        (static_cast<uint64_t>(input.stride(axis)) != run_elements ||
         static_cast<uint64_t>(output.stride(axis)) != run_elements)) {
      break;
    }
    run_elements *= extent;
    --plan.dimensions;
  }
  const int axes_end = plan.dimensions;
  plan.dimensions = 0;
  for (int dim = 0; local_scatter != 0 && dim < axes_end; ++dim) {
    const uint64_t extent = dim == scatter_dim ? local_scatter : input.size(dim);
    if (extent == 1) {
      continue;
    }
    const uint64_t src_stride = input.stride(dim) * element_bytes;
    const uint64_t dst_stride = output.stride(dim) * element_bytes;
    // Flatten affine coordinates shared by both layouts to reduce divisions
    // in the kernel. Division keeps the stride comparison overflow-free.
    const int previous = plan.dimensions - 1;
    if (previous >= 0 && plan.src_strides[previous] % extent == 0 &&
        plan.src_strides[previous] / extent == src_stride &&
        plan.dst_strides[previous] % extent == 0 &&
        plan.dst_strides[previous] / extent == dst_stride) {
      plan.extents[previous] *= extent;
      plan.src_strides[previous] = src_stride;
      plan.dst_strides[previous] = dst_stride;
    } else {
      plan.extents[plan.dimensions] = extent;
      plan.src_strides[plan.dimensions] = src_stride;
      plan.dst_strides[plan.dimensions] = dst_stride;
      ++plan.dimensions;
    }
  }
  plan.run_bytes = run_elements * element_bytes;
  const uint64_t bytes_per_slice_element = input.nbytes() / input.size(scatter_dim);
  plan.payload_bytes = local_scatter * bytes_per_slice_element;
  plan.largest_payload_bytes = slice.largest * bytes_per_slice_element;
  if (local_scatter != 0) {
    plan.rank_offset_bytes = static_cast<uint64_t>(slice.offset) *
        input.stride(scatter_dim) * element_bytes;
  }
  if (ranks > 1 && local_scatter > 0) {
    plan.peer_stride_bytes = static_cast<uint64_t>(input.size(gather_dim)) *
        output.stride(gather_dim) * element_bytes;
  }
  return plan;
}

template <int CopyBytes>
__global__ void all_to_all_lsa_axes_kernel(
    ncclWindow_t window, uint64_t window_offset, char* out,
    AllToAllAxesPlan plan, ncclDevComm devcomm) {
  const ncclCoopCta coop{};
  const int peer = blockIdx.x;
  ncclLsaBarrierSession<ncclCoopCta> barrier{
      coop, devcomm, ncclTeamLsa(devcomm), devcomm.lsaBarrier,
      peer * gridDim.y + blockIdx.y};
  barrier.sync(coop, cuda::memory_order_acquire);
  const uint64_t units_per_run = plan.run_bytes / CopyBytes;
  const uint64_t units_per_peer = plan.payload_bytes / CopyBytes;
  const uint64_t thread = blockIdx.y * blockDim.x + threadIdx.x;
  const uint64_t stride = gridDim.y * blockDim.x;
  for (uint64_t index = thread; index < units_per_peer; index += stride) {
    uint64_t remaining = index / units_per_run;
    const uint64_t inner_byte = (index % units_per_run) * CopyBytes;
    uint64_t src_offset = window_offset + plan.rank_offset_bytes + inner_byte;
    uint64_t dst_offset = peer * plan.peer_stride_bytes + inner_byte;
    for (int dim = plan.dimensions - 1; dim >= 0; --dim) {
      const uint64_t coordinate = remaining % plan.extents[dim];
      remaining /= plan.extents[dim];
      src_offset += coordinate * plan.src_strides[dim];
      dst_offset += coordinate * plan.dst_strides[dim];
    }
    const auto* src =
        static_cast<const char*>(ncclGetLsaPointer(window, src_offset, peer));
    if constexpr (CopyBytes >= 4) {
      auto data = at::native::memory::ld_vec<CopyBytes>(src);
      at::native::memory::st_vec<CopyBytes>(out + dst_offset, data);
    } else {
      out[dst_offset] = *src;
    }
  }
  barrier.sync(coop, cuda::memory_order_release);
}

void launch_general_axes(
    const at::Tensor& input, at::Tensor& output, int scatter_dim, int gather_dim,
    const std::string& group, NCCLSymmetricMemory& memory, ncclDevComm devcomm,
    ncclWindow_t window, size_t window_offset, c10::cuda::CUDAStream stream,
    std::optional<at::IntArrayRef> scatter_sizes) {
  const int ranks = devcomm.nRanks;
  const auto plan = make_axes_plan(
      input, output, scatter_dim, gather_dim, devcomm.rank, ranks,
      memory.get_buffer_size(), scatter_sizes);
  if (plan.largest_payload_bytes == 0) {
    return;
  }
  auto* dst = plan.payload_bytes == 0 ? nullptr : static_cast<char*>(output.data_ptr());
  // A row's actual start includes both rank/peer offsets and the
  // selected coordinates of its remaining axes. Check all possible
  // offsets before choosing a copy width.
  uint64_t alignment_bits = plan.run_bytes | window_offset |
      reinterpret_cast<uintptr_t>(dst) | plan.rank_offset_bytes |
      plan.peer_stride_bytes;
  for (int dim = 0; dim < plan.dimensions; ++dim) {
    alignment_bits |= plan.src_strides[dim] | plan.dst_strides[dim];
  }
  // Use the largest receive slice to keep the CTA barrier grid identical.
  // A zero-length receiver still signals availability of its input to peers.
  const auto ctas = std::min<uint64_t>(
      1 + (plan.largest_payload_bytes - 1) / (A2A_THREADS_PER_CTA * 16),
      A2A_MAX_CTAS_PER_SLOT);
  const dim3 grid(ranks, ctas);
  GroupStreamGuard stream_guard(group);
  if (alignment_bits % 16 == 0) {
    all_to_all_lsa_axes_kernel<16>
        <<<grid, A2A_THREADS_PER_CTA, 0, stream>>>(
            window, window_offset, dst, plan, devcomm);
  } else if (alignment_bits % 8 == 0) {
    all_to_all_lsa_axes_kernel<8>
        <<<grid, A2A_THREADS_PER_CTA, 0, stream>>>(
            window, window_offset, dst, plan, devcomm);
  } else if (alignment_bits % 4 == 0) {
    all_to_all_lsa_axes_kernel<4>
        <<<grid, A2A_THREADS_PER_CTA, 0, stream>>>(
            window, window_offset, dst, plan, devcomm);
  } else {
    all_to_all_lsa_axes_kernel<1>
        <<<grid, A2A_THREADS_PER_CTA, 0, stream>>>(
            window, window_offset, dst, plan, devcomm);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

#endif // NCCL_HAS_DEVCOMM

// Host entry point.  Validates arguments, builds the devcomm (cached), and
// launches the kernel.  See file-level comment for semantics.
void nccl_all_to_all_nd(
    const at::Tensor& input,
    at::Tensor& out,
    int64_t scatter_dim,
    int64_t gather_dim,
    const std::string& group_name,
    std::optional<at::IntArrayRef> scatter_sizes) {
#ifdef NCCL_HAS_DEVCOMM
  TORCH_CHECK(input.dim() >= 2,
              "nccl_all_to_all_nd: input must have at least two axes");
  TORCH_CHECK(input.layout() == at::kStrided && out.layout() == at::kStrided,
              "nccl_all_to_all_nd: input and output must be strided tensors");
  TORCH_CHECK(input.device() == out.device(),
              "nccl_all_to_all_nd: input and output must be on the same device");
  TORCH_CHECK(scatter_dim >= -input.dim() && scatter_dim < input.dim() &&
                  gather_dim >= -input.dim() && gather_dim < input.dim(),
              "nccl_all_to_all_nd: axes must be in range");
  if (scatter_dim < 0) {
    scatter_dim += input.dim();
  }
  if (gather_dim < 0) {
    gather_dim += input.dim();
  }
  TORCH_CHECK(scatter_dim != gather_dim,
              "nccl_all_to_all_nd: scatter and gather axes must differ");
  const bool col_scatter = scatter_dim == 1 && gather_dim == 0;
  const bool row_scatter = scatter_dim == 0 && gather_dim == 1;
  const bool legacy_layout =
      !scatter_sizes && input.dim() <= 3 && (col_scatter || row_scatter);
  if (legacy_layout) {
    TORCH_CHECK(out.is_contiguous(), "nccl_all_to_all_nd: out must be contiguous");
    TORCH_CHECK(input.stride(-1) == 1,
                "nccl_all_to_all_nd: innermost dimension must have stride 1");
  }

  auto symm_mem = c10d::symmetric_memory::rendezvous(input, group_name);
  TORCH_CHECK(
      symm_mem != nullptr,
      "nccl_all_to_all_nd: input must be allocated via NCCL symmetric memory "
      "(use empty_strided_p2p with NCCL backend)");

  auto* nccl_hdl = dynamic_cast<NCCLSymmetricMemory*>(symm_mem.get());
  TORCH_CHECK(nccl_hdl != nullptr, "nccl_all_to_all_nd: requires NCCL symmetric memory backend");

  c10::cuda::CUDAGuard guard(input.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto device = input.device();

  auto& manager = c10d::symmetric_memory::NCCLDevCommManager::get(device);
  ncclComm_t comm = manager.get_comm(group_name);

  static constexpr char const kDevcommKey[] = "nccl_all_to_all_nd";
  auto devcomm_opt = manager.get_devcomm(group_name, kDevcommKey);
  if (!devcomm_opt) {
    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaBarrierCount = A2A_MAX_CTA_COUNT;
    ncclDevComm devcomm;
    C10D_NCCL_CHECK(
        ncclDevCommCreate(comm, &reqs, &devcomm),
        "ncclDevCommCreate failed in nccl_all_to_all_nd");
    devcomm_opt = manager.register_devcomm(group_name, devcomm, kDevcommKey);
  }
  ncclDevComm devcomm = devcomm_opt->get();

  const int my_rank = devcomm.rank;
  const int p = devcomm.nRanks;

  TORCH_CHECK(
      p <= A2A_MAX_SLOTS,
      "nccl_all_to_all_nd: group size (", p, ") exceeds maximum supported (", A2A_MAX_SLOTS, ")");

  TORCH_CHECK(
      out.scalar_type() == input.scalar_type(),
      "nccl_all_to_all_nd: out must have the same dtype as input");

  auto window = nccl_hdl->get_window();
  TORCH_CHECK(window != nullptr, "nccl_all_to_all_nd: NCCL window is null");

  // The window base is the signal pad, so offsets into it must skip the pad;
  // use get_window_offset() (buffer_offset + get_offset()), not get_offset().
  const size_t window_base_offset = nccl_hdl->get_window_offset();

  const int64_t esize = input.element_size();
  const size_t tensor_leading_offset =
      window_base_offset +
      static_cast<size_t>(input.storage_offset()) * static_cast<size_t>(esize);
  if (!legacy_layout) {
    launch_general_axes(input, out, scatter_dim, gather_dim, group_name,
                        *nccl_hdl, devcomm, window, tensor_leading_offset, stream,
                        scatter_sizes);
    return;
  }
  TORCH_CHECK(
      tensor_leading_offset % 16 == 0,
      "nccl_all_to_all_nd: tensor byte offset within the symmetric window must be 16-byte aligned");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0,
      "nccl_all_to_all_nd: input tensor data pointer must be 16-byte aligned");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
      "nccl_all_to_all_nd: output tensor data pointer must be 16-byte aligned");

  const int unroll = 4 * 16 / static_cast<int>(input.element_size());
  const int elems_per_cta = A2A_THREADS_PER_CTA * unroll;
  int ctas_per_slot = 1;

  if (col_scatter) {
    const int rows = static_cast<int>(input.size(0));
    int64_t total_cols = 0;
    int local_cols = 0;
    if (input.dim() == 2) {
      total_cols = input.size(1);
      TORCH_CHECK(
          total_cols % p == 0,
          "nccl_all_to_all_nd: input columns (", total_cols, ") must be divisible by group size (",
          p, ")");
      local_cols = static_cast<int>(total_cols / p);
    } else {
      TORCH_CHECK(
          input.dim() == 3,
          "nccl_all_to_all_nd: for scatter_dim=1, gather_dim=0, input must be 2-D or 3-D");
      TORCH_CHECK(
          input.size(1) == p,
          "nccl_all_to_all_nd: 3-D input must have shape [rows, G, local_cols] with size(1) equal "
          "to group size (",
          p, "); got ",
          input.size(1));
      const int64_t local_cols_i64 = input.size(2);
      total_cols = static_cast<int64_t>(p) * local_cols_i64;
      TORCH_CHECK(
          input.stride(1) == local_cols_i64 && input.stride(0) == total_cols,
          "nccl_all_to_all_nd: 3-D input must be row-major contiguous in the last two dimensions "
          "(stride(1)=local_cols, stride(0)=G*local_cols)");
      local_cols = static_cast<int>(local_cols_i64);
    }

    const bool out_shape_3d =
        out.dim() == 3 && out.size(0) == p && out.size(1) == rows && out.size(2) == local_cols;
    const bool out_shape_2d = out.dim() == 2 &&
        out.size(0) == static_cast<int64_t>(p) * static_cast<int64_t>(rows) &&
        out.size(1) == local_cols;
    TORCH_CHECK(
        out_shape_3d || out_shape_2d,
        "nccl_all_to_all_nd: out must have shape [", p, ", ", rows, ", ", local_cols, "] or [",
        static_cast<int64_t>(p) * static_cast<int64_t>(rows), ", ", local_cols,
        "] for scatter_dim=1, gather_dim=0");

    const size_t row_bytes =
        static_cast<size_t>(local_cols) * static_cast<size_t>(esize);
    TORCH_CHECK(
        row_bytes % 16 == 0,
        "nccl_all_to_all_nd: local column span in bytes (local_cols * element_size) must be "
        "divisible by 16 for vectorized copy");

    ctas_per_slot = std::max(1, std::min(
        (rows * local_cols + elems_per_cta - 1) / elems_per_cta,
        A2A_MAX_CTAS_PER_SLOT));

    const size_t esz_u = static_cast<size_t>(esize);
    const size_t rank_block_elems =
        static_cast<size_t>(my_rank) * static_cast<size_t>(local_cols);
    const size_t base_src_byte_offset =
        tensor_leading_offset + rank_block_elems * esz_u;
    const size_t src_row_stride_bytes =
        static_cast<size_t>(total_cols) * esz_u;
    const size_t peer_stride_bytes =
        static_cast<size_t>(rows * local_cols) * esz_u;
    const size_t dst_row_stride_bytes =
        static_cast<size_t>(local_cols) * esz_u;

    // The LSA barriers belong to the group's device communicator, shared by
    // every call of this op on the group: calls on different streams must run
    // in issue order, or ranks pair one call's barrier with another's. Taken
    // after validation so a rejected call leaves the group's ordering alone.
    GroupStreamGuard stream_guard(group_name);
    all_to_all_lsa_kernel<<<dim3(p, ctas_per_slot), A2A_THREADS_PER_CTA, 0, stream>>>(
        window,
        base_src_byte_offset,
        reinterpret_cast<unsigned char*>(out.data_ptr()),
        rows,
        src_row_stride_bytes,
        row_bytes,
        peer_stride_bytes,
        dst_row_stride_bytes,
        devcomm);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    int local_rows = 0;
    int cols = 0;
    if (input.dim() == 2) {
      const int64_t total_rows = input.size(0);
      cols = static_cast<int>(input.size(1));
      TORCH_CHECK(
          total_rows % p == 0,
          "nccl_all_to_all_nd: input rows (", total_rows, ") must be divisible by group size (",
          p, ")");
      local_rows = static_cast<int>(total_rows / p);
    } else {
      TORCH_CHECK(
          input.dim() == 3,
          "nccl_all_to_all_nd: for scatter_dim=0, gather_dim=1, input must be 2-D or 3-D");
      TORCH_CHECK(
          input.size(0) == p,
          "nccl_all_to_all_nd: 3-D input must have shape [G, local_rows, cols] with size(0) equal "
          "to group size (",
          p, "); got ",
          input.size(0));
      local_rows = static_cast<int>(input.size(1));
      const int64_t cols_i64 = input.size(2);
      cols = static_cast<int>(cols_i64);
      const int64_t stride01 = static_cast<int64_t>(local_rows) * cols_i64;
      TORCH_CHECK(
          input.stride(1) == cols_i64 && input.stride(0) == stride01,
          "nccl_all_to_all_nd: 3-D input must be row-major contiguous in the last two dimensions "
          "(stride(1)=cols, stride(0)=local_rows*cols)");
    }

    const bool out_shape_3d =
        out.dim() == 3 && out.size(0) == local_rows && out.size(1) == p && out.size(2) == cols;
    const bool out_shape_2d = out.dim() == 2 && out.size(0) == local_rows &&
        out.size(1) == static_cast<int64_t>(p) * static_cast<int64_t>(cols);
    TORCH_CHECK(
        out_shape_3d || out_shape_2d,
        "nccl_all_to_all_nd: out must have shape [", local_rows, ", ", p, ", ", cols, "] or [",
        local_rows, ", ", static_cast<int64_t>(p) * static_cast<int64_t>(cols),
        "] for scatter_dim=0, gather_dim=1");

    const size_t row_bytes =
        static_cast<size_t>(cols) * static_cast<size_t>(esize);
    TORCH_CHECK(
        row_bytes % 16 == 0,
        "nccl_all_to_all_nd: full row in bytes (cols * element_size) must be divisible by 16 "
        "for vectorized copy");

    ctas_per_slot = std::max(1, std::min(
        (local_rows * cols + elems_per_cta - 1) / elems_per_cta,
        A2A_MAX_CTAS_PER_SLOT));

    const size_t esz_u = static_cast<size_t>(esize);
    const size_t cols_u = static_cast<size_t>(cols);
    const size_t rank_block_elems =
        static_cast<size_t>(my_rank * local_rows) * cols_u;
    const size_t base_src_byte_offset =
        tensor_leading_offset + rank_block_elems * esz_u;
    const size_t src_row_stride_bytes = cols_u * esz_u;
    const size_t peer_stride_bytes = cols_u * esz_u;
    const size_t dst_row_stride_bytes =
        static_cast<size_t>(p) * cols_u * esz_u;

    GroupStreamGuard stream_guard(group_name);
    all_to_all_lsa_kernel<<<dim3(p, ctas_per_slot), A2A_THREADS_PER_CTA, 0, stream>>>(
        window,
        base_src_byte_offset,
        reinterpret_cast<unsigned char*>(out.data_ptr()),
        local_rows,
        src_row_stride_bytes,
        row_bytes,
        peer_stride_bytes,
        dst_row_stride_bytes,
        devcomm);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
#else
  TORCH_CHECK(false, "nccl_all_to_all_nd requires NCCL >= 2.29 with the symmetric-memory device-communicator API");
#endif // NCCL_HAS_DEVCOMM
}

} // namespace c10d::nccl_extension
