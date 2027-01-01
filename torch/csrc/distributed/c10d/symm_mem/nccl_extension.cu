#include <algorithm>
#include <functional>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAEvent.h>
#include <torch/custom_class.h>
#include <c10/util/IntegerDivider.h>
#include <c10/util/SmallVector.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <torch/csrc/distributed/c10d/NCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#include <c10/util/irange.h>

namespace c10d::nccl_extension {

using namespace c10d::symmetric_memory;

#define THREADS_PER_BLOCK 512

#ifdef NCCL_HAS_SYMMEM_SUPPORT
__device__ __forceinline__ char* get_remote_ptr(
    void** buffer,  // buffers_dev_
    int peer,  // peer index
    size_t byte_offset  // buffer byte offset, default 0
) {
    char* base = reinterpret_cast<char*>(buffer[peer]);
    return base + byte_offset;
}

__device__ inline void copy_bytes_vec16(
    const char* src_base,
    char* dst_base,
    size_t nbytes,
    size_t tid,
    size_t stride)
{
    if (nbytes == 0) return;

    uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_base);
    uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_base);

    // head: try to align both to 16B
    // We can only align both with a small head copy if they share the
    // same offset modulo 16.
    size_t head = 0;
    if ((src_addr & 0xF) == (dst_addr & 0xF)) {
        size_t misalign = src_addr & 0xF;
        if (misalign != 0) {
            size_t to_align = min(nbytes, 16 - misalign);
            if (tid == 0) {
                for (const auto i : c10::irange(to_align)) {
                    dst_base[i] = src_base[i];
                }
            }
            head = to_align;
            src_addr += head;
            dst_addr += head;
            src_base += head;
            dst_base += head;
            nbytes -= head;
        }
    }
    if (nbytes == 0) return;

    // If either pointer is still not 16B aligned, we *must not* issue
    // 16B vector loads/stores. Fall back to scalar grid-stride copy.
    if ((src_addr & 0xF) != 0 || (dst_addr & 0xF) != 0) {
        for (size_t i = tid; i < nbytes; i += stride) {
            dst_base[i] = src_base[i];
        }
        return;
    }

    // middle: 16B vectorized copy
    size_t n_vec = nbytes / 16;

    for (size_t vec_idx = tid; vec_idx < n_vec; vec_idx += stride) {
        const char* src_ptr = src_base + vec_idx * 16;
        char* dst_ptr = dst_base + vec_idx * 16;
        auto v = at::native::memory::ld_vec<16>(src_ptr);   // load 16 bytes
        at::native::memory::st_vec<16>(dst_ptr, v);         // store 16 bytes
    }

    // tail: leftover bytes (< 16)
    size_t copied = n_vec * 16;
    size_t tail   = nbytes - copied;
    for (size_t i = tid; i < tail; i += stride) {
        dst_base[copied + i] = src_base[copied + i];
    }
}

namespace {

constexpr size_t kMaxRmaDimensions = 16;

// Matching views on the two ranks use the same layout. Strides are sorted by
// storage order, so consecutive axes can be folded before launching.
struct RmaLayout {
  size_t size[kMaxRmaDimensions]{};
  size_t stride[kMaxRmaDimensions]{};
  c10::IntDivider<unsigned int> dividers[kMaxRmaDimensions]{};
  bool fast_index = false;
  size_t dimensions = 0;
  size_t elements = 0;
  size_t element_bytes = 0;
  size_t span_bytes = 0;
};

RmaLayout make_rma_layout(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.layout() == at::kStrided, "NCCL RMA requires a strided tensor");
  TORCH_CHECK(!tensor.is_conj() && !tensor.is_neg(),
              "NCCL RMA requires a view without conjugate or negative bits");
  RmaLayout layout;
  layout.elements = tensor.numel();
  layout.element_bytes = tensor.element_size();
  if (layout.elements == 0) {
    return layout;
  }

  c10::SmallVector<int64_t, 8> axes;
  for (const auto axis : c10::irange(tensor.dim())) {
    if (tensor.size(axis) > 1) {
      axes.push_back(axis);
    }
  }
  std::sort(axes.begin(), axes.end(), [&](int64_t lhs, int64_t rhs) {
    return tensor.stride(lhs) < tensor.stride(rhs);
  });

  // Validate the span in element units before multiplying by element size.
  const size_t available = tensor.storage().nbytes() / layout.element_bytes;
  const size_t offset = tensor.storage_offset();
  TORCH_CHECK(offset < available, "NCCL RMA view starts outside its allocation");
  const size_t capacity = available - offset;
  size_t span = 1;
  for (const auto axis : axes) {
    const size_t count = tensor.size(axis);
    const int64_t step = tensor.stride(axis);
    TORCH_CHECK(step > 0 && static_cast<size_t>(step) >= span,
                "NCCL RMA requires a non-overlapping positive-stride view");
    const size_t stride = step;
    TORCH_CHECK(count - 1 <= (capacity - span) / stride,
                "NCCL RMA view extends outside its allocation");
    span += (count - 1) * stride;

    if (layout.dimensions != 0) {
      const size_t previous = layout.dimensions - 1;
      if (stride / layout.stride[previous] == layout.size[previous] &&
          stride % layout.stride[previous] == 0) {
        layout.size[previous] *= count;
        continue;
      }
    }
    TORCH_CHECK(layout.dimensions < kMaxRmaDimensions,
                "NCCL RMA supports at most 16 unmerged view dimensions");
    layout.size[layout.dimensions] = count;
    layout.stride[layout.dimensions] = stride;
    ++layout.dimensions;
  }
  layout.span_bytes = span * layout.element_bytes;
  // IntDivider's multiply-high implementation requires inputs no larger than
  // INT32_MAX. An element's intermediate coordinates cannot exceed the span.
  if (span <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
      span != layout.elements) {
    layout.fast_index = true;
    for (size_t dim = 0; dim < layout.dimensions; ++dim) {
      layout.dividers[dim] =
          c10::IntDivider<unsigned int>(layout.size[dim]);
    }
  }
  return layout;
}

template <bool Fast>
__device__ size_t get_strided_offset(const RmaLayout& layout, size_t index) {
  using Index = std::conditional_t<Fast, unsigned int, size_t>;
  Index remaining = static_cast<Index>(index);
  Index offset = 0;
  for (size_t dim = 0; dim < layout.dimensions; ++dim) {
    if constexpr (Fast) {
      const auto dm = layout.dividers[dim].divmod(remaining);
      offset += dm.mod * static_cast<Index>(layout.stride[dim]);
      remaining = dm.div;
    } else {
      offset += (remaining % layout.size[dim]) * layout.stride[dim];
      remaining /= layout.size[dim];
    }
  }
  return static_cast<size_t>(offset) * layout.element_bytes;
}

template <bool Fast, int ElementBytes>
__device__ void copy_strided_elements(
    const char* src, char* dst, const RmaLayout& layout, size_t tid,
    size_t grid_stride) {
  for (size_t index = tid; index < layout.elements; index += grid_stride) {
    const auto offset = get_strided_offset<Fast>(layout, index);
    if constexpr (ElementBytes >= 4) {
      auto value = at::native::memory::ld_vec<ElementBytes>(src + offset);
      at::native::memory::st_vec<ElementBytes>(dst + offset, value);
    } else if constexpr (ElementBytes == 2) {
      *reinterpret_cast<uint16_t*>(dst + offset) =
          *reinterpret_cast<const uint16_t*>(src + offset);
    } else if constexpr (ElementBytes == 1) {
      dst[offset] = src[offset];
    } else {
      for (size_t byte = 0; byte < layout.element_bytes; ++byte) {
        dst[offset + byte] = src[offset + byte];
      }
    }
  }
}

template <bool Fast>
__device__ void copy_strided_view(
    const char* src, char* dst, const RmaLayout& layout, size_t tid,
    size_t grid_stride) {
  // The storage base and offset are aligned to element size for tensors with
  // the same layout. Guard the word path for externally supplied storage.
  const auto address_bits =
      reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  if (layout.element_bytes == 16 && address_bits % 16 == 0) {
    copy_strided_elements<Fast, 16>(src, dst, layout, tid, grid_stride);
  } else if (layout.element_bytes == 8 && address_bits % 8 == 0) {
    copy_strided_elements<Fast, 8>(src, dst, layout, tid, grid_stride);
  } else if (layout.element_bytes == 4 && address_bits % 4 == 0) {
    copy_strided_elements<Fast, 4>(src, dst, layout, tid, grid_stride);
  } else if (layout.element_bytes == 2 && address_bits % 2 == 0) {
    copy_strided_elements<Fast, 2>(src, dst, layout, tid, grid_stride);
  } else if (layout.element_bytes == 1) {
    copy_strided_elements<Fast, 1>(src, dst, layout, tid, grid_stride);
  } else {
    copy_strided_elements<Fast, 0>(src, dst, layout, tid, grid_stride);
  }
}

__device__ void copy_rma_view(
    const char* src, char* dst, const RmaLayout& layout,
    size_t tid, size_t grid_stride) {
  if (layout.elements == 0) {
    return;
  }
  if (layout.span_bytes == layout.elements * layout.element_bytes) {
    copy_bytes_vec16(src, dst, layout.span_bytes, tid, grid_stride);
  } else if (layout.fast_index) {
    copy_strided_view<true>(src, dst, layout, tid, grid_stride);
  } else {
    copy_strided_view<false>(src, dst, layout, tid, grid_stride);
  }
}

template <bool Get, bool Signal>
__global__ void lsa_rma_kernel(
    void** buffers, void** signal_pads, int peer, size_t byte_offset,
    char* local, RmaLayout layout, unsigned int* blocks_done, uint64_t signal) {
  if (layout.elements != 0) {
    auto* remote = get_remote_ptr(buffers, peer, byte_offset);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if constexpr (Get) {
      copy_rma_view(remote, local, layout, tid, stride);
    } else {
      copy_rma_view(local, remote, layout, tid, stride);
    }
  }

  if constexpr (Signal) {
    // Each writer must fence before its block publishes completion.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(blocks_done, 1) == gridDim.x - 1) {
      auto* pad = reinterpret_cast<unsigned long long*>(signal_pads[peer]);
      atomicExch(pad, static_cast<unsigned long long>(signal));
    }
  }
}

constexpr size_t kRmaBatchCapacity = 4;
constexpr size_t kMaxRmaBlocks = 4096;

struct RmaBatchEntry {
  RmaLayout layout;
  void** buffers;
  char* local;
  size_t offset;
  unsigned int blocks;
  int peer;
};

struct RmaBatch {
  RmaBatchEntry entries[kRmaBatchCapacity]{};
};

// Keep the launch compatible with CUDA's legacy 4 KiB parameter limit.
static_assert(sizeof(RmaBatch) <= 4096);

unsigned int rma_blocks(const RmaLayout& layout) {
  const auto work = layout.span_bytes == layout.elements * layout.element_bytes
      ? layout.span_bytes / 16 + (layout.span_bytes % 16 != 0)
      : layout.elements;
  return std::clamp<size_t>(
      work / THREADS_PER_BLOCK + (work % THREADS_PER_BLOCK != 0),
      1,
      kMaxRmaBlocks);
}

template <bool Get>
__global__ void lsa_rma_batch_kernel(RmaBatch batch) {
  // The host grid contains exactly the blocks needed for each entry.
  auto block = blockIdx.x;
  int index = 0;
  while (block >= batch.entries[index].blocks) {
    block -= batch.entries[index].blocks;
    ++index;
  }
  const auto& entry = batch.entries[index];
  auto* remote = get_remote_ptr(entry.buffers, entry.peer, entry.offset);
  const size_t thread = static_cast<size_t>(block) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(entry.blocks) * blockDim.x;
  if constexpr (Get) {
    copy_rma_view(remote, entry.local, entry.layout, thread, stride);
  } else {
    copy_rma_view(entry.local, remote, entry.layout, thread, stride);
  }
}

// Batch entries must refer to distinct symmetric allocations. This rules out
// conflicting copies between entries without imposing order on CUDA blocks.
template <bool Get>
void launch_rma_batch(
    at::TensorList tensors, at::IntArrayRef peers, const std::string& group) {
  TORCH_CHECK(!tensors.empty(), "NCCL RMA batch requires at least one tensor");
  TORCH_CHECK(tensors.size() == peers.size(),
              "NCCL RMA batch requires one peer per tensor");

  const auto device = tensors.front().device();
  c10::cuda::CUDAGuard device_guard(device);
  c10::SmallVector<RmaBatchEntry, kRmaBatchCapacity> entries;
  c10::SmallVector<c10::intrusive_ptr<SymmetricMemory>, kRmaBatchCapacity>
      memories;
  entries.reserve(tensors.size());
  memories.reserve(tensors.size());
  std::unordered_set<const c10::StorageImpl*> storages;
  for (const auto i : c10::irange(tensors.size())) {
    const auto& tensor = tensors[i];
    TORCH_CHECK(tensor.device() == device,
                "NCCL RMA batch tensors must be on the same device");
    auto layout = make_rma_layout(tensor);
    if (layout.elements == 0) {
      continue;
    }
    TORCH_CHECK(storages.insert(tensor.storage().unsafeGetStorageImpl()).second,
                "NCCL RMA batch requires distinct symmetric allocations");
    auto memory = c10d::symmetric_memory::rendezvous(tensor, group);
    TORCH_CHECK(memory, "NCCL RMA requires a symmetric-memory allocation");
    const auto peer = peers[i];
    TORCH_CHECK(peer >= 0 && peer < memory->get_world_size(),
                "NCCL RMA peer must be a valid rank in the group");
    const size_t offset = tensor.storage_offset() * layout.element_bytes;
    const size_t capacity = memory->get_buffer_size();
    TORCH_CHECK(offset <= capacity && layout.span_bytes <= capacity - offset,
                "NCCL RMA view extends beyond the registered buffer");
    entries.push_back({layout, memory->get_buffer_ptrs_dev(),
                       static_cast<char*>(tensor.data_ptr()), offset,
                       rma_blocks(layout), static_cast<int>(peer)});
    memories.push_back(std::move(memory));
  }

  const auto stream = at::cuda::getCurrentCUDAStream();
  for (size_t first = 0; first < entries.size(); first += kRmaBatchCapacity) {
    const auto count = std::min(kRmaBatchCapacity, entries.size() - first);
    RmaBatch batch;
    unsigned int blocks = 0;
    for (const auto i : c10::irange(count)) {
      batch.entries[i] = entries[first + i];
      blocks += batch.entries[i].blocks;
    }
    lsa_rma_batch_kernel<Get>
        <<<blocks, THREADS_PER_BLOCK, 0, stream>>>(batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Enumerate logical coordinates in the same order on both views. Each
// stride array represents one operand, so transposes and stepped slices can
// be combined without packing either side.
struct RmaPairedLayout {
  size_t extent[kMaxRmaDimensions]{};
  size_t local_stride[kMaxRmaDimensions]{};
  size_t remote_stride[kMaxRmaDimensions]{};
  size_t dimensions = 0;
};

RmaPairedLayout make_rma_paired_layout(
    const at::Tensor& local, const at::Tensor& remote) {
  RmaPairedLayout plan;
  for (int64_t axis = local.dim() - 1; axis >= 0; --axis) {
    const size_t extent = local.size(axis);
    if (extent == 1) {
      continue;
    }
    const size_t lhs = local.stride(axis);
    const size_t rhs = remote.stride(axis);
    if (plan.dimensions != 0) {
      const auto previous = plan.dimensions - 1;
      const auto inner = plan.extent[previous];
      if (lhs % inner == 0 && lhs / inner == plan.local_stride[previous] &&
          rhs % inner == 0 && rhs / inner == plan.remote_stride[previous]) {
        plan.extent[previous] *= extent;
        continue;
      }
    }
    TORCH_CHECK(plan.dimensions < kMaxRmaDimensions,
                "NCCL RMA copy supports at most 16 unmerged dimensions");
    plan.extent[plan.dimensions] = extent;
    plan.local_stride[plan.dimensions] = lhs;
    plan.remote_stride[plan.dimensions] = rhs;
    ++plan.dimensions;
  }
  return plan;
}

template <bool Get>
__device__ void copy_rma_paired_view(
    char* local, char* remote, const RmaPairedLayout& plan, size_t elements,
    size_t element_bytes, size_t first, size_t step) {
  for (size_t index = first; index < elements; index += step) {
    size_t remaining = index;
    size_t local_offset = 0;
    size_t remote_offset = 0;
    for (size_t dim = 0; dim < plan.dimensions; ++dim) {
      const size_t coordinate = remaining % plan.extent[dim];
      remaining /= plan.extent[dim];
      local_offset += coordinate * plan.local_stride[dim];
      remote_offset += coordinate * plan.remote_stride[dim];
    }
    auto* local_element = local + local_offset * element_bytes;
    auto* remote_element = remote + remote_offset * element_bytes;
    for (size_t byte = 0; byte < element_bytes; ++byte) {
      if constexpr (Get) {
        local_element[byte] = remote_element[byte];
      } else {
        remote_element[byte] = local_element[byte];
      }
    }
  }
}

struct RmaPairedCopy {
  RmaLayout matching;
  RmaPairedLayout paired;
  char* local = nullptr;
  void** buffers = nullptr;
  size_t offset = 0;
  unsigned int blocks = 0;
  int peer = 0;
  bool same_layout = false;
  bool get = false;
};

constexpr size_t kPairedBatchCapacity = 4;
struct RmaPairedBatch {
  RmaPairedCopy copies[kPairedBatchCapacity]{};
};
static_assert(sizeof(RmaPairedBatch) <= 4096);

template <bool Get>
__device__ void execute_paired_copy(const RmaPairedCopy& copy, size_t block) {
  auto* remote = get_remote_ptr(copy.buffers, copy.peer, copy.offset);
  const size_t first = block * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(copy.blocks) * blockDim.x;
  if (copy.same_layout) {
    if constexpr (Get) {
      copy_rma_view(remote, copy.local, copy.matching, first, step);
    } else {
      copy_rma_view(copy.local, remote, copy.matching, first, step);
    }
  } else {
    copy_rma_paired_view<Get>(
        copy.local, remote, copy.paired, copy.matching.elements,
        copy.matching.element_bytes, first, step);
  }
}

template <bool Get>
__global__ void lsa_rma_copy_view_kernel(RmaPairedCopy copy) {
  execute_paired_copy<Get>(copy, blockIdx.x);
}

__global__ void lsa_rma_copy_views_kernel(RmaPairedBatch batch) {
  auto block = blockIdx.x;
  size_t index = 0;
  while (block >= batch.copies[index].blocks) {
    block -= batch.copies[index].blocks;
    ++index;
  }
  const auto& copy = batch.copies[index];
  if (copy.get) {
    execute_paired_copy<true>(copy, block);
  } else {
    execute_paired_copy<false>(copy, block);
  }
}

struct PreparedPairedCopy {
  RmaPairedCopy copy;
  c10::intrusive_ptr<SymmetricMemory> memory;
  size_t remote_span = 0;
};

PreparedPairedCopy prepare_rma_copy_view(
    const at::Tensor& local, const at::Tensor& remote, int64_t peer,
    const std::string& group) {
  TORCH_CHECK(local.device() == remote.device(),
              "NCCL RMA copy views must be on the same CUDA device");
  TORCH_CHECK(local.sizes() == remote.sizes(),
              "NCCL RMA copy views must have the same shape");
  TORCH_CHECK(local.scalar_type() == remote.scalar_type(),
              "NCCL RMA copy views must have the same dtype");
  const auto local_layout = make_rma_layout(local);
  const auto remote_layout = make_rma_layout(remote);
  if (local_layout.elements == 0) {
    return {};
  }
  auto memory = c10d::symmetric_memory::rendezvous(remote, group);
  TORCH_CHECK(memory, "NCCL RMA requires a symmetric-memory allocation");
  TORCH_CHECK(peer >= 0 && peer < memory->get_world_size(),
              "NCCL RMA peer must be a valid rank in the group");
  TORCH_CHECK(peer != memory->get_rank() || !local.is_alias_of(remote),
              "NCCL RMA copy views cannot alias for a self transfer");
  const size_t offset = remote.storage_offset() * remote_layout.element_bytes;
  const size_t capacity = memory->get_buffer_size();
  TORCH_CHECK(offset <= capacity && remote_layout.span_bytes <= capacity - offset,
              "NCCL RMA view extends beyond the registered buffer");

  const bool same_layout = local.strides() == remote.strides();
  const auto paired = same_layout ? RmaPairedLayout{} :
      make_rma_paired_layout(local, remote);
  const size_t elements = local_layout.elements;
  const auto blocks = same_layout ? rma_blocks(local_layout) :
      std::clamp<size_t>(
          elements / THREADS_PER_BLOCK + (elements % THREADS_PER_BLOCK != 0),
          1, kMaxRmaBlocks);
  return {{local_layout, paired, static_cast<char*>(local.data_ptr()),
           memory->get_buffer_ptrs_dev(), offset, static_cast<unsigned int>(blocks),
           static_cast<int>(peer), same_layout},
          std::move(memory), remote_layout.span_bytes};
}

template <bool Get>
void launch_rma_copy_view(
    const at::Tensor& local, const at::Tensor& remote, int64_t peer,
    const std::string& group) {
  c10::cuda::CUDAGuard guard(local.device());
  const auto prepared = prepare_rma_copy_view(local, remote, peer, group);
  if (prepared.copy.blocks == 0) {
    return;
  }
  lsa_rma_copy_view_kernel<Get>
      <<<prepared.copy.blocks, THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
          prepared.copy);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct RmaAccess {
  const c10::StorageImpl* storage;
  int rank;
  size_t begin;
  size_t end;
  bool write;
};

void check_rma_accesses(c10::SmallVectorImpl<RmaAccess>& accesses) {
  std::sort(accesses.begin(), accesses.end(), [](const auto& a, const auto& b) {
    if (a.storage != b.storage) {
      return std::less<const c10::StorageImpl*>{}(a.storage, b.storage);
    }
    if (a.rank != b.rank) {
      return a.rank < b.rank;
    }
    return a.begin < b.begin;
  });

  const RmaAccess* previous = nullptr;
  size_t accessed_end = 0;
  size_t written_end = 0;
  for (const auto& access : accesses) {
    if (!previous || access.storage != previous->storage ||
        access.rank != previous->rank) {
      accessed_end = 0;
      written_end = 0;
    }
    TORCH_CHECK(
        access.begin >= (access.write ? accessed_end : written_end),
        "NCCL RMA batch has overlapping read and write spans or overlapping writes");
    accessed_end = std::max(accessed_end, access.end);
    if (access.write) {
      written_end = std::max(written_end, access.end);
    }
    previous = &access;
  }
}

struct PairedLaunch {
  RmaPairedBatch batch;
  unsigned int blocks = 0;
};

struct PreparedPairedBatch {
  std::vector<PairedLaunch> launches;
  std::vector<c10::intrusive_ptr<SymmetricMemory>> memories;
};

PreparedPairedBatch prepare_rma_copy_views(
    at::TensorList locals, at::TensorList remotes, at::IntArrayRef peers,
    const std::string& group, std::optional<bool> uniform_get,
    at::IntArrayRef directions = {}) {
  TORCH_CHECK(!locals.empty() && locals.size() == remotes.size() &&
                  locals.size() == peers.size(),
              "NCCL RMA needs equally sized nonempty local, remote, and peer lists");
  TORCH_CHECK(uniform_get.has_value() || directions.size() == locals.size(),
              "NCCL RMA needs one direction per pair");
  const auto device = locals.front().device();
  c10::cuda::CUDAGuard guard(device);
  c10::SmallVector<PreparedPairedCopy, kPairedBatchCapacity> prepared;
  prepared.reserve(locals.size());
  c10::SmallVector<RmaAccess, 2 * kPairedBatchCapacity> accesses;
  for (const auto i : c10::irange(locals.size())) {
    const auto& local = locals[i];
    const auto& remote = remotes[i];
    TORCH_CHECK(local.device() == device,
                "NCCL RMA local views must be on the same CUDA device");
    const auto direction = uniform_get.has_value() ? int(*uniform_get) : directions[i];
    TORCH_CHECK(direction == 0 || direction == 1,
                "NCCL RMA direction must be 0 (put) or 1 (get)");
    auto entry = prepare_rma_copy_view(local, remote, peers[i], group);
    if (entry.copy.blocks == 0) {
      continue;
    }
    entry.copy.get = direction == 1;
    const auto local_offset =
        local.storage_offset() * entry.copy.matching.element_bytes;
    accesses.push_back({local.storage().unsafeGetStorageImpl(),
                        entry.memory->get_rank(), local_offset,
                        local_offset + entry.copy.matching.span_bytes,
                        entry.copy.get});
    accesses.push_back({remote.storage().unsafeGetStorageImpl(), entry.copy.peer,
                        entry.copy.offset, entry.copy.offset + entry.remote_span,
                        !entry.copy.get});
    prepared.push_back(std::move(entry));
  }
  check_rma_accesses(accesses);
  PreparedPairedBatch result;
  result.memories.reserve(prepared.size());
  for (size_t first = 0; first < prepared.size(); first += kPairedBatchCapacity) {
    PairedLaunch launch;
    const auto count = std::min(kPairedBatchCapacity, prepared.size() - first);
    for (const auto i : c10::irange(count)) {
      auto& entry = prepared[first + i];
      launch.batch.copies[i] = entry.copy;
      launch.blocks += entry.copy.blocks;
      result.memories.push_back(std::move(entry.memory));
    }
    result.launches.push_back(std::move(launch));
  }
  return result;
}

void submit_rma_copy_views(
    at::ArrayRef<PairedLaunch> launches, c10::cuda::CUDAStream stream) {
  for (const auto& launch : launches) {
    lsa_rma_copy_views_kernel
        <<<launch.blocks, THREADS_PER_BLOCK, 0, stream>>>(launch.batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void launch_rma_copy_views(
    at::TensorList locals, at::TensorList remotes, at::IntArrayRef peers,
    const std::string& group, std::optional<bool> uniform_get,
    at::IntArrayRef directions = {}) {
  const auto prepared =
      prepare_rma_copy_views(locals, remotes, peers, group, uniform_get, directions);
  c10::cuda::CUDAGuard guard(locals.front().device());
  submit_rma_copy_views(prepared.launches, at::cuda::getCurrentCUDAStream());
}

// Hold the storage even if the caller drops or rebinds the original Tensor.
// Reallocation of a bound storage invalidates its cached device address.
struct RmaStorageBinding {
  c10::Storage storage;
  const void* base;
  size_t bytes;

  explicit RmaStorageBinding(const at::Tensor& tensor)
      : storage(tensor.storage()), base(storage.data()), bytes(storage.nbytes()) {}

  void check() const {
    TORCH_CHECK(storage.data() == base && storage.nbytes() >= bytes,
                "NCCL exchange plan storage changed after preparation");
  }
};

c10::cuda::CUDAStream rma_plan_stream(at::TensorList locals) {
  TORCH_CHECK(!locals.empty() && locals.front().is_cuda(),
              "NCCL exchange plan requires a nonempty list of CUDA views");
  return c10::cuda::getCurrentCUDAStream(locals.front().get_device());
}

void check_rma_plan_capture(c10::cuda::CUDAStream stream) {
  cudaStreamCaptureStatus status;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
  TORCH_CHECK(status == cudaStreamCaptureStatusNone,
              "NCCL exchange plans do not support CUDA graph capture");
}

// One completion event orders all previous
// submissions on that stream, and the owning storage remains alive until then.
class NcclExchangePlan : public torch::CustomClassHolder {
 public:
  NcclExchangePlan(
      std::vector<at::Tensor> locals, std::vector<at::Tensor> remotes,
      std::vector<int64_t> peers, std::vector<int64_t> directions,
      std::string group)
      : stream_(rma_plan_stream(locals)) {
    c10::cuda::CUDAGuard guard(stream_.device());
    check_rma_plan_capture(stream_);
    prepared_ = prepare_rma_copy_views(
        locals, remotes, peers, group, std::nullopt, directions);
    bindings_.reserve(locals.size() + remotes.size());
    for (const auto i : c10::irange(locals.size())) {
      if (locals[i].numel() != 0) {
        bindings_.emplace_back(locals[i]);
        bindings_.emplace_back(remotes[i]);
      }
    }
  }

  ~NcclExchangePlan() override {
    try {
      wait_locked();
    } catch (const c10::Error& error) {
      TORCH_WARN("Failed to drain NCCL exchange plan: ", error.what());
    }
  }

  void run() {
    c10::cuda::CUDAGuard guard(stream_.device());
    const auto current = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(current == stream_,
                "NCCL exchange plan must run on its preparation stream");
    run_on_stream(current);
  }

  void run_on_current_stream() {
    c10::cuda::CUDAGuard guard(stream_.device());
    run_on_stream(c10::cuda::getCurrentCUDAStream());
  }

  void wait() {
    std::lock_guard<std::mutex> lock(mutex_);
    wait_locked();
  }

  int64_t launch_count() const {
    return prepared_.launches.size();
  }

 private:
  void wait_locked() {
    if (!pending_stream_) {
      return;
    }
    if (event_recorded_) {
      done_.synchronize();
    } else {
      c10::cuda::CUDAGuard guard(stream_.device());
      C10_CUDA_CHECK(cudaStreamSynchronize(*pending_stream_));
    }
    pending_stream_.reset();
  }

  void run_on_stream(c10::cuda::CUDAStream current) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_rma_plan_capture(current);
    for (const auto& binding : bindings_) {
      binding.check();
    }
    if (prepared_.launches.empty()) {
      return;
    }

    if (pending_stream_) {
      if (!event_recorded_) {
        // A previous event-record failure left only the stream as a fence.
        wait_locked();
      } else if (*pending_stream_ != current) {
        // StreamWaitEvent captures the event's latest record at enqueue time.
        // Re-recording after this submission does not change that dependency.
        done_.block(current);
      }
    }

    pending_stream_ = current;
    event_recorded_ = false;
    try {
      submit_rma_copy_views(prepared_.launches, current);
      done_.record(current);
      event_recorded_ = true;
    } catch (...) {
      // Earlier groups may have launched before the failure. Preserve the
      // pending stream if draining it fails, so resources stay bound.
      const auto drain = cudaStreamSynchronize(current);
      if (drain == cudaSuccess) {
        pending_stream_.reset();
      } else {
        C10_CUDA_CHECK_WARN(drain);
      }
      throw;
    }
  }

  c10::cuda::CUDAStream stream_;
  PreparedPairedBatch prepared_;
  std::vector<RmaStorageBinding> bindings_;
  c10::cuda::CUDAEvent done_;
  std::mutex mutex_;
  std::optional<c10::cuda::CUDAStream> pending_stream_;
  bool event_recorded_ = false;
};

static auto nccl_exchange_plan_class =
    torch::class_<NcclExchangePlan>("c10d", "NcclExchangePlan")
        .def(torch::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                         std::vector<int64_t>, std::vector<int64_t>,
                         std::string>())
        .def("run", &NcclExchangePlan::run)
        .def("run_on_current_stream", &NcclExchangePlan::run_on_current_stream)
        .def("wait", &NcclExchangePlan::wait)
        .def("launch_count", &NcclExchangePlan::launch_count);

template <bool Get, bool Signal>
void launch_rma_view(
    at::Tensor& tensor, int64_t peer, const std::string& group, uint64_t signal = 0) {
  const RmaLayout layout = make_rma_layout(tensor);
  if constexpr (!Signal) {
    if (layout.elements == 0) {
      return;
    }
  }

  c10::cuda::CUDAGuard guard(tensor.device());
  auto memory = c10d::symmetric_memory::rendezvous(tensor, group);
  TORCH_CHECK(memory, "NCCL RMA requires a symmetric-memory allocation");
  TORCH_CHECK(peer >= 0 && peer < memory->get_world_size(),
              "NCCL RMA peer must be a valid rank in the group");
  size_t offset = 0;
  if (layout.elements != 0) {
    offset = tensor.storage_offset() * layout.element_bytes;
    const size_t buffer_bytes = memory->get_buffer_size();
    TORCH_CHECK(offset <= buffer_bytes && layout.span_bytes <= buffer_bytes - offset,
                "NCCL RMA view extends beyond the registered buffer");
  }

  // Use bounded grid-stride traversal for large tensors and launch one block
  // for an empty signaled put so it still publishes the signal.
  const auto blocks = rma_blocks(layout);
  const auto launch = [&](unsigned int* counter, void** pads) {
    lsa_rma_kernel<Get, Signal>
        <<<blocks, THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
            layout.elements == 0 ? nullptr : memory->get_buffer_ptrs_dev(),
            pads, peer, offset,
            layout.elements == 0 ? nullptr : static_cast<char*>(tensor.data_ptr()),
            layout, counter, signal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if constexpr (Signal) {
    GroupStreamGuard stream_guard(memory->get_group_name());
    auto counter = at::zeros({1}, tensor.options().dtype(at::kInt));
    launch(reinterpret_cast<unsigned int*>(counter.data_ptr<int>()),
           memory->get_signal_pad_ptrs_dev());
  } else {
    launch(nullptr, nullptr);
  }
}

} // namespace

__global__ void nccl_wait_for_signal_kernel(
    void**  signal_pad,
    int  cur_rank,
    uint64_t  target_signal_value
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        volatile unsigned long long* sig_ptr =
            reinterpret_cast<volatile unsigned long long*>(signal_pad[cur_rank]);

        while (true) {
            unsigned long long val = *sig_ptr;
            if (val >= static_cast<unsigned long long>(target_signal_value)) break;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(64);
#endif
        }
    }
}

// "0" is WORLD's name under the default init_process_group.
static std::string group_or_default(
    const std::optional<std::string>& group_name) {
  return group_name.value_or("0");
}
#endif

void nccl_put(
    at::Tensor& tensor,
    const int64_t peer,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_view<false, false>(tensor, peer, group_or_default(group_name));
#else
  TORCH_CHECK(false, "NCCL symmetric memory is not supported. Requires NCCL >= 2.28.9");
#endif
}

void nccl_wait_for_signal(
    at::Tensor& sigpad,
    int64_t signal,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  c10::cuda::CUDAGuard guard(sigpad.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto group = group_or_default(group_name);
  auto symm_mem = c10d::symmetric_memory::rendezvous(sigpad, group);
  GroupStreamGuard stream_guard(symm_mem->get_group_name());

  // Always use device-side kernel because this function waits for a SPECIFIC signal value.
  // ncclWaitSignal only synchronizes on a channel without checking values, so it's not
  // suitable for this API which expects to wait for signal pad to reach a specific value.
  int cur_rank = symm_mem->get_rank();
  nccl_wait_for_signal_kernel<<<1, THREADS_PER_BLOCK, 0, stream>>>(
    symm_mem->get_signal_pad_ptrs_dev(),
    cur_rank,
    signal);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "NCCL symmetric memory is not supported. Requires NCCL >= 2.28.9");
#endif
}

void nccl_put_with_signal(
    at::Tensor& tensor,
    int64_t signal,
    int64_t peer,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_view<false, true>(tensor, peer, group_or_default(group_name), signal);
#else
  TORCH_CHECK(false, "NCCL symmetric memory is not supported. Requires NCCL >= 2.28.9");
#endif
}

#ifdef NCCL_HAS_SYMMEM_SUPPORT
__global__ void lsa_get_kernel(
    void**  buffer,  // buffers_dev_
    int  peer,
    size_t  src_byte_offset, // byte offset inside that peer's buffer
    void*  dst,
    size_t  nbytes
) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = blockDim.x * gridDim.x;

    // remote src pointer
    auto src = get_remote_ptr(buffer, peer, src_byte_offset);
    char* dst_bytes = reinterpret_cast<char*>(dst);
    copy_bytes_vec16(src, dst_bytes, nbytes, tid, stride);
}
#endif

void nccl_get(
    at::Tensor& tensor,
    const int64_t peer,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_view<true, false>(tensor, peer, group_or_default(group_name));
#else
  TORCH_CHECK(false, "NCCL symmetric memory is not supported. Requires NCCL >= 2.28.9");
#endif
}

void nccl_put_batch(
    at::TensorList tensors,
    at::IntArrayRef peers,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_batch<false>(tensors, peers, group_or_default(group_name));
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_get_batch(
    at::TensorList tensors,
    at::IntArrayRef peers,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_batch<true>(tensors, peers, group_or_default(group_name));
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_put_view(
    const at::Tensor& local, at::Tensor& remote, int64_t peer,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_copy_view<false>(local, remote, peer, group_or_default(group_name));
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_get_view(
    at::Tensor& local, const at::Tensor& remote, int64_t peer,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_copy_view<true>(local, remote, peer, group_or_default(group_name));
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_put_views(
    at::TensorList locals, at::TensorList remotes, at::IntArrayRef peers,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_copy_views(locals, remotes, peers, group_or_default(group_name), false);
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_get_views(
    at::TensorList locals, at::TensorList remotes, at::IntArrayRef peers,
    const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_copy_views(locals, remotes, peers, group_or_default(group_name), true);
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_exchange_views(
    at::TensorList locals, at::TensorList remotes, at::IntArrayRef peers,
    at::IntArrayRef directions, const std::optional<std::string>& group_name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  launch_rma_copy_views(
      locals, remotes, peers, group_or_default(group_name), std::nullopt,
      directions);
#else
  TORCH_CHECK(false, "NCCL symmetric memory requires NCCL >= 2.28.9");
#endif
}

void nccl_get_out(
    at::Tensor& dst,
    const c10::intrusive_ptr<SymmetricMemory>& hdl,
    int64_t offset,
    int64_t size,
    int64_t peer) {
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
  TORCH_CHECK(dst.is_cuda(), "symm_mem.get: expected a CUDA tensor");
  TORCH_CHECK(
      dst.device() == hdl->get_device(),
      "symm_mem.get: dst must be on the same device as hdl");
  TORCH_CHECK(
      dst.is_contiguous(),
      "symm_mem.get: dst must be backed by contiguous memory");
  TORCH_CHECK(offset >= 0, "symm_mem.get: offset must be non-negative");
  TORCH_CHECK(size >= 0, "symm_mem.get: size must be non-negative");
  TORCH_CHECK(
      dst.numel() >= size,
      "symm_mem.get: dst must contain at least `size` elements");
  TORCH_CHECK(
      peer >= 0 && peer < hdl->get_world_size(), "symm_mem.get: invalid peer");
  auto element_size = static_cast<size_t>(dst.element_size());
  auto buffer_offset = hdl->get_offset();
  TORCH_CHECK(
      buffer_offset % element_size == 0,
      "symm_mem.get: handle offset is not element-aligned");
  auto buffer_size = hdl->get_buffer_size();
  TORCH_CHECK(
      buffer_offset <= buffer_size,
      "symm_mem.get: handle offset exceeds symmetric allocation");
  auto available_bytes = buffer_size - buffer_offset;
  TORCH_CHECK(
      static_cast<size_t>(offset) <= available_bytes / element_size &&
          static_cast<size_t>(size) <=
              (available_bytes - static_cast<size_t>(offset) * element_size) /
                  element_size,
      "symm_mem.get: requested range exceeds symmetric allocation");
  auto nbytes = static_cast<size_t>(size) * element_size;
  if (nbytes == 0) {
    return;
  }

  c10::cuda::CUDAGuard guard(dst.device());
  int threads = THREADS_PER_BLOCK;
  int blocks = (nbytes + threads - 1) / threads;
  size_t src_byte_offset =
      buffer_offset + static_cast<size_t>(offset) * element_size;

  lsa_get_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      hdl->get_buffer_ptrs_dev(),
      peer,
      src_byte_offset,
      dst.mutable_data_ptr(),
      nbytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(
      false,
      "NCCL symmetric memory get is not supported. Requires NCCL >= 2.28.0");
#endif
}

bool is_nccl_symmem_available() {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
    return true;
#else
    return false;
#endif
}

void nccl_put_signal(at::Tensor& tensor, const c10::intrusive_ptr<SymmetricMemory>& hdl, int64_t peer) {
#ifdef NCCL_HAS_ONE_SIDED_API
  // Check input arguments
  TORCH_CHECK(tensor.is_contiguous(),
      "nccl_put_signal op currently supports contiguous tensors only");
  TORCH_CHECK(peer < hdl->get_world_size(), "peer must be smaller than world size");

  // Context setup
  auto device = tensor.device();
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();

  // Get window etc
  auto nccl_hdl = dynamic_cast<NCCLSymmetricMemory*>(hdl.get());
  TORCH_CHECK(nccl_hdl != nullptr, "nccl_put_signal requires an NCCL handle");
  auto window = nccl_hdl->get_window();
  TORCH_CHECK(window != nullptr, "window is nullptr");
  auto offset = nccl_hdl->get_window_offset();
  auto byte_size = tensor.numel() * tensor.element_size();

  // Get the NCCL communicator
  auto& manager = NCCLDevCommManager::get(device);
  ncclComm_t comm = manager.get_comm(nccl_hdl->get_group_name());

  // Issue the NCCL API
  C10D_NCCL_CHECK(
      ncclPutSignal(
          tensor.data_ptr(), byte_size, ncclChar,
          peer, window, offset,
          /*sigIdx=*/0, /*ctx=*/0, /*flags=*/0, // Need to be 0 for now
          comm, stream),
      c10::str("ncclPutSignal failed"));
#else
  TORCH_CHECK(false, "NCCL one-sided API is not supported. Requires NCCL >= 2.29.0");
#endif // NCCL_HAS_ONE_SIDED_API
}

void nccl_wait_signal(const c10::intrusive_ptr<SymmetricMemory>& hdl, int64_t peer) {
#ifdef NCCL_HAS_ONE_SIDED_API
  // Check input arguments
  TORCH_CHECK(peer < hdl->get_world_size(), "peer must be smaller than world size");

  // Context setup
  auto device = hdl->get_device();
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();

  // Get the NCCL handle
  auto nccl_hdl = dynamic_cast<NCCLSymmetricMemory*>(hdl.get());
  TORCH_CHECK(nccl_hdl != nullptr, "nccl_wait_signal requires an NCCL handle");
  // Get the NCCL communicator
  auto& manager = NCCLDevCommManager::get(device);
  ncclComm_t comm = manager.get_comm(nccl_hdl->get_group_name());

  ncclWaitSignalDesc_t signalDesc;
  signalDesc.opCnt = 1;
  signalDesc.peer = peer;
  signalDesc.sigIdx = 0; // Need to be 0 for now
  signalDesc.ctx = 0; // Need to be 0 for now

  C10D_NCCL_CHECK(
      ncclWaitSignal(1, &signalDesc, comm, stream),
      c10::str("ncclWaitSignal failed"));
#else
  TORCH_CHECK(false, "NCCL one-sided API is not supported. Requires NCCL >= 2.29.0");
#endif // NCCL_HAS_ONE_SIDED_API
}

} // namespace c10d::nccl_extension


namespace {
// Boxed functions for the APIs that use custom class `SymmetricMemory`.
// Why do we need boxed functions?
// Problem:
// `SymmetricMemory` is a custom class that needs to be TorchBind'ed first
// before it can be supported by the dispatcher. Since both TorchBind
// registration and m.impl registration happen in static initialization, we can
// hit static initialization order fiasco since C++ provides no ordering
// guarantees for static initializers across translation units.
// Solution:
// Use boxed kernels that operate on the IValue stack directly. The
// makeFromBoxedFunction path never calls inferFunctionSchemaFromFunctor at all:
// For details, see https://github.com/pytorch/pytorch/pull/174034.

void nccl_put_signal_boxed(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet ks,
    c10::Stack* stack) {
  auto peer = torch::jit::pop(*stack).toInt();
  auto hdl = torch::jit::pop(*stack).toCustomClass<
      c10d::symmetric_memory::SymmetricMemory>();
  auto tensor = torch::jit::pop(*stack).toTensor();
  c10d::nccl_extension::nccl_put_signal(tensor, hdl, peer);
}

void nccl_wait_signal_boxed(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet ks,
    c10::Stack* stack) {
  auto peer = torch::jit::pop(*stack).toInt();
  auto hdl = torch::jit::pop(*stack).toCustomClass<
      c10d::symmetric_memory::SymmetricMemory>();
  c10d::nccl_extension::nccl_wait_signal(hdl, peer);
}

void nccl_get_out_boxed(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet ks,
    c10::Stack* stack) {
  auto peer = torch::jit::pop(*stack).toInt();
  auto size = torch::jit::pop(*stack).toInt();
  auto offset = torch::jit::pop(*stack).toInt();
  auto hdl = torch::jit::pop(*stack).toCustomClass<
      c10d::symmetric_memory::SymmetricMemory>();
  auto dst = torch::jit::pop(*stack).toTensor();
  c10d::nccl_extension::nccl_get_out(dst, hdl, offset, size, peer);
}
} // namespace

TORCH_LIBRARY_IMPL(symm_mem, CUDA, m) {
  m.impl("nccl_put", c10d::nccl_extension::nccl_put);
  m.impl("nccl_get", c10d::nccl_extension::nccl_get);
  m.impl("nccl_put_batch", c10d::nccl_extension::nccl_put_batch);
  m.impl("nccl_get_batch", c10d::nccl_extension::nccl_get_batch);
  m.impl("nccl_put_view", c10d::nccl_extension::nccl_put_view);
  m.impl("nccl_get_view", c10d::nccl_extension::nccl_get_view);
  m.impl("nccl_put_views", c10d::nccl_extension::nccl_put_views);
  m.impl("nccl_get_views", c10d::nccl_extension::nccl_get_views);
  m.impl("nccl_exchange_views", c10d::nccl_extension::nccl_exchange_views);
  // APIs that accept a signal pad from user
  // TODO: rename with more descriptive name
  m.impl("nccl_wait_for_signal", c10d::nccl_extension::nccl_wait_for_signal);
  m.impl("nccl_put_with_signal", c10d::nccl_extension::nccl_put_with_signal);
  // APIs that accept a handle
  m.impl("nccl_put_signal",
      torch::CppFunction::makeFromBoxedFunction<&nccl_put_signal_boxed>());
  m.impl("nccl_get_out",
      torch::CppFunction::makeFromBoxedFunction<&nccl_get_out_boxed>());
  m.impl("nccl_reduce_scatter_offset", c10d::nccl_extension::nccl_reduce_scatter_offset);
  m.impl("nccl_all_to_all_nd", c10d::nccl_extension::nccl_all_to_all_nd);
}

// Use CompositeExplicitAutograd as key since ops do not accept tensor as input
TORCH_LIBRARY_IMPL(symm_mem, CompositeExplicitAutograd, m) {
  // API that uses internal signal mechanism and accepts handle
  m.impl("nccl_wait_signal",
      torch::CppFunction::makeFromBoxedFunction<&nccl_wait_signal_boxed>());
}
