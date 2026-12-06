#pragma once

#include <ATen/ATen.h>
#include <c10/util/intrusive_ptr.h>
#include <c10/util/irange.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryTypes.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/StoreExchange.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace c10d {
namespace symmetric_memory {

// Synchronize before cleanup, or skip it during shutdown or device failure.
bool should_skip_cuda_cleanup(int device_idx);

bool device_has_multicast_support(int device_idx);

bool allow_overlapping_devices();

// Query environment variable to get the backend used for CUDA Symmetric Memory.
std::string getSymmMemBackendCUDA();

// All-gather a fixed-size byte payload through the given ProcessGroup.
// Uses ProcessGroup::all_gather_single (NCCL allgather for a NCCL-backed PG).
// The payload is staged through a uint8 tensor on `device_idx`. Returns a
// contiguous CPU tensor of world_size * nbytes uint8 elements.
at::Tensor pg_all_gather_bytes(
    const c10::intrusive_ptr<c10d::ProcessGroup>& pg,
    const void* data,
    size_t nbytes,
    int device_idx);

// Broadcast a fixed-size byte payload from rank `root` through the given
// ProcessGroup. Same staging scheme as `pg_all_gather_bytes`. Returns a
// contiguous CPU tensor of `nbytes` uint8 elements.
at::Tensor pg_broadcast_bytes(
    const c10::intrusive_ptr<c10d::ProcessGroup>& pg,
    const void* data,
    size_t nbytes,
    int device_idx,
    int root);

// Blocking barrier over the given ProcessGroup, pinned to `device_idx` so the
// backend does not have to guess which device to barrier on.
bool pg_all_true(
    const c10::intrusive_ptr<c10d::ProcessGroup>& pg,
    int device_idx,
    bool value);

void pg_barrier(
    const c10::intrusive_ptr<c10d::ProcessGroup>& pg,
    int device_idx);

// Templated wrapper around `pg_all_gather_bytes` matching the shape of
// `StoreExchange::all_gather` so rendezvous code can swap transports without
// caring about serialization.
template <typename T>
std::vector<T> pg_all_gather(
    const c10::intrusive_ptr<c10d::ProcessGroup>& pg,
    int device_idx,
    const T& val) {
  static_assert(
      std::is_trivially_copyable_v<T>,
      "pg_all_gather requires a trivially copyable type");
  at::Tensor flat = pg_all_gather_bytes(pg, &val, sizeof(T), device_idx);
  const auto world_size = pg->getSize();
  const size_t expected = static_cast<size_t>(world_size) * sizeof(T);
  TORCH_CHECK(
      static_cast<size_t>(flat.numel()) == expected,
      "pg_all_gather: expected ",
      expected,
      " bytes but got ",
      flat.numel());
  std::vector<T> out(world_size);
  std::memcpy(out.data(), flat.data_ptr(), expected);
  return out;
}

// Templated wrapper around `pg_broadcast_bytes`. On non-source ranks `val` is
// ignored and only used to size the payload.
template <typename T>
T pg_broadcast(
    const c10::intrusive_ptr<c10d::ProcessGroup>& pg,
    int device_idx,
    int root,
    const T& val) {
  static_assert(
      std::is_trivially_copyable_v<T>,
      "pg_broadcast requires a trivially copyable type");
  at::Tensor flat = pg_broadcast_bytes(pg, &val, sizeof(T), device_idx, root);
  TORCH_CHECK(
      static_cast<size_t>(flat.numel()) == sizeof(T),
      "pg_broadcast: expected ",
      sizeof(T),
      " bytes but got ",
      flat.numel());
  T out{};
  std::memcpy(&out, flat.data_ptr(), sizeof(T));
  return out;
}

class IpcChannel {
 public:
  IpcChannel();
  ~IpcChannel();

  void send_fd(int dst_pid, int fd);
  int recv_fd();

  std::vector<int> all_gather_fds(
      int rank,
      const std::vector<int>& pids,
      int fd);

  int broadcast_fds(
      int rank,
      int src_rank,
      const std::vector<int>& pids,
      int fd);

 private:
  static std::string get_socket_name(int pid);

  std::string socket_name_;
  int socket_;
};

// A set of store-based exchange methods with a preset prefix typically type of
// the SymmetricMemory.  Most used as static instances at respective
// SymmetricMemory implementation files.
//
// Returns a pointer of virtual address that is mapped to the physical memory
// held by the handle.
void map_block(
    void** ptr,
    c10d::symmetric_memory::HandleType handle,
    size_t size,
    int device_idx);

} // namespace symmetric_memory
} // namespace c10d
