#pragma once

#include <c10/util/Exception.h>
#include <c10/util/intrusive_ptr.h>
#include <c10/util/irange.h>
#include <torch/csrc/distributed/c10d/Store.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace c10d::symmetric_memory {

// The ranks of a group must issue exchanges one at a time and in the same
// order. The mutex makes the counter increment atomic; it does not make
// concurrent rendezvous safe.
class StoreExchange {
 public:
  StoreExchange(std::string store_prefix)
      : store_prefix_(std::move(store_prefix)) {}

  // Put template function in header file so that compiler can easily access it.
  template <typename T>
  std::vector<T> all_gather(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int world_size,
      T val) {
    static_assert(std::is_trivially_copyable_v<T>);

    TORCH_CHECK(rank >= 0 && rank < world_size, "Invalid Store gather rank");
    if (world_size == 1) {
      return {val};
    }
    const auto key = store_prefix_ + '/' + std::to_string(next_seq_id(store));
    std::vector<std::string> peer_keys;
    peer_keys.reserve(world_size);
    for (const auto r : c10::irange(world_size)) {
      peer_keys.push_back(key + '/' + std::to_string(r));
    }

    {
      std::vector<uint8_t> payload(
          reinterpret_cast<uint8_t*>(&val),
          reinterpret_cast<uint8_t*>(&val) + sizeof(T));
      store->set(peer_keys[rank], payload);
    }

    auto payloads = store->multiGet(peer_keys);

    std::vector<T> peer_vals;
    peer_vals.reserve(world_size);
    for (const auto r : c10::irange(world_size)) {
      TORCH_CHECK(payloads[r].size() == sizeof(T));
      T peer_val{};
      std::memcpy(&peer_val, payloads[r].data(), sizeof(T));
      peer_vals.push_back(peer_val);
    }
    acknowledge(store, key, world_size, peer_keys);
    return peer_vals;
  }

  template <typename T>
  T broadcast(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int world_size,
      int root,
      T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    TORCH_CHECK(
        rank >= 0 && rank < world_size && root >= 0 && root < world_size,
        "Invalid Store broadcast rank");
    if (world_size == 1) {
      return value;
    }
    const auto key = collective_key(store, "broadcast");
    const auto payload_key = key + "/payload";
    if (rank == root) {
      const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
      store->set(payload_key, std::vector<uint8_t>(bytes, bytes + sizeof(T)));
    } else {
      const auto payload = store->get(payload_key);
      TORCH_CHECK(payload.size() == sizeof(T), "Invalid Store broadcast payload");
      std::memcpy(&value, payload.data(), sizeof(T));
    }
    acknowledge(store, key, world_size, std::array{payload_key});
    return value;
  }

  bool all_true(
      const c10::intrusive_ptr<c10d::Store>& store,
      int world_size,
      bool value) {
    TORCH_CHECK(world_size > 0, "Invalid Store agreement size");
    if (world_size == 1) {
      return value;
    }
    const auto key = collective_key(store, "all_true");
    const auto votes_key = key + "/votes";
    const auto result_key = key + "/result";
    // The low part counts all votes. The high part counts failed votes.
    // The stride exceeds the maximum number of votes, so the low part
    // cannot carry into the high part. An int-sized group fits in int64_t.
    const auto stride = static_cast<int64_t>(world_size) + 1;
    const auto votes = store->add(votes_key, value ? 1 : 1 + stride);
    std::vector<uint8_t> result;
    if (votes % stride == world_size) {
      result.push_back(static_cast<uint8_t>(votes == world_size));
      store->set(result_key, result);
    } else {
      result = store->get(result_key);
    }
    TORCH_CHECK(
        result.size() == 1 && result.front() <= 1,
        "Invalid Store agreement result");
    acknowledge(store, key, world_size, std::array{votes_key, result_key});
    return result.front() != 0;
  }

  void barrier(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int world_size) {
    (void)rank;
    std::ostringstream oss;
    oss << store_prefix_ << '/' << next_seq_id(store);
    store->barrier(std::move(oss).str(), world_size);
  }

 private:
  std::string collective_key(
      const c10::intrusive_ptr<c10d::Store>& store,
      const char* operation) {
    return store_prefix_ + '/' + std::to_string(next_seq_id(store)) + '/' +
        operation;
  }

  // Each participant has read its result before acknowledging. The last
  // reader can reclaim the round without making other ranks wait.
  static void acknowledge(
      const c10::intrusive_ptr<c10d::Store>& store,
      const std::string& key,
      int world_size,
      std::span<const std::string> payload_keys) {
    const auto readers_key = key + "/readers";
    if (store->add(readers_key, 1) == world_size) {
      for (const auto& payload_key : payload_keys) {
        store->deleteKey(payload_key);
      }
      store->deleteKey(readers_key);
    }
  }

  // One counter per group: the sequence number is part of the key every rank
  // computes, so a process-global counter desyncs ranks that sit out a
  // rendezvous (pytorch/pytorch#196082).
  //
  // Keyed by the group's store, not its name: destroy_process_group() resets
  // the name counter so names are reused, while new_group() builds a fresh
  // PrefixStore per group. The weak reference keeps the address allocated
  // while the entry lives, so a live store can never reuse it.
  size_t next_seq_id(const c10::intrusive_ptr<c10d::Store>& store) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto key = reinterpret_cast<std::uintptr_t>(store.get());
    auto it = seq_ids_.find(key);
    if (it == seq_ids_.end()) {
      // Prune on a miss only: the map grows just when a new group appears,
      // so the scan tracks group creation, not rendezvous frequency.
      std::erase_if(
          seq_ids_, [](const auto& kv) { return kv.second.ref.expired(); });
      it = seq_ids_
               .emplace(
                   key, Entry{c10::weak_intrusive_ptr<c10d::Store>(store), 0})
               .first;
    }
    return it->second.seq_id++;
  }

  struct Entry {
    c10::weak_intrusive_ptr<c10d::Store> ref;
    size_t seq_id;
  };

  const std::string store_prefix_;
  std::mutex mutex_;
  // The key is the store's address as an integer: an identity token, never
  // dereferenced. Entry::ref pins the allocation so it cannot be reissued.
  std::unordered_map<std::uintptr_t, Entry> seq_ids_;
};

} // namespace c10d::symmetric_memory
