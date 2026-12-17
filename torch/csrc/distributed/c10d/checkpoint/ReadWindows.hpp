#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace c10d::checkpoint {

// An exclusive end index for each window. Keep request order, including when
// ranges overlap. A singleton can use the reader's original streaming path.
inline std::vector<size_t> checkpointReadWindows(
    const std::vector<std::pair<int64_t, int64_t>>& ranges,
    int64_t maxBytes) {
  std::vector<size_t> ends;
  size_t begin = 0;
  while (begin < ranges.size()) {
    const auto [offset, length] = ranges[begin];
    size_t next = begin + 1;
    if (offset >= 0 && length > 0 && length <= maxBytes &&
        length <= std::numeric_limits<int64_t>::max() - offset) {
      int64_t end = offset + length;
      for (; next < ranges.size(); ++next) {
        const auto [partOffset, partLength] = ranges[next];
        if (partOffset < offset || partOffset > end || partLength <= 0 ||
            partLength > maxBytes - (partOffset - offset) ||
            partLength > std::numeric_limits<int64_t>::max() - partOffset) {
          break;
        }
        end = std::max(end, partOffset + partLength);
      }
    }
    ends.push_back(next);
    begin = next;
  }
  return ends;
}

} // namespace c10d::checkpoint
