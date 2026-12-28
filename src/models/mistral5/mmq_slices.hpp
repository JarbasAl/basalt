// src/models/mistral5/mmq_slices.hpp - how a layer's (row, expert) pairs are cut into runs whose hidden rows fit one buffer (no GPU
// types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

/// The experts [e0, e1) of a run: their pairs [first, first + rows) in the sorted order, at most `most` of them one expert's.
struct MmqSlice {
    int e0 = 0, e1 = 0;
    int64_t first = 0, rows = 0, most = 0;
};

/// The runs of whole experts, in order, that cover every pair: `bounds` [experts + 1] are the sorted pairs' bounds by expert, `cap` the
/// pairs a run may hold. Runs without a pair are left out. A run holds more than `cap` only when one expert alone does.
inline std::vector<MmqSlice> mmq_slices(const int32_t* bounds, int experts, int64_t cap) {
    std::vector<MmqSlice> out;
    for (int e0 = 0; e0 < experts;) {
        int e1 = e0 + 1;
        while (e1 < experts && (int64_t) bounds[e1 + 1] - bounds[e0] <= cap) ++e1;
        MmqSlice s{e0, e1, bounds[e0], (int64_t) bounds[e1] - bounds[e0], 0};
        for (int e = e0; e < e1; ++e) s.most = std::max<int64_t>(s.most, (int64_t) bounds[e + 1] - bounds[e]);
        if (s.rows > 0) out.push_back(s);
        e0 = e1;
    }
    return out;
}

}  // namespace basalt::models::mistral5
