// src/models/mistral5/mmq_slices_test.cpp - the runs a layer's sorted pairs are cut into (mmq_slices.hpp).
#include "models/mistral5/mmq_slices.hpp"

#include <cstdio>
#include <vector>

using basalt::models::mistral5::mmq_slices;
using basalt::models::mistral5::MmqSlice;

namespace {
int failures = 0;

void expect(const char* what, const std::vector<int32_t>& bounds, int64_t cap, const std::vector<MmqSlice>& want) {
    const std::vector<MmqSlice> got = mmq_slices(bounds.data(), (int) bounds.size() - 1, cap);
    bool same = got.size() == want.size();
    for (size_t i = 0; same && i < got.size(); ++i)
        same = got[i].e0 == want[i].e0 && got[i].e1 == want[i].e1 && got[i].first == want[i].first && got[i].rows == want[i].rows &&
               got[i].most == want[i].most;
    if (same) return;
    ++failures;
    std::printf("%s: got", what);
    for (const MmqSlice& s : got) std::printf(" [%d,%d) %lld+%lld most %lld", s.e0, s.e1, (long long) s.first, (long long) s.rows, (long long) s.most);
    std::printf("\n");
}
}  // namespace

int main() {
    expect("all in one run", {0, 3, 5, 9}, 9, {{0, 3, 0, 9, 4}});
    expect("cut at the cap", {0, 3, 5, 9}, 8, {{0, 2, 0, 5, 3}, {2, 3, 5, 4, 4}});
    expect("experts without pairs", {0, 0, 4, 4, 4, 8}, 4, {{0, 4, 0, 4, 4}, {4, 5, 4, 4, 4}});
    expect("no pairs", {0, 0, 0}, 4, {});
    expect("an expert past the cap runs alone", {0, 1, 7, 8}, 4, {{0, 1, 0, 1, 1}, {1, 2, 1, 6, 6}, {2, 3, 7, 1, 1}});
    if (failures) return 1;
    std::printf("mmq_slices: ok\n");
    return 0;
}
