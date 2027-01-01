// tests/models/glm5next/forward_tail.hpp - forward_test.cpp's checks of the indexer's tail, the shared experts'
// clamp and the session's bounds.
// Included inside its anonymous namespace, after make_pack, check and decode_rows.
#pragma once

void tail_and_clamp_checks(const std::vector<int32_t>& one) {
    // --- the indexer past its first unpicked pool, against llama.cpp. Pools of 4 and 2 picks: from the third pool on, a
    // token that completes a pool the indexer does not pick attends none of that pool's cells. The reference is
    // llama.cpp's CPU logits (3 tokens of vocab) at the positions that complete a pool, on the GGUF of this pack with a
    // tokenizer added and its Q8_0 experts stored as F32.
    {
        const std::vector<int32_t> ids = {1, 1, 2, 2, 0, 0, 2, 2, 0, 0, 2, 1, 0, 2, 0, 1, 1, 1, 0, 0,
                                          2, 2, 2, 1, 2, 0, 1, 2, 0, 0, 0, 1, 2, 0, 1, 1, 2, 0, 1, 0};
        static const float kRef[10][3] = {
            {15.780008f, -2.745418f, 7.634351f},    {4.929864f, 3.699451f, -0.495885f},
            {19.165428f, -5.788546f, -11.638168f},  {22.102779f, -8.597181f, -6.897363f},
            {-9.894377f, -7.355332f, 0.243253f},    {19.215807f, -7.331114f, -9.413273f},
            {-2.727573f, -4.648151f, -6.167906f},   {6.237006f, -8.563743f, -8.160061f},
            {20.812206f, -7.382297f, -8.814764f},   {-10.437540f, -7.629524f, 0.291890f}};
        const std::string pooled = make_pack("/tmp/glm5next_pool4.basalt", "--kpool 4 --top-k 8 --n-ff-shexp 256 --q8-experts");
        if (!pooled.empty()) {
            const std::vector<float> rows = decode_rows(pooled, ids);
            check(rows.size() == ids.size() * 3, "the pool-4 pack runs 40 tokens");
            if (rows.size() == ids.size() * 3) {
                float worst = 0.f;
                for (int p = 0; p < 10; ++p)
                    for (int v = 0; v < 3; ++v)
                        worst = std::max(worst, std::fabs(rows[(size_t) (4 * p + 3) * 3 + v] - kRef[p][v]));
                std::printf("  pool-4 pack against llama.cpp: max |dlogit| %.4f\n", worst);
                check(worst < 0.05f, "a token that completes an unpicked pool attends none of it, as in llama.cpp");
            }
        }
    }

    // --- a pack that states no swiglu_clamp_shexp takes swiglu_clamp_exp for it, as llama.cpp does
    {
        const std::string none = make_pack("/tmp/glm5next_no_shexp.basalt", "--clamp-exp 0.3 --dense-clamp-exp 0.3 --no-clamp-shexp");
        const std::string same = make_pack("/tmp/glm5next_shexp_low.basalt", "--clamp-exp 0.3 --dense-clamp-exp 0.3 --clamp-shexp 0.3");
        const std::string high = make_pack("/tmp/glm5next_shexp_high.basalt", "--clamp-exp 0.3 --dense-clamp-exp 0.3 --clamp-shexp 8");
        if (!none.empty() && !same.empty() && !high.empty()) {
            const std::vector<float> a = decode_rows(none, one), b = decode_rows(same, one), c = decode_rows(high, one);
            check(!a.empty() && a.size() == b.size() && a.size() == c.size(), "the three clamp packs run");
            check(a == b, "no swiglu_clamp_shexp is swiglu_clamp_exp");
            check(a != c, "the shared experts' clamp is reached, so the line above says something");
        }
    }
}

// a window past the cache is refused, and an empty one is refused
void bounds_checks(basalt::models::glm5next::GlmSession& sess, const std::vector<int32_t>& one, int vocab) {
    basalt::model::DecodeRequest dr;
    dr.tokens = one.data();
    dr.n_tokens = 1;
    dr.pos = (int64_t) sess.context();
    check(!sess.decode_window(dr).ok(), "a window past the cache is refused");
    dr.pos = 0;
    dr.n_tokens = 0;
    check(!sess.decode_window(dr).ok(), "an empty window is refused");
    // an id outside the pack's vocab cannot address an embedding row
    const std::vector<int32_t> bad = {vocab};
    dr.tokens = bad.data();
    dr.n_tokens = 1;
    check(!sess.decode_window(dr).ok(), "a token id outside the vocab is refused");
    // penalties without a token history: the window is Refused, and the session still runs the same window without them
    basalt::kernels::SamplerParams penalised;
    penalised.greedy = true;
    penalised.penalty_last_n = 64;
    penalised.penalty_freq = 0.1f;
    dr.tokens = one.data();
    dr.sampling = &penalised;
    check(sess.decode_window(dr).status == basalt::model::Status::Refused, "a window with a penalty and no history is refused");
    dr.sampling = nullptr;
    check(sess.decode_window(dr).ok(), "the session runs the same window without the penalty");
}
