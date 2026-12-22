#include "../src/spec_tree.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace pico;

static void test_p1_draft_vocab() {
    DraftVocabWindow w0, w1;
    // Empty window + ASCII anchor -> EN_CORE (mode=2), EN_FULL (mode=1), EN_32K (mode=3)
    const DraftVocabWindow* ws1[1] = {&w0};
    int32_t a1[1] = {1024};
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 0) == make_draft_vocab_full());
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 1) == make_draft_vocab_en_full());
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 2) == make_draft_vocab_en_core());
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 3) == make_draft_vocab_en32k());

    // Special ChatML/think tokens (248044..248077) MUST stay inside EN_CORE / EN_32K!
    for (int32_t sp : {248044, 248045, 248046, 248068, 248069, 248077}) {
        assert(make_draft_vocab_en32k().holds(sp));
        assert(make_draft_vocab_en_core().holds(sp));
        assert(make_draft_vocab_en_full().holds(sp));
        assert(make_draft_vocab_zh_en_core().holds(sp));
        assert(make_draft_vocab_zh_en_full().holds(sp));
    }
    // Edge check: 247935 NOT in tail, 247936 IN tail
    assert(!make_draft_vocab_en_core().holds(247935));
    assert(make_draft_vocab_en_core().holds(247936));

    // Push core CJK token (103725 = "模型") -> promotes to ZH_EN_CORE (91,520 rows, -63% DRAM!)
    w0.push(103725);
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 2) == make_draft_vocab_zh_en_core());
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 1) == make_draft_vocab_zh_en_full());

    // Push rarer English token (75000) while CJK core is still in window -> promotes to ZH_EN_FULL (148K)!
    w0.push(75000);
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 2) == make_draft_vocab_zh_en_full());

    // Push 64 ASCII tokens < 32768 -> evicts both 103725 and 75000 -> drops back to EN_CORE!
    for (int i = 0; i < kDfVocabWindowSize; ++i) w0.push(500 + i);
    assert(select_batch_draft_vocab_plan(ws1, a1, 1, 2) == make_draft_vocab_en_core());

    // Batch B=2: slot 0 is pure EN_CORE, slot 1 has rare token 200000 -> whole batch falls back to FULL!
    w1.push(200000);
    const DraftVocabWindow* ws2[2] = {&w0, &w1};
    int32_t a2[2] = {100, 200};
    assert(select_batch_draft_vocab_plan(ws2, a2, 2, 2) == make_draft_vocab_full());

    // ChatML trailing `<|im_start|>assistant\n<think>\n\n</think>\n` (assistant=74455) must NOT poison EN_CORE!
    DraftVocabWindow w_chat;
    std::vector<int32_t> chat_prompt = {100, 200, 300, 248046, 198, 248045, 74455, 198, 248068, 198, 198, 248069, 198};
    w_chat.push_prompt_tail(chat_prompt.data(), (int)chat_prompt.size());
    const DraftVocabWindow* wsc[1] = {&w_chat};
    assert(select_batch_draft_vocab_plan(wsc, a1, 1, 2) == make_draft_vocab_en_core());

    // All plans must be 128-row aligned
    for (const auto& p : {make_draft_vocab_en32k(), make_draft_vocab_en_core(), make_draft_vocab_zh_en_core(),
                          make_draft_vocab_en_full(), make_draft_vocab_zh_en_full(), make_draft_vocab_full()}) {
        assert(p.total_rows() % 128 == 0);
        assert(p.total_rows() <= 248320);
    }
    std::printf("[PASS] test_p1_draft_vocab\n");
}

static void test_p2_suffix_automaton() {
    SuffixLookupIndex idx;
    // Prompt containing repeated code pattern followed by a 15-token continuation
    std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190,
                                   999, 998, 997, 10, 20, 30, 40};
    idx.init_from_prompt(prompt.data(), (int)prompt.size());
    assert(idx.match_len() == 4);
    int32_t prop[15] = {};
    int cnt = idx.proposals(prop, 15);
    assert(cnt == 15);
    assert(prop[0] == 50 && prop[1] == 60 && prop[14] == 190);

    // Append more matching tokens -> match grows and prefers most recent occurrence
    idx.append_token(50);
    idx.append_token(60);
    assert(idx.match_len() == 6);
    cnt = idx.proposals(prop, 15);
    assert(cnt >= 13 && prop[0] == 70 && prop[1] == 80);

    // Unmatched sequence -> match_len == 0
    idx.append_token(55555);
    idx.append_token(55556);
    idx.append_token(55557);
    assert(idx.match_len() == 0);
    assert(idx.proposals(prop, 15) == 0);

    // Large window stress (> kMaxWindowTok compaction)
    std::vector<int32_t> big(70000);
    for (int i = 0; i < 70000; ++i) big[i] = (i % 97) + 1;
    idx.init_from_prompt(big.data(), (int)big.size());
    assert(idx.size() == SuffixLookupIndex::kMaxWindowTok);
    assert(idx.match_len() == SuffixLookupIndex::kMaxMatch);
    cnt = idx.proposals(prop, 15);
    assert(cnt == 15);
    for (int i = 0; i < 15; ++i) {
        assert(prop[i] == ((70000 + i) % 97) + 1);
    }
    std::printf("[PASS] test_p2_suffix_automaton\n");
}

static void test_p2_p3_tree_fusion_and_width() {
    // Build a synthetic 8-node DFlash2 chain matching tokens [40 -> 50 -> 60 -> 70 -> 80 -> 90 -> 100 -> 110]
    // while suffix automaton matches length=12 and predicts 15 tokens [50..190]!
    SuffixLookupIndex idx;
    std::vector<int32_t> hist;
    for (int i = 0; i < 40; ++i) hist.push_back(1000 + i);
    // Repeat suffix [1010..1021] (len=12) at end -> continues with [1022..1036] (15 tokens)
    for (int i = 10; i < 22; ++i) hist.push_back(1000 + i);
    idx.init_from_prompt(hist.data(), (int)hist.size());
    assert(idx.match_len() == 12);

    SpecTreePackView df{};
    df.tok[0] = 1021; df.parent[0] = -1; df.depth[0] = 0; df.node_prob[0] = 1.0f;
    // DFlash2 predicts 7 tokens matching the lookup chain with high prob, plus 1 alt branch at depth 1
    float p = 1.0f;
    for (int i = 1; i <= 7; ++i) {
        p *= 0.92f;
        df.tok[i]       = 1021 + i;
        df.parent[i]    = (int8_t)(i - 1);
        df.depth[i]     = (uint8_t)i;
        df.node_prob[i] = p;
    }
    df.tok[8] = 9999; df.parent[8] = 0; df.depth[8] = 1; df.node_prob[8] = 0.05f;

    LookupAcceptanceModel model;
    SpecTreePackView fused{};
    LookupTraceMeta tr{};
    int out_n = fuse_lookup_into_ddtree(df, 9, idx, model, /*max_N=*/16, /*max_depth=*/15, fused, tr);
    assert(out_n == 16);
    assert(tr.active && tr.match_len == 12 && tr.chain_len == 15);

    // Validate strict topological invariant & no duplicate (parent, tok)
    assert(fused.tok[0] == 1021 && fused.parent[0] == -1 && fused.depth[0] == 0);
    int max_d = 0;
    for (int i = 1; i < out_n; ++i) {
        assert(fused.parent[i] >= 0 && fused.parent[i] < i);
        assert(fused.depth[i] == fused.depth[fused.parent[i]] + 1);
        assert(fused.depth[i] <= 15);
        if (fused.depth[i] > max_d) max_d = fused.depth[i];
        for (int j = 1; j < i; ++j) {
            assert(!(fused.parent[i] == fused.parent[j] && fused.tok[i] == fused.tok[j]));
        }
    }
    // Must extend past DFlash2's 7-token horizon via lookup chain!
    assert(max_d >= 12);

    // P3 dynamic width check:
    // Case A: B=1 with strong 15-token match -> should choose N=16 (highest E[tok]/ms)!
    const SpecTreePackView* t1[1] = {&fused};
    int av1[1] = {out_n};
    int pick_high = pick_dynamic_tree_width(t1, av1, 1, /*min_headroom=*/100);
    assert(pick_high == 16);

    // Case B: B=6 hard prose (low probs after depth 3) -> should shrink to N=4!
    SpecTreePackView hard{};
    hard.tok[0] = 1; hard.parent[0] = -1; hard.depth[0] = 0; hard.node_prob[0] = 1.0f;
    float hp[8] = {1.0f, 0.45f, 0.20f, 0.08f, 0.03f, 0.01f, 0.005f, 0.002f};
    for (int i = 1; i < 8; ++i) {
        hard.tok[i] = 100 + i; hard.parent[i] = (int8_t)(i - 1); hard.depth[i] = (uint8_t)i;
        hard.node_prob[i] = hp[i];
    }
    const SpecTreePackView* t6[6] = {&hard, &hard, &hard, &hard, &hard, &hard};
    int av6[6] = {8, 8, 8, 8, 8, 8};
    int pick_hard_b6 = pick_dynamic_tree_width(t6, av6, 6, 100);
    assert(pick_hard_b6 == 4);

    // Case C: B=6 high-confidence code/JSON (probs ~0.92^d) -> should expand to N=8 or 10!
    const SpecTreePackView* t6_easy[6] = {&fused, &fused, &fused, &fused, &fused, &fused};
    int av6_easy[6] = {10, 10, 10, 10, 10, 10};
    int pick_easy_b6 = pick_dynamic_tree_width(t6_easy, av6_easy, 6, 100);
    assert(pick_easy_b6 >= 8);

    // Case D: Headroom near 262K boundary (min_headroom=6) -> must NEVER exceed depth >= 6!
    int pick_hr = pick_dynamic_tree_width(t1, av1, 1, /*min_headroom=*/6);
    assert(pick_hr == 4 || pick_hr == 6);
    for (int i = 0; i < pick_hr; ++i) assert((int)fused.depth[i] < 6);

    // Online Empirical-Bayes observation updates cleanly
    float r_before = model.rate(12, 0, 0);
    model.observe(tr.match_len, tr.agree, tr.chain_len, 10);
    float r_after = model.rate(12, 0, 0);
    assert(r_after >= r_before);

    std::printf("[PASS] test_p2_p3_tree_fusion_and_width (max_d=%d, pick_high=%d, pick_hard_b6=%d, pick_easy_b6=%d)\n",
                max_d, pick_high, pick_hard_b6, pick_easy_b6);
}

int main() {
    test_p1_draft_vocab();
    test_p2_suffix_automaton();
    test_p2_p3_tree_fusion_and_width();
    std::printf("ALL test_spec_tree PASSED!\n");
    return 0;
}
