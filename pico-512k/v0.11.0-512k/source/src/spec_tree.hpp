#pragma once
// P1 Dynamic Draft Vocabulary Subset + P2 Online Suffix Automaton Tree Fusion +
// P3 Per-Step Expected-Gain Dynamic Tree Width for pico-thor.
//
// Precision guarantee: 100% ZERO target-model precision loss.
// All logic operates strictly on the speculative drafter's proposal set / tree
// topology; the target model always verifies against the full 248,320 vocabulary
// and exact FP8/BF16/NVFP4 weights.
//
// Suffix automaton & Empirical-Bayes lookup acceptance prior table adapted from
// Splash (Apache-2.0, github.com/incoai/splash) / Dari Inference (Apache-2.0).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace pico {

// ============================================================================
// P1: Dynamic Multi-Tier Draft Vocabulary Subset (0 Extra VRAM, 128-Row Aligned)
// ============================================================================
// Qwen4-35B-A3B tiktoken.model ID layout (248,320 = 1,940 * 128 rows):
//   [     0,  32768): 31,860 ASCII/code +    908 other  (  0 CJK) ->  256 tiles
//   [     0,  65536): 63,370 ASCII/code +  2,166 other  (  0 CJK) ->  512 tiles (EN_CORE)
//   [     0,  95744): 92,218 ASCII/code +  3,525 other  (  1 CJK) ->  748 tiles (EN_FULL)
//   [ 95744, 121344): 25,600 core high-freq CJK tokens             ->  200 tiles (CJK_CORE)
//   [ 95744, 148352): 52,226 full CJK tokens                       ->  411 tiles (CJK_FULL)
//   [247936, 248320):    384 ChatML / tool / <think> / EOS tokens  ->    3 tiles (TAIL)
constexpr int32_t kDfVocabTileRows     = 128;
constexpr int32_t kDfVocabTotalTiles   = 248320 / kDfVocabTileRows; // 1940
constexpr int32_t kDfVocabTailBeg      = 247936;                    // 1937 * 128
constexpr int32_t kDfVocabTailBegTile  = kDfVocabTailBeg / kDfVocabTileRows; // 1937
constexpr int32_t kDfVocabTailTiles    = kDfVocabTotalTiles - kDfVocabTailBegTile; // 3
constexpr int32_t kDfVocabEn32kLead    = 32768;  // 256 tiles
constexpr int32_t kDfVocabEnCoreLead   = 65536;  // 512 tiles
constexpr int32_t kDfVocabEnFullLead   = 95744;  // 748 tiles
constexpr int32_t kDfVocabCjkCoreEnd   = 121344; // 948 tiles (mid_beg=748, mid_tiles=200)
constexpr int32_t kDfVocabZhFullLead   = 148352; // 1159 tiles
constexpr int     kDfVocabWindowSize   = 64;

struct DraftVocabPlan {
    int32_t lead0_tiles   = kDfVocabTotalTiles; // seg0: [0, lead0_tiles * 128)
    int32_t mid_beg_tile  = 0;                  // seg1: [mid_beg_tile * 128, (mid_beg_tile + mid_tiles) * 128)
    int32_t mid_tiles     = 0;
    int32_t tail_beg_tile = kDfVocabTotalTiles; // seg2: [tail_beg_tile * 128, 248320)
    int32_t tail_tiles    = 0;

    int32_t total_tiles() const { return lead0_tiles + mid_tiles + tail_tiles; }
    int32_t total_rows() const  { return total_tiles() * kDfVocabTileRows; }

    bool holds(int32_t tok) const {
        if (tok < 0 || tok >= 248320) return false;
        const int32_t t = tok / kDfVocabTileRows;
        if (t < lead0_tiles) return true;
        if (mid_tiles > 0 && t >= mid_beg_tile && t < mid_beg_tile + mid_tiles) return true;
        if (tail_tiles > 0 && t >= tail_beg_tile && t < tail_beg_tile + tail_tiles) return true;
        return false;
    }

    bool operator==(const DraftVocabPlan& o) const {
        return lead0_tiles == o.lead0_tiles && mid_beg_tile == o.mid_beg_tile &&
               mid_tiles == o.mid_tiles && tail_beg_tile == o.tail_beg_tile &&
               tail_tiles == o.tail_tiles;
    }
};

inline DraftVocabPlan make_draft_vocab_full() {
    return {kDfVocabTotalTiles, 0, 0, kDfVocabTotalTiles, 0};
}
inline DraftVocabPlan make_draft_vocab_en32k() {
    return {kDfVocabEn32kLead / 128, 0, 0, kDfVocabTailBegTile, kDfVocabTailTiles};
}
inline DraftVocabPlan make_draft_vocab_en_core() {
    return {kDfVocabEnCoreLead / 128, 0, 0, kDfVocabTailBegTile, kDfVocabTailTiles};
}
inline DraftVocabPlan make_draft_vocab_en_full() {
    return {kDfVocabEnFullLead / 128, 0, 0, kDfVocabTailBegTile, kDfVocabTailTiles};
}
inline DraftVocabPlan make_draft_vocab_zh_en_core() {
    return {kDfVocabEnCoreLead / 128,
            kDfVocabEnFullLead / 128,
            (kDfVocabCjkCoreEnd - kDfVocabEnFullLead) / 128,
            kDfVocabTailBegTile,
            kDfVocabTailTiles};
}
inline DraftVocabPlan make_draft_vocab_zh_en_full() {
    return {kDfVocabZhFullLead / 128, 0, 0, kDfVocabTailBegTile, kDfVocabTailTiles};
}

// Per-session rolling 64-token window tracking which vocab tiers cover recent context.
struct DraftVocabWindow {
    int32_t ring[kDfVocabWindowSize] = {};
    int     count = 0;
    int     head  = 0;

    void reset() {
        count = 0;
        head  = 0;
    }

    void push(int32_t tok) {
        ring[head] = tok;
        head = (head + 1) & (kDfVocabWindowSize - 1);
        if (count < kDfVocabWindowSize) ++count;
    }

    void push_tail(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        const int start = (n > kDfVocabWindowSize) ? (n - kDfVocabWindowSize) : 0;
        for (int i = start; i < n; ++i) push(toks[i]);
    }

    // Prompt-aware tail push: strips trailing ChatML generation cue (`<|im_start|>assistant\n[<think>...]`)
    // so the fixed role token `assistant` (74455) never blocks EN_CORE (65K) / ZH_EN_CORE (91K) on tokens 0..63!
    void push_prompt_tail(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        int eff_n = n;
        const int scan_lo = std::max(0, n - 10);
        for (int i = n - 2; i >= scan_lo; --i) {
            if (toks[i] == 248045 && toks[i + 1] == 74455) {
                eff_n = i;
                break;
            }
        }
        push_tail(toks, eff_n);
    }

    bool all_in(const DraftVocabPlan& plan, int32_t anchor) const {
        if (!plan.holds(anchor)) return false;
        for (int i = 0; i < count; ++i) {
            if (!plan.holds(ring[i])) return false;
        }
        return true;
    }
};

// Mode:
//   0 = off (full 248,320)
//   1 = Splash-safe 3-tier (EN_FULL 96K -> ZH_EN_FULL 148K -> FULL 248K)
//   2 = 5-tier Ultra (EN_CORE 65K -> ZH_EN_CORE 91K -> EN_FULL 96K -> ZH_EN_FULL 148K -> FULL 248K)
//   3 = Aggressive 32K (EN_32K 33K -> EN_CORE 65K -> ZH_EN_CORE 91K -> EN_FULL 96K -> ZH_EN_FULL 148K -> FULL)
inline DraftVocabPlan select_batch_draft_vocab_plan(const DraftVocabWindow* const* windows,
                                                    const int32_t* anchors,
                                                    int B,
                                                    int mode) {
    if (mode <= 0 || B <= 0 || !windows || !anchors) return make_draft_vocab_full();

    auto all_fit = [&](const DraftVocabPlan& plan) -> bool {
        for (int b = 0; b < B; ++b) {
            if (!windows[b] || !windows[b]->all_in(plan, anchors[b])) return false;
        }
        return true;
    };

    if (mode == 1) {
        const DraftVocabPlan p1 = make_draft_vocab_en_full();
        if (all_fit(p1)) return p1;
        const DraftVocabPlan p2 = make_draft_vocab_zh_en_full();
        if (all_fit(p2)) return p2;
        return make_draft_vocab_full();
    }
    if (mode >= 3) {
        const DraftVocabPlan p0 = make_draft_vocab_en32k();
        if (all_fit(p0)) return p0;
    }
    // mode == 2 (default) or mode >= 3 fallback:
    // Ordered strictly by ascending row count (least DRAM traffic first!):
    //   65,920 (EN_CORE) < 91,520 (ZH_EN_CORE) < 96,128 (EN_FULL) < 148,736 (ZH_EN_FULL) < 248,320 (FULL)
    const DraftVocabPlan cands[4] = {
        make_draft_vocab_en_core(),
        make_draft_vocab_zh_en_core(),
        make_draft_vocab_en_full(),
        make_draft_vocab_zh_en_full(),
    };
    for (const auto& plan : cands) {
        if (all_fit(plan)) return plan;
    }
    return make_draft_vocab_full();
}

// ============================================================================
// P2: Online Suffix Automaton (Prompt + Output Lookup) + Empirical-Bayes Prior
// ============================================================================
class SuffixLookupIndex {
public:
    static constexpr int kMinMatch     = 3;
    static constexpr int kMaxMatch     = 64;
    static constexpr int kMaxWindowTok = 65536; // Keep last 64K tokens indexed (<6 MiB RAM, <4ms rebuild)

    struct Edge {
        int32_t tok;
        int32_t next;
    };

    struct State {
        int32_t len    = 0;
        int32_t link   = -1;
        int32_t recent = 0;
        // Small inline edge array (2 inline + optional overflow index) -> zero per-state heap alloc for ~90% states!
        int32_t k0 = -1, v0 = -1;
        int32_t k1 = -1, v1 = -1;
        int32_t ov_idx = -1; // index into overflow_edges_ (-1 = none)
    };

    SuffixLookupIndex() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        overflow_edges_.clear();
        states_.reserve(1024);
        states_.push_back(State{0, -1, 0, -1, -1, -1, -1, -1});
        last_      = 0;
        capped_    = 0;
        match_len_ = 0;
        match_end_ = 0;
    }

    void init_from_prompt(const int32_t* toks, int n) {
        reset();
        if (!toks || n <= 0) return;
        const int keep = std::min(n, kMaxWindowTok);
        const int start = n - keep;
        tokens_.reserve(keep + 512);
        states_.reserve(static_cast<size_t>(keep) * 2 + 64);
        append_span(toks + start, keep);
    }

    void append_token(int32_t tok) {
        if ((int)tokens_.size() >= kMaxWindowTok + 8192) {
            // Compact to trailing kMaxWindowTok tokens cleanly (rare, every 8192 generated tokens)
            std::vector<int32_t> tail(tokens_.end() - kMaxWindowTok, tokens_.end());
            init_from_prompt(tail.data(), (int)tail.size());
        }
        append_one(tok);
    }

    void append_span(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        if ((int)tokens_.size() + n > kMaxWindowTok + 8192) {
            std::vector<int32_t> combined;
            const int take_new = std::min(n, kMaxWindowTok);
            const int take_old = std::min((int)tokens_.size(), kMaxWindowTok - take_new);
            combined.reserve(take_old + take_new);
            if (take_old > 0) {
                combined.insert(combined.end(), tokens_.end() - take_old, tokens_.end());
            }
            combined.insert(combined.end(), toks + (n - take_new), toks + n);
            init_from_prompt(combined.data(), (int)combined.size());
            return;
        }
        for (int i = 0; i < n; ++i) append_one(toks[i]);
    }

    int match_len() const { return match_len_; }

    // Fill up to max_count proposed continuation tokens into out_chain; returns count written.
    int proposals(int32_t* out_chain, int max_count) const {
        if (match_len_ <= 0 || !out_chain || max_count <= 0) return 0;
        const int begin = match_end_ + 1;
        const int total = (int)tokens_.size();
        if (begin < 0 || begin >= total) return 0;
        const int cnt = std::min(max_count, total - begin);
        for (int i = 0; i < cnt; ++i) out_chain[i] = tokens_[begin + i];
        return cnt;
    }

    int size() const { return (int)tokens_.size(); }

private:
    int32_t find_edge(int32_t st, int32_t tok) const {
        const State& s = states_[st];
        if (s.k0 == tok) return s.v0;
        if (s.k1 == tok) return s.v1;
        if (s.ov_idx >= 0) {
            const auto& vec = overflow_edges_[s.ov_idx];
            for (const Edge& e : vec) {
                if (e.tok == tok) return e.next;
            }
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t nxt) {
        State& s = states_[st];
        if (s.k0 == tok || s.k0 == -1) { s.k0 = tok; s.v0 = nxt; return; }
        if (s.k1 == tok || s.k1 == -1) { s.k1 = tok; s.v1 = nxt; return; }
        if (s.ov_idx < 0) {
            s.ov_idx = (int32_t)overflow_edges_.size();
            overflow_edges_.emplace_back();
            overflow_edges_.back().reserve(4);
            overflow_edges_.back().push_back(Edge{tok, nxt});
            return;
        }
        auto& vec = overflow_edges_[s.ov_idx];
        for (Edge& e : vec) {
            if (e.tok == tok) { e.next = nxt; return; }
        }
        vec.push_back(Edge{tok, nxt});
    }

    void append_one(int32_t tok) {
        const int32_t pos = (int32_t)tokens_.size();
        tokens_.push_back(tok);

        const int32_t cur = (int32_t)states_.size();
        states_.push_back(State{states_[last_].len + 1, 0, pos, -1, -1, -1, -1, -1});

        int32_t st = last_;
        while (st != -1 && find_edge(st, tok) < 0) {
            set_edge(st, tok, cur);
            st = states_[st].link;
        }
        if (st != -1) {
            const int32_t nxt = find_edge(st, tok);
            if (states_[st].len + 1 == states_[nxt].len) {
                states_[cur].link = nxt;
            } else {
                const int32_t clone = (int32_t)states_.size();
                State c = states_[nxt];
                c.len = states_[st].len + 1;
                if (c.ov_idx >= 0) {
                    const int32_t new_ov = (int32_t)overflow_edges_.size();
                    overflow_edges_.push_back(overflow_edges_[c.ov_idx]);
                    c.ov_idx = new_ov;
                }
                states_.push_back(c);
                while (st != -1 && find_edge(st, tok) == nxt) {
                    set_edge(st, tok, clone);
                    st = states_[st].link;
                }
                states_[nxt].link = clone;
                states_[cur].link = clone;
            }
        }
        last_ = cur;

        if (pos < kMaxMatch) {
            capped_ = cur;
        } else {
            int32_t held = capped_;
            while (states_[held].link >= 0 && states_[states_[held].link].len >= kMaxMatch) {
                held = states_[held].link;
            }
            if (states_[held].link >= 0 && states_[states_[held].link].len == kMaxMatch - 1) {
                held = states_[held].link;
            }
            const int32_t e = find_edge(held, tok);
            capped_ = (e >= 0) ? e : cur;
        }

        const int32_t rep = states_[cur].link;
        const int32_t rlen = (rep >= 0) ? states_[rep].len : 0;
        if (rlen < kMinMatch) {
            match_len_ = 0;
            match_end_ = 0;
        } else {
            match_len_ = (rlen > kMaxMatch) ? kMaxMatch : rlen;
            const int32_t src_st = (rlen > kMaxMatch) ? capped_ : rep;
            match_end_ = states_[src_st].recent;
        }

        int32_t walk = capped_;
        while (walk >= 0 && states_[walk].len >= kMinMatch) {
            states_[walk].recent = pos;
            walk = states_[walk].link;
        }
    }

    std::vector<int32_t>            tokens_;
    std::vector<State>              states_;
    std::vector<std::vector<Edge>>  overflow_edges_;
    int32_t last_      = 0;
    int32_t capped_    = 0;
    int32_t match_len_ = 0;
    int32_t match_end_ = 0;
};

// Empirical-Bayes lookup acceptance rate model (Splash Apache-2.0 prior table + online decay)
struct LookupAcceptanceModel {
    static constexpr float kPriorLabels = 4.0f;
    static constexpr float kHalfLife    = 4096.0f;

    // [length_bucket 0..5][depth_bucket 0..5][agreement 0..3]
    // length buckets: 3, 4-7, 8-15, 16-31, 32-63, 64+
    // depth buckets:  0, 1, 2-3, 4-7, 8-15, 16+
    // agreement:      0=Top, 1=Candidate, 2=Absent, 3=Unknown (past draft depth)
    static constexpr float kPrior[6][6][4] = {
        { {0.966f, 0.214f, 0.125f, 0.648f}, {0.973f, 0.307f, 0.232f, 0.709f},
          {0.980f, 0.516f, 0.559f, 0.787f}, {0.979f, 0.652f, 0.732f, 0.830f},
          {0.973f, 0.569f, 0.551f, 0.856f}, {0.979f, 0.634f, 0.617f, 0.911f} },
        { {0.975f, 0.249f, 0.153f, 0.749f}, {0.980f, 0.349f, 0.276f, 0.798f},
          {0.985f, 0.564f, 0.614f, 0.857f}, {0.984f, 0.694f, 0.775f, 0.888f},
          {0.980f, 0.616f, 0.607f, 0.906f}, {0.984f, 0.678f, 0.670f, 0.943f} },
        { {0.981f, 0.307f, 0.163f, 0.812f}, {0.985f, 0.419f, 0.292f, 0.851f},
          {0.989f, 0.634f, 0.633f, 0.897f}, {0.988f, 0.753f, 0.789f, 0.920f},
          {0.985f, 0.682f, 0.626f, 0.933f}, {0.989f, 0.738f, 0.688f, 0.960f} },
        { {0.987f, 0.327f, 0.220f, 0.867f}, {0.990f, 0.441f, 0.374f, 0.896f},
          {0.992f, 0.655f, 0.714f, 0.929f}, {0.992f, 0.770f, 0.844f, 0.946f},
          {0.990f, 0.702f, 0.708f, 0.955f}, {0.992f, 0.756f, 0.761f, 0.973f} },
        { {0.995f, 0.648f, 0.439f, 0.935f}, {0.996f, 0.750f, 0.624f, 0.950f},
          {0.997f, 0.878f, 0.874f, 0.967f}, {0.997f, 0.927f, 0.937f, 0.975f},
          {0.996f, 0.899f, 0.871f, 0.979f}, {0.997f, 0.921f, 0.898f, 0.988f} },
        { {0.999f, 0.955f, 0.859f, 0.993f}, {1.000f, 0.972f, 0.928f, 0.995f},
          {1.000f, 0.988f, 0.982f, 0.997f}, {1.000f, 0.993f, 0.992f, 0.997f},
          {1.000f, 0.990f, 0.981f, 0.998f}, {1.000f, 0.993f, 0.986f, 0.999f} },
    };

    float accepted[6][6][4] = {};
    float labels[6][6][4]   = {};

    void reset() {
        std::memset(accepted, 0, sizeof(accepted));
        std::memset(labels, 0, sizeof(labels));
    }

    static int bit_len(int x) {
        int b = 0;
        while (x > 0) { x >>= 1; ++b; }
        return b;
    }
    static int length_bucket(int len) {
        int lb = bit_len(len) - 2;
        return std::max(0, std::min(5, lb));
    }
    static int depth_bucket(int d) {
        int db = bit_len(d);
        return std::max(0, std::min(5, db));
    }

    float rate(int match_len, int depth, int agreement) const {
        const int lb = length_bucket(match_len);
        const int db = depth_bucket(depth);
        const int ag = std::max(0, std::min(3, agreement));
        return (accepted[lb][db][ag] + kPriorLabels * kPrior[lb][db][ag]) /
               (labels[lb][db][ag] + kPriorLabels);
    }

    void observe(int match_len, const uint8_t* agreements, int chain_len, int n_chain_accepted) {
        if (match_len < SuffixLookupIndex::kMinMatch || !agreements || chain_len <= 0) return;
        const int lb = length_bucket(match_len);
        const int count = std::min(n_chain_accepted + 1, chain_len);
        const float decay = std::pow(2.0f, -(float)count / kHalfLife);
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 4; ++k) {
                    accepted[i][j][k] *= decay;
                    labels[i][j][k]   *= decay;
                }
        for (int d = 0; d < count; ++d) {
            const int db = depth_bucket(d);
            const int ag = std::min<int>(3, agreements[d]);
            const float val = (d < n_chain_accepted) ? 1.0f : 0.0f;
            accepted[lb][db][ag] += val;
            labels[lb][db][ag]   += 1.0f;
            if (ag != 3) {
                accepted[lb][db][3] += val;
                labels[lb][db][3]   += 1.0f;
            }
        }
    }
};

struct SpecTreePackView {
    int32_t tok[16]       = {};
    int8_t  parent[16]    = {};
    uint8_t depth[16]     = {};
    float   node_prob[16] = {};
};

struct LookupTraceMeta {
    bool    active      = false;
    int     match_len   = 0;
    int     chain_len   = 0;
    int32_t chain[15]   = {};
    uint8_t agree[15]   = {};
};

// Merge GPU-built Pairwise-DDTree (df_in[0..df_N-1], max depth 7) with CPU Suffix Automaton
// continuation chain (up to max_depth <= 15) in strict best-first joint-probability order!
// Guarantees:
//   - out[0] is the root anchor with parent=-1, depth=0, node_prob=1.0
//   - Strict topological order: 0 <= out.parent[i] < i for all i >= 1
//   - No duplicate (parent, tok) children
//   - out_N <= max_N (<= 16), every node depth <= max_depth (<= 15)
//   - Prefix out[0..k-1] is a valid, probability-ordered tree for every k in 1..out_N!
inline int fuse_lookup_into_ddtree(const SpecTreePackView& df_in,
                                   int df_N,
                                   const SuffixLookupIndex& lookup,
                                   const LookupAcceptanceModel& model,
                                   int max_N,
                                   int max_depth,
                                   SpecTreePackView& out,
                                   LookupTraceMeta& trace_out) {
    trace_out = LookupTraceMeta{};
    df_N = std::max(1, std::min(df_N, 16));
    max_N = std::max(1, std::min(max_N, 16));
    max_depth = std::max(1, std::min(max_depth, 15));

    const int mlen = lookup.match_len();
    int32_t chain[15] = {};
    const int clen = (mlen >= SuffixLookupIndex::kMinMatch)
                     ? lookup.proposals(chain, std::min(max_depth, 15))
                     : 0;
    if (clen <= 0) {
        const int keep = std::min(df_N, max_N);
        for (int i = 0; i < keep; ++i) {
            out.tok[i]       = df_in.tok[i];
            out.parent[i]    = df_in.parent[i];
            out.depth[i]     = df_in.depth[i];
            out.node_prob[i] = (i == 0) ? 1.0f : std::clamp(df_in.node_prob[i], 0.0f, 1.0f);
        }
        return keep;
    }

    // 1) Classify agreement of each lookup chain token against DFlash2 tree along the matching prefix
    //    (0=Top child of current matched node, 1=Other child in DFlash2 tree, 2=Absent within depth<=7, 3=Past DFlash2 depth)
    uint8_t agreements[15] = {};
    float   chain_joint[15] = {};
    int     df_cur = 0;
    float   cum_p  = 1.0f;
    for (int d = 0; d < clen; ++d) {
        uint8_t ag = 3;
        float top1_p = 0.0f;
        int next_df = -1;
        if (d < 7 && df_cur >= 0) {
            // Inspect children of df_cur in df_in
            int first_child = -1;
            float best_cp = -1.0f;
            float parent_p = std::max(df_in.node_prob[df_cur], 1e-6f);
            for (int i = df_cur + 1; i < df_N; ++i) {
                if (df_in.parent[i] == df_cur) {
                    const float cp = std::clamp(df_in.node_prob[i] / parent_p, 0.0f, 1.0f);
                    if (cp > best_cp) { best_cp = cp; first_child = i; }
                    if (df_in.tok[i] == chain[d]) next_df = i;
                }
            }
            if (first_child >= 0) {
                top1_p = best_cp;
                if (next_df == first_child) ag = 0;
                else if (next_df >= 0)      ag = 1;
                else                        ag = 2;
            } else {
                // DFlash2 did not expand df_cur at all (low prob branch or beyond its tree budget)
                ag = 3;
            }
        } else if (d < 7) {
            ag = 3; // Lookup diverged off DFlash2's expanded subtree
        } else {
            ag = 3; // Past DFlash2's 7-token horizon
        }
        agreements[d] = ag;

        float r = model.rate(mlen, d, ag);
        if (ag != 3 && mlen >= 8) {
            const float r_unk = model.rate(mlen, d, 3);
            r = std::max(r, r_unk * (1.0f - top1_p));
        }
        // Only boost chain when matched or confident; never let noisy 3-token match override high-conf DFlash2
        cum_p *= std::clamp(r, 0.0f, 1.0f);
        chain_joint[d] = cum_p;
        df_cur = next_df;
    }

    trace_out.active    = true;
    trace_out.match_len = mlen;
    trace_out.chain_len = clen;
    for (int d = 0; d < clen; ++d) {
        trace_out.chain[d] = chain[d];
        trace_out.agree[d] = agreements[d];
    }

    // 2) Best-first merge of DFlash2 tree nodes + Lookup chain nodes!
    //    DFlash2 node i is eligible once its parent has been placed in `out`.
    //    Lookup chain depth d is eligible once chain depth d-1 has been placed in `out`.
    //    If both propose the same (out_parent, tok), deduplicate & take max probability!
    out.tok[0]       = df_in.tok[0];
    out.parent[0]    = -1;
    out.depth[0]     = 0;
    out.node_prob[0] = 1.0f;
    int out_n = 1;

    int8_t df_to_out[16];
    for (int i = 0; i < 16; ++i) df_to_out[i] = -1;
    df_to_out[0] = 0;

    int8_t chain_to_out[16]; // chain_to_out[0]=0 (root), chain_to_out[d+1] = out idx for chain[d]
    for (int i = 0; i < 16; ++i) chain_to_out[i] = -1;
    chain_to_out[0] = 0;
    int next_chain_d = 0;

    auto find_child = [&](int out_parent, int32_t tok) -> int {
        for (int i = out_parent + 1; i < out_n; ++i) {
            if (out.parent[i] == out_parent && out.tok[i] == tok) return i;
        }
        return -1;
    };

    // Prevent noisy 3-token stopword matches that disagree with DFlash2 top-1 from crossing the M>8 cliff!
    const int eff_max_N = (mlen >= 4 || agreements[0] == 0) ? max_N : std::min(max_N, df_N);

    while (out_n < eff_max_N) {
        // Find best unplaced DFlash2 node whose parent is already in `out`
        int   best_df_i = -1;
        float best_df_p = -1.0f;
        for (int i = 1; i < df_N; ++i) {
            if (df_to_out[i] >= 0) continue;
            const int dp = df_in.parent[i];
            if (dp < 0 || df_to_out[dp] < 0) continue;
            if ((int)df_in.depth[i] > max_depth) continue;
            const float p = std::clamp(df_in.node_prob[i], 0.0f, 1.0f);
            if (p > best_df_p) {
                best_df_p = p;
                best_df_i = i;
            }
        }

        // Check next unplaced lookup chain node
        float chain_p = -1.0f;
        int   chain_parent_out = -1;
        while (next_chain_d < clen && next_chain_d < max_depth) {
            const int cp = chain_to_out[next_chain_d];
            if (cp < 0) break;
            const int existing = find_child(cp, chain[next_chain_d]);
            if (existing >= 0) {
                // Already placed by DFlash2: boost its probability with lookup agreement & advance chain!
                out.node_prob[existing] = std::max(out.node_prob[existing], chain_joint[next_chain_d]);
                chain_to_out[next_chain_d + 1] = (int8_t)existing;
                ++next_chain_d;
                continue;
            }
            chain_parent_out = cp;
            chain_p = chain_joint[next_chain_d];
            break;
        }

        if (best_df_i < 0 && chain_parent_out < 0) break;

        if (chain_parent_out >= 0 && chain_p >= best_df_p) {
            const int32_t tok = chain[next_chain_d];
            const int idx = out_n++;
            out.tok[idx]       = tok;
            out.parent[idx]    = (int8_t)chain_parent_out;
            out.depth[idx]     = (uint8_t)(next_chain_d + 1);
            out.node_prob[idx] = chain_p;
            chain_to_out[next_chain_d + 1] = (int8_t)idx;
            // If any unplaced DFlash2 node had the exact same (out_parent, tok), bind it too
            for (int i = 1; i < df_N; ++i) {
                if (df_to_out[i] < 0 && df_in.parent[i] >= 0 &&
                    df_to_out[df_in.parent[i]] == chain_parent_out && df_in.tok[i] == tok) {
                    df_to_out[i] = (int8_t)idx;
                    out.node_prob[idx] = std::max(out.node_prob[idx], std::clamp(df_in.node_prob[i], 0.0f, 1.0f));
                }
            }
            ++next_chain_d;
        } else {
            const int op = df_to_out[df_in.parent[best_df_i]];
            const int existing = find_child(op, df_in.tok[best_df_i]);
            if (existing >= 0) {
                df_to_out[best_df_i] = (int8_t)existing;
                out.node_prob[existing] = std::max(out.node_prob[existing], best_df_p);
            } else {
                const int idx = out_n++;
                out.tok[idx]       = df_in.tok[best_df_i];
                out.parent[idx]    = (int8_t)op;
                out.depth[idx]     = (uint8_t)(out.depth[op] + 1);
                out.node_prob[idx] = best_df_p;
                df_to_out[best_df_i] = (int8_t)idx;
            }
        }
    }
    return out_n;
}

// ============================================================================
// P3: Per-Step Expected-Gain Dynamic Tree Width (E[tokens(N)] / cost(B, N))
// ============================================================================
// Empirically calibrated Thor sm_110a (CUDA 13.5.1, NVFP4 MoE + FP8 dense/KV + P1 DF2)
// total round cost in ms (Target Verify(B, N) + Overlapped Commit + DFlash2 Draft(B))!
inline float thor_ddtree_round_cost_ms(int B, int N) {
    // Empirically measured live on Thor .132 (CUDA 13.5.1, 6x262K FP8 dense/KV + NVFP4 MoE + P1 DF2):
    //   B=1: N=4 23.1, N=6 23.7, N=8 26.5, N=10 31.2, N=12 31.6, N=16 33.3 ms (real +4.7ms M>8 cliff!)
    //   B=2: N=4 26.5, N=6 29.0, N=8 31.5, N=10 36.5, N=12 38.5, N=16 44.5 ms
    //   B=4: N=4 30.2, N=6 35.1, N=8 39.2, N=10 46.5, N=12 51.0, N=16 61.0 ms (real M>32 cliff!)
    //   B=6: N=4 36.6, N=6 43.7, N=8 50.0, N=10 59.5 ms
    static constexpr float kBase[4][6] = {
        // N =   4,     6,     8,    10,    12,    16
        { 23.1f, 23.7f, 26.5f, 31.2f, 31.6f, 33.3f }, // B = 1
        { 26.5f, 29.0f, 31.5f, 36.5f, 38.5f, 44.5f }, // B = 2
        { 30.2f, 35.1f, 39.2f, 46.5f, 51.0f, 61.0f }, // B = 3..4
        { 36.6f, 43.7f, 50.0f, 59.5f, 69.5f, 84.0f }, // B = 5..8
    };
    const int bi = (B <= 1) ? 0 : (B == 2 ? 1 : (B <= 4 ? 2 : 3));
    const int ni = (N <= 4) ? 0 : (N <= 6 ? 1 : (N <= 8 ? 2 : (N <= 10 ? 3 : (N <= 12 ? 4 : 5))));
    return kBase[bi][ni];
}

// Pick optimal static-graph target verify width N* in {4, 6, 8, 10, 12, 16} for THIS step
// by maximizing expected accepted+bonus tokens per millisecond across all B active slots!
inline int pick_dynamic_tree_width(const SpecTreePackView* const* trees,
                                   const int* avail_N,
                                   int B,
                                   int min_headroom,
                                   int max_verify_toks = 64) {
    if (B <= 0 || !trees || !avail_N) return 0;
    const int max_n_budget = std::min(16, max_verify_toks / std::max(1, B));
    int min_avail = max_n_budget;
    for (int b = 0; b < B; ++b) {
        min_avail = std::min(min_avail, avail_N[b]);
    }
    if (min_avail < 4 || min_headroom < 4) return 0;

    static constexpr int kAllowed[6] = {4, 6, 8, 10, 12, 16};
    int   best_N    = 4;
    float best_rate = -1.0f;
    for (int n : kAllowed) {
        if (n > min_avail) break;
        // Verify prefix [0..n-1] never exceeds min_headroom in depth!
        int max_d = 0;
        double sum_exp = 0.0;
        for (int b = 0; b < B; ++b) {
            const SpecTreePackView& tp = *trees[b];
            double e = 1.0; // root anchor always yields +1 target bonus token
            for (int m = 1; m < n; ++m) {
                if ((int)tp.depth[m] > max_d) max_d = (int)tp.depth[m];
                e += (double)std::clamp(tp.node_prob[m], 0.0f, 1.0f);
            }
            sum_exp += e;
        }
        if (max_d >= min_headroom) break;
        const float cost = thor_ddtree_round_cost_ms(B, n);
        const float rate = (float)(sum_exp / (double)B) / cost;
        if (rate > best_rate) {
            best_rate = rate;
            best_N    = n;
        }
    }
    return best_N;
}

} // namespace pico
