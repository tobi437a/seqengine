// Sequential Probability Ratio Test for the Sequence engine.
//
// Pairs of games (same initial deal, swapped seats) between two engines.
// After each pair we update pentanomial outcome counts, compute the
// Generalized SPRT log-likelihood ratio under a normal model of pair
// scores, and stop when:
//
//   LLR ≥ log((1-β)/α)  → accept H1 (dev gains ≥ elo1)
//   LLR ≤ log(β/(1-α))  → accept H0 (dev gains ≤ elo0)
//
// Each periodic row also reports trinomial LOS over the underlying
// single games and an Elo point estimate + 95% normal-approx CI.
//
// Two builds of this file:
//
//   build/sprt      base and dev are two configs of the current engine.
//   build/sprt_ref  base is the engine as it was at a git ref (`make
//                   sprt-ref REF=<ref>`, see tools/sprt_ref_prep.py), dev
//                   is the current one — for testing code changes.
//
// Equal-time games: --base-ms / --dev-ms give each side a per-move budget
// of its own thread's CPU time instead of an iteration count. Each game
// alternates base and dev moves, so a background load on the machine hits
// both sides alike; the closing summary reports each side's iterations
// per move, which is also an interleaved speed comparison.
//
// Usage:
//   ./build/sprt --tc stc --dev-eps 0.25         # default elo0=0, elo1=5
//   ./build/sprt --tc ltc --base-ucb-c 2.0 --dev-ucb-c 2.5
//   ./build/sprt --base-ms 20 --dev-ms 20 --dev-learned-policy 0
//   ./build/sprt_ref --base-ms 20 --dev-ms 20
//
// Every engine setting not given on the command line keeps that engine's
// own default (for sprt_ref: the default at the ref).
//
// Pairing: each pair shares one state_seed, dev sits 0 in game 1 and
// seat 1 in game 2. Halves the games needed for a given Elo resolution
// because most of the deal-luck variance cancels across the pair.

#include "../src/state.hpp"
#include "../src/search.hpp"
#include "../src/eval.hpp"
#include "../src/rng.hpp"

#ifdef SEQ_REF
#include <ref_src/state.hpp>
#include <ref_src/search.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace seq;

// --- args ------------------------------------------------------------------

// One side's settings; unset fields keep the engine's default.
struct Side {
    std::optional<int>    iters, reuse, cutoff, learned_policy, learned_value,
                          dead_windows, random_ply_jacks;
    std::optional<int>    hand_support;
    std::optional<double> ms, ucb_c, eps, fpu, cscale, cbonus, j2, j1, seq_bonus, prior_temp;
};

struct Args {
    Side     base, dev;
    double   elo0          = 0.0;
    double   elo1          = 5.0;
    double   alpha         = 0.05;
    double   beta          = 0.05;
    int      max_pairs     = 20000;
    int      workers       = 16;
    uint64_t seed          = 0xC0FFEEBEEFULL;
    int      report_every  = 16;
    int      identical     = 0;     // > 0: same-seed move-match check
};

[[noreturn]] static void usage_and_exit(int code) {
    std::printf(
        "Usage: sprt [options]       (every --base-X has a matching --dev-X)\n"
        "  --tc stc|ltc                       shortcut: STC=800 iters, LTC=8000 iters (both sides)\n"
        "  --base-iters N                     iteration budget (with --base-ms: a cap; default none)\n"
        "  --base-ms X                        per-move budget in ms of the search thread's CPU time\n"
        "  --base-ucb-c X                     PUCT exploration constant\n"
        "  --base-eps X                       epsilon for epsilon-greedy rollouts\n"
        "  --base-fpu X                       first-play-urgency reduction\n"
        "  --base-reuse 0|1                   tree reuse across moves (default 1 on both sides)\n"
        "  --base-cutoff N                    rollout plies before the static score (0 = full, <0 = none)\n"
        "  --base-cscale X --base-cbonus X    hand-set static score: tanh scale, sequence bonus\n"
        "  --base-j2 X --base-j1 X            hand-set two-/one-eyed jack values\n"
        "  --base-seq-bonus X                 hand-set move score bonus for completing a five\n"
        "  --base-learned-policy 0|1          learned move scores\n"
        "  --base-learned-value 0|1           learned static value\n"
        "  --base-dead-windows 0|1            score dead windows as zero\n"
        "  --base-random-ply-jacks 0|1        let random rollout plies spend jacks\n"
        "  --base-hand-support 0|1            hand support in the learned move scores\n"
        "  --base-prior-temp X                PUCT prior temperature (softmax of score / X)\n"
        "  --elo0 X --elo1 Y                  SPRT bounds in Elo (default 0 / 5)\n"
        "  --alpha X --beta X                 type-I / type-II error rates (default 0.05 / 0.05)\n"
        "  --max-pairs N                      hard cap on game pairs (default 20000)\n"
        "  --workers N                        parallel game-pair workers (default 16)\n"
        "  --seed S                           master RNG seed (default 0xC0FFEEBEEF)\n"
        "  --report-every N                   print a status row every N pairs (default 16)\n"
        "  --identical N                      instead of a match: play N games where base and dev\n"
        "                                     get the same seeds; count positions where their\n"
        "                                     moves differ (0 = behaviour-preserving change) and\n"
        "                                     compare their speed, interleaved move by move\n"
        "  -h, --help                         this message\n"
    );
    std::exit(code);
}

static Args parse_args(int argc, char** argv) {
    Args a;
    auto need = [&](int& i, const std::string& flag) -> const char* {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s: missing value\n", flag.c_str());
            usage_and_exit(2);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        if (f == "-h" || f == "--help") usage_and_exit(0);
        if (f == "--tc") {
            const std::string v = need(i, f);
            if      (v == "stc") { a.base.iters = a.dev.iters = 800;  }
            else if (v == "ltc") { a.base.iters = a.dev.iters = 8000; }
            else { std::fprintf(stderr, "--tc expects stc or ltc\n"); usage_and_exit(2); }
            continue;
        }
        Side* side = f.rfind("--base-", 0) == 0 ? &a.base
                   : f.rfind("--dev-", 0) == 0  ? &a.dev : nullptr;
        if (side) {
            const std::string k = f.substr(side == &a.base ? 7 : 6);
            const char* v = need(i, f);
            if      (k == "iters")            side->iters            = std::atoi(v);
            else if (k == "ms")               side->ms               = std::atof(v);
            else if (k == "ucb-c")            side->ucb_c            = std::atof(v);
            else if (k == "eps")              side->eps              = std::atof(v);
            else if (k == "fpu")              side->fpu              = std::atof(v);
            else if (k == "reuse")            side->reuse            = std::atoi(v);
            else if (k == "cutoff")           side->cutoff           = std::atoi(v);
            else if (k == "cscale")           side->cscale           = std::atof(v);
            else if (k == "cbonus")           side->cbonus           = std::atof(v);
            else if (k == "j2")               side->j2               = std::atof(v);
            else if (k == "j1")               side->j1               = std::atof(v);
            else if (k == "seq-bonus")        side->seq_bonus        = std::atof(v);
            else if (k == "learned-policy")   side->learned_policy   = std::atoi(v);
            else if (k == "learned-value")    side->learned_value    = std::atoi(v);
            else if (k == "dead-windows")     side->dead_windows     = std::atoi(v);
            else if (k == "random-ply-jacks") side->random_ply_jacks = std::atoi(v);
            else if (k == "hand-support")     side->hand_support     = std::atoi(v);
            else if (k == "prior-temp")       side->prior_temp       = std::atof(v);
            else { std::fprintf(stderr, "unknown flag: %s\n", f.c_str()); usage_and_exit(2); }
            continue;
        }
        if      (f == "--elo0")         a.elo0         = std::atof(need(i, f));
        else if (f == "--elo1")         a.elo1         = std::atof(need(i, f));
        else if (f == "--alpha")        a.alpha        = std::atof(need(i, f));
        else if (f == "--beta")         a.beta         = std::atof(need(i, f));
        else if (f == "--max-pairs")    a.max_pairs    = std::atoi(need(i, f));
        else if (f == "--workers")      a.workers      = std::atoi(need(i, f));
        else if (f == "--seed")         a.seed         = std::strtoull(need(i, f), nullptr, 0);
        else if (f == "--report-every") a.report_every = std::atoi(need(i, f));
        else if (f == "--identical")    a.identical    = std::atoi(need(i, f));
        else { std::fprintf(stderr, "unknown flag: %s\n", f.c_str()); usage_and_exit(2); }
    }
    return a;
}

// --- engines ---------------------------------------------------------------

[[noreturn]] static void unsupported(const char* who, const char* what) {
    std::fprintf(stderr, "%s engine has no '%s' setting\n", who, what);
    std::exit(2);
}

// Apply a side's settings to either engine's MCTSConfig. A setting the
// engine doesn't have (an older ref) is an error, not silently dropped.
template <class Cfg>
static Cfg make_config(const Side& s, const char* who) {
    Cfg c{};
    c.n_threads  = 1;                   // game-level parallelism only
    c.tree_reuse = s.reuse.value_or(1) != 0;
    if (s.iters) c.iterations = *s.iters;
    if (s.ms) {
        if constexpr (requires { c.time_ms; c.time_cpu; }) {
            c.time_ms    = *s.ms;
            c.time_cpu   = true;
            c.iterations = s.iters.value_or(0);     // no cap unless given
        } else {
            unsupported(who, "ms");
        }
    }
#define SEQ_SET(field, member)                                               \
    if (s.field) {                                                           \
        if constexpr (requires { c.member; }) c.member = decltype(c.member)(*s.field); \
        else unsupported(who, #field);                                       \
    }
    SEQ_SET(ucb_c,            ucb_c)
    SEQ_SET(eps,              rollout_epsilon)
    SEQ_SET(fpu,              fpu_reduction)
    SEQ_SET(cutoff,           rollout_cutoff)
    SEQ_SET(cscale,           cutoff_scale)
    SEQ_SET(cbonus,           cutoff_seq_bonus)
    SEQ_SET(j2,               jack2_value)
    SEQ_SET(j1,               jack1_value)
    SEQ_SET(seq_bonus,        shaping_seq_bonus)
    SEQ_SET(learned_policy,   learned_policy)
    SEQ_SET(learned_value,    learned_value)
    SEQ_SET(dead_windows,     dead_windows)
    SEQ_SET(random_ply_jacks, random_ply_jacks)
    SEQ_SET(hand_support,     hand_support)
    SEQ_SET(prior_temp,       prior_temp)
#undef SEQ_SET
    return c;
}

template <class Cfg>
static void describe(const char* who, const Cfg& c) {
    std::printf("  %-4s", who);
    if constexpr (requires { c.time_ms; }) {
        if (c.time_ms > 0) std::printf(" ms=%g%s", c.time_ms, c.iterations > 0 ? "" : " (no iter cap)");
    }
    if (c.iterations > 0) std::printf(" iters=%d", c.iterations);
    std::printf(" ucb_c=%.2f eps=%.2f fpu=%.2f reuse=%d cutoff=%d",
                c.ucb_c, c.rollout_epsilon, c.fpu_reduction, int(c.tree_reuse), c.rollout_cutoff);
    if constexpr (requires { c.learned_policy; c.learned_value; }) {
        std::printf(" learned=%d/%d", int(c.learned_policy), int(c.learned_value));
    }
    if constexpr (requires { c.dead_windows; c.random_ply_jacks; }) {
        std::printf(" dead_windows=%d random_ply_jacks=%d",
                    int(c.dead_windows), int(c.random_ply_jacks));
    }
    if constexpr (requires { c.hand_support; c.prior_temp; }) {
        std::printf(" hand_support=%d prior_temp=%.2f", int(c.hand_support), c.prior_temp);
    }
    std::printf("\n");
}

// The current engine.
struct CurEngine {
    using Config = MCTSConfig;
    MCTSEngine e;
    explicit CurEngine(const Config& c) : e(c) {}
    Move suggest(const GameState& s)            { return e.suggest_move(s); }
    void advance(const GameState& s, Move m)    { e.advance(s, m); }
    int  last_iterations() const                { return e.last_stats().iterations; }
};

#ifdef SEQ_REF
// The engine at the ref, driven from the current GameState. Field-by-field
// copy: if the ref's GameState differs, this fails to compile rather than
// passing garbage.
struct RefEngine {
    using Config = seqref::MCTSConfig;
    seqref::MCTSEngine e;
    explicit RefEngine(const Config& c) : e(c) {}

    static seqref::GameState convert(const GameState& s) {
        seqref::GameState r;
        for (int p = 0; p < 2; ++p) {
            r.chips[p].lo  = s.chips[p].lo;  r.chips[p].hi  = s.chips[p].hi;
            r.locked[p].lo = s.locked[p].lo; r.locked[p].hi = s.locked[p].hi;
            for (int i = 0; i < HAND_SIZE; ++i) r.hands[p][i] = s.hands[p][i];
            r.sequences[p]      = s.sequences[p];
            r.dead_card_used[p] = s.dead_card_used[p];
        }
        r.deck.count = s.deck.count;
        std::memcpy(r.deck.data, s.deck.data, sizeof(s.deck.data));
        r.discard.count = s.discard.count;
        std::memcpy(r.discard.data, s.discard.data, sizeof(s.discard.data));
        r.current_player = s.current_player;
        r.done           = s.done;
        r.winner         = s.winner;
        return r;
    }
    Move suggest(const GameState& s) {
        const seqref::Move m = e.suggest_move(convert(s));
        return Move{m.card_idx, m.cell};
    }
    void advance(const GameState& s, Move m) {
        e.advance(convert(s), seqref::Move{m.card_idx, m.cell});
    }
    int last_iterations() const { return e.last_stats().iterations; }
};
using BaseEngine = RefEngine;
#else
using BaseEngine = CurEngine;
#endif
using DevEngine = CurEngine;

// --- one game --------------------------------------------------------------

struct GameResult {
    int       r = 0;                    // +1 dev won, -1 base won, 0 unresolved
    long long iters[2] = {0, 0};        // [base, dev] iterations searched
    long long moves[2] = {0, 0};        // [base, dev] moves that searched
};

static GameResult play_one_game(const BaseEngine::Config& base_cfg,
                                const DevEngine::Config& dev_cfg,
                                int dev_seat, uint64_t state_seed,
                                uint64_t base_mcts_seed, uint64_t dev_mcts_seed)
{
    BaseEngine::Config bc = base_cfg; bc.seed = base_mcts_seed;
    DevEngine::Config  dc = dev_cfg;  dc.seed = dev_mcts_seed;
    BaseEngine base_eng(bc);
    DevEngine  dev_eng(dc);

    GameResult res;
    GameState s; s.reset(state_seed);
    const int MAX_PLIES = 1200;
    int plies = 0;
    while (!s.done && plies < MAX_PLIES) {
        const bool dev_moves = s.current_player == dev_seat;
        Move m;
        int  it;
        if (dev_moves) { m = dev_eng.suggest(s);  it = dev_eng.last_iterations(); }
        else           { m = base_eng.suggest(s); it = base_eng.last_iterations(); }
        if (it > 0) {
            res.iters[dev_moves] += it;
            res.moves[dev_moves] += 1;
        }
        // Report every played move to both engines so tree reuse can
        // re-root at the next search (no-op when tree_reuse is off).
        base_eng.advance(s, m);
        dev_eng.advance(s, m);
        if (!s.make_move(m)) break;
        ++plies;
    }
    res.r = s.winner == -1 ? 0 : s.winner == dev_seat ? +1 : -1;
    return res;
}

// Same seeds on both sides; at every position both engines search (in
// alternating order, so neither always runs on warm caches), and the game
// continues with dev's move. Counts positions where base chose
// differently, and times every search in the searching thread's CPU time.
struct IdenticalResult {
    int       positions = 0, diff = 0;
    double    ms[2]    = {0, 0};        // [base, dev]
    long long iters[2] = {0, 0};
};

static IdenticalResult identical_game(const BaseEngine::Config& base_cfg,
                                      const DevEngine::Config& dev_cfg,
                                      uint64_t state_seed, uint64_t mcts_seed)
{
    BaseEngine::Config bc = base_cfg; bc.seed = mcts_seed;
    DevEngine::Config  dc = dev_cfg;  dc.seed = mcts_seed;
    BaseEngine base_eng(bc);
    DevEngine  dev_eng(dc);
    IdenticalResult res;
    GameState s; s.reset(state_seed);
    for (int ply = 0; !s.done && ply < 1200; ++ply) {
        Move m[2] = {};
        for (int k = 0; k < 2; ++k) {
            const int side = (ply + k) & 1;             // 0 base, 1 dev
            const double t = thread_cpu_ms();
            if (side == 0) { m[0] = base_eng.suggest(s); res.iters[0] += base_eng.last_iterations(); }
            else           { m[1] = dev_eng.suggest(s);  res.iters[1] += dev_eng.last_iterations(); }
            res.ms[side] += thread_cpu_ms() - t;
        }
        ++res.positions;
        if (!(m[0] == m[1])) ++res.diff;
        base_eng.advance(s, m[1]);
        dev_eng.advance(s, m[1]);
        if (!s.make_move(m[1])) break;
    }
    return res;
}

// --- SPRT math -------------------------------------------------------------

static double elo_to_score(double elo) {
    return 1.0 / (1.0 + std::pow(10.0, -elo / 400.0));
}

static double score_to_elo(double s) {
    s = std::clamp(s, 1e-9, 1.0 - 1e-9);
    return -400.0 * std::log10(1.0 / s - 1.0);
}

static double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

struct SprtState {
    // Pentanomial pair counts indexed by pair score * 2 → {0..4}, i.e.
    // LL, LD/DL, DD/WL/LW, WD/DW, WW.
    long long penta[5] = {0,0,0,0,0};
    long long wins = 0, losses = 0, draws = 0;   // underlying single-game tally
    long long iters[2] = {0, 0}, moves[2] = {0, 0};
};

struct SprtReport {
    long long pairs;
    long long wins, losses, draws;
    double mu_pair;        // observed mean pair score (range 0..2)
    double sigma_pair_sq;  // observed variance of pair score
    double llr;
    double upper, lower;
    double elo;
    double elo_lo, elo_hi;
    double los;
};

static SprtReport compute(const SprtState& st, double elo0, double elo1,
                          double alpha, double beta)
{
    SprtReport r{};
    long long N = st.penta[0] + st.penta[1] + st.penta[2] + st.penta[3] + st.penta[4];
    r.pairs  = N;
    r.wins   = st.wins;
    r.losses = st.losses;
    r.draws  = st.draws;
    r.upper  = std::log((1.0 - beta)  / alpha);
    r.lower  = std::log(beta          / (1.0 - alpha));

    if (N == 0) {
        r.mu_pair = 1.0;
        r.sigma_pair_sq = 0.25;
        r.elo = r.elo_lo = r.elo_hi = 0.0;
        r.los = 0.5;
        return r;
    }

    const double sv[5] = {0.0, 0.5, 1.0, 1.5, 2.0};
    double sum = 0.0;
    for (int k = 0; k < 5; ++k) sum += double(st.penta[k]) * sv[k];
    r.mu_pair = sum / double(N);

    double vsum = 0.0;
    for (int k = 0; k < 5; ++k) {
        double d = sv[k] - r.mu_pair;
        vsum += double(st.penta[k]) * d * d;
    }
    r.sigma_pair_sq = vsum / double(N);
    // Guard the early degenerate case where every pair scored identically.
    double s2 = std::max(r.sigma_pair_sq, 1e-9);

    // GSPRT under a normal model of per-pair scores: H0:E[s]=2·score(elo0),
    // H1:E[s]=2·score(elo1). With known μ0,μ1 and plug-in variance s2,
    // LLR = N · (μ1-μ0) · (μ̂ - (μ0+μ1)/2) / σ². Asymptotically equivalent
    // to the BayesElo / logistic LLR Fishtest uses; cleaner to derive.
    double s0_pair = 2.0 * elo_to_score(elo0);
    double s1_pair = 2.0 * elo_to_score(elo1);
    r.llr = double(N) * (s1_pair - s0_pair) *
            (r.mu_pair - 0.5 * (s0_pair + s1_pair)) / s2;

    double per_game = 0.5 * r.mu_pair;
    r.elo = score_to_elo(per_game);
    // Per-pair score variance / N → per-game score variance / (4N).
    double sd_per_game = std::sqrt(s2 / (4.0 * double(N)));
    r.elo_lo = score_to_elo(per_game - 1.96 * sd_per_game);
    r.elo_hi = score_to_elo(per_game + 1.96 * sd_per_game);

    long long W = st.wins, L = st.losses;
    r.los = (W + L == 0) ? 0.5
                          : normal_cdf(double(W - L) / std::sqrt(double(W + L)));
    return r;
}

// --- output ----------------------------------------------------------------

static void print_header(const Args& a, const BaseEngine::Config& bc,
                         const DevEngine::Config& dc) {
#ifdef SEQ_REF
    std::printf("SPRT: base = engine at " SEQ_REF_NAME ", dev = current engine\n");
#else
    std::printf("SPRT: base and dev = current engine\n");
#endif
    describe("base", bc);
    describe("dev", dc);
    std::printf("H0: elo <= %.1f   H1: elo >= %.1f   alpha=%.3f beta=%.3f\n",
                a.elo0, a.elo1, a.alpha, a.beta);
    std::printf("Bounds: LLR in [%.3f, %.3f]   max_pairs=%d   workers=%d\n\n",
                std::log(a.beta / (1.0 - a.alpha)),
                std::log((1.0 - a.beta) / a.alpha),
                a.max_pairs, a.workers);
    std::printf("%6s %5s %5s %5s   %4s %4s %4s %4s %4s   %7s   %7s   %18s   %5s\n",
                "pairs", "W", "L", "D",
                "LL", "LD", "DD", "WD", "WW",
                "LLR", "Elo", "Elo 95% CI", "LOS");
}

static void print_row(const SprtState& st, const SprtReport& r) {
    std::printf("%6lld %5lld %5lld %5lld   %4lld %4lld %4lld %4lld %4lld   "
                "%+7.3f   %+7.2f   %+7.2f .. %+7.2f   %5.3f\n",
                r.pairs, r.wins, r.losses, r.draws,
                st.penta[0], st.penta[1], st.penta[2], st.penta[3], st.penta[4],
                r.llr, r.elo, r.elo_lo, r.elo_hi, r.los);
    std::fflush(stdout);
}

// --- main ------------------------------------------------------------------

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);

    const auto base_cfg = make_config<BaseEngine::Config>(a.base, "base");
    const auto dev_cfg  = make_config<DevEngine::Config>(a.dev, "dev");

    print_header(a, base_cfg, dev_cfg);

    if (a.identical > 0) {
        Xoshiro256pp rng(a.seed);
        std::vector<std::pair<uint64_t, uint64_t>> gseeds(size_t(a.identical));
        for (auto& g : gseeds) { g.first = rng(); g.second = rng(); }
        IdenticalResult total;
        std::mutex mu;
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < std::max(1, std::min(a.workers, a.identical)); ++t) {
            pool.emplace_back([&] {
                for (int g; (g = next.fetch_add(1)) < a.identical; ) {
                    const IdenticalResult r = identical_game(
                        base_cfg, dev_cfg, gseeds[size_t(g)].first, gseeds[size_t(g)].second);
                    std::lock_guard<std::mutex> lock(mu);
                    total.positions += r.positions;
                    total.diff      += r.diff;
                    for (int k = 0; k < 2; ++k) { total.ms[k] += r.ms[k]; total.iters[k] += r.iters[k]; }
                }
            });
        }
        for (auto& th : pool) th.join();
        const double rate[2] = {total.iters[0] / std::max(1e-9, total.ms[0]),
                                total.iters[1] / std::max(1e-9, total.ms[1])};
        std::printf("Identical-move check: %d of %d positions differ over %d games\n",
                    total.diff, total.positions, a.identical);
        std::printf("Speed (iterations per CPU ms): base %.1f, dev %.1f, dev/base %.3f\n",
                    rate[0], rate[1], rate[1] / std::max(1e-9, rate[0]));
        return total.diff == 0 ? 0 : 1;
    }

    // Pre-derive every pair's seeds up-front so the result is reproducible
    // regardless of worker scheduling — same trick compete.cpp uses.
    Xoshiro256pp seed_rng(a.seed);
    struct PairSeeds {
        uint64_t state_seed;
        uint64_t g1_base, g1_dev;
        uint64_t g2_base, g2_dev;
    };
    std::vector<PairSeeds> seeds(a.max_pairs);
    for (int p = 0; p < a.max_pairs; ++p) {
        seeds[p].state_seed = seed_rng();
        seeds[p].g1_base    = seed_rng();
        seeds[p].g1_dev     = seed_rng();
        seeds[p].g2_base    = seed_rng();
        seeds[p].g2_dev     = seed_rng();
    }

    SprtState           state;
    std::mutex          st_mu;
    std::atomic<int>    next_pair{0};
    std::atomic<bool>   stop_flag{false};
    long long           last_reported_at = 0;  // protected by st_mu

    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        for (;;) {
            if (stop_flag.load(std::memory_order_relaxed)) return;
            int p = next_pair.fetch_add(1, std::memory_order_relaxed);
            if (p >= a.max_pairs) return;
            const auto& s = seeds[p];

            const GameResult g1 = play_one_game(base_cfg, dev_cfg, /*dev_seat=*/0,
                                                s.state_seed, s.g1_base, s.g1_dev);
            const GameResult g2 = play_one_game(base_cfg, dev_cfg, /*dev_seat=*/1,
                                                s.state_seed, s.g2_base, s.g2_dev);

            // r ∈ {-1,0,+1} → per-game dev score (r+1)/2; pair sum in {0..2}.
            int bucket = g1.r + g2.r + 2;   // 0..4 by construction

            std::lock_guard<std::mutex> g(st_mu);
            state.penta[bucket]++;
            for (const GameResult* gr : {&g1, &g2}) {
                if      (gr->r > 0) state.wins++;
                else if (gr->r < 0) state.losses++;
                else                state.draws++;
                for (int k = 0; k < 2; ++k) {
                    state.iters[k] += gr->iters[k];
                    state.moves[k] += gr->moves[k];
                }
            }

            long long N = state.penta[0] + state.penta[1] + state.penta[2]
                        + state.penta[3] + state.penta[4];

            if (N >= last_reported_at + a.report_every) {
                last_reported_at = N;
                auto rep = compute(state, a.elo0, a.elo1, a.alpha, a.beta);
                print_row(state, rep);
                if (rep.llr >= rep.upper) {
                    if (!stop_flag.exchange(true))
                        std::printf("==> H1 accepted (dev gains >= %.1f Elo)\n", a.elo1);
                } else if (rep.llr <= rep.lower) {
                    if (!stop_flag.exchange(true))
                        std::printf("==> H0 accepted (dev gains <= %.1f Elo)\n", a.elo0);
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(a.workers);
    for (int t = 0; t < a.workers; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    auto rep = compute(state, a.elo0, a.elo1, a.alpha, a.beta);
    std::printf("\nFinal:\n");
    print_row(state, rep);

    if (rep.llr < rep.upper && rep.llr > rep.lower) {
        std::printf("==> Inconclusive at %lld pairs; "
                    "LLR=%+.3f in (%.3f, %.3f). Re-run with --max-pairs higher.\n",
                    rep.pairs, rep.llr, rep.lower, rep.upper);
    }
    const double ipm[2] = {
        double(state.iters[0]) / double(std::max(1LL, state.moves[0])),
        double(state.iters[1]) / double(std::max(1LL, state.moves[1])),
    };
    std::printf("Iterations per searched move: base %.0f, dev %.0f (dev/base %.3f)\n",
                ipm[0], ipm[1], ipm[0] > 0 ? ipm[1] / ipm[0] : 0.0);
    double total_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("Total wall time: %.1fs (%.3fs/pair)\n",
                total_s, total_s / double(std::max(1LL, rep.pairs)));
    return 0;
}
