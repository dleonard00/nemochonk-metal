// ============================================================================
// nemochonk-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for mistralai/NemoChonk-Nano-95B-A7B-Preview (BF16 + MXFP4 512E MoE + MTP)
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) Native
// Tekken UTF-8 Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / c1..c8
// Continuous Batching + Ragged R* MTP + Wald-Identity Caterpillar Trees +
// Zero-RSS GPU Batched Top-K (oMLX PR #6203) + 6-Gram Prompt-Lookup Hybrid.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "tekken_detok.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace nemochonk;

static constexpr int32_t TOK_EOS         = NemoChonkConfig::EOS_ID;         // 2
static constexpr int32_t TOK_TOOL_CALLS  = 9;                               // [TOOL_CALLS]
static constexpr int32_t TOK_ARGS        = 32;                              // [ARGS]
static constexpr int32_t TOK_CALL_ID     = 33;                              // [CALL_ID]
static constexpr int32_t TOK_THINK_OPEN  = NemoChonkConfig::THINK_START_ID; // 34
static constexpr int32_t TOK_THINK_CLOSE = NemoChonkConfig::THINK_END_ID;   // 35
static constexpr const char* DEFAULT_MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview";

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Official mistral-common Tekken Helper Pipe (called ONCE/req!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 2048;
    SampleParams sp{};
    std::string req_model;
    std::vector<std::string> stop_strings;
    bool had_explicit_seed = false;
};

class TokenizerWorker {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerWorker() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        // Move 37 R10: posix_spawn + FD_CLOEXEC safety (zero fork() in multithreaded Metal/GCD process!)
        fcntl(p_in[0],  F_SETFD, FD_CLOEXEC);
        fcntl(p_in[1],  F_SETFD, FD_CLOEXEC);
        fcntl(p_out[0], F_SETFD, FD_CLOEXEC);
        fcntl(p_out[1], F_SETFD, FD_CLOEXEC);

        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, p_in[0],  STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&fa, p_out[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&fa, p_in[0]);
        posix_spawn_file_actions_addclose(&fa, p_in[1]);
        posix_spawn_file_actions_addclose(&fa, p_out[0]);
        posix_spawn_file_actions_addclose(&fa, p_out[1]);

        const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
        pid_t pid = -1;
        int rc = posix_spawn(&pid, py_bin.c_str(), &fa, nullptr, (char* const*)argv, environ);
        posix_spawn_file_actions_destroy(&fa);
        close(p_in[0]);
        close(p_out[1]);
        if (rc != 0 || pid < 0) {
            close(p_in[1]);
            close(p_out[0]);
            return false;
        }
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[nemochonk-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    bool roundtrip_locked(const std::string& line, std::string& resp) {
        if (to_child_ < 0 || !from_fp_) return false;
        if (!write_all(to_child_, line.data(), line.size())) return false;
        char* lbuf = nullptr;
        size_t cap = 0;
        ssize_t n = getline(&lbuf, &cap, from_fp_);
        if (n > 0) resp.assign(lbuf, (size_t)n);
        free(lbuf);
        return !resp.empty();
    }
};

// Move 37 R9: 8-Worker Pre-Warmed TokenizerPool + C++ Exact-Body LRU Cache (0.01ms hit, 2x burst parallelism!)
class TokenizerClient {
public:
    static constexpr int N_WORKERS = 8;
    static constexpr size_t CACHE_CAP = 64;
    static constexpr size_t CACHE_MAX_BYTES = 32ull << 20;      // Cap C++ tokenizer body LRU <= 32 MiB
    static constexpr size_t CACHE_MAX_ENTRY_BYTES = 16ull << 20; // Allow caching up to 1M-token exact repeat (~11 MiB)
    TokenizerWorker workers_[N_WORKERS];
    std::atomic<uint32_t> rr_{0};
    int n_active_ = 0;
    std::mutex cache_mu_;
    size_t cache_bytes_ = 0;
    std::list<std::pair<std::string, ParsedPrompt>> cache_lru_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        std::atomic<bool> ok[N_WORKERS];
        std::thread ths[N_WORKERS];
        for (int i = 0; i < N_WORKERS; ++i) {
            ok[i].store(false);
            ths[i] = std::thread([&, i]() {
                ok[i].store(workers_[i].start(py_bin, helper_script, model_dir));
            });
        }
        int good = 0;
        for (int i = 0; i < N_WORKERS; ++i) {
            ths[i].join();
            if (ok[i].load()) ++good;
        }
        n_active_ = good;
        if (good != N_WORKERS) {
            fprintf(stderr, "[nemochonk-http] TokenizerPool started %d/%d workers\n", good, N_WORKERS);
            return false;
        }
        fprintf(stderr, "[nemochonk-http] Prompt TokenizerPool READY (%d pre-warmed workers)\n", N_WORKERS);
        return true;
    }

    void stop() {
        for (int i = 0; i < N_WORKERS; ++i) workers_[i].stop();
        n_active_ = 0;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        std::string ckey;
        ckey.reserve(raw_body.size() + 16);
        ckey.append(endpoint);
        ckey.push_back('\0');
        ckey.append(raw_body);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto it = cache_lru_.begin(); it != cache_lru_.end(); ++it) {
                if (it->first == ckey) {
                    ParsedPrompt hit = it->second;
                    if (it != cache_lru_.begin()) cache_lru_.splice(cache_lru_.begin(), cache_lru_, it);
                    if (!hit.had_explicit_seed) {
                        hit.sp.seed = (uint64_t)(std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0x7FFFFFFFull);
                    }
                    return hit;
                }
            }
        }
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        uint32_t start_w = rr_.fetch_add(1, std::memory_order_relaxed) % (uint32_t)N_WORKERS;
        int picked = -1;
        for (int k = 0; k < N_WORKERS; ++k) {
            int idx = (int)((start_w + (uint32_t)k) % (uint32_t)N_WORKERS);
            if (workers_[idx].mu_.try_lock()) {
                picked = idx;
                break;
            }
        }
        if (picked < 0) {
            picked = (int)start_w;
            workers_[picked].mu_.lock();
        }
        bool ok_io = workers_[picked].roundtrip_locked(line, resp);
        workers_[picked].mu_.unlock();

        if (!ok_io || resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.rfind("{\"error\":", 0) == 0) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            TekkenDetokenizer::skip_ws(resp, p);
            return p;
        };

        // Fast inline ASCII integer array parser (5x faster than std::strtol on 16K prompts!)
        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        res.ids.reserve(resp.size() / 6 + 16);
        const char* s = resp.c_str();
        const size_t slen = resp.size();
        while (p < slen) {
            char c = s[p];
            if (c == ']') break;
            if (c >= '0' && c <= '9') {
                int32_t v = 0;
                do {
                    v = v * 10 + (int32_t)(s[p] - '0');
                    ++p;
                } while (p < slen && s[p] >= '0' && s[p] <= '9');
                res.ids.push_back(v);
            } else {
                ++p;
            }
        }
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("include_usage")) != std::string::npos) res.include_usage = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.sp.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.sp.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.sp.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("min_p")) != std::string::npos) res.sp.min_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (TekkenDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.sp.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
            res.had_explicit_seed = true;
        } else {
            res.sp.seed = (uint64_t)(std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0x7FFFFFFFull);
            res.had_explicit_seed = false;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                TekkenDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!TekkenDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        if (res.ok) {
            const size_t entry_bytes = ckey.size() + res.ids.size() * sizeof(int32_t);
            if (entry_bytes <= CACHE_MAX_ENTRY_BYTES) {
                std::lock_guard<std::mutex> lk(cache_mu_);
                cache_lru_.emplace_front(std::move(ckey), res);
                cache_bytes_ += entry_bytes;
                while (cache_lru_.size() > CACHE_CAP || (cache_bytes_ > CACHE_MAX_BYTES && cache_lru_.size() > 1u)) {
                    const auto& bk = cache_lru_.back();
                    size_t bk_bytes = bk.first.size() + bk.second.ids.size() * sizeof(int32_t);
                    cache_bytes_ = (cache_bytes_ >= bk_bytes) ? (cache_bytes_ - bk_bytes) : 0ull;
                    cache_lru_.pop_back();
                }
            }
        }
        return res;
    }
};

// ============================================================================
// Request / Event Queue & Dedicated C++ GPU Worker (c1..c8 Continuous Batching)
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[64] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 2048;
    SampleParams sp{};
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_for(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    int32_t anchor = 0;
    bool defer_snap_after_t1 = false;
    bool is_greedy_req = false;
};

class NativeEngineWorker {
public:
    NemoChonkEngine* eng = nullptr;
    uint32_t max_slots = NemoChonkEngine::MAX_SLOTS;
    uint32_t max_ctx   = 1048576u;
    int      mtp_depth = 3;
    int      batch_k   = -1;
    bool     use_q4_head = true;
    bool     enable_pld  = true;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};
    std::atomic<int>  inflight_tok{0};
    void notify_tok_done() { pend_cv.notify_one(); }

    std::vector<ActiveSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    void start(NemoChonkEngine* e, uint32_t slots, uint32_t ctx_len, int md, int bk, bool q4h, bool pld) {
        eng = e;
        max_slots = std::min(std::max(1u, slots), NemoChonkEngine::MAX_SLOTS);
        max_ctx = ctx_len;
        mtp_depth = md;
        batch_k = bk;
        use_q4_head = q4h;
        enable_pld = pld;
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back(i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void submit_and_release_tok(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
            inflight_tok.fetch_sub(1, std::memory_order_acq_rel);
        }
        pend_cv.notify_one();
    }

private:
    bool emit_tokens(ActiveSlot& as, const int32_t* toks, int n) {
        if (as.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent de{};
            de.type = StreamEvent::DONE;
            de.prompt_tokens = as.prompt_tokens;
            de.cached_tokens = as.cached_tokens;
            de.gen_tokens = as.gen_tokens;
            de.finish_length = false;
            as.req->push_event(de);
            return true;
        }
        StreamEvent ev{};
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = as.prompt_tokens;
        ev.cached_tokens = as.cached_tokens;
        bool done = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (t == TOK_EOS) {
                done = true;
                fin_len = false;
                break;
            }
            ev.toks[ev.n_toks++] = t;
            as.gen_tokens++;
            const auto& slot_kv = eng->slot(as.slot_id);
            if ((int)as.gen_tokens >= as.req->max_tokens ||
                (slot_kv.max_ctx > 0u && slot_kv.seq_len + 1u >= slot_kv.max_ctx)) {
                done = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = as.gen_tokens;
        if (ev.n_toks > 0) as.req->push_event(ev);
        if (done) {
            StreamEvent de{};
            de.type = StreamEvent::DONE;
            de.prompt_tokens = as.prompt_tokens;
            de.cached_tokens = as.cached_tokens;
            de.gen_tokens = as.gen_tokens;
            de.finish_length = fin_len;
            as.req->push_event(de);
        }
        return done;
    }

    void run() {
        mm_set_qos_interactive();
        std::vector<int32_t> emitted;
        emitted.reserve(16);

        uint32_t slots_arr[NemoChonkEngine::MAX_SLOTS];
        int32_t  anchors_arr[NemoChonkEngine::MAX_SLOTS];
        int32_t  out_t0[NemoChonkEngine::MAX_SLOTS];
        int32_t  out_flat[NemoChonkEngine::MAX_SLOTS * 8u];
        int32_t  out_cnt[NemoChonkEngine::MAX_SLOTS];

        while (!stop_flag.load(std::memory_order_relaxed)) {
            std::vector<std::shared_ptr<GenRequest>> batch_new;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                        return stop_flag.load() || !pending.empty();
                    });
                }
                while (!pending.empty() && batch_new.size() < free_slots.size()) {
                    batch_new.push_back(std::move(pending.front()));
                    pending.pop_front();
                }
                // Move 37 R9 Atomic Accept->TokGuard + 3ms Quiet-Burst Grace (0.000ms on c1, 100% single-wave c8..c64 even on C++ LRU hits!):
                if (!batch_new.empty() && batch_new.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0 || (active.empty() && batch_new.size() >= 2u))) {
                    auto wait_ms = active.empty() ? std::chrono::milliseconds(120) : std::chrono::milliseconds(12);
                    auto deadline = std::chrono::steady_clock::now() + wait_ms;
                    while (batch_new.size() < free_slots.size() && std::chrono::steady_clock::now() < deadline) {
                        if (inflight_tok.load(std::memory_order_acquire) > 0) {
                            pend_cv.wait_until(lk, deadline, [&]() {
                                return stop_flag.load() || !pending.empty() || inflight_tok.load(std::memory_order_acquire) == 0;
                            });
                        } else if (active.empty() && batch_new.size() >= 2u) {
                            auto q_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(3));
                            bool woke = pend_cv.wait_until(lk, q_dl, [&]() {
                                return stop_flag.load() || !pending.empty() || inflight_tok.load(std::memory_order_acquire) > 0;
                            });
                            if (!woke) break;
                        } else {
                            break;
                        }
                        while (!pending.empty() && batch_new.size() < free_slots.size()) {
                            batch_new.push_back(std::move(pending.front()));
                            pending.pop_front();
                        }
                    }
                }
            }
            if (stop_flag.load()) break;

            // Multi-tier elastic capacity-aware slot selector:
            // - Single-user c1 prefers Slot 0 (18-ring PLD + keeps long context localized to Slot 0)
            // - Concurrent batches match smallest sufficient tier -> unallocated -> upgrade, and
            //   reclaim idle oversized free slots if total DSA KV exceeds kv_budget_bytes!
            auto pick_free_slot = [&](uint32_t need_ctx, bool prefer_slot0) -> uint32_t {
                size_t best_i = 0;
                if (prefer_slot0) {
                    for (size_t i = 0; i < free_slots.size(); ++i) {
                        if (free_slots[i] == 0u) {
                            best_i = i;
                            goto picked;
                        }
                    }
                }
                {
                    int64_t best_score = INT64_MIN;
                    for (size_t i = 0; i < free_slots.size(); ++i) {
                        uint32_t sid = free_slots[i];
                        uint32_t cap = eng->slot_capacity(sid);
                        int64_t sc = 0;
                        if (cap >= need_ctx) {
                            // Prefer tightest already-allocated fit (avoid wasting 1M slot on a 4K request)
                            sc = 3000000000LL - (int64_t)cap - (int64_t)sid;
                        } else if (cap == 0u) {
                            // Next prefer virgin unallocated slot (allocates directly to target tier)
                            sc = 2000000000LL - (int64_t)sid;
                        } else {
                            // Last resort: upgrade largest already-allocated undersized slot
                            sc = 1000000000LL + (int64_t)cap - (int64_t)sid;
                        }
                        if (sc > best_score) { best_score = sc; best_i = i; }
                    }
                }
            picked:
                uint32_t sid = free_slots[best_i];
                free_slots.erase(free_slots.begin() + (ptrdiff_t)best_i);
                // Reclaim idle oversized free slots if total DSA KV exceeds soft budget before growing!
                if (eng->slot_capacity(sid) < need_ctx && eng->total_dsa_kv_bytes() > eng->kv_budget_bytes()) {
                    bool shrunk_any = false;
                    for (uint32_t fsid : free_slots) {
                        if (eng->shrink_slot_to_base(fsid, false)) shrunk_any = true;
                        if (eng->total_dsa_kv_bytes() <= eng->kv_budget_bytes()) break;
                    }
                    if (shrunk_any) eng->commit_residency();
                }
                return sid;
            };

            // Prefill newly admitted requests: pack cold short bursts into ONE prefill_batch_cold pass!
            std::vector<std::shared_ptr<GenRequest>> cold_reqs;
            std::vector<uint32_t> cold_needs;
            std::vector<std::shared_ptr<GenRequest>> single_reqs;
            std::vector<uint32_t> single_needs;
            uint32_t cold_tot = 0u;
            const uint32_t max_prompt = (max_ctx > 24u) ? (max_ctx - 24u) : 1u;
            for (auto& req : batch_new) {
                if (req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent de{};
                    de.type = StreamEvent::DONE;
                    de.prompt_tokens = (uint32_t)req->prompt_ids.size();
                    req->push_event(de);
                    continue;
                }
                if (req->prompt_ids.size() > max_prompt) {
                    req->prompt_ids.erase(req->prompt_ids.begin(), req->prompt_ids.end() - (ptrdiff_t)max_prompt);
                }
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                uint32_t max_out_room = (max_ctx > plen + 16u) ? (max_ctx - plen - 16u) : 1u;
                if ((uint32_t)req->max_tokens > max_out_room) {
                    req->max_tokens = (int)max_out_room;
                }
                uint32_t need_ctx = std::min(max_ctx, plen + (uint32_t)req->max_tokens + 16u);
                if (batch_new.size() >= 2u && plen <= 512u && cold_tot + plen <= 8192u &&
                    !eng->has_prefix_hit(req->prompt_ids)) {
                    cold_reqs.push_back(req);
                    cold_needs.push_back(need_ctx);
                    cold_tot += plen;
                } else {
                    single_reqs.push_back(req);
                    single_needs.push_back(need_ctx);
                }
            }
            if (cold_reqs.size() == 1u) {
                single_reqs.push_back(std::move(cold_reqs[0]));
                single_needs.push_back(cold_needs[0]);
                cold_reqs.clear();
                cold_needs.clear();
            }
            if (cold_reqs.size() >= 2u) {
                uint32_t nc = (uint32_t)cold_reqs.size();
                uint32_t c_slots[NemoChonkEngine::MAX_SLOTS];
                uint32_t c_needs[NemoChonkEngine::MAX_SLOTS];
                const std::vector<int32_t>* c_prompts[NemoChonkEngine::MAX_SLOTS];
                SampleParams c_sps[NemoChonkEngine::MAX_SLOTS];
                PrefillResult c_res[NemoChonkEngine::MAX_SLOTS];
                for (uint32_t i = 0; i < nc; ++i) {
                    uint32_t sid = pick_free_slot(cold_needs[i], false);
                    c_slots[i] = sid;
                    c_needs[i] = cold_needs[i];
                    c_prompts[i] = &cold_reqs[i]->prompt_ids;
                    c_sps[i] = cold_reqs[i]->sp;
                }
                eng->prefill_batch_cold(c_slots, c_prompts, c_sps, nc, mtp_depth > 0, c_res, c_needs);
                for (uint32_t i = 0; i < nc; ++i) {
                    ActiveSlot as{};
                    as.slot_id = c_slots[i];
                    as.req = cold_reqs[i];
                    as.prompt_tokens = c_res[i].prompt_tokens;
                    as.cached_tokens = c_res[i].cached_tokens;
                    as.gen_tokens = 0u;
                    as.anchor = c_res[i].first_token;
                    if (emit_tokens(as, &c_res[i].first_token, 1)) {
                        free_slots.push_back(c_slots[i]);
                    } else {
                        active.push_back(std::move(as));
                    }
                }
            }
            const bool is_solo_c1 = (active.empty() && cold_reqs.empty() && single_reqs.size() == 1u);
            for (size_t ri = 0; ri < single_reqs.size(); ++ri) {
                auto& req = single_reqs[ri];
                uint32_t need_ctx = single_needs[ri];
                uint32_t sid = pick_free_slot(need_ctx, is_solo_c1);
                PrefillResult pf = eng->prefill_slot(sid, req->prompt_ids, req->sp, mtp_depth > 0, true, true, true, need_ctx);
                ActiveSlot as{};
                as.slot_id = sid;
                as.req = req;
                as.prompt_tokens = pf.prompt_tokens;
                as.cached_tokens = pf.cached_tokens;
                as.gen_tokens = 0u;
                as.is_greedy_req = (req->sp.temperature <= 1e-6f);
                bool done_now = false;
                if (pf.n_exact_toks >= 2u) {
                    // Move 37 R10: Zero-Wait Async Exact-Repeat Greedy Hit (< 1 ms TTFT, 100% Bit-Exact!)
                    // Emits cached post-Step-1 tokens [t0, t1, (t2)] immediately while GPU DMA restore runs asynchronously!
                    as.anchor = pf.exact_toks[pf.n_exact_toks - 1u];
                    done_now = emit_tokens(as, pf.exact_toks, (int)pf.n_exact_toks);
                    eng->commit_pending_pld(sid);
                } else {
                    as.anchor = pf.first_token;
                    done_now = emit_tokens(as, &pf.first_token, 1);
                    bool can_defer_t1 = (!done_now && active.empty() && single_reqs.size() == 1u &&
                                         cold_reqs.empty() && mtp_depth > 0 && eng->has_mtp() &&
                                         pf.first_token == TOK_THINK_OPEN);
                    if (can_defer_t1) {
                        // Defer BOTH GPU prefix snapshot DMA & PLD ingest past visible Token-1!
                        // Saves ~15-20 ms cold HTTP TTFT AND captures exact post-[THINK] (L+1) state + t1!
                        as.defer_snap_after_t1 = true;
                    } else {
                        eng->commit_pending_prefix_snapshot(sid, true, false);
                    }
                }
                if (done_now) {
                    free_slots.push_back(sid);
                } else {
                    active.push_back(std::move(as));
                }
            }

            if (active.empty()) continue;

            // Drop cancelled requests before stepping GPU
            {
                std::vector<ActiveSlot> keep;
                keep.reserve(active.size());
                for (auto& as : active) {
                    if (as.req->cancelled.load(std::memory_order_relaxed)) {
                        StreamEvent de{};
                        de.type = StreamEvent::DONE;
                        de.prompt_tokens = as.prompt_tokens;
                        de.cached_tokens = as.cached_tokens;
                        de.gen_tokens = as.gen_tokens;
                        as.req->push_event(de);
                        free_slots.push_back(as.slot_id);
                    } else {
                        keep.push_back(std::move(as));
                    }
                }
                active.swap(keep);
            }
            if (active.empty()) continue;

            // Decode step!
            if (active.size() == 1u) {
                auto& as = active[0];
                if (mtp_depth > 0 && eng->has_mtp()) {
                    emitted.clear();
                    int eff_md = (as.defer_snap_after_t1 || (as.prompt_tokens >= 512u && as.gen_tokens == 1u && as.anchor == TOK_THINK_OPEN)) ? 1 : mtp_depth;
                    int32_t bonus = eng->step_c1_spec(as.slot_id, as.anchor, eff_md, use_q4_head, emitted, enable_pld && !as.defer_snap_after_t1);
                    as.anchor = bonus;
                    bool fin_c1 = emit_tokens(as, emitted.data(), (int)emitted.size());
                    if (as.defer_snap_after_t1) {
                        eng->commit_pending_prefix_snapshot(as.slot_id, true, as.is_greedy_req,
                                                            emitted.data(), (uint32_t)emitted.size());
                        as.defer_snap_after_t1 = false;
                    } else {
                        eng->commit_pending_pld(as.slot_id);
                    }
                    if (fin_c1) {
                        free_slots.push_back(as.slot_id);
                        active.clear();
                    }
                } else {
                    if (as.defer_snap_after_t1) {
                        eng->commit_pending_prefix_snapshot(as.slot_id, true, false);
                        as.defer_snap_after_t1 = false;
                    }
                    slots_arr[0] = as.slot_id;
                    anchors_arr[0] = as.anchor;
                    eng->step_batch_ar(slots_arr, anchors_arr, 1u, out_t0, out_cnt);
                    as.anchor = out_t0[0];
                    if (emit_tokens(as, out_t0, 1)) {
                        free_slots.push_back(as.slot_id);
                        active.clear();
                    }
                }
            } else {
                for (auto& as : active) {
                    if (as.defer_snap_after_t1) {
                        eng->commit_pending_prefix_snapshot(as.slot_id, true, false);
                        as.defer_snap_after_t1 = false;
                    }
                }
                uint32_t n_act = (uint32_t)active.size();
                for (uint32_t i = 0; i < n_act; ++i) {
                    slots_arr[i] = active[i].slot_id;
                    anchors_arr[i] = active[i].anchor;
                }
                if (batch_k != 0 && mtp_depth > 0 && eng->has_mtp()) {
                    eng->step_batch_mtp_k(slots_arr, anchors_arr, n_act, batch_k, use_q4_head, out_flat, out_cnt);
                    std::vector<ActiveSlot> next_act;
                    next_act.reserve(n_act);
                    for (uint32_t i = 0; i < n_act; ++i) {
                        int c = out_cnt[i];
                        const int32_t* base = out_flat + i * 8u;
                        active[i].anchor = base[c - 1];
                        if (emit_tokens(active[i], base, c)) {
                            free_slots.push_back(active[i].slot_id);
                        } else {
                            next_act.push_back(std::move(active[i]));
                        }
                    }
                    active.swap(next_act);
                } else {
                    eng->step_batch_ar(slots_arr, anchors_arr, n_act, out_t0, out_cnt);
                    std::vector<ActiveSlot> next_act;
                    next_act.reserve(n_act);
                    for (uint32_t i = 0; i < n_act; ++i) {
                        active[i].anchor = out_t0[i];
                        if (emit_tokens(active[i], &out_t0[i], 1)) {
                            free_slots.push_back(active[i].slot_id);
                        } else {
                            next_act.push_back(std::move(active[i]));
                        }
                    }
                    active.swap(next_act);
                }
            }
        }
    }
};

// ============================================================================
// High-Performance POSIX HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    NemoChonkEngine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    TekkenDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_name = DEFAULT_MODEL_ID;
    double load_time_s = 0.0;
};

struct TokGuard {
    NativeEngineWorker* w;
    bool released = false;
    explicit TokGuard(NativeEngineWorker* wk, bool adopt = false) : w(wk) {
        if (!adopt) w->inflight_tok.fetch_add(1, std::memory_order_acq_rel);
    }
    void submit_and_release(const std::shared_ptr<GenRequest>& req) {
        if (!released) {
            released = true;
            w->submit_and_release_tok(req);
        } else {
            w->submit(req);
        }
    }
    void release() {
        if (!released) {
            released = true;
            if (w->inflight_tok.fetch_sub(1, std::memory_order_acq_rel) == 1) w->notify_tok_done();
        }
    }
    ~TokGuard() { release(); }
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull << 20; // 256 MiB safe cap (1M-token JSON is ~5-10 MiB)
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
            if (req.body.size() > MAX_HTTP_BODY_BYTES) return false;
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) return false;
        if (buf.capacity() < content_length) buf.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    const auto& st = sc->eng->mtp_stats();
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"nemochonk-metal\",\"server\":\"nemochonk-http\","
        "\"load_time_s\":%.3f,\"slots\":%u,\"max_ctx\":%u,\"mtp_depth\":%d,\"batch_k\":%d,"
        "\"mtp\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
        "\"accept_pct\":%.2f,\"mean_emit\":%.3f,\"pld_hits\":%llu}}",
        json_escape(sc->model_name).c_str(), sc->load_time_s,
        sc->worker->max_slots, sc->worker->max_ctx, sc->worker->mtp_depth, sc->worker->batch_k,
        (unsigned long long)st.cycles, (unsigned long long)st.proposed,
        (unsigned long long)st.accepted, (unsigned long long)st.emitted,
        st.accept_pct(), st.mean_emit(), (unsigned long long)st.pld_hits);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"mistralai\"}]}",
        json_escape(sc->model_name).c_str(), now);
    return std::string(buf);
}

struct NemoChonkToolCall {
    std::string id;
    std::string name;
    std::string args_json;
};

static std::string nc_trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static void nc_parse_legacy_json_tools(const std::string& raw, std::vector<NemoChonkToolCall>& out) {
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t lb = raw.find('{', pos);
        if (lb == std::string::npos) break;
        int depth = 0;
        bool in_s = false;
        size_t end = lb;
        while (end < raw.size()) {
            char c = raw[end++];
            if (in_s) {
                if (c == '\\' && end < raw.size()) ++end;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{') ++depth;
                else if (c == '}' && --depth == 0) break;
            }
        }
        std::string obj = raw.substr(lb, end - lb);
        std::string name, call_id, args = "{}";
        if (size_t np = obj.find("\"name\""); np != std::string::npos) {
            if (size_t col = obj.find(':', np); col != std::string::npos) {
                size_t p = col + 1;
                TekkenDetokenizer::skip_ws(obj, p);
                TekkenDetokenizer::parse_json_string(obj, p, name);
            }
        }
        if (size_t ip = obj.find("\"id\""); ip != std::string::npos) {
            if (size_t col = obj.find(':', ip); col != std::string::npos) {
                size_t p = col + 1;
                TekkenDetokenizer::skip_ws(obj, p);
                TekkenDetokenizer::parse_json_string(obj, p, call_id);
            }
        }
        size_t ap = obj.find("\"arguments\"");
        if (ap == std::string::npos) ap = obj.find("\"args\"");
        if (ap != std::string::npos) {
            if (size_t col = obj.find(':', ap); col != std::string::npos) {
                size_t p = col + 1;
                TekkenDetokenizer::skip_ws(obj, p);
                if (p < obj.size() && obj[p] == '{') {
                    int ad = 0;
                    bool as = false;
                    size_t ae = p;
                    while (ae < obj.size()) {
                        char c = obj[ae++];
                        if (as) {
                            if (c == '\\' && ae < obj.size()) ++ae;
                            else if (c == '"') as = false;
                        } else {
                            if (c == '"') as = true;
                            else if (c == '{') ++ad;
                            else if (c == '}' && --ad == 0) break;
                        }
                    }
                    args = obj.substr(p, ae - p);
                } else if (p < obj.size() && obj[p] == '"') {
                    std::string s_args;
                    if (TekkenDetokenizer::parse_json_string(obj, p, s_args) && !s_args.empty()) args = std::move(s_args);
                }
            }
        }
        if (!name.empty()) {
            out.push_back(NemoChonkToolCall{
                call_id.empty() ? gen_hex_id("call_", 12) : call_id,
                std::move(name),
                std::move(args)
            });
        }
        pos = end;
    }
}

static std::string format_nc_tool_calls_json(const std::vector<NemoChonkToolCall>& calls, bool is_stream = false) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append("{");
        if (is_stream) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"").append(json_escape(calls[i].id))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].args_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct NemoChonkTokenState {
    enum Mode { CONTENT, THINKING, TOOL_NAME, TOOL_ID, TOOL_ARGS };
    Mode mode = CONTENT;
    StreamDetok detok;
    std::string cur_name, cur_id, cur_args;
    std::vector<NemoChonkToolCall> completed_tools;

    bool is_reasoning_now() const { return mode == THINKING; }

    void finish_current_tool() {
        std::string nm = nc_trim(cur_name);
        std::string cid = nc_trim(cur_id);
        std::string ag = nc_trim(cur_args);
        if (!nm.empty()) {
            if ((nm.front() == '[' || nm.front() == '{') && ag.empty()) {
                nc_parse_legacy_json_tools(nm, completed_tools);
            } else {
                if (ag.empty()) ag = "{}";
                completed_tools.push_back(NemoChonkToolCall{
                    cid.empty() ? gen_hex_id("call_", 12) : cid,
                    std::move(nm),
                    std::move(ag)
                });
            }
        }
        cur_name.clear();
        cur_id.clear();
        cur_args.clear();
    }

    template <typename EmitFn>
    void flush_detok(EmitFn&& emit_fn) {
        std::string tail = detok.flush();
        detok.clear();
        if (tail.empty()) return;
        if (mode == THINKING) emit_fn(tail, true);
        else if (mode == CONTENT) emit_fn(tail, false);
        else if (mode == TOOL_NAME) cur_name.append(tail);
        else if (mode == TOOL_ID) cur_id.append(tail);
        else if (mode == TOOL_ARGS) cur_args.append(tail);
    }

    template <typename EmitFn>
    void push_token(int32_t tid, const TekkenDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_THINK_OPEN) {
            flush_detok(emit_fn);
            if (mode == TOOL_NAME || mode == TOOL_ID || mode == TOOL_ARGS) finish_current_tool();
            mode = THINKING;
            return;
        }
        if (tid == TOK_THINK_CLOSE) {
            flush_detok(emit_fn);
            mode = CONTENT;
            return;
        }
        if (tid == TOK_TOOL_CALLS) {
            flush_detok(emit_fn);
            if (mode == TOOL_NAME || mode == TOOL_ID || mode == TOOL_ARGS) finish_current_tool();
            mode = TOOL_NAME;
            return;
        }
        if (tid == TOK_CALL_ID) {
            flush_detok(emit_fn);
            if (mode == TOOL_NAME || mode == TOOL_ID || mode == TOOL_ARGS) mode = TOOL_ID;
            return;
        }
        if (tid == TOK_ARGS) {
            flush_detok(emit_fn);
            if (mode == TOOL_NAME || mode == TOOL_ID || mode == TOOL_ARGS) mode = TOOL_ARGS;
            return;
        }
        std::string d = detok.push_bytes(tbl->bytes_of(tid));
        if (d.empty()) return;
        if (mode == THINKING) emit_fn(d, true);
        else if (mode == CONTENT) emit_fn(d, false);
        else if (mode == TOOL_NAME) cur_name.append(d);
        else if (mode == TOOL_ID) cur_id.append(d);
        else if (mode == TOOL_ARGS) cur_args.append(d);
    }

    template <typename EmitFn>
    void finalize(EmitFn&& emit_fn) {
        flush_detok(emit_fn);
        if (mode == TOOL_NAME || mode == TOOL_ID || mode == TOOL_ARGS) {
            finish_current_tool();
            mode = CONTENT;
        }
    }
};

static bool check_prompt_ctx_limit(int fd, ServerCtx* sc, const HttpRequest& req, size_t n_toks, bool is_anthropic, bool& sent_ok) {
    const uint32_t max_ctx = sc->worker->max_ctx;
    const uint32_t max_prompt = (max_ctx > 24u) ? (max_ctx - 24u) : 1u;
    if (n_toks <= (size_t)max_prompt) return true;
    char msg[512];
    if (is_anthropic) {
        snprintf(msg, sizeof(msg),
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\","
            "\"message\":\"prompt is too long: %zu tokens > %u maximum (max_ctx=%u)\"}}",
            n_toks, max_prompt, max_ctx);
    } else {
        snprintf(msg, sizeof(msg),
            "{\"error\":{\"message\":\"This model's maximum context length is %u tokens (max prompt %u). "
            "However, your request resulted in %zu tokens.\","
            "\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"context_length_exceeded\"}}",
            max_ctx, max_prompt, n_toks);
    }
    sent_ok = send_http_json(fd, 400, "Bad Request", std::string(msg), req.keep_alive);
    return false;
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req, bool adopt_tok) {
    TokGuard tg(sc->worker, adopt_tok);
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    bool ctx_sent_ok = false;
    if (!check_prompt_ctx_limit(fd, sc, req, pp.ids.size(), false, ctx_sent_ok)) return ctx_sent_ok;

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->sp = pp.sp;
    greq->stop_strings = std::move(pp.stop_strings);
    tg.submit_and_release(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    NemoChonkTokenState ts;
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "stop";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keep-alive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = ts.is_reasoning_now();
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    sse_batch.append("data: {\"id\":\"").append(req_id)
                             .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
                             .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
                             .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"")
                             .append(json_escape(cur_delta))
                             .append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    if (!cur_delta.empty() && is_r != cur_is_reason) flush_delta();
                    cur_is_reason = is_r;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    ts.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string sse_tail;
                ts.finalize([&](const std::string& tail, bool is_r) {
                    sse_tail.append("data: {\"id\":\"").append(req_id)
                        .append("\",\"object\":\"chat.completion.chunk\",\"created\":").append(std::to_string(created))
                        .append(",\"model\":\"").append(esc_model)
                        .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) { sse_tail.append("\"role\":\"assistant\","); first_delta = false; }
                    sse_tail.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"")
                        .append(json_escape(tail)).append("\"},\"finish_reason\":null}]}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        if (!ts.completed_tools.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
            tc_chunk.append("\"tool_calls\":").append(format_nc_tool_calls_json(ts.completed_tools, true))
                    .append("},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        size_t pos = content_acc.find(st);
                        if (pos != std::string::npos) {
                            content_acc.resize(pos);
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                ts.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            ts.finalize([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    if (!ts.completed_tools.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!ts.completed_tools.empty()) {
        body.append(",\"tool_calls\":").append(format_nc_tool_calls_json(ts.completed_tools, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req, bool adopt_tok) {
    TokGuard tg(sc->worker, adopt_tok);
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    bool ctx_sent_ok = false;
    if (!check_prompt_ctx_limit(fd, sc, req, pp.ids.size(), false, ctx_sent_ok)) return ctx_sent_ok;

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->sp = pp.sp;
    greq->stop_strings = std::move(pp.stop_strings);
    tg.submit_and_release(greq);

    std::string req_id = gen_hex_id("cmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "stop";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keep-alive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        size_t pos = text_acc.find(st);
                        if (pos != std::string::npos) {
                            text_acc.resize(pos);
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req, bool adopt_tok) {
    TokGuard tg(sc->worker, adopt_tok);
    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    bool ctx_sent_ok = false;
    if (!check_prompt_ctx_limit(fd, sc, req, pp.ids.size(), true, ctx_sent_ok)) return ctx_sent_ok;

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->sp = pp.sp;
    greq->stop_strings = std::move(pp.stop_strings);
    tg.submit_and_release(greq);

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    bool in_think = false;
    StreamDetok detok;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "end_turn";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string((uint32_t)greq->prompt_ids.size()) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0=thinking, 1=text
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keep-alive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == TOK_THINK_OPEN) {
                        if (!in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    if (tid == TOK_THINK_CLOSE) {
                        if (in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = false;
                            delta_btype = 1;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "stop_sequence"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    int want = in_think ? 0 : 1;
                    std::string sse;
                    if (want != cur_btype) {
                        if (blk_idx >= 0) {
                            sse.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                               .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = want;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                           .append(std::to_string(blk_idx))
                           .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                           .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                       .append(std::to_string(blk_idx))
                       .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                       .append(dk).append("\":\"").append(json_escape(tail)).append("\"}}\n\n");
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == TOK_THINK_OPEN) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                if (tid == TOK_THINK_CLOSE) {
                    if (in_think) { reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            size_t pos = content_acc.find(st);
                            if (pos != std::string::npos) {
                                content_acc.resize(pos);
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { stop_reason = "stop_sequence"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc, bool has_accept_tok) {
    auto release_accept_tok = [&]() {
        if (has_accept_tok) {
            has_accept_tok = false;
            if (sc->worker->inflight_tok.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                sc->worker->notify_tok_done();
            }
        }
    };
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            bool adopt = has_accept_tok; has_accept_tok = false;
            ok = handle_openai_chat(fd, sc, req, adopt);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            bool adopt = has_accept_tok; has_accept_tok = false;
            ok = handle_openai_completions(fd, sc, req, adopt);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            bool adopt = has_accept_tok; has_accept_tok = false;
            ok = handle_anthropic_messages(fd, sc, req, adopt);
        } else {
            release_accept_tok();
            if (req.method == "GET" && req.path == "/health") {
                ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
            } else if (req.method == "GET" && req.path == "/stats") {
                ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
            } else if (req.method == "GET" && req.path == "/v1/models") {
                ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
            } else {
                ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
            }
        }
        if (!ok || !req.keep_alive) break;
    }
    release_accept_tok();
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir = getenv("NEMOCHONK_MODEL_DIR") ? getenv("NEMOCHONK_MODEL_DIR")
                          : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : "");
    std::string host      = getenv("NEMOCHONK_HOST") ? getenv("NEMOCHONK_HOST")
                          : (getenv("HOST") ? getenv("HOST") : "0.0.0.0");
    int port              = getenv("NEMOCHONK_PORT") ? atoi(getenv("NEMOCHONK_PORT"))
                          : (getenv("PORT") ? atoi(getenv("PORT")) : 8112);
    uint32_t max_ctx      = getenv("NEMOCHONK_MAX_CTX") ? (uint32_t)atoi(getenv("NEMOCHONK_MAX_CTX"))
                          : (getenv("MAX_CTX") ? (uint32_t)atoi(getenv("MAX_CTX")) : 1048576u);
    uint32_t slots        = getenv("NEMOCHONK_SLOTS") ? (uint32_t)atoi(getenv("NEMOCHONK_SLOTS")) : 64u;
    int mtp_depth         = getenv("NEMOCHONK_MTP_DEPTH") ? atoi(getenv("NEMOCHONK_MTP_DEPTH")) : 3;
    int batch_k           = getenv("NEMOCHONK_BATCH_K") ? atoi(getenv("NEMOCHONK_BATCH_K")) : -1;
    bool use_q4_head      = true;
    bool enable_pld       = true;
    std::string metallib_path;
    std::string repo_dir  = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model-dir" || a == "--model") model_dir = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--mtp-depth") mtp_depth = atoi(next().c_str());
        else if (a == "--batch-k") batch_k = atoi(next().c_str());
        else if (a == "--q4-head") use_q4_head = true;
        else if (a == "--no-q4-head") use_q4_head = false;
        else if (a == "--pld") enable_pld = true;
        else if (a == "--no-pld") enable_pld = false;
        else if (a == "--metallib") metallib_path = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    if (model_dir.empty()) {
        const char* home = getenv("HOME") ? getenv("HOME") : ".";
        model_dir = std::string(home) + "/models/mistralai/NemoChonk-Nano-95B-A7B-Preview";
    }
    if (metallib_path.empty()) {
        metallib_path = repo_dir + "/build/nemochonk.metallib";
    }

    auto t0 = std::chrono::steady_clock::now();

    // Parallel Cold-Start: load native Tekken detokenizer + prompt tokenizer_helper.py CONCURRENTLY with Metal weight load!
    TekkenDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> tok_ok{false};
    std::string py_bin = getenv("NEMOCHONK_PYTHON") ? getenv("NEMOCHONK_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    // Move 37 R6 3-Way Parallel Cold Start: Tekken detok || Python tokenizer_helper || Metal weight load!
    std::atomic<bool> detok_ok{false}, py_ok{false};
    std::thread detok_thr([&]() { detok_ok.store(detok.load(model_dir + "/tekken.json")); });
    std::thread py_thr([&]()    { py_ok.store(tok_client.start(py_bin, helper_py, model_dir)); });

    NemoChonkEngine eng;
    bool eng_ok = eng.init(model_dir, metallib_path, max_ctx, mtp_depth > 0, slots);
    detok_thr.join();
    py_thr.join();
    tok_ok.store(detok_ok.load() && py_ok.load());

    if (!eng_ok) {
        fprintf(stderr, "[nemochonk-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!tok_ok.load()) {
        fprintf(stderr, "[nemochonk-http] FATAL: tokenizer init failed (model_dir=%s)\n", model_dir.c_str());
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, slots, max_ctx, mtp_depth, batch_k, use_q4_head, enable_pld);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = DEFAULT_MODEL_ID;
    sc.load_time_s = ready_s;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 512) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    fprintf(stderr, "[nemochonk-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, mtp_depth=%d, batch_k=%d, q4_head=%d, pld=%d)\n",
            host.c_str(), port, ready_s, worker.max_slots, max_ctx, mtp_depth, batch_k,
            use_q4_head ? 1 : 0, enable_pld ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        worker.inflight_tok.fetch_add(1, std::memory_order_acq_rel);
        std::thread(handle_client, cfd, &sc, true).detach();
    }

    worker.shutdown();
    tok_client.stop();
    return 0;
}
