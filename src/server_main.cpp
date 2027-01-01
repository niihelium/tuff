#include "engine.hpp"
#include "pack_format.h"

extern "C" {
#include "srv/gguf_parser.h"
#include "srv/tokenizer.h"
#include "srv/q35_json.h"
#include "srv/q35_template.h"
#include "srv/q35_toolparse.h"
#include "srv/q35_sample.h"
}

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

void json_escape_append(std::string &out, const char *s, size_t n) {
    out.push_back('"');
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
}

std::string json_quote(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    json_escape_append(out, s.data(), s.size());
    return out;
}

std::string openai_error_json(const std::string &msg, const char *type = "server_error") {
    return "{\"error\":{\"message\":" + json_quote(msg) + ",\"type\":" + json_quote(type) + "}}";
}

bool send_all(int fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool send_http(int fd, int status, const char *status_text, const char *ctype, const std::string &body) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, ctype, body.size());
    return send_all(fd, hdr, (size_t)hlen) && (body.empty() || send_all(fd, body.data(), body.size()));
}

bool send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, strlen(hdr));
}

bool send_sse_event(int fd, const std::string &json_payload) {
    std::string msg = "data: " + json_payload + "\n\n";
    return send_all(fd, msg.data(), msg.size());
}

// Peer closed or reset the connection (a half-close counts as an abort, as in nginx).
bool client_gone(int fd) {
    pollfd p{fd, POLLRDHUP, 0};
    return ::poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR)) != 0;
}

struct HttpReq {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_req(int fd, HttpReq &req) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 16u * 1024u * 1024u) return false;
    }
    size_t line_end = buf.find("\r\n");
    std::string start_line = buf.substr(0, line_end);
    size_t sp1 = start_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : start_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = start_line.substr(0, sp1);
    req.path = start_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_len = 0;
    std::string hdrs = buf.substr(0, hdr_end);
    std::string hdrs_low = hdrs;
    std::transform(hdrs_low.begin(), hdrs_low.end(), hdrs_low.begin(), [](unsigned char c){ return (char)std::tolower(c); });
    size_t cl_pos = hdrs_low.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_len = (size_t)strtoull(hdrs_low.c_str() + cl_pos + 15, nullptr, 10);
    }
    if (content_len > 64u * 1024u * 1024u) return false;

    size_t body_start = hdr_end + 4;
    req.body = buf.substr(body_start);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - req.body.size()), 0);
        if (n <= 0) return false;
        req.body.append(tmp, (size_t)n);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

struct ServerState {
    leanlab::LeanLabEngine eng;
    leanlab::EngineConfig cfg;
    gguf_context_t *gguf = nullptr;
    tokenizer_t *tok = nullptr;
    std::string model_id = "Qwen4-35B-A3B-GSQ-RCO-Q3_K";
    int max_gen_cap = 4096;
    std::string default_kwargs_json = "{\"enable_thinking\":false}";
    qj_val *default_kwargs = nullptr;
    int32_t eos_id = 248044;
    int32_t im_end_id = 248046;
    // Optional server-side sampling defaults, applied only when the request JSON
    // omits the corresponding field.
    bool default_temp_set = false;
    float default_temp = 0.0f;
    bool default_top_p_set = false;
    float default_top_p = 1.0f;
    bool default_top_k_set = false;
    int32_t default_top_k = 0;
    bool default_presence_penalty_set = false;
    float default_presence_penalty = 0.0f;
    std::mutex mu;
    std::vector<int32_t> cached_tokens; // committed KV/GDN/PLE prefix currently live in eng
    std::vector<float> logits_buf;
    uint64_t req_counter = 0;

    ~ServerState() {
        if (default_kwargs) qj_free(default_kwargs);
        if (tok) tokenizer_free(tok);
        if (gguf) tuff_gguf_free(gguf);
    }
};

std::string decode_tokens(const tokenizer_t *tok, const int32_t *ids, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) {
        const char *p = tokenizer_decode(tok, ids[i]);
        if (p) out += p;
    }
    return out;
}

void parse_sampling_from_json(const qj_val *root, q35_sampling &sp, const ServerState &st) {
    q35_sampling_defaults(&sp);
    sp.temp = 0.0f; // default greedy for fast lossless spec_step unless caller sets temperature > 0
    if (st.default_temp_set) sp.temp = st.default_temp;
    if (st.default_top_p_set) sp.top_p = st.default_top_p;
    if (st.default_top_k_set) sp.top_k = st.default_top_k;
    if (st.default_presence_penalty_set) sp.presence_penalty = st.default_presence_penalty;
    if (const qj_val *v = qj_get(root, "temperature")) sp.temp = (float)qj_num(v, 0.0);
    if (const qj_val *v = qj_get(root, "top_k")) sp.top_k = (int32_t)qj_int(v, sp.top_k);
    if (const qj_val *v = qj_get(root, "top_p")) sp.top_p = (float)qj_num(v, sp.top_p);
    if (const qj_val *v = qj_get(root, "min_p")) sp.min_p = (float)qj_num(v, sp.min_p);
    if (const qj_val *v = qj_get(root, "repeat_penalty")) sp.repeat_penalty = (float)qj_num(v, sp.repeat_penalty);
    if (const qj_val *v = qj_get(root, "frequency_penalty")) sp.freq_penalty = (float)qj_num(v, sp.freq_penalty);
    const qj_val *presence_v = qj_get(root, "presence_penalty");
    if (presence_v) sp.presence_penalty = (float)qj_num(presence_v, sp.presence_penalty);
    if (const qj_val *v = qj_get(root, "seed")) sp.seed = (uint64_t)std::max(0L, qj_int(v, 0));
    if (sp.temp <= 0.0f) {
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        // An explicit greedy request must stay on the logits-free spec_step fast path;
        // drop a server-side presence-penalty default unless the request asked for it.
        if (!presence_v) sp.presence_penalty = 0.0f;
    }
}

std::vector<std::string> parse_stops(const qj_val *root) {
    std::vector<std::string> stops;
    const qj_val *sv = qj_get(root, "stop");
    if (!sv) return stops;
    if (sv->type == QJ_STR && sv->str && sv->str[0]) stops.emplace_back(sv->str);
    else if (sv->type == QJ_ARR) {
        for (int i = 0; i < sv->n; ++i) {
            if (sv->items[i] && sv->items[i]->type == QJ_STR && sv->items[i]->str && sv->items[i]->str[0]) {
                stops.emplace_back(sv->items[i]->str);
            }
        }
    }
    return stops;
}

bool is_stop_token(const ServerState &st, int32_t id) {
    return id == st.eos_id || id == st.im_end_id || id == leanlab::Q4_PLE_EOS;
}

bool hit_stop_string(std::string &text, const std::vector<std::string> &stops) {
    for (const auto &s : stops) {
        size_t p = text.find(s);
        if (p != std::string::npos) {
            text.resize(p);
            return true;
        }
    }
    return false;
}

struct GenResult {
    std::string raw_text;
    std::string finish_reason = "length";
    int prompt_tokens = 0;
    int cached_prefix = 0;
    int completion_tokens = 0;
    int draft_n = 0;
    int draft_acc = 0;
    leanlab::StepStats steps;
    double pf_ms = 0.0;
    double dec_ms = 0.0;
    bool cuda_error = false;
    std::string error_msg;
    bool bad_request = false; // error_msg is the client's fault
};

void send_gen_error(int fd, const GenResult &r) {
    if (r.bad_request) send_http(fd, 400, "Bad Request", "application/json", openai_error_json(r.error_msg, "invalid_request_error"));
    else send_http(fd, 500, "Internal Server Error", "application/json", openai_error_json(r.error_msg));
}

template <typename TokenCb>
GenResult run_generation(int fd,
                         ServerState &st,
                         const std::vector<int32_t> &prompt,
                         int max_tokens,
                         const q35_sampling &sampling,
                         const std::vector<std::string> &stops,
                         TokenCb &&on_chunk) {
    GenResult res{};
    res.prompt_tokens = (int)prompt.size();
    if (prompt.empty()) {
        res.error_msg = "empty prompt";
        res.bad_request = true;
        return res;
    }
    if ((int)prompt.size() + 2 >= st.cfg.max_ctx) {
        res.error_msg = "prompt exceeds max_ctx";
        res.bad_request = true;
        return res;
    }
    int max_gen = std::max(1, std::min(max_tokens, std::min(st.max_gen_cap, st.cfg.max_ctx - (int)prompt.size() - 2)));

    // Exact prefix KV reuse (huge TTFT win on multi-turn opencode tool calls!)
    int lcp = 0;
    int lim = (int)std::min(st.cached_tokens.size(), prompt.size());
    while (lcp < lim && st.cached_tokens[lcp] == prompt[lcp]) lcp++;

    double tp0 = now_ms();
    int32_t curr = 0;
    if (lcp > 0 && lcp == (int)st.cached_tokens.size() && lcp < (int)prompt.size()) {
        st.eng.clear_pending();
        curr = st.eng.prefill(prompt.data() + lcp, (int)prompt.size() - lcp, lcp);
        res.cached_prefix = lcp;
    } else {
        st.eng.reset();
        st.cached_tokens.clear();
        curr = st.eng.prefill(prompt.data(), (int)prompt.size(), 0);
        res.cached_prefix = 0;
    }
    if (st.eng.has_cuda_error()) {
        res.cuda_error = true;
        res.error_msg = st.eng.last_cuda_error();
        st.cached_tokens.clear();
        return res;
    }
    if (st.eng.verify_failed()) {
        res.error_msg = "prefill failed";
        st.cached_tokens.clear();
        return res;
    }
    res.pf_ms = now_ms() - tp0;

    std::vector<int32_t> hist = prompt;
    // Exact sequence of tokens committed into GDN+QSA recurrent/KV state.
    std::vector<int32_t> committed = prompt;
    int pos = (int)prompt.size();
    const bool use_spec = st.cfg.use_mtp || st.cfg.use_lookup || st.eng.dflash_active();
    const bool sampling_active = (sampling.temp > 0.0f || q35_sampling_needs_logits(&sampling));
    const bool use_greedy_spec = (sampling.temp <= 0.0f && !q35_sampling_needs_logits(&sampling) && use_spec);
    const bool use_sampled_spec = (sampling_active && use_spec);
    if (!use_greedy_spec) {
        const size_t need_logits = (size_t)leanlab::Q4_MAX_VERIFY_T * (size_t)leanlab::Q4_VOCAB;
        if (st.logits_buf.size() < need_logits) st.logits_buf.resize(need_logits);
    }
    uint64_t rng = q35_rng_seed(sampling.seed, 0, ++st.req_counter);

    double td0 = now_ms();
    int emitted_buf[leanlab::Q4_MAX_VERIFY_T];
    bool stopped = false;

    auto accept_tok = [&](int32_t tid, bool push_hist = true) -> bool {
        if (is_stop_token(st, tid)) {
            res.finish_reason = "stop";
            stopped = true;
            return false;
        }
        if (push_hist) hist.push_back(tid);
        res.completion_tokens++;
        const char *piece = tokenizer_decode(st.tok, tid);
        if (piece && piece[0]) {
            res.raw_text += piece;
            if (!stops.empty() && hit_stop_string(res.raw_text, stops)) {
                res.finish_reason = "stop";
                stopped = true;
                return false;
            }
            if (!on_chunk(piece)) { // client stopped reading
                stopped = true;
                return false;
            }
        }
        return true;
    };

    if (use_greedy_spec) {
        if (!accept_tok(curr)) {
            res.dec_ms = now_ms() - td0;
            st.cached_tokens = std::move(committed);
            st.eng.clear_pending();
            return res;
        }
        while (res.completion_tokens < max_gen && leanlab::has_ctx_room(st.cfg, pos) && !g_stop.load() && !client_gone(fd)) {
            int k = st.eng.spec_step(curr, pos, emitted_buf, &res.steps);
            if (st.eng.has_cuda_error()) {
                res.cuda_error = true;
                res.error_msg = st.eng.last_cuda_error();
                st.cached_tokens.clear();
                return res;
            }
            if (k <= 0) {
                res.error_msg = "spec_step failed";
                st.cached_tokens.clear();
                return res;
            }
            // spec_step committed curr followed by emitted_buf[0 .. k-2].
            committed.push_back(curr);
            for (int i = 0; i < k - 1; ++i) committed.push_back(emitted_buf[i]);
            for (int i = 0; i < k && res.completion_tokens < max_gen; ++i) {
                if (!accept_tok(emitted_buf[i])) break;
            }
            curr = emitted_buf[k - 1];
            pos += k;
            if (stopped) break;
        }
    } else if (use_sampled_spec) {
        if (!accept_tok(curr)) {
            res.dec_ms = now_ms() - td0;
            st.cached_tokens = std::move(committed);
            st.eng.clear_pending();
            return res;
        }
        while (res.completion_tokens < max_gen && leanlab::has_ctx_room(st.cfg, pos) && !g_stop.load() && !client_gone(fd)) {
            // Accepted draft tokens are appended to hist inside the callback as they are
            // accepted so penalties see the exact preceding tokens within this verify step.
            auto sample_cb = [&](int step_idx, float *logits_row, int32_t draft_tok, int *accepted_out) -> int32_t {
                (void)step_idx;
                int32_t tok = q35_sampling_spec_step(logits_row, leanlab::Q4_VOCAB, &sampling,
                                                     hist.data(), (int)hist.size(),
                                                     draft_tok, &rng, accepted_out);
                if (accepted_out && *accepted_out) hist.push_back(tok);
                return tok;
            };
            int k = st.eng.spec_step_sampled(curr, pos, emitted_buf, st.logits_buf.data(), sample_cb, &res.steps);
            if (st.eng.has_cuda_error()) {
                res.cuda_error = true;
                res.error_msg = st.eng.last_cuda_error();
                st.cached_tokens.clear();
                return res;
            }
            if (k <= 0) {
                res.error_msg = "spec_step_sampled failed";
                res.dec_ms = now_ms() - td0;
                st.cached_tokens.clear();
                st.eng.clear_pending();
                return res;
            }
            res.draft_n = res.steps.drafted;
            res.draft_acc = res.steps.accepted;
            // spec_step_sampled committed curr followed by emitted_buf[0 .. k-2].
            committed.push_back(curr);
            for (int i = 0; i < k - 1; ++i) committed.push_back(emitted_buf[i]);
            for (int i = 0; i < k && res.completion_tokens < max_gen; ++i) {
                // Accepted drafts were already appended to hist by the callback.
                bool already_pushed = (i < k - 1);
                if (!accept_tok(emitted_buf[i], !already_pushed)) break;
            }
            curr = emitted_buf[k - 1];
            pos += k;
            if (stopped) break;
        }
    } else {
        // Sampling path (temp > 0 or penalties active)
        if (!accept_tok(curr)) {
            res.dec_ms = now_ms() - td0;
            st.cached_tokens = std::move(committed);
            st.eng.clear_pending();
            return res;
        }
        while (res.completion_tokens < max_gen && pos + 2 < st.cfg.max_ctx && !g_stop.load() && !client_gone(fd)) {
            int32_t am = 0;
            const bool ok = st.eng.forward_verify(&curr, 1, pos, &am, st.logits_buf.data(), nullptr);
            if (ok) st.eng.commit_verify(1, pos, &curr);
            if (st.eng.has_cuda_error()) {
                res.cuda_error = true;
                res.error_msg = st.eng.last_cuda_error();
                st.cached_tokens.clear();
                return res;
            }
            if (!ok) {
                res.error_msg = "forward_verify failed";
                st.cached_tokens.clear();
                return res;
            }
            committed.push_back(curr);
            int32_t next = (sampling.temp <= 0.0f)
                ? q35_sampling_greedy(st.logits_buf.data(), leanlab::Q4_VOCAB, &sampling, hist.data(), (int)hist.size())
                : q35_sampling_sample(st.logits_buf.data(), leanlab::Q4_VOCAB, &sampling, hist.data(), (int)hist.size(), &rng);
            pos += 1;
            curr = next;
            if (!accept_tok(curr)) break;
        }
    }

    res.dec_ms = now_ms() - td0;
    // Exact GDN+QSA committed prefix (safe even when EOS/max_gen hits mid-spec_step).
    if ((int)committed.size() == pos) {
        st.cached_tokens = std::move(committed);
    } else {
        st.cached_tokens.clear();
    }
    st.eng.clear_pending();
    if (st.cfg.prof) {
        const auto &s = res.steps;
        fprintf(stderr, "[tuff-server] prof: pf=%.1f ms dec=%.1f ms tok=%d | verify=%.1f commit=%.1f draft=%.1f router_wait=%.1f cpu_miss=%.1f ms | hit=%.1f%% acc=%d/%d | %s\n",
                res.pf_ms, res.dec_ms, res.completion_tokens, s.ms_verify, s.ms_commit, s.ms_draft, s.ms_router_wait,
                s.ms_cpu_miss, st.eng.cache_hit_rate(), s.accepted, s.drafted, st.eng.policy_summary().c_str());
        st.eng.reset_stats();
    }
    return res;
}

std::string make_timings_json(const GenResult &r) {
    char buf[512];
    double pf_tps = r.pf_ms > 0 ? (1000.0 * (r.prompt_tokens - r.cached_prefix) / r.pf_ms) : 0.0;
    double dec_tps = r.dec_ms > 0 ? (1000.0 * r.completion_tokens / r.dec_ms) : 0.0;
    snprintf(buf, sizeof(buf),
        "{\"cache_n\":%d,\"prompt_n\":%d,\"prompt_ms\":%.1f,\"prompt_per_second\":%.2f,"
        "\"predicted_n\":%d,\"predicted_ms\":%.1f,\"predicted_per_second\":%.2f,"
        "\"draft_n\":%d,\"draft_acc\":%d}",
        r.cached_prefix, r.prompt_tokens - r.cached_prefix, r.pf_ms, pf_tps,
        r.completion_tokens, r.dec_ms, dec_tps, r.draft_n, r.draft_acc);
    return buf;
}

void handle_client(int fd, ServerState &st) {
    HttpReq req;
    if (!read_http_req(fd, req)) return;
    if (req.method == "OPTIONS") {
        send_http(fd, 204, "No Content", "text/plain", "");
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        send_http(fd, 200, "OK", "application/json", "{\"status\":\"ok\",\"engine\":\"tuff-v2\"}");
        return;
    }
    if (req.method == "GET" && req.path == "/v1/models") {
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(st.model_id) +
            ",\"object\":\"model\",\"owned_by\":\"tuff-v2\"}]}";
        send_http(fd, 200, "OK", "application/json", body);
        return;
    }
    if (req.method == "GET" && req.path == "/props") {
        char buf[512];
        snprintf(buf, sizeof(buf),
            "{\"engine\":\"tuff-v2\",\"model\":%s,\"total_slots\":1,\"n_ctx\":%d,\"cache_slots\":%d,\"kv_mode\":\"%s\"}",
            json_quote(st.model_id).c_str(), st.cfg.max_ctx, st.eng.cache_slots(),
            st.cfg.kv_mode == leanlab::KV_K8V4 ? "k8v4" : "int8");
        send_http(fd, 200, "OK", "application/json", buf);
        return;
    }

    if (req.method != "POST") {
        send_http(fd, 404, "Not Found", "application/json", openai_error_json("not found", "invalid_request_error"));
        return;
    }

    qj_val *root = qj_parse(req.body.data(), req.body.size());
    if (!root || root->type != QJ_OBJ) {
        if (root) qj_free(root);
        send_http(fd, 400, "Bad Request", "application/json", openai_error_json("invalid JSON body", "invalid_request_error"));
        return;
    }

    if (req.path == "/tokenize") {
        const qj_val *cv = qj_get(root, "content");
        const char *txt = cv ? qj_str(cv) : "";
        std::vector<int32_t> toks(std::max<size_t>(64, strlen(txt ? txt : "") + 16));
        int n = tokenizer_tokenize(st.tok, txt ? txt : "", toks.data(), (int)toks.size());
        std::string out = "{\"tokens\":[";
        for (int i = 0; i < n; ++i) {
            if (i) out.push_back(',');
            out += std::to_string(toks[i]);
        }
        out += "]}";
        qj_free(root);
        send_http(fd, 200, "OK", "application/json", out);
        return;
    }

    if (req.path == "/detokenize") {
        const qj_val *tv = qj_get(root, "tokens");
        std::vector<int32_t> ids;
        if (tv && tv->type == QJ_ARR) {
            for (int i = 0; i < tv->n; ++i) ids.push_back((int32_t)qj_int(tv->items[i], 0));
        }
        std::string out = "{\"content\":" + json_quote(decode_tokens(st.tok, ids.data(), (int)ids.size())) + "}";
        qj_free(root);
        send_http(fd, 200, "OK", "application/json", out);
        return;
    }

    if (req.path == "/apply-template" || req.path == "/v1/chat/completions") {
        const qj_val *msgs_v = qj_get(root, "messages");
        if (!msgs_v || msgs_v->type != QJ_ARR) {
            qj_free(root);
            send_http(fd, 400, "Bad Request", "application/json", openai_error_json("missing messages array", "invalid_request_error"));
            return;
        }
        q35_msgs msgs{};
        char err[512] = {0};
        if (q35_messages_from_json(msgs_v, &msgs, err, sizeof(err)) != 0) {
            qj_free(root);
            send_http(fd, 400, "Bad Request", "application/json", openai_error_json(err, "invalid_request_error"));
            return;
        }
        const qj_val *tools = qj_get(root, "tools");
        q35_template_opts opts{};
        q35_template_opts_init(&opts);
        if (q35_qwen4_opts_from_request(root, st.default_kwargs, &opts, err, sizeof(err)) != 0) {
            q35_messages_free(&msgs);
            qj_free(root);
            send_http(fd, 400, "Bad Request", "application/json", openai_error_json(err, "invalid_request_error"));
            return;
        }
        char *rendered = q35_render_chat_ex(&msgs, tools, &opts, Q35_TEMPLATE_QWEN4, err, sizeof(err));
        q35_messages_free(&msgs);
        if (!rendered) {
            qj_free(root);
            send_http(fd, 400, "Bad Request", "application/json", openai_error_json(err, "invalid_request_error"));
            return;
        }
        if (req.path == "/apply-template") {
            std::string body = "{\"prompt\":" + json_quote(rendered) + "}";
            free(rendered);
            qj_free(root);
            send_http(fd, 200, "OK", "application/json", body);
            return;
        }

        const bool stream = qj_bool(qj_get(root, "stream"), 0) != 0;
        int max_tokens = (int)qj_int(qj_get(root, "max_tokens"),
                                     qj_int(qj_get(root, "max_completion_tokens"), 1024));
        q35_sampling sampling{};
        parse_sampling_from_json(root, sampling, st);
        auto stops = parse_stops(root);
        const int thinking_on = (opts.enable_thinking == 1) ? 1 : 0;

        std::vector<int32_t> prompt(std::max<size_t>(128, strlen(rendered) + 16));
        int np = tokenizer_tokenize(st.tok, rendered, prompt.data(), (int)prompt.size());
        free(rendered);
        prompt.resize((size_t)np);

        std::lock_guard<std::mutex> lk(st.mu);
        std::string req_id = "chatcmpl-" + std::to_string((long long)std::time(nullptr)) + "-" + std::to_string(st.req_counter + 1);

        if (stream) {
            send_sse_headers(fd);
            bool sent_role = false;
            auto send_role_once = [&]() {
                if (sent_role) return;
                sent_role = true;
                std::string chunk = "{\"id\":" + json_quote(req_id) +
                    ",\"object\":\"chat.completion.chunk\",\"model\":" + json_quote(st.model_id) +
                    ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
                send_sse_event(fd, chunk);
            };
            // Stream raw tokens directly only when no tools are requested; with tools, emit parsed tool_calls cleanly at end.
            const bool buffer_for_tools = (tools && tools->type == QJ_ARR && tools->n > 0);
            send_role_once();
            GenResult r = run_generation(fd, st, prompt, max_tokens, sampling, stops, [&](const char *piece) {
                if (buffer_for_tools) return true;
                std::string chunk = "{\"id\":" + json_quote(req_id) +
                    ",\"object\":\"chat.completion.chunk\",\"model\":" + json_quote(st.model_id) +
                    ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_quote(piece) + "},\"finish_reason\":null}]}";
                return send_sse_event(fd, chunk);
            });
            if (!r.error_msg.empty()) {
                send_sse_event(fd, openai_error_json(r.error_msg));
                send_all(fd, "data: [DONE]\n\n", 14);
                qj_free(root);
                return;
            }
            std::string fin = r.finish_reason;
            if (buffer_for_tools) {
                q35_out parsed{};
                q35_parse_output(r.raw_text.data(), r.raw_text.size(), tools, thinking_on, 1, &parsed);
                if (parsed.reasoning && parsed.reasoning[0]) {
                    std::string chunk = "{\"id\":" + json_quote(req_id) +
                        ",\"object\":\"chat.completion.chunk\",\"model\":" + json_quote(st.model_id) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":" + json_quote(parsed.reasoning) + "},\"finish_reason\":null}]}";
                    send_sse_event(fd, chunk);
                }
                if (parsed.content && parsed.content[0]) {
                    std::string chunk = "{\"id\":" + json_quote(req_id) +
                        ",\"object\":\"chat.completion.chunk\",\"model\":" + json_quote(st.model_id) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + json_quote(parsed.content) + "},\"finish_reason\":null}]}";
                    send_sse_event(fd, chunk);
                }
                if (parsed.n_calls > 0) {
                    fin = "tool_calls";
                    std::string tcs = "[";
                    for (int i = 0; i < parsed.n_calls; ++i) {
                        if (i) tcs.push_back(',');
                        std::string cid = "call_" + std::to_string(st.req_counter) + "_" + std::to_string(i);
                        tcs += "{\"index\":" + std::to_string(i) + ",\"id\":" + json_quote(cid) +
                            ",\"type\":\"function\",\"function\":{\"name\":" + json_quote(parsed.calls[i].name ? parsed.calls[i].name : "") +
                            ",\"arguments\":" + json_quote(parsed.calls[i].arguments ? parsed.calls[i].arguments : "{}") + "}}";
                    }
                    tcs.push_back(']');
                    std::string chunk = "{\"id\":" + json_quote(req_id) +
                        ",\"object\":\"chat.completion.chunk\",\"model\":" + json_quote(st.model_id) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" + tcs + "},\"finish_reason\":null}]}";
                    send_sse_event(fd, chunk);
                }
                q35_out_free(&parsed);
            }
            std::string end_chunk = "{\"id\":" + json_quote(req_id) +
                ",\"object\":\"chat.completion.chunk\",\"model\":" + json_quote(st.model_id) +
                ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + json_quote(fin) + "}]," +
                "\"usage\":{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(r.completion_tokens) +
                ",\"total_tokens\":" + std::to_string(r.prompt_tokens + r.completion_tokens) + "}," +
                "\"timings\":" + make_timings_json(r) + "}";
            send_sse_event(fd, end_chunk);
            send_all(fd, "data: [DONE]\n\n", 14);
            qj_free(root);
            return;
        }

        GenResult r = run_generation(fd, st, prompt, max_tokens, sampling, stops, [](const char *) { return true; });
        if (!r.error_msg.empty()) {
            qj_free(root);
            send_gen_error(fd, r);
            return;
        }
        q35_out parsed{};
        q35_parse_output(r.raw_text.data(), r.raw_text.size(), tools, thinking_on, 1, &parsed);
        std::string msg = "{\"role\":\"assistant\",\"content\":" + json_quote(parsed.content ? parsed.content : "");
        if (parsed.reasoning && parsed.reasoning[0]) {
            msg += ",\"reasoning_content\":" + json_quote(parsed.reasoning);
        }
        std::string fin = r.finish_reason;
        if (parsed.n_calls > 0) {
            fin = "tool_calls";
            msg += ",\"tool_calls\":[";
            for (int i = 0; i < parsed.n_calls; ++i) {
                if (i) msg.push_back(',');
                std::string cid = "call_" + std::to_string(st.req_counter) + "_" + std::to_string(i);
                msg += "{\"id\":" + json_quote(cid) + ",\"type\":\"function\",\"function\":{\"name\":" +
                    json_quote(parsed.calls[i].name ? parsed.calls[i].name : "") + ",\"arguments\":" +
                    json_quote(parsed.calls[i].arguments ? parsed.calls[i].arguments : "{}") + "}}";
            }
            msg.push_back(']');
        }
        msg.push_back('}');
        q35_out_free(&parsed);

        std::string body = "{\"id\":" + json_quote(req_id) +
            ",\"object\":\"chat.completion\",\"model\":" + json_quote(st.model_id) +
            ",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":" + json_quote(fin) + "}]," +
            "\"usage\":{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(r.completion_tokens) +
            ",\"total_tokens\":" + std::to_string(r.prompt_tokens + r.completion_tokens) + "}," +
            "\"timings\":" + make_timings_json(r) + "}";
        qj_free(root);
        send_http(fd, 200, "OK", "application/json", body);
        return;
    }

    if (req.path == "/v1/completions") {
        const qj_val *pv = qj_get(root, "prompt");
        const char *ptxt = pv ? qj_str(pv) : "";
        int max_tokens = (int)qj_int(qj_get(root, "max_tokens"), 256);
        const bool stream = qj_bool(qj_get(root, "stream"), 0) != 0;
        q35_sampling sampling{};
        parse_sampling_from_json(root, sampling, st);
        auto stops = parse_stops(root);

        std::vector<int32_t> prompt(std::max<size_t>(128, strlen(ptxt ? ptxt : "") + 16));
        int np = tokenizer_tokenize(st.tok, ptxt ? ptxt : "", prompt.data(), (int)prompt.size());
        prompt.resize((size_t)np);

        std::lock_guard<std::mutex> lk(st.mu);
        std::string req_id = "cmpl-" + std::to_string((long long)std::time(nullptr)) + "-" + std::to_string(st.req_counter + 1);
        if (stream) {
            send_sse_headers(fd);
            GenResult r = run_generation(fd, st, prompt, max_tokens, sampling, stops, [&](const char *piece) {
                std::string chunk = "{\"id\":" + json_quote(req_id) +
                    ",\"object\":\"text_completion\",\"model\":" + json_quote(st.model_id) +
                    ",\"choices\":[{\"index\":0,\"text\":" + json_quote(piece) + ",\"finish_reason\":null}]}";
                return send_sse_event(fd, chunk);
            });
            if (!r.error_msg.empty()) {
                send_sse_event(fd, openai_error_json(r.error_msg));
                send_all(fd, "data: [DONE]\n\n", 14);
                qj_free(root);
                return;
            }
            std::string end_chunk = "{\"id\":" + json_quote(req_id) +
                ",\"object\":\"text_completion\",\"model\":" + json_quote(st.model_id) +
                ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" + json_quote(r.finish_reason) + "}]," +
                "\"timings\":" + make_timings_json(r) + "}";
            send_sse_event(fd, end_chunk);
            send_all(fd, "data: [DONE]\n\n", 14);
            qj_free(root);
            return;
        }
        GenResult r = run_generation(fd, st, prompt, max_tokens, sampling, stops, [](const char *) { return true; });
        if (!r.error_msg.empty()) {
            qj_free(root);
            send_gen_error(fd, r);
            return;
        }
        std::string body = "{\"id\":" + json_quote(req_id) +
            ",\"object\":\"text_completion\",\"model\":" + json_quote(st.model_id) +
            ",\"choices\":[{\"index\":0,\"text\":" + json_quote(r.raw_text) + ",\"finish_reason\":" + json_quote(r.finish_reason) + "}]," +
            "\"usage\":{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(r.completion_tokens) +
            ",\"total_tokens\":" + std::to_string(r.prompt_tokens + r.completion_tokens) + "}," +
            "\"timings\":" + make_timings_json(r) + "}";
        qj_free(root);
        send_http(fd, 200, "OK", "application/json", body);
        return;
    }

    qj_free(root);
    send_http(fd, 404, "Not Found", "application/json", openai_error_json("unknown endpoint", "invalid_request_error"));
}

} // namespace

int main(int argc, char **argv) {
    ServerState st;
    st.cfg.pack_dir     = "/run/media/nii/pohjola/leanlab_qwen4_q3k";
    st.cfg.shard1_gguf  = "/run/media/nii/pohjola/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf";
    st.cfg.ple_gguf     = "/run/media/nii/pohjola/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf";
    st.cfg.profile_path = "/run/media/nii/pohjola/tmp_strata_qwen4_q3k/expert-profile-real.bin";
    st.cfg.max_ctx      = 32768;
    // Default allows 1 uncached expert admit/layer. Pass --admit 0 explicitly for
    // deterministic same-seed replay (GPU hit vs CPU miss perturbs logits slightly).
    st.cfg.admit_max    = 1;

    std::string host = "127.0.0.1";
    int port = 8080;
    bool profile_given = false;
    std::string record_path;
    int warmup = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--help" || a == "-h")) {
            printf("Usage: tuff-server [options]\n"
                   "  --pack <dir>               q4p pack dir (default: %s)\n"
                   "  --shard1 <gguf>            shard 1 GGUF (tokenizer + token_embd)\n"
                   "  --ple-gguf <gguf>          ngram PLE GGUF\n"
                   "  --profile <bin>            expert profile (STRP; default: <pack>/expert-profile.bin if present)\n"
                   "  --record-profile <bin>     save a STRP profile of the routed experts on shutdown\n"
                   "  --warmup <n>               decode n tokens before listening (default: 0)\n"
                   "  --prof                     print per-request phase timings to stderr\n"
                   "  --host <addr>              bind address (default: 127.0.0.1)\n"
                   "  --port <n>                 listen port (default: 8080)\n"
                   "  -c, --ctx-size, --max-seq  max elastic context (default: 32768)\n"
                   "  --init-ctx <n>             initial physical KV/indexer commit (default: 2048)\n"
                   "  --max-gen <n>              max completion tokens (default: 4096)\n"
                   "  --kv, --kv-quant <m>       int8 | k8v4 (default: int8)\n"
                   "  --spec <n>                 MTP depth 0..4 (default: 3)\n"
                   "  --no-mtp                   disable MTP\n"
                   "  --no-lookup                disable suffix lookup\n"
                   "  --lookup-max-t <n>         max lookup verify window (default: 12)\n"
                   "  --mtp-vocab <n>            draft head vocab cap (default: 96000)\n"
                   "  --mtp-margin <f>           margin threshold (default: 2.5)\n"
                   "  --draft-model <pack>       DFlash-2 drafter instead of MTP; --spec then allows 0..7 (default: 7; 4 and 6 act as 3 and 5)\n"
                   "  --draft-vocab <file>       int32 ids the DFlash-2 head scores (default: first --mtp-vocab rows)\n"
                   "  --draft-conf <p>           DFlash-2 cumulative confidence cutoff (default: 0.35)\n"
                   "  --pin-mtp                  pin all 256 blk.40 experts in VRAM\n"
                   "  --no-pin-mtp               keep blk.40 in the shared cache (default)\n"
                   "  --reserve-mib <n>          VRAM reserve MiB (default: 256)\n"
                   "  --threads <n>              CPU miss pool threads (default: 8)\n"
                   "  --temp <f>                 default request temp when omitted (default: 0 greedy)\n"
                   "  --top-p <f>                default request top_p when omitted\n"
                   "  --top-k <n>                default request top_k when omitted\n"
                   "  --presence-penalty <f>     default request presence_penalty when omitted\n"
                   "  --admit <n>                max expert admits/layer (default: 1; 0 = deterministic replay)\n"
                   "  --pf-chunk <n>             prefill chunk size C (default: 256)\n"
                   "  --ple-ram                  hint madvise WILLNEED/HUGEPAGE on PLE\n"
                   "  --model-id <name>          model id reported by /v1/models\n"
                   "  --chat-template-kwargs <j> default Qwen4 template kwargs JSON\n",
                   st.cfg.pack_dir.c_str());
            return 0;
        }
        else if (a == "--pack" && i + 1 < argc) st.cfg.pack_dir = argv[++i];
        else if (a == "--shard1" && i + 1 < argc) st.cfg.shard1_gguf = argv[++i];
        else if (a == "--ple-gguf" && i + 1 < argc) st.cfg.ple_gguf = argv[++i];
        else if (a == "--profile" && i + 1 < argc) { st.cfg.profile_path = argv[++i]; profile_given = true; }
        else if (a == "--record-profile" && i + 1 < argc) { record_path = argv[++i]; st.cfg.record_profile = true; }
        else if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (a == "--prof") st.cfg.prof = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx-size" || a == "--max-seq") && i + 1 < argc) st.cfg.max_ctx = atoi(argv[++i]);
        else if (a == "--init-ctx" && i + 1 < argc) st.cfg.init_ctx = atoi(argv[++i]);
        else if (a == "--max-gen" && i + 1 < argc) st.max_gen_cap = atoi(argv[++i]);
        else if ((a == "--kv" || a == "--kv-quant") && i + 1 < argc) {
            std::string kv = argv[++i];
            st.cfg.kv_mode = (kv == "k8v4" || kv == "q4_0") ? leanlab::KV_K8V4 : leanlab::KV_INT8;
        }
        else if (a == "--spec" && i + 1 < argc) leanlab::set_spec_depth(st.cfg, atoi(argv[++i]));
        else if (a == "--no-mtp") st.cfg.use_mtp = false;
        else if (a == "--no-lookup") st.cfg.use_lookup = false;
        else if (a == "--lookup-max-t" && i + 1 < argc) st.cfg.lookup_max_t = atoi(argv[++i]);
        else if (a == "--mtp-vocab" && i + 1 < argc) st.cfg.mtp_vocab = atoi(argv[++i]);
        else if (a == "--mtp-margin" && i + 1 < argc) st.cfg.mtp_margin_tau = (float)atof(argv[++i]);
        else if (a == "--draft-model" && i + 1 < argc) st.cfg.draft_model = argv[++i];
        else if (a == "--draft-vocab" && i + 1 < argc) st.cfg.draft_vocab = argv[++i];
        else if (a == "--draft-conf" && i + 1 < argc) st.cfg.draft_conf = (float)atof(argv[++i]);
        else if (a == "--pin-mtp") st.cfg.pin_mtp = true;
        else if (a == "--no-pin-mtp") st.cfg.pin_mtp = false;
        else if (a == "--reserve-mib" && i + 1 < argc) st.cfg.reserve_mib = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) st.cfg.n_threads = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) { st.default_temp_set = true; st.default_temp = (float)atof(argv[++i]); }
        else if (a == "--top-p" && i + 1 < argc) { st.default_top_p_set = true; st.default_top_p = (float)atof(argv[++i]); }
        else if (a == "--top-k" && i + 1 < argc) { st.default_top_k_set = true; st.default_top_k = atoi(argv[++i]); }
        else if (a == "--presence-penalty" && i + 1 < argc) { st.default_presence_penalty_set = true; st.default_presence_penalty = (float)atof(argv[++i]); }
        else if (a == "--admit" && i + 1 < argc) st.cfg.admit_max = atoi(argv[++i]);
        else if (a == "--pf-chunk" && i + 1 < argc) st.cfg.pf_chunk = atoi(argv[++i]);
        else if (a == "--ple-ram") st.cfg.ple_ram = true;
        else if (a == "--model-id" && i + 1 < argc) st.model_id = argv[++i];
        else if (a == "--chat-template-kwargs" && i + 1 < argc) st.default_kwargs_json = argv[++i];
        // Ignored legacy compat flags
        else if (a == "--ple-io" && i + 1 < argc) ++i;
        else if (a == "--model" && i + 1 < argc) ++i;
        else if (a == "--reasoning-format" && i + 1 < argc) ++i;
    }

    if (!profile_given) leanlab::use_pack_profile(st.cfg);

    st.default_kwargs = qj_parse(st.default_kwargs_json.data(), st.default_kwargs_json.size());

    fprintf(stderr, "[tuff-server] Loading tokenizer from %s...\n", st.cfg.shard1_gguf.c_str());
    st.gguf = tuff_gguf_parse_kv_only(st.cfg.shard1_gguf.c_str());
    if (!st.gguf) {
        fprintf(stderr, "[tuff-server] Failed to parse GGUF for tokenizer\n");
        return 1;
    }
    st.tok = tokenizer_init(st.gguf);
    if (!st.tok) {
        fprintf(stderr, "[tuff-server] Failed to init tokenizer\n");
        return 1;
    }
    if (st.tok->eos_id >= 0) st.eos_id = st.tok->eos_id;

    fprintf(stderr, "[tuff-server] Initializing tuff v2 engine (ctx=%d, init_ctx=%d, kv=%s, spec=%d, lookup=%d)...\n",
            st.cfg.max_ctx, st.cfg.init_ctx, st.cfg.kv_mode == leanlab::KV_K8V4 ? "k8v4" : "int8",
            st.cfg.use_mtp ? st.cfg.spec_depth : 0, st.cfg.use_lookup ? st.cfg.lookup_max_t : 0);
    if (!st.eng.init(st.cfg)) {
        fprintf(stderr, "[tuff-server] Engine init failed\n");
        return 1;
    }

    if (warmup > 0) {
        const int32_t ids[] = {7734, 264, 4101, 12654, 709, 310, 12204, 76938, 4947, 5199, 7638, 13};
        int pos = (int)std::size(ids), out[leanlab::Q4_MAX_VERIFY_T];
        int32_t cur = leanlab::has_ctx_room(st.cfg, pos) ? st.eng.prefill(ids, pos, 0) : 0;
        for (int n = 0; n < warmup && leanlab::has_ctx_room(st.cfg, pos);) {
            const int k = st.eng.spec_step(cur, pos, out, nullptr);
            if (k <= 0) break;
            cur = out[k - 1];
            pos += k;
            n += k;
        }
        if (st.eng.has_cuda_error() || st.eng.verify_failed()) {
            fprintf(stderr, "[tuff-server] Warmup failed: %s\n", st.eng.last_cuda_error().c_str());
            return 1;
        }
        st.eng.reset();
        st.eng.reset_stats();
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "[tuff-server] Invalid host: %s\n", host.c_str());
        return 1;
    }
    if (::bind(sfd, (sockaddr *)&addr, sizeof(addr)) != 0) { perror("bind"); return 1; }
    if (::listen(sfd, 16) != 0) { perror("listen"); return 1; }

    fprintf(stderr, "[tuff-server] tuff v2 listening on http://%s:%d (model=%s, slots=%d, ctx=%d)\n",
            host.c_str(), port, st.model_id.c_str(), st.eng.cache_slots(), st.cfg.max_ctx);
    fflush(stderr);

    while (!g_stop.load()) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(sfd, &fds);
        timeval tv{0, 250000};
        int ready = ::select(sfd + 1, &fds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        int nd = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        // One client at a time: a stalled peer must not hold the server forever.
        timeval io_tv{30, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &io_tv, sizeof(io_tv));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &io_tv, sizeof(io_tv));
        handle_client(cfd, st);
        ::close(cfd);
    }

    ::close(sfd);
    if (!record_path.empty()) {
        if (!st.eng.save_profile(record_path.c_str())) return 1;
        fprintf(stderr, "[tuff-server] Saved expert profile %s\n", record_path.c_str());
    }
    fprintf(stderr, "[tuff-server] stopped cleanly\n");
    return 0;
}
