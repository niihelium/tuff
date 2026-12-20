// tuff-server: OpenAI-compatible HTTP front end for every engine behind the vtable.
//
// This file owns the socket, HTTP/1.1 framing, model loading and CLI flags. Every request body is
// handled by src/qwen35/q35_server.c (Qwen chat template, tools, reasoning parse, the llama.cpp
// sampler chain, logprobs, SSE, prefix cache, -np slots). Dense Qwen3.5 uses its multi-slot engine;
// every other architecture (qwen35moe, qwen4, lfm2, inkling2) runs one slot through the vtable.
//
// Endpoints: GET /health, GET /v1/models, GET /props, POST /v1/completions,
//            POST /v1/chat/completions, POST /tokenize, /detokenize, /apply-template

#define _GNU_SOURCE

#include "gpu.h"
#include "tokenizer.h"
#include "qwen35.h"
#include "q35_server.h"
#include "tuff_vtable.h"
#include "tuff_exact.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <signal.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <netdb.h>

// ---------------------------------------------------------------------------
// P0 shims: tuff_exact() and the final-logit capture sink are normally
// defined in src/main.c, which this target does not link. Provide the same
// semantics locally so engine.c / cpu_ops.c / gpu.cu resolve (the tuff_exact
// pattern mirrors src/cpu_expert_bench.c).
// ---------------------------------------------------------------------------

static int g_tuff_exact = -1;

int tuff_exact(void) {
    int v = g_tuff_exact;
    if (v < 0) {
        const char *e = getenv("TUFF_EXACT");
        v = (e && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
        g_tuff_exact = v;
    }
    return v;
}

int tuff_logit_capture_enable(int on) { (void)on; return 0; }
int tuff_logit_capture_is_enabled(void) { return 0; }
void tuff_logit_capture(const float *logits, uint32_t n) { (void)logits; (void)n; }
const float *tuff_logit_capture_take(uint32_t *n_out) { if (n_out) *n_out = 0; return NULL; }

// ---------------------------------------------------------------------------
// HTTP server plumbing
// ---------------------------------------------------------------------------

typedef struct {
    char    method[16];
    char    path[1024];
    int     content_length;  // -1 = absent
    int     chunked;
    char   *body;
    size_t  body_len;
} http_req_t;

#define MAX_BODY (16u * 1024u * 1024u)

static int send_all(int fd, const void *data, size_t len) {
    const char *p = (const char *)data;
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)r;
    }
    return 0;
}

static char *mem_find(const char *hay, size_t haylen, const char *needle, size_t needlelen) {
    if (haylen < needlelen || needlelen == 0) return NULL;
    for (size_t i = 0; i + needlelen <= haylen; i++) {
        if (memcmp(hay + i, needle, needlelen) == 0) return (char *)(hay + i);
    }
    return NULL;
}

typedef struct {
    int fd;
    char buf[4096];
    size_t pos;
    size_t len;
    int eof;
} rdr_t;

static int rdr_getc(rdr_t *r, int *out) {
    if (r->pos >= r->len) {
        ssize_t n = recv(r->fd, r->buf, sizeof(r->buf), 0);
        if (n <= 0) { r->eof = 1; return -1; }
        r->pos = 0;
        r->len = (size_t)n;
    }
    *out = (unsigned char)r->buf[r->pos++];
    return 0;
}

static int read_request(int fd, http_req_t *req) {
    q35_buf buf; q35_buf_init(&buf);
    const char *body_start = NULL;
    for (;;) {
        char *p = mem_find(buf.data, buf.len, "\r\n\r\n", 4);
        if (p) { body_start = p + 4; break; }
        if (buf.len > 65536) { q35_buf_free(&buf); return -1; }
        q35_buf_reserve(&buf, 4096);
        ssize_t r = recv(fd, buf.data + buf.len, 4096, 0);
        if (r <= 0) { q35_buf_free(&buf); return -1; }
        buf.len += (size_t)r;
    }
    size_t header_len = (size_t)(body_start - buf.data);
    buf.data[header_len - 4] = '\0';   // NUL-terminate the header text

    // Request line
    char *line = buf.data;
    char *sp = strchr(line, ' ');
    if (!sp) { q35_buf_free(&buf); return -1; }
    size_t mlen = (size_t)(sp - line);
    if (mlen >= sizeof(req->method)) mlen = sizeof(req->method) - 1;
    memcpy(req->method, line, mlen);
    req->method[mlen] = '\0';

    char *path = sp + 1;
    while (*path == ' ') path++;
    char *sp2 = strchr(path, ' ');
    if (!sp2) { q35_buf_free(&buf); return -1; }
    size_t plen = (size_t)(sp2 - path);
    if (plen >= sizeof(req->path)) plen = sizeof(req->path) - 1;
    memcpy(req->path, path, plen);
    req->path[plen] = '\0';

    // Headers. The header text is NUL-terminated at header_len-4, which is the first
    // byte of the "\r\n\r\n" terminator. The last header line therefore has no trailing
    // '\n' inside the NUL-terminated region, so it is handled by the end-of-string branch.
    req->content_length = -1;
    req->chunked = 0;
    char *hdr = strchr(sp2, '\n');
    hdr = hdr ? hdr + 1 : NULL;
    while (hdr && *hdr) {
        char *nl = strchr(hdr, '\n');
        char *line_end;
        if (nl) { *nl = '\0'; line_end = nl; }
        else { line_end = hdr + strlen(hdr); }
        char *e = line_end;
        while (e > hdr && (e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) *--e = '\0';
        if (*hdr) {
            char *colon = strchr(hdr, ':');
            if (colon) {
                *colon = '\0';
                char *value = colon + 1;
                while (*value == ' ' || *value == '\t') value++;
                if (strcasecmp(hdr, "Content-Length") == 0) req->content_length = atoi(value);
                else if (strcasecmp(hdr, "Transfer-Encoding") == 0 && strcasestr(value, "chunked")) req->chunked = 1;
            }
        }
        hdr = nl ? nl + 1 : NULL;
    }

    size_t already = buf.len - header_len;

    if (req->chunked) {
        rdr_t r;
        r.fd = fd; r.pos = 0; r.len = 0; r.eof = 0;
        size_t seed = already;
        if (seed > sizeof(r.buf)) seed = sizeof(r.buf);
        if (seed > 0) { memcpy(r.buf, buf.data + header_len, seed); r.len = seed; }

        q35_buf body; q35_buf_init(&body);
        for (;;) {
            char szline[64]; int n = 0, c;
            while (n < 63 && rdr_getc(&r, &c) == 0 && c != '\n') {
                if (c != '\r') szline[n++] = (char)c;
            }
            if (r.eof) { q35_buf_free(&body); q35_buf_free(&buf); return -1; }
            szline[n] = '\0';
            char *semi = strchr(szline, ';');
            if (semi) *semi = '\0';
            unsigned long cs = strtoul(szline, NULL, 16);
            if (cs == 0) break;
            if (cs > MAX_BODY || body.len + cs > MAX_BODY) { q35_buf_free(&body); q35_buf_free(&buf); return -1; }
            q35_buf_reserve(&body, (size_t)cs + 1);
            for (unsigned long i = 0; i < cs; i++) {
                if (rdr_getc(&r, &c) != 0) { q35_buf_free(&body); q35_buf_free(&buf); return -1; }
                body.data[body.len++] = (char)c;
            }
            rdr_getc(&r, &c);
            rdr_getc(&r, &c);
        }
        body.data[body.len] = '\0';
        req->body = body.data;
        req->body_len = body.len;
        q35_buf_free(&buf);
        return 0;
    }

    if (req->content_length > 0) {
        size_t cl = (size_t)req->content_length;
        if (cl > MAX_BODY) { q35_buf_free(&buf); return -1; }
        req->body = (char *)malloc(cl + 1);
        size_t have = already < cl ? already : cl;
        if (have) memcpy(req->body, buf.data + header_len, have);
        while (have < cl) {
            ssize_t r = recv(fd, req->body + have, cl - have, 0);
            if (r <= 0) { free(req->body); req->body = NULL; q35_buf_free(&buf); return -1; }
            have += (size_t)r;
        }
        req->body[cl] = '\0';
        req->body_len = cl;
    } else {
        req->body = NULL;
        req->body_len = 0;
    }

    q35_buf_free(&buf);
    return 0;
}

static void respond_raw(int fd, int status, const char *status_text, const char *ctype,
                        const void *body, size_t body_len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Connection: close\r\n"
        "\r\n", status, status_text, ctype, body_len);
    send_all(fd, hdr, (size_t)n);
    if (body_len) send_all(fd, body, body_len);
}

static void handle_options(int fd) {
    const char *resp = "HTTP/1.1 204 No Content\r\n"
                       "Access-Control-Allow-Origin: *\r\n"
                       "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                       "Access-Control-Allow-Headers: *\r\n"
                       "Content-Length: 0\r\n"
                       "Connection: close\r\n\r\n";
    send_all(fd, resp, strlen(resp));
}

static void respond_not_found(int fd) {
    const char *b = "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}";
    respond_raw(fd, 404, "Not Found", "application/json", b, strlen(b));
}

typedef struct {
    int fd;
    q35_server *srv;
} conn_arg_t;

static void *handle_connection(void *arg) {
    conn_arg_t *ca = (conn_arg_t *)arg;
    int fd = ca->fd;
    q35_server *s = ca->srv;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    http_req_t req;
    memset(&req, 0, sizeof(req));
    req.content_length = -1;

    if (read_request(fd, &req) != 0) {
        free(req.body);
        close(fd);
        return NULL;
    }

    const char *body = req.body ? req.body : "";
    const int post = strcmp(req.method, "POST") == 0, get = strcmp(req.method, "GET") == 0;
    if (strcmp(req.method, "OPTIONS") == 0) {
        handle_options(fd);
    } else if (get && strcmp(req.path, "/health") == 0) {
        respond_raw(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}", 15);
    } else if (get && strcmp(req.path, "/v1/models") == 0) {
        q35_http_models(s, fd);
    } else if (post && strcmp(req.path, "/v1/completions") == 0) {
        q35_http_completion(s, fd, body, req.body_len);
    } else if (post && strcmp(req.path, "/v1/chat/completions") == 0) {
        q35_http_chat(s, fd, body, req.body_len);
    } else if (post && strcmp(req.path, "/tokenize") == 0) {
        q35_http_tokenize(s, fd, body, req.body_len);
    } else if (post && strcmp(req.path, "/detokenize") == 0) {
        q35_http_detokenize(s, fd, body, req.body_len);
    } else if (post && strcmp(req.path, "/apply-template") == 0) {
        q35_http_apply_template(s, fd, body, req.body_len);
    } else if (get && strcmp(req.path, "/props") == 0) {
        q35_http_props(s, fd);
    } else {
        respond_not_found(fd);
    }

    free(req.body);
    close(fd);
    return NULL;
}

// ---------------------------------------------------------------------------
// Helpers: RSS / model name / bind address
// ---------------------------------------------------------------------------

static double vmrss_mib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char line[256];
    double vmrss = -1.0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %lf kB", &vmrss) == 1) { vmrss /= 1024.0; break; }
    }
    fclose(f);
    return vmrss;
}

static char *model_name_from_path(const char *path) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    char *name = strdup(base);
    char *dot = strrchr(name, '.');
    if (dot && strcmp(dot, ".gguf") == 0) *dot = '\0';
    return name;
}


static int resolve_bind_addr(const char *host, int port, struct sockaddr_in *out) {
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char portstr[16];
    snprintf(portstr, sizeof(portstr), "%d", port);
    struct addrinfo *res = NULL;
    if (getaddrinfo(host, portstr, &hints, &res) != 0) return -1;
    if (res) {
        memcpy(out, res->ai_addr, res->ai_addrlen);
        freeaddrinfo(res);
        return 0;
    }
    return -1;
}


static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model <path_to_gguf> [options]\n"
        "\n"
        "OpenAI-compatible HTTP API server for Tuff.\n"
        "\n"
        "Options:\n"
        "  --model <path>             GGUF model file (required)\n"
        "  --port <n>                 listen port (default: 8080)\n"
        "  --host <addr>              bind address (default: 127.0.0.1)\n"
        "  -c, --ctx-size, --max-seq  max context length (default: 131072)\n"
        "  --fill-ram, --fill-vram    inflate context to maximize VRAM utilization\n"
        "  --max-gen <n>              max tokens per response, hard cap (default: 2048)\n"
        "  --system <prompt>          override the default chat system prompt\n"
        "  -np, --parallel <n>        slots (qwen35 dense only; >1 is an error for other models)\n"
        "  --chat-template-kwargs J   default template kwargs, e.g. '{\"enable_thinking\":true}'\n"
        "  --reasoning-format F       deepseek (default) | none\n"
        "  --steps-per-launch <n>     max decode launches between admissions (default 16)\n"
        "  --kv-quant <m>             KV cache quant: f32, q8_0/int8, q4_0 (default fp16 here)\n"
        "  --ple-io <m>               PLE/ngram table I/O: lazy (default), mmap, ram\n"
        "  --spec-mtp, --spec <N>     enable Qwen4 MTP speculation (N drafts 1..4)\n"
        "  --kv-unified, --jinja      accepted as no-ops\n"
        "\n"
        "Endpoints:\n"
        "  GET  /health  /v1/models  /props\n"
        "  POST /v1/completions        {\"prompt\":\"...\",\"max_tokens\":N,\"stream\":bool}\n"
        "  POST /v1/chat/completions   {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}],...}\n"
        "  POST /tokenize  /detokenize  /apply-template\n"
        "\n"
        "Sampling is the llama.cpp chain (penalties, top-k/top-p/min-p, temperature, seed) on every\n"
        "engine; logprobs need an engine that returns logits. Chat uses the Qwen template.\n",
        prog);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *host = "127.0.0.1";
    int port = 8080;
    int max_seq = 131072;
    int max_gen = 2048;
    int fill_ram = 0;
    int parallel = 1;
    const char *system_prompt = NULL;
    const char *chat_template_kwargs = NULL;
    int reasoning_format = 1;
    int steps_per_launch = 16;
    int kv_quant = -1;
    const char *ple_io = NULL;
    int spec_n = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if ((strcmp(argv[i], "--max-seq") == 0 || strcmp(argv[i], "-c") == 0 ||
                    strcmp(argv[i], "--ctx-size") == 0 || strcmp(argv[i], "--ctx") == 0 ||
                    strcmp(argv[i], "--context-size") == 0) && i + 1 < argc) {
            max_seq = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fill-ram") == 0 || strcmp(argv[i], "--fill-vram") == 0 ||
                   strcmp(argv[i], "--fill_ram") == 0 || strcmp(argv[i], "--fill_vram") == 0) {
            fill_ram = 1;
        } else if (strcmp(argv[i], "--max-gen") == 0 && i + 1 < argc) {
            max_gen = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--parallel") == 0 || strcmp(argv[i], "-np") == 0) && i + 1 < argc) {
            parallel = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (strcmp(argv[i], "--chat-template-kwargs") == 0 && i + 1 < argc) {
            chat_template_kwargs = argv[++i];
        } else if (strcmp(argv[i], "--reasoning-format") == 0 && i + 1 < argc) {
            const char *f = argv[++i];
            reasoning_format = (strcmp(f, "none") == 0) ? 0 : 1;
        } else if (strcmp(argv[i], "--steps-per-launch") == 0 && i + 1 < argc) {
            steps_per_launch = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--kv-quant") == 0 || strcmp(argv[i], "--kv") == 0) && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "f32") == 0 || strcmp(v, "fp32") == 0 || strcmp(v, "fp16") == 0) kv_quant = 0;
            else if (strcmp(v, "q8_0") == 0 || strcmp(v, "q8") == 0 || strcmp(v, "int8") == 0) kv_quant = 1;
            else if (strcmp(v, "q4_0") == 0 || strcmp(v, "q4") == 0) kv_quant = 2;
            else { fprintf(stderr, "Error: --kv-quant must be f32/fp16, q8_0/int8, or q4_0 (got '%s')\n", v); return 2; }
        } else if (strcmp(argv[i], "--ple-io") == 0 && i + 1 < argc) {
            ple_io = argv[++i];
            if (strcmp(ple_io, "ram") != 0 && strcmp(ple_io, "mmap") != 0 && strcmp(ple_io, "lazy") != 0) {
                fprintf(stderr, "Error: --ple-io must be ram, mmap, or lazy (got '%s')\n", ple_io);
                return 2;
            }
        } else if (strcmp(argv[i], "--spec-mtp") == 0) {
            spec_n = 1;
        } else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
            spec_n = atoi(argv[++i]);
            if (spec_n < 1 || spec_n > 4) {
                fprintf(stderr, "Error: --spec must be between 1 and 4 (got %d)\n", spec_n);
                return 2;
            }
        } else if (strcmp(argv[i], "--kv-unified") == 0 || strcmp(argv[i], "--jinja") == 0 ||
                   strcmp(argv[i], "--no-kv-unified") == 0 || strcmp(argv[i], "--no-jinja") == 0) {
            // accepted as no-ops, matching llama-server defaults
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required\n");
        print_usage(argv[0]);
        return 2;
    }
    if (max_seq < 16) { fprintf(stderr, "Error: --max-seq too small\n"); return 2; }
    if (max_gen < 1)  { fprintf(stderr, "Error: --max-gen must be >= 1\n"); return 2; }
    if (parallel < 1 || parallel > 32) { fprintf(stderr, "Error: --parallel must be 1..32\n"); return 2; }

    signal(SIGPIPE, SIG_IGN);

    if (kv_quant >= 0) setenv("TUFF_QWEN4_Q8KV", kv_quant == 1 ? "1" : "0", 1);
    if (ple_io) setenv("TUFF_PLE_IO", strcmp(ple_io, "ram") == 0 ? "ram" : "mmap", 1);
    if (spec_n > 0) {
        char nb[16];
        snprintf(nb, sizeof(nb), "%d", spec_n);
        setenv("TUFF_QWEN4_MTP", "1", 1);
        setenv("TUFF_QWEN4_CKPTS", "1", 1);
        setenv("TUFF_QWEN4_SPEC", nb, 1);
    }

    fprintf(stderr, "[tuff-server] TUFF_EXACT=%d (%s)\n", tuff_exact(),
            tuff_exact() ? "bit-exact reference kernels" : "fast paths permitted");
    fprintf(stderr, "[tuff-server] Loading GGUF model from: %s\n", model_path);

    tuff_arch_t arch = q35_model_is_arch(model_path) ? TUFF_ARCH_QWEN35 : tuff_detect_arch(model_path);
    const engine_vtable_t *vt = tuff_get_vtable(arch);
    if (!vt) {
        fprintf(stderr, "[tuff-server] Error: unsupported or unrecognized architecture in %s\n", model_path);
        return 1;
    }
    const int dense = arch == TUFF_ARCH_QWEN35;
    if (!dense && parallel > 1) {
        fprintf(stderr, "[tuff-server] Error: -np/--parallel > 1 requires the qwen35 dense engine "
                        "(%s serves one request at a time)\n", vt->name);
        return 2;
    }

    void *model = vt->model_load(model_path);
    if (!model) { fprintf(stderr, "[tuff-server] %s load failed\n", vt->name); return 1; }
    gguf_context_t *gguf = vt->model_get_gguf(model);
    if (!dense) {
        double rss_before = vmrss_mib();
        double t0 = (double)clock() / CLOCKS_PER_SEC;
        tuff_gguf_warmup_memory(gguf);
        double t1 = (double)clock() / CLOCKS_PER_SEC;
        fprintf(stderr, "[tuff-server] Page-warmup: %.2f s; VmRSS %.0f MiB -> %.0f MiB\n",
                t1 - t0, rss_before, vmrss_mib());
    }

    // -c is split evenly across slots (dense qwen35; every other engine has exactly one).
    int ctx = max_seq / parallel;
    if (ctx < 64) { fprintf(stderr, "[tuff-server] -c %d / -np %d leaves < 64 positions per slot\n", max_seq, parallel); return 1; }
    if (vt->gpu_prepare(model, &ctx, fill_ram) != 0) { fprintf(stderr, "[tuff-server] %s prepare failed\n", vt->name); return 1; }
    void *engine = dense ? (void *)q35_engine_init((q35_model *)model, ctx, parallel) : vt->engine_init(model, ctx);
    if (!engine) { fprintf(stderr, "[tuff-server] %s engine_init failed\n", vt->name); return 1; }
    if (!dense) { sampler_params_t greedy = sampler_params_default(); vt->engine_set_sampler(engine, &greedy); }
    tokenizer_t *tok = tokenizer_init(gguf);
    if (!tok) { fprintf(stderr, "[tuff-server] tokenizer init failed\n"); return 1; }
    char *model_name = model_name_from_path(model_path);
    fprintf(stderr, "[tuff-server] engine=%s slots=%d ctx/slot=%d\n", vt->name, parallel, ctx);

    q35_server_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vt = vt;
    cfg.model = model;
    cfg.engine = engine;
    cfg.tok = tok;
    cfg.gguf = gguf;
    cfg.vocab = (int)vt->model_get_vocab_size(model);
    cfg.model_name = model_name;
    cfg.system_prompt = system_prompt;
    cfg.chat_template_kwargs = chat_template_kwargs;
    cfg.n_slots = parallel;
    cfg.slot_ctx = ctx;
    cfg.max_gen = max_gen;
    cfg.steps_per_launch = steps_per_launch;
    cfg.reasoning_format = reasoning_format;
    cfg.mtp_spec = spec_n;
    q35_server *srv = q35_server_create(&cfg);
    if (!srv) { fprintf(stderr, "[tuff-server] scheduler init failed\n"); return 1; }

    fprintf(stderr, "[tuff-server] model=%s vocab=%d max_seq=%d max_gen=%d\n", model_name, cfg.vocab, ctx, max_gen);
    fprintf(stderr, "[tuff-server] RSS=%.0f MiB  VRAM=%.1f MiB\n", vmrss_mib(), gpu_vram_used_mb());

    // Bind + listen
    struct sockaddr_in addr;
    if (resolve_bind_addr(host, port, &addr) != 0) {
        fprintf(stderr, "[tuff-server] Failed to resolve host %s\n", host);
        return 1;
    }
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("[tuff-server] socket"); return 1; }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("[tuff-server] bind");
        close(lfd);
        return 1;
    }
    if (listen(lfd, 128) < 0) { perror("[tuff-server] listen"); close(lfd); return 1; }

    fprintf(stderr, "[tuff-server] listening on http://%s:%d  (model=%s, RSS=%.0f MiB, VRAM=%.1f MiB)\n",
            host, port, model_name, vmrss_mib(), gpu_vram_used_mb());
    fprintf(stderr, "[tuff-server] endpoints: /health /v1/models /v1/completions /v1/chat/completions\n");

    for (;;) {
        struct sockaddr_in ca;
        socklen_t clen = sizeof(ca);
        int cfd = accept(lfd, (struct sockaddr *)&ca, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("[tuff-server] accept");
            continue;
        }
        conn_arg_t *arg = (conn_arg_t *)malloc(sizeof(conn_arg_t));
        arg->fd = cfd;
        arg->srv = srv;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, handle_connection, arg) != 0) {
            close(cfd);
            free(arg);
        }
        pthread_attr_destroy(&attr);
    }

    return 0;
}
