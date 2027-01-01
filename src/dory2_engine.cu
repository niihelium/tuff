#include "dory2_engine.hpp"
#include "dory2_gemv.cuh"
#include "kernels_sm86_dense.cuh"
#include "vmm_arena.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <vector>

namespace leanlab {
namespace {

constexpr int H = D2_HIDDEN;
constexpr int C = D2_COND_DIM;
constexpr int KV_DIM = D2_KV_DIM;

struct Map {
    const uint8_t *ptr = nullptr;
    size_t size = 0;
    bool open(const char *path) {
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        void *m = MAP_FAILED;
        if (fstat(fd, &st) == 0 && st.st_size > 0)
            m = mmap(nullptr, size = (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        ptr = static_cast<const uint8_t *>(m);
        return true;
    }
    ~Map() { if (ptr) munmap(const_cast<uint8_t *>(ptr), size); }
};

struct Layer {
    DevTensor norm{};
    // GDP
    DevTensor q{}, k{}, v{}, z{}, out{}, a{}, b{}, conv{}, A_log{}, dt_bias{}, mnorm{};
    // MLP
    DevTensor up{}, down{};
    // loop conditioning
    DevTensor cdown{}, cup{};
    int gdp_base = -1, attn_base = -1; // state instance of loop 0
};

struct Cond { // device vectors of one (layer, conditioning index)
    const float *gamma1 = nullptr, *beta = nullptr, *adapter = nullptr, *gate1 = nullptr;
};
struct Seam {
    const float *gamma1 = nullptr, *beta = nullptr, *mix = nullptr, *step = nullptr; // step: exit gate * softplus(alpha)
};

struct KvSlot { VmmBuffer k, v; }; // [tokens, d2_kv_row_bytes]

float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

} // namespace

struct Dory2Engine::Impl {
    Map file;
    const Dory2Header *hdr = nullptr;
    std::map<std::string, const TensorDesc *> desc;
    uint8_t *slab = nullptr;
    int K = 0;
    int past = 0;
    int last_T = 0;
    int max_ctx = 0, saved_past = -1;
    KvQuant kvq = KvQuant::F16;
    KvMode mode = KvMode::PerLoop;
    float *part = nullptr, *saved_state = nullptr, *saved_hist = nullptr;
    cudaStream_t s = nullptr, side = nullptr; // side: short branches next to s
    cudaEvent_t fork = nullptr, join = nullptr;

    Layer layer[D2_N_LAYERS];
    Cond cond[D2_N_LAYERS][D2_MAX_LOOPS + 1];
    Seam seam[D2_MAX_LOOPS];
    DevTensor embed{}, lm_head{}, norm_f{}, entry_norm{}, state_proj{};
    const float *state_bias = nullptr;

    int n_gdp = 0, n_attn = 0;
    float *gdp_state = nullptr, *conv_hist = nullptr;
    std::vector<KvSlot> kv;

    float *d_cond = nullptr;
    int32_t *d_ids = nullptr;
    float *x = nullptr, *xr = nullptr, *input_h = nullptr, *loop_in = nullptr, *normed = nullptr, *mix = nullptr,
          *adapt = nullptr, *adapt_up = nullptr, *wide = nullptr, *conv = nullptr, *bk = nullptr, *bq = nullptr,
          *bz = nullptr, *ba = nullptr, *bb = nullptr, *gy = nullptr, *hidden = nullptr, *d_logits = nullptr;
    DenseQ81Block *q8 = nullptr;
    uint8_t *qk = nullptr;       // dory2_gemv activations
    const float *mv_in = nullptr; // input of the following mv() calls and which int8 copies of it exist
    int mv_n = 0;
    bool have_q8 = false, have_qk = false;
    int *d_past = nullptr;       // device copy of `past`
    int n_part = 1;              // attention key partitions of the current forward
    cudaGraphExec_t graph = nullptr; // one-token forward, valid while n_part == graph_part
    int graph_part = 0;
    float *am_val = nullptr;
    int *am_idx = nullptr, *am_tok = nullptr;
    std::vector<void *> owned;

    ~Impl() {
        if (s) cudaStreamSynchronize(s);
        if (side) cudaStreamSynchronize(side);
        if (graph) cudaGraphExecDestroy(graph);
        for (void *p : owned) cudaFree(p);
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
        if (side) cudaStreamDestroy(side);
        if (s) cudaStreamDestroy(s);
    }

    template <class T> bool alloc(T *&p, size_t n) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
            fprintf(stderr, "[dory2] cudaMalloc(%zu MiB) failed\n", (n * sizeof(T)) >> 20);
            return false;
        }
        owned.push_back(p);
        return true;
    }

    const TensorDesc *find(const std::string &name) const {
        auto it = desc.find(name);
        if (it == desc.end()) { fprintf(stderr, "[dory2] missing tensor %s\n", name.c_str()); return nullptr; }
        return it->second;
    }
    bool tensor(const std::string &name, DevTensor &t) const {
        const TensorDesc *d = find(name);
        if (!d || d->offset >= hdr->gpu_bytes) return false;
        t = {slab + d->offset, d->qtype, (int)d->dims[0], d->ndims > 1 ? (int)d->dims[1] : 1};
        return true;
    }
    const uint8_t *host(const TensorDesc *d) const { return file.ptr + hdr->data_offset + d->offset; }

    // y = W x (+ bias) in float on the CPU, for the host-only conditioning weights (BF16 weight, F32 bias).
    bool linear(const std::string &name, const float *in, std::vector<float> &out) const {
        const TensorDesc *w = find(name + ".weight"), *b = find(name + ".bias");
        if (!w || !b || w->qtype != QT_BF16 || b->qtype != QT_F32) return false;
        const int n_in = (int)w->dims[0], n_out = (int)w->dims[1];
        const uint16_t *W = reinterpret_cast<const uint16_t *>(host(w));
        out.assign(reinterpret_cast<const float *>(host(b)), reinterpret_cast<const float *>(host(b)) + n_out);
        for (int r = 0; r < n_out; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < n_in; ++c) {
                const uint32_t u = (uint32_t)W[(size_t)r * n_in + c] << 16;
                float f;
                memcpy(&f, &u, 4);
                acc += f * in[c];
            }
            out[r] += acc;
        }
        return true;
    }

    bool build_conditioning() {
        // conds[t], t = 0..K: progress (t+1)/K (1.0 for the output block), budget K/4
        std::vector<std::vector<float>> conds(K + 1);
        for (int t = 0; t <= K; ++t) {
            float emb[2 * C];
            const float values[2] = {t < K ? (float)(t + 1) / K : 1.0f, (float)K / D2_MAX_LOOPS};
            for (int e = 0; e < 2; ++e)
                for (int i = 0; i < C / 2; ++i) {
                    const float a = values[e] * std::exp(-std::log(100.0f) * i / (C / 2)) * 100.0f;
                    emb[e * C + i] = std::cos(a);
                    emb[e * C + C / 2 + i] = std::sin(a);
                }
            std::vector<float> hid;
            if (!linear("model.loop_conditioner.mlp.0", emb, hid)) return false;
            for (float &v : hid) v = v / (1.0f + std::exp(-v));
            if (!linear("model.loop_conditioner.mlp.2", hid.data(), conds[t])) return false;
        }

        std::vector<float> flat;
        std::vector<std::pair<const float **, size_t>> fix; // pointers to patch after upload
        auto put = [&](const float **dst, const std::vector<float> &v) {
            fix.push_back({dst, flat.size()});
            flat.insert(flat.end(), v.begin(), v.end());
        };
        std::vector<float> v;
        for (int il = D2_N_INPUT; il < D2_N_LAYERS; ++il) {
            const std::string p = "model.layers." + std::to_string(il) + ".loop_conditioning.";
            const bool rec = il < D2_N_INPUT + D2_N_RECURRENT;
            for (int t = rec ? 0 : K; t < (rec ? K : K + 1); ++t) {
                Cond &c = cond[il][t];
                const std::pair<const char *, const float **> heads[] = {
                    {"gamma_head", &c.gamma1}, {"beta_head", &c.beta},
                    {"adapter_gate", &c.adapter}, {"gate_head", &c.gate1}};
                for (const auto &[name, dst] : heads) {
                    if (!linear(p + name, conds[t].data(), v)) return false;
                    if (dst == &c.gamma1 || dst == &c.gate1)
                        for (float &f : v) f += 1.0f;
                    put(dst, v);
                }
            }
        }
        const TensorDesc *al = find("model.state_update.base_alpha_raw");
        if (!al || al->qtype != QT_F32) return false;
        const float *alpha = reinterpret_cast<const float *>(host(al));
        for (int t = 0; t < K; ++t) {
            Seam &sm = seam[t];
            if (!linear("model.loop_seam.entry_gamma", conds[t].data(), v)) return false;
            for (float &f : v) f += 1.0f;
            put(&sm.gamma1, v);
            if (!linear("model.loop_seam.entry_beta", conds[t].data(), v)) return false;
            put(&sm.beta, v);
            if (!linear("model.loop_seam.input_mix", conds[t].data(), v)) return false;
            put(&sm.mix, v);
            if (!linear("model.loop_seam.exit_gate", conds[t].data(), v)) return false;
            for (int i = 0; i < H; ++i) v[i] = (v[i] + (t == 0 ? 1.0f : 0.0f)) * softplus(alpha[i]);
            put(&sm.step, v);
        }
        if (!alloc(d_cond, flat.size())) return false;
        if (cudaMemcpy(d_cond, flat.data(), flat.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        for (auto &[dst, off] : fix) *dst = d_cond + off;
        return true;
    }

    bool load(const std::string &path, int num_loops, KvQuant quant_mode, KvMode kv_mode, int ctx) {
        K = num_loops;
        kvq = quant_mode;
        mode = kv_mode;
        max_ctx = ctx;
        if (max_ctx < 1 || max_ctx > Dory2Engine::kMaxContext) {
            fprintf(stderr, "[dory2] context size must be 1..%d\n", Dory2Engine::kMaxContext);
            return false;
        }
        if (K < 1 || K > D2_MAX_LOOPS) { fprintf(stderr, "[dory2] loops must be 1..4\n"); return false; }
        if (!file.open(path.c_str())) { fprintf(stderr, "[dory2] cannot map %s\n", path.c_str()); return false; }
        hdr = reinterpret_cast<const Dory2Header *>(file.ptr);
        if (file.size < sizeof(*hdr) || hdr->magic != D2P_MAGIC || hdr->version != D2P_VERSION ||
            hdr->total_bytes != file.size || hdr->data_offset > file.size ||
            hdr->gpu_bytes > file.size - hdr->data_offset ||
            sizeof(*hdr) + (uint64_t)hdr->n_tensors * sizeof(TensorDesc) > hdr->data_offset) {
            fprintf(stderr, "[dory2] not a valid .d2p bundle: %s\n", path.c_str());
            return false;
        }
        const TensorDesc *td = reinterpret_cast<const TensorDesc *>(file.ptr + sizeof(*hdr));
        for (uint32_t i = 0; i < hdr->n_tensors; ++i) {
            if (td[i].offset + td[i].size_bytes > file.size - hdr->data_offset) return false;
            desc[std::string(td[i].name, strnlen(td[i].name, sizeof(td[i].name)))] = &td[i];
        }
        if (cudaStreamCreate(&s) != cudaSuccess || cudaStreamCreate(&side) != cudaSuccess ||
            cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&join, cudaEventDisableTiming) != cudaSuccess) return false;
        if (!alloc(slab, hdr->gpu_bytes)) return false;
        if (cudaMemcpy(slab, file.ptr + hdr->data_offset, hdr->gpu_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;

        bool ok = tensor("model.embed_tokens.weight", embed) && tensor("lm_head.weight", lm_head) &&
                  tensor("model.norm_f.weight", norm_f) && tensor("model.loop_seam.entry_norm.weight", entry_norm) &&
                  tensor("model.state_update.proj.weight", state_proj);
        DevTensor bias{};
        ok = ok && tensor("model.state_update.proj.bias", bias);
        if (!ok || (embed.qtype != QT_Q8_0 && embed.qtype != QT_Q6_K)) return false;
        state_bias = static_cast<const float *>(bias.dev);

        for (int il = 0; il < D2_N_LAYERS; ++il) {
            Layer &L = layer[il];
            const std::string p = "model.layers." + std::to_string(il) + ".";
            const std::string m = p + "mixer.";
            const int copies = (il >= D2_N_INPUT && il < D2_N_INPUT + D2_N_RECURRENT) ? K : 1;
            ok = ok && tensor(p + "norm.weight", L.norm);
            if (d2_is_linear(il)) {
                ok = ok && tensor(m + "q_proj.weight", L.q) && tensor(m + "k_proj.weight", L.k) &&
                     tensor(m + "v_proj.weight", L.v) && tensor(m + "z_proj.weight", L.z) &&
                     tensor(m + "out_proj.weight", L.out) && tensor(m + "a_proj.weight", L.a) &&
                     tensor(m + "b_proj.weight", L.b) && tensor(m + "conv1d.weight", L.conv) &&
                     tensor(m + "A_log", L.A_log) && tensor(m + "dt_bias", L.dt_bias) &&
                     tensor(m + "norm.weight", L.mnorm);
                L.gdp_base = n_gdp;
                n_gdp += copies;
            } else if (d2_is_attn(il)) {
                ok = ok && tensor(m + "q_proj.weight", L.q) && tensor(m + "k_proj.weight", L.k) &&
                     tensor(m + "v_proj.weight", L.v) && tensor(m + "o_proj.weight", L.out);
                L.attn_base = n_attn;
                n_attn += mode == KvMode::LastLoop ? 1 : copies;
            } else {
                ok = ok && tensor(m + "up_proj.weight", L.up) && tensor(m + "down_proj.weight", L.down);
            }
            if (il >= D2_N_INPUT)
                ok = ok && tensor(p + "loop_conditioning.down_proj.weight", L.cdown) &&
                     tensor(p + "loop_conditioning.up_proj.weight", L.cup);
        }
        if (!ok || !build_conditioning()) return false;

        kv.resize(n_attn);
        for (KvSlot &k : kv)
            if (!k.k.reserve(max_ctx * d2_kv_row_bytes(kvq, false)) || !k.v.reserve(max_ctx * d2_kv_row_bytes(kvq, true)))
                return false;

        constexpr size_t T = kMaxChunk;
        constexpr size_t S = (size_t)D2_GDP_HV * D2_GDP_DK * D2_GDP_DV;
        ok = alloc(gdp_state, n_gdp * S) && alloc(conv_hist, (size_t)n_gdp * 3 * D2_CONV_DIM) &&
             alloc(d_ids, T) && alloc(x, T * H) && alloc(xr, T * H) && alloc(input_h, T * H) &&
             alloc(loop_in, T * H) && alloc(normed, T * H) && alloc(mix, T * H) && alloc(adapt, T * C) &&
             alloc(adapt_up, T * H) && alloc(wide, T * D2_INTER) && alloc(conv, T * D2_CONV_DIM) &&
             alloc(bk, T * D2_CONV_KEY) && alloc(bq, T * H) && alloc(bz, T * H) && alloc(ba, T * D2_GDP_HV) &&
             alloc(bb, T * D2_GDP_M * D2_GDP_HV) && alloc(gy, T * H) && alloc(hidden, T * H) &&
             alloc(d_logits, (size_t)kMaxLogitRows * D2_VOCAB) && alloc(q8, T * (D2_INTER / 32)) &&
             alloc(qk, dory2_gemv_ws_bytes(D2_INTER, (int)T)) && alloc(d_past, 1) &&
             alloc(part, (size_t)D2_ATTN_PART_ROWS * D2_N_HEADS * D2_ATTN_PART_STRIDE) && alloc(am_val, 256) && alloc(am_idx, 256) && alloc(am_tok, 1);
        if (!ok) return false;
        reset();
        return cudaStreamSynchronize(s) == cudaSuccess;
    }

    void reset() {
        past = last_T = 0;
        saved_past = -1;
        cudaMemsetAsync(gdp_state, 0, (size_t)n_gdp * D2_GDP_HV * D2_GDP_DK * D2_GDP_DV * 4, s);
        cudaMemsetAsync(conv_hist, 0, (size_t)n_gdp * 3 * D2_CONV_DIM * 4, s);
    }

    bool save() {
        const size_t st = (size_t)n_gdp * D2_GDP_HV * D2_GDP_DK * D2_GDP_DV, h = (size_t)n_gdp * 3 * D2_CONV_DIM;
        if (!saved_state && (!alloc(saved_state, st) || !alloc(saved_hist, h))) return false;
        cudaMemcpyAsync(saved_state, gdp_state, st * 4, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(saved_hist, conv_hist, h * 4, cudaMemcpyDeviceToDevice, s);
        saved_past = past;
        return cudaGetLastError() == cudaSuccess;
    }
    bool rewind() {
        if (saved_past < 0 || past < saved_past) return false;
        cudaMemcpyAsync(gdp_state, saved_state, (size_t)n_gdp * D2_GDP_HV * D2_GDP_DK * D2_GDP_DV * 4,
                        cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(conv_hist, saved_hist, (size_t)n_gdp * 3 * D2_CONV_DIM * 4, cudaMemcpyDeviceToDevice, s);
        past = saved_past; // KV rows beyond past are overwritten by the next forward
        last_T = 0;
        return cudaGetLastError() == cudaSuccess;
    }

    // dory2_gemv, or the kernels of kernels_sm86_dense? tuff's Q6_K kernel is the faster one for a few tokens.
    static bool wants_qk(const DevTensor &W, int T) {
        return W.qtype == QT_Q4_K || W.qtype == QT_Q5_K || (W.qtype == QT_Q6_K && T >= 6);
    }
    // Announce the (rewritten) input of the following mv() calls. Returns the int8 copy that W, the first of them,
    // needs, for the kernel that writes the input; other copies are made on first use.
    D2QuantOut quant(const float *in, int n, int T, const DevTensor &W) {
        mv_in = in;
        mv_n = n;
        have_qk = wants_qk(W, T);
        have_q8 = !have_qk && (W.qtype == QT_Q8_0 || W.qtype == QT_Q6_K);
        if (have_qk) return dory2_gemv_ws(qk, n, T);
        return {have_q8 ? q8 : nullptr};
    }
    // y[i] = W[i] * in for n <= 4 matrices
    void mv(std::initializer_list<const DevTensor *> Ws, std::initializer_list<float *> ys, int T) {
        const DevTensor *const *W = Ws.begin();
        float *const *y = ys.begin();
        for (int i = 0, m, n = (int)Ws.size(); i < n; i += m) {
            for (m = 1; i + m < n && W[i + m]->qtype == W[i]->qtype; ++m) {}
            if (wants_qk(*W[i], T)) {
                if (!have_qk) dory2_gemv_quant(mv_in, qk, mv_n, T, s);
                have_qk = true;
                dory2_gemv(W + i, m, qk, y + i, T, s);
                continue;
            }
            if (!have_q8 && (W[i]->qtype == QT_Q8_0 || W[i]->qtype == QT_Q6_K)) {
                dense_quant_q8_1(mv_in, q8, mv_n, T, s);
                have_q8 = true;
            }
            if (T == 1 && W[i]->qtype == QT_Q8_0 && dense_gemv_q8_0_multi(W + i, m, q8, y + i, s)) continue;
            for (int j = i; j < i + m; ++j) dense_gemv_prefill(*W[j], mv_in, q8, y[j], T, s);
        }
    }

    // normed is the input of both mixers, announced by run_layer
    void gdp(const Layer &L, int inst, int T) {
        float *v = wide;
        // The small FP32-input projections run next to the large ones instead of after them.
        const bool split = L.a.qtype == QT_BF16 && L.b.qtype == QT_BF16;
        bool side_ok = false;
        if (split) {
            if (cudaEventRecord(fork, s) == cudaSuccess && cudaStreamWaitEvent(side, fork, 0) == cudaSuccess) {
                dense_gemv_prefill(L.a, normed, nullptr, ba, T, side);
                dense_gemv_prefill(L.b, normed, nullptr, bb, T, side);
                side_ok = (cudaEventRecord(join, side) == cudaSuccess);
                if (!side_ok) cudaStreamSynchronize(side);
            }
        }
        mv({&L.v, &L.k, &L.q, &L.z}, {v, bk, bq, bz}, T);
        if (side_ok) {
            if (cudaStreamWaitEvent(s, join, 0) != cudaSuccess) cudaStreamSynchronize(side);
        } else {
            mv({&L.a, &L.b}, {ba, bb}, T);
        }
        d2_gdp_mixer(v, bk, bq, static_cast<const float *>(L.conv.dev), conv_hist + (size_t)inst * 3 * D2_CONV_DIM,
                     conv, ba, bb, static_cast<const float *>(L.A_log.dev), static_cast<const float *>(L.dt_bias.dev),
                     gdp_state + (size_t)inst * D2_GDP_HV * D2_GDP_DK * D2_GDP_DV, gy, T, s);
        d2_group_norm(gy, bz, static_cast<const float *>(L.mnorm.dev), bq, H,
                      D2_NORM_GROUP_DIM, T, s, {}, quant(bq, H, T, L.out));
        mv({&L.out}, {mix}, T);
    }

    void attention(const Layer &L, int slot, int T) {
        float *k = wide, *v = wide + (size_t)T * KV_DIM;
        mv({&L.q, &L.k, &L.v}, {bq, k, v}, T);
        if (kvq != KvQuant::F16) {
            d2_wht(k, T * D2_N_KV_HEADS, false, s);
            d2_wht(v, T * D2_N_KV_HEADS, false, s);
            d2_wht(bq, T * D2_N_HEADS, false, s);
        }
        d2_kv_write(kvq, k, v, kv[slot].k.ptr(), kv[slot].v.ptr(), d_past, T, s);
        d2_attention(kvq, bq, kv[slot].k.ptr(), kv[slot].v.ptr(), part, gy, d_past, n_part, T, s);
        quant(gy, H, T, L.out);
        have_qk = have_q8 = false; // gy comes without an int8 copy
        mv({&L.out}, {mix}, T);
    }

    void run_layer(int il, int loop, float *h, int T) {
        const Layer &L = layer[il];
        const bool rec = il >= D2_N_INPUT && il < D2_N_INPUT + D2_N_RECURRENT;
        const Cond *c = il >= D2_N_INPUT ? &cond[il][rec ? loop : K] : nullptr;
        const DevTensor &first = d2_is_linear(il) ? L.v : d2_is_attn(il) ? L.q : L.up; // of the mixer
        D2Affine f;
        if (c) { f.a = c->gamma1; f.b = c->beta; }
        d2_group_norm(h, nullptr, static_cast<const float *>(L.norm.dev), normed, H, H, T, s, f,
                      quant(normed, H, T, c ? L.cdown : first));
        if (c) {
            mv({&L.cdown}, {adapt}, T);
            d2_affine(adapt, adapt, {c->adapter}, C, T, s, quant(adapt, C, T, L.cup));
            mv({&L.cup}, {adapt_up}, T);
            d2_affine(normed, normed, {nullptr, nullptr, nullptr, adapt_up}, H, T, s, quant(normed, H, T, first));
        }
        if (d2_is_linear(il)) {
            gdp(L, L.gdp_base + (rec ? loop : 0), T);
        } else if (d2_is_attn(il)) {
            attention(L, L.attn_base + (rec && mode == KvMode::PerLoop ? loop : 0), T);
        } else {
            mv({&L.up}, {wide}, T);
            d2_relu_sq(wide, D2_INTER, T, s, quant(wide, D2_INTER, T, L.down));
            mv({&L.down}, {mix}, T);
        }
        d2_affine(h, h, {nullptr, nullptr, c ? c->gate1 : nullptr, mix}, H, T, s);
    }

    size_t kv_bytes() const {
        size_t n = 0;
        for (const KvSlot &k : kv) n += k.k.committed_bytes() + k.v.committed_bytes();
        return n;
    }

    template <bool kWithHooks>
    bool forward(const int32_t *tokens, int T, const Dory2Hooks *hooks) {
        if (T < 1 || T > kMaxChunk) return false;
        if (past + T > max_ctx) {
            fprintf(stderr, "[dory2] context overflow: %d cached + %d new tokens > context size %d\n", past, T,
                    max_ctx);
            return false;
        }
        for (int i = 0; i < T; ++i)
            if (tokens[i] < 0 || tokens[i] >= D2_VOCAB) return false;
        // commit every KV slot before any state changes, so running out of memory leaves the sequence intact
        for (KvSlot &k : kv)
            if (!k.k.ensure_committed((past + T) * d2_kv_row_bytes(kvq, false)) ||
                !k.v.ensure_committed((past + T) * d2_kv_row_bytes(kvq, true))) {
                fprintf(stderr, "[dory2] out of VRAM growing the KV cache past %d tokens (%zu MiB committed); "
                        "use a smaller --kv-quant, --kv-mode last_loop or a smaller context\n", past,
                        kv_bytes() >> 20);
                return false;
            }

        if (cudaMemcpyAsync(d_ids, tokens, (size_t)T * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_past, &past, 4, cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
        n_part = d2_attn_parts(past + T, T);
        if constexpr (kWithHooks) {
            body<true>(T, hooks);
        } else if (T > 1) {
            body<false>(T, nullptr);
        } else {
            if (graph && graph_part != n_part) { // rare: every 256 tokens up to 10K, then never
                cudaStreamSynchronize(s);
                cudaGraphExecDestroy(graph);
                graph = nullptr;
            }
            if (!graph) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
                body<false>(1, nullptr);
                if (cudaStreamEndCapture(s, &g) != cudaSuccess || cudaGraphInstantiate(&graph, g, 0) != cudaSuccess) {
                    fprintf(stderr, "[dory2] graph capture: %s\n", cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
                cudaGraphDestroy(g);
                graph_part = n_part;
            }
            if (cudaGraphLaunch(graph, s) != cudaSuccess) return false;
        }
        past += T;
        last_T = T;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) fprintf(stderr, "[dory2] forward: %s\n", cudaGetErrorString(e));
        return e == cudaSuccess;
    }

    // The whole model for the T tokens in d_ids at position *d_past. Depends on nothing else that changes per step.
    template <bool kWithHooks>
    void body(int T, const Dory2Hooks *hooks) {
        auto tag = [&](const char *fmt, int loop, int il, float *h) {
            if constexpr (kWithHooks) {
                char name[16];
                if (loop >= 0 && il >= 0) snprintf(name, sizeof(name), fmt, loop, il);
                else snprintf(name, sizeof(name), fmt, loop >= 0 ? loop : il);
                hooks->on_virtual_tag(name, loop, il, h, T, s, hooks->ctx);
            }
        };

        d2_embed(embed.dev, embed.qtype, d_ids, x, T, s);
        for (int il = 0; il < D2_N_INPUT; ++il) {
            run_layer(il, 0, x, T);
            tag("in_%d", -1, il, x);
        }
        tag("h_in", -1, -1, x);
        const size_t bytes = (size_t)T * H * 4;
        cudaMemcpyAsync(input_h, x, bytes, cudaMemcpyDeviceToDevice, s); // x is the loop state from here on

        for (int loop = 0; loop < K; ++loop) {
            d2_affine(loop_in, x, {nullptr, nullptr, nullptr, input_h}, H, T, s);
            if (loop == 0) {
                cudaMemcpyAsync(xr, loop_in, bytes, cudaMemcpyDeviceToDevice, s);
            } else {
                const Seam &sm = seam[loop];
                d2_group_norm(loop_in, nullptr, static_cast<const float *>(entry_norm.dev), xr, H, H, T, s,
                              {sm.gamma1, sm.beta, sm.mix, input_h});
            }
            for (int il = D2_N_INPUT; il < D2_N_INPUT + D2_N_RECURRENT; ++il) {
                run_layer(il, loop, xr, T);
                tag("l%d_%d", loop, il, xr);
            }
            quant(loop_in, H, T, state_proj);
            have_qk = have_q8 = false; // the layers have overwritten it
            mv({&state_proj}, {mix}, T);
            d2_state_update(x, xr, mix, state_bias, seam[loop].step, T, s);
            tag("s%d", loop, -1, x);
        }
        for (int il = D2_N_INPUT + D2_N_RECURRENT; il < D2_N_LAYERS; ++il) {
            run_layer(il, K, x, T);
            tag("out_%d", -1, il, x);
        }
        d2_group_norm(x, nullptr, static_cast<const float *>(norm_f.dev), hidden, H, H, T, s);
    }
};

Dory2Engine::Dory2Engine() : p_(new Impl()) {}
Dory2Engine::~Dory2Engine() = default;

bool Dory2Engine::load(const std::string &path, int num_loops, KvQuant kvq, KvMode mode, int max_ctx) {
    p_.reset(new Impl());
    return p_->load(path, num_loops, kvq, mode, max_ctx);
}
bool Dory2Engine::save() { return p_->save(); }
bool Dory2Engine::rewind() { return p_->rewind(); }
size_t Dory2Engine::kv_bytes() const { return p_->kv_bytes(); }
bool Dory2Engine::kv_read(int slot, std::vector<uint8_t> &k, std::vector<uint8_t> &v) const {
    if (slot < 0 || slot >= (int)p_->kv.size() || p_->past < 1) return false;
    k.resize(p_->past * d2_kv_row_bytes(p_->kvq, false));
    v.resize(p_->past * d2_kv_row_bytes(p_->kvq, true));
    return cudaMemcpyAsync(k.data(), p_->kv[slot].k.ptr(), k.size(), cudaMemcpyDeviceToHost, p_->s) == cudaSuccess &&
           cudaMemcpyAsync(v.data(), p_->kv[slot].v.ptr(), v.size(), cudaMemcpyDeviceToHost, p_->s) == cudaSuccess &&
           cudaStreamSynchronize(p_->s) == cudaSuccess;
}
void Dory2Engine::reset() { p_->reset(); }
int Dory2Engine::past() const { return p_->past; }
bool Dory2Engine::forward(const int32_t *tokens, int T) { return p_->forward<false>(tokens, T, nullptr); }
bool Dory2Engine::forward_hooked(const int32_t *tokens, int T, const Dory2Hooks &hooks) {
    return hooks.on_virtual_tag ? p_->forward<true>(tokens, T, &hooks) : p_->forward<false>(tokens, T, nullptr);
}
const float *Dory2Engine::hidden() const { return p_->hidden; }
cudaStream_t Dory2Engine::stream() const { return p_->s; }

const float *Dory2Engine::logits(int first, int n) {
    if (first < 0 || n < 1 || n > kMaxLogitRows || first + n > p_->last_T) return nullptr;
    const float *h = p_->hidden + (size_t)first * H;
    p_->quant(h, H, n, p_->lm_head);
    p_->have_qk = p_->have_q8 = false;
    p_->mv({&p_->lm_head}, {p_->d_logits}, n);
    return p_->d_logits;
}

int Dory2Engine::argmax_last() {
    const float *l = logits(p_->last_T - 1, 1);
    if (!l) return -1;
    dense_argmax(l, p_->am_val, p_->am_idx, p_->am_tok, 1, D2_VOCAB, p_->s);
    int tok = -1;
    if (cudaMemcpyAsync(&tok, p_->am_tok, 4, cudaMemcpyDeviceToHost, p_->s) != cudaSuccess ||
        cudaStreamSynchronize(p_->s) != cudaSuccess) return -1;
    return tok;
}

} // namespace leanlab
