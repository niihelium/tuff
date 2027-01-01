#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_csv_ints(const char *s) {
    std::vector<int32_t> out;
    while (*s) {
        char *end = nullptr;
        long v = strtol(s, &end, 10);
        if (end == s) break;
        out.push_back((int32_t)v);
        s = end;
        if (*s == ',') s++;
    }
    return out;
}

int main(int argc, char **argv) {
    leanlab::EngineConfig cfg;
    cfg.pack_dir     = "/run/media/nii/pohjola/leanlab_qwen4_q3k";
    cfg.shard1_gguf  = "/run/media/nii/pohjola/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf";
    cfg.ple_gguf     = "/run/media/nii/pohjola/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf";
    cfg.profile_path = "/run/media/nii/pohjola/tmp_strata_qwen4_q3k/expert-profile-real.bin";

    std::vector<int32_t> prompt = {7734, 264, 4101, 12654, 709, 310, 12204, 76938, 4947, 5199, 7638, 321, 2830, 264, 4479, 889, 321, 3010, 10121, 13};
    std::string prompts_file;
    std::string record_path;
    bool profile_given = false;
    int n_gen = 64;
    int warmup = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--version" || a == "-V") { puts("tuff 2.1 (qwen4-sm86)"); return 0; }
        if (a == "--pack" && i + 1 < argc) cfg.pack_dir = argv[++i];
        else if (a == "--shard1" && i + 1 < argc) cfg.shard1_gguf = argv[++i];
        else if (a == "--ple-gguf" && i + 1 < argc) cfg.ple_gguf = argv[++i];
        else if (a == "--profile" && i + 1 < argc) { cfg.profile_path = argv[++i]; profile_given = true; }
        else if (a == "--record-profile" && i + 1 < argc) { record_path = argv[++i]; cfg.record_profile = true; }
        else if (a == "-c" && i + 1 < argc) cfg.max_ctx = atoi(argv[++i]);
        else if (a == "--init-ctx" && i + 1 < argc) cfg.init_ctx = atoi(argv[++i]);
        else if (a == "-n" && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (a == "--reserve-mib" && i + 1 < argc) cfg.reserve_mib = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (a == "--no-mtp") cfg.use_mtp = false;
        else if (a == "--pin-mtp") cfg.pin_mtp = true;
        else if (a == "--no-pin-mtp") cfg.pin_mtp = false;
        else if (a == "--no-lookup") cfg.use_lookup = false;
        else if (a == "--lookup-max-t" && i + 1 < argc) cfg.lookup_max_t = atoi(argv[++i]);
        else if (a == "--no-hc-fuse") cfg.use_hc_fuse = false;
        else if (a == "--no-q8k-d2h") cfg.q8k_d2h = false;
        else if (a == "--doorbell-sleep" && i + 1 < argc) cfg.doorbell_sleep_ns = atoi(argv[++i]);
        else if (a == "--pcie-miss" && i + 1 < argc) cfg.pcie_miss_min = atoi(argv[++i]);
        else if (a == "--spec" && i + 1 < argc) {
            leanlab::set_spec_depth(cfg, atoi(argv[++i]));
        } else if (a == "--mtp-vocab" && i + 1 < argc) {
            cfg.mtp_vocab = atoi(argv[++i]);
        } else if (a == "--mtp-margin" && i + 1 < argc) {
            cfg.mtp_margin_tau = (float)atof(argv[++i]);
        }
        else if (a == "--draft-model" && i + 1 < argc) cfg.draft_model = argv[++i];
        else if (a == "--draft-vocab" && i + 1 < argc) cfg.draft_vocab = argv[++i];
        else if (a == "--draft-conf" && i + 1 < argc) cfg.draft_conf = (float)atof(argv[++i]);
        else if (a == "--no-graph") cfg.use_graph = false;
        else if (a == "--no-doorbell") cfg.use_doorbell = false;
        else if (a == "--admit" && i + 1 < argc) cfg.admit_max = atoi(argv[++i]);
        else if (a == "--pf-chunk" && i + 1 < argc) cfg.pf_chunk = atoi(argv[++i]);
        else if (a == "--ple-ram") cfg.ple_ram = true;
        else if (a == "--prof") cfg.prof = true;
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            cfg.kv_mode = (kv == "k8v4") ? leanlab::KV_K8V4 : leanlab::KV_INT8;
        } else if (a == "--tokens" && i + 1 < argc) {
            prompt = parse_csv_ints(argv[++i]);
        } else if (a == "--prompts-file" && i + 1 < argc) {
            prompts_file = argv[++i];
        }
    }

    if (!profile_given) leanlab::use_pack_profile(cfg);

    leanlab::LeanLabEngine eng;
    if (!eng.init(cfg)) {
        fprintf(stderr, "[leanlab] Engine init failed\n");
        return 1;
    }

    auto save_profile = [&]() -> bool {
        if (!cfg.record_profile) return true;
        if (!eng.save_profile(record_path.c_str())) return false;
        fprintf(stderr, "[leanlab] Saved expert profile %s\n", record_path.c_str());
        return true;
    };

    auto prompt_fits = [&](const std::vector<int32_t> &p) {
        if (!p.empty() && leanlab::has_ctx_room(cfg, (int)p.size())) return true;
        fprintf(stderr, "[leanlab] Prompt of %zu tokens does not fit -c %d\n", p.size(), cfg.max_ctx);
        return false;
    };
    auto run_failed = [&](const char *where) {
        if (!eng.has_cuda_error() && !eng.verify_failed()) return false;
        fprintf(stderr, "[leanlab] FATAL: %s failed: %s\n", where,
                eng.has_cuda_error() ? eng.last_cuda_error().c_str() : "verify error");
        return true;
    };

    if (!prompts_file.empty()) {
        std::ifstream ifs(prompts_file);
        if (!ifs) { fprintf(stderr, "[leanlab] Failed to open %s\n", prompts_file.c_str()); return 1; }
        std::vector<std::pair<std::string, std::vector<int32_t>>> suite;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            auto bar = line.find('|');
            if (bar == std::string::npos) continue;
            suite.emplace_back(line.substr(0, bar), parse_csv_ints(line.c_str() + bar + 1));
        }
        if (suite.empty()) return 1;
        for (auto &it : suite) if (!prompt_fits(it.second)) return 1;
        // Single warmup matching Strata --serve (16 tokens on suite[0])
        {
            eng.reset();
            int32_t cur = eng.prefill(suite[0].second.data(), (int)suite[0].second.size(), 0);
            int p = (int)suite[0].second.size(), g = 0, em[leanlab::Q4_MAX_VERIFY_T];
            while (g < 16 && leanlab::has_ctx_room(cfg, p)) {
                int k = eng.spec_step(cur, p, em, nullptr);
                if (k <= 0) break;
                cur = em[k-1]; p += k; g += k;
            }
            if (run_failed("warmup")) return 2;
        }
        int tot_tok = 0; double tot_s = 0.0, tot_pf_s = 0.0, tot_dec_s = 0.0, sum_tps = 0.0;
        leanlab::StepStats tot{};
        for (auto &it : suite) {
            eng.reset();
            eng.reset_stats();
            leanlab::StepStats st{};
            int emitted[leanlab::Q4_MAX_VERIFY_T];
            auto t0 = std::chrono::steady_clock::now();
            int32_t curr = eng.prefill(it.second.data(), (int)it.second.size(), 0);
            auto t_pf = std::chrono::steady_clock::now();
            int pos = (int)it.second.size();
            int gen = 1; // count first token from prefill like Strata T
            while (gen < n_gen && leanlab::has_ctx_room(cfg, pos)) {
                int k = eng.spec_step(curr, pos, emitted, &st);
                if (k <= 0) break;
                curr = emitted[k - 1];
                pos += k;
                gen += k;
            }
            auto t1 = std::chrono::steady_clock::now();
            double pf_s = std::chrono::duration<double>(t_pf - t0).count();
            double dec_s = std::chrono::duration<double>(t1 - t_pf).count();
            if (run_failed(it.first.c_str())) return 2;
            if (gen < n_gen) fprintf(stderr, "[leanlab] %s: stopped at the -c %d limit\n", it.first.c_str(), cfg.max_ctx);
            double dt = std::chrono::duration<double>(t1 - t0).count();
            double dec_tps = (double)(gen - 1) / dec_s;
            double acc_pct = st.drafted ? (100.0 * st.accepted / st.drafted) : 0.0;
            printf("  %-28s : %3d tok | pf=%.3fs dec=%.3fs (%6.2f dec tok/s) | hit=%4.1f%% acc=%4.1f%% (%d/%d) lk=%d/%d(%d)\n",
                   it.first.c_str(), gen, pf_s, dec_s, dec_tps, eng.cache_hit_rate(), acc_pct, st.accepted, st.drafted,
                   st.lookup_accepted, st.lookup_drafted, st.lookup_steps);
            tot_tok += gen; tot_s += dt; tot_pf_s += pf_s; tot_dec_s += dec_s; sum_tps += dec_tps;
            tot.ms_verify += st.ms_verify; tot.ms_commit += st.ms_commit; tot.ms_draft += st.ms_draft;
            tot.drafted += st.drafted; tot.accepted += st.accepted;
            tot.lookup_steps += st.lookup_steps; tot.mtp_steps += st.mtp_steps;
            tot.rounds += st.rounds;
        }
        printf("\n[LEANLAB_SUITE] %d tok | total=%.3fs (%.2f agg) | pf=%.3fs | dec=%.3fs -> %.2f agg DEC tok/s (mean %.2f) | slots=%d%s\n",
               tot_tok, tot_s, (double)tot_tok / tot_s, tot_pf_s, tot_dec_s,
               (double)(tot_tok - (int)suite.size()) / tot_dec_s, sum_tps / (double)suite.size(), eng.cache_slots(),
               eng.mtp_pinned() ? " (mtp_pinned)" : "");
        if (cfg.prof) {
            printf("[LEANLAB_SUITE] Prof totals: verify=%.1f ms commit=%.1f ms draft=%.1f ms acc=%.1f%% (%d/%d) lk_steps=%d mtp_steps=%d rounds=%d (%.2f tok/round)\n",
                   tot.ms_verify, tot.ms_commit, tot.ms_draft, tot.drafted ? 100.0 * tot.accepted / tot.drafted : 0.0,
                   tot.accepted, tot.drafted, tot.lookup_steps, tot.mtp_steps, tot.rounds,
                   tot.rounds ? (double)(tot_tok - (int)suite.size()) / tot.rounds : 0.0);
            printf("[policy] %s\n", eng.policy_summary().c_str());
        }
        return save_profile() ? 0 : 1;
    }

    if (!prompt_fits(prompt)) return 1;
    fprintf(stderr, "[leanlab] Prefilling %zu tokens (ctx=%d, kv=%s, spec=%d, mtp_v=%d, slots=%d)...\n",
            prompt.size(), cfg.max_ctx, cfg.kv_mode == leanlab::KV_K8V4 ? "k8v4" : "int8",
            cfg.use_mtp ? cfg.spec_depth : 0, cfg.mtp_vocab, eng.cache_slots());

    auto tp0 = std::chrono::steady_clock::now();
    int32_t curr = eng.prefill(prompt.data(), (int)prompt.size(), 0);
    auto tp1 = std::chrono::steady_clock::now();
    double pf_s = std::chrono::duration<double>(tp1 - tp0).count();
    fprintf(stderr, "[leanlab] Prefill: %zu tok in %.3f s -> %.2f tok/s\n",
            prompt.size(), pf_s, (double)prompt.size() / pf_s);

    int pos = (int)prompt.size();
    leanlab::StepStats st{};
    int emitted[leanlab::Q4_MAX_VERIFY_T];
    std::vector<int32_t> out_toks;
    out_toks.push_back(curr);

    int gen = 0;
    bool timed = false;
    auto td0 = std::chrono::steady_clock::now();
    while (gen < warmup + n_gen && leanlab::has_ctx_room(cfg, pos)) {
        if (!timed && gen >= warmup) {
            timed = true;
            eng.reset_stats();
            st = {};
            td0 = std::chrono::steady_clock::now();
        }
        int k = eng.spec_step(curr, pos, emitted, &st);
        if (k <= 0) break;
        for (int i = 0; i < k; ++i) out_toks.push_back(emitted[i]);
        curr = emitted[k - 1];
        pos += k;
        gen += k;
    }
    auto td1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(td1 - td0).count();
    if (gen < warmup + n_gen && !eng.verify_failed()) fprintf(stderr, "[leanlab] Stopped at the -c %d limit\n", cfg.max_ctx);
    int timed_gen = timed ? gen - warmup : 0;
    printf("[leanlab] Decode: %d tok in %.3f s -> %.2f tok/s | hit=%.1f%% | slots=%d\n",
           timed_gen, dt, (double)timed_gen / dt, eng.cache_hit_rate(), eng.cache_slots());
    if (cfg.prof) {
        printf("[leanlab] Prof: verify=%.1f ms commit=%.1f ms draft=%.1f ms (drafted=%d acc=%d lk=%d/%d(%d) mtp=%d)\n",
               st.ms_verify, st.ms_commit, st.ms_draft, st.drafted, st.accepted,
               st.lookup_accepted, st.lookup_drafted, st.lookup_steps, st.mtp_steps);
        printf("[leanlab] Breakdown: router_wait=%.1f ms cpu_miss=%.1f ms ple_host=%.1f ms | gpu_est: pre=%.1f ms moe=%.1f ms (hits=%llu misses=%llu)\n",
               st.ms_router_wait, st.ms_cpu_miss, st.ms_ple_host, st.ms_attn_gdn, st.ms_gpu_hits,
               (unsigned long long)eng.cache_hits(), (unsigned long long)eng.cache_misses());
        printf("[policy] %s\n", eng.policy_summary().c_str());
    }
    printf("tokens:");
    for (size_t i = 0; i < out_toks.size(); ++i) printf("%s%d", i ? "," : " ", out_toks[i]);
    printf("\n");
    if (run_failed("run")) return 2;
    return save_profile() ? 0 : 1;
}
