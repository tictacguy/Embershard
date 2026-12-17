// bench_gx.c: reproducible throughput, latency, memory and perplexity
// measurements for es_gx, with libllama as the reference on the same GGUF.
//
// Every mode prints one JSON object per line on stdout, so runs can be
// collected and summarised by bench/summarize.py. Run one backend per process:
// the peak memory figure is per process.
//
//   bench_gx speed <model.gguf> <text.txt> [--backend gx|llama] [--pp N]
//                  [--tg N] [--reps N] [--ctx N] [--kv 0|1|2]
//                  [--sampler greedy|app]
//   bench_gx ppl   <model.gguf> <text.txt> [--backend gx|llama] [--chunk N]
//                  [--chunks N] [--kv 0|1|2]
//
// speed: the prompt is the first `pp` tokens of text.txt (BOS + text). One
//   untimed warm-up rep, then `reps` timed reps. Each rep clears the cache,
//   prefills the prompt (timed: prefill_ms, prefill_tps; ttft_ms adds the
//   greedy pick of the first token), then greedy-decodes `tg` tokens one at a
//   time (timed: decode_tps). With --sampler app, decoding goes through each
//   engine's own sampler with the app's default settings (temp 0.7, top_p
//   0.95, top_k 40, min_p 0.05, repeat penalty 1.1 over 64 tokens, seed 42):
//   es_gx_generate_stream for es_gx, a llama_sampler chain for libllama.
//   Generation may stop early at an end-of-generation token, so decode_tps is
//   computed over the tokens actually produced (reported as tg_done).
// ppl: text.txt is tokenised once (BOS not added), cut into `chunks` chunks of
//   `chunk` tokens, the first token of each chunk is replaced by BOS (as in
//   llama-perplexity), and the negative log-likelihood is averaged over the
//   second half of each chunk. es_gx only exposes last-position logits, so it
//   prefills the first half in one batch and scores the rest one token at a
//   time; libllama scores the whole chunk in one batch. Both score exactly the
//   same positions.

#include "es_gx.h"
#include "llama.h"

#include <IOKit/ps/IOPowerSources.h>
#include <mach/mach.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// Peak physical footprint of this process (includes Metal allocations on
// unified memory), in MiB.
static double peak_footprint_mib(void) {
    task_vm_info_data_t info; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS) return -1;
    return info.ledger_phys_footprint_peak / (1024.0 * 1024.0);
}

// 1-minute load average: recorded with every measurement so runs made on a
// busy machine can be recognised.
static double load1(void) { double l[1]; return getloadavg(l, 1) == 1 ? l[0] : -1; }

// "ac" or "battery": macOS may manage CPU and GPU power differently on battery,
// so every measurement records where the power came from.
static const char *power_source(void) {
    CFTypeRef info = IOPSCopyPowerSourcesInfo();
    if (!info) return "unknown";
    CFStringRef type = IOPSGetProvidingPowerSourceType(info);
    const char *r = !type ? "unknown"
                  : CFStringCompare(type, CFSTR(kIOPMACPowerKey), 0) == kCFCompareEqualTo ? "ac"
                  : CFStringCompare(type, CFSTR(kIOPMBatteryPowerKey), 0) == kCFCompareEqualTo ? "battery"
                  : "unknown";
    CFRelease(info);
    return r;
}

static int argmax(const float *v, int n) {
    int b = 0; for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b;
}

// -log softmax(logits)[target], computed stably in double.
static double nll(const float *logits, int n_vocab, int target) {
    double mx = logits[0];
    for (int i = 1; i < n_vocab; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0;
    for (int i = 0; i < n_vocab; i++) sum += exp((double)logits[i] - mx);
    return -((double)logits[target] - mx - log(sum));
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    buf[sz] = 0; fclose(f);
    return buf;
}

// ── Backend abstraction: just enough to run the same protocol on both ───────

typedef struct {
    int is_gx;
    es_gx_model *gx;
    struct llama_model *lm;
    struct llama_context *lc;
    const struct llama_vocab *vocab;
    int n_vocab;
    int bos;
} backend;

static int be_open(backend *b, const char *path, int is_gx, int n_ctx, int kv) {
    memset(b, 0, sizeof *b);
    b->is_gx = is_gx;
    if (is_gx) {
        b->gx = es_gx_load(path, n_ctx, kv);
        if (!b->gx) return -1;
        b->n_vocab = es_gx_n_vocab(b->gx);
        b->bos = es_gx_bos(b->gx);
        return 0;
    }
    llama_backend_init();
    b->lm = llama_model_load_from_file(path, llama_model_default_params());
    if (!b->lm) return -1;
    b->vocab = llama_model_get_vocab(b->lm);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_ctx;
    cp.n_batch = (uint32_t)n_ctx;
    if (kv == 1) { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    if (kv == 2) { cp.type_k = GGML_TYPE_Q4_0; cp.type_v = GGML_TYPE_Q4_0; }
    b->lc = llama_init_from_model(b->lm, cp);
    if (!b->lc) return -1;
    b->n_vocab = llama_vocab_n_tokens(b->vocab);
    b->bos = llama_vocab_bos(b->vocab);
    return 0;
}

static void be_close(backend *b) {
    if (b->is_gx) { es_gx_free(b->gx); return; }
    llama_free(b->lc); llama_model_free(b->lm); llama_backend_free();
}

static int be_tokenize(backend *b, const char *text, int32_t *out, int max_out, int add_bos) {
    if (b->is_gx) return es_gx_encode(b->gx, text, out, max_out, add_bos, false);
    return llama_tokenize(b->vocab, text, (int)strlen(text), out, max_out, add_bos, false);
}

static void be_reset(backend *b) {
    if (b->is_gx) es_gx_reset(b->gx);
    else llama_memory_clear(llama_get_memory(b->lc), true);
}

// Evaluate tokens at positions n_past.. and return the logits of the last one.
// If all_logits is non-NULL (llama only), it receives n * n_vocab floats.
static const float *be_eval(backend *b, const int32_t *toks, int n, int n_past, float *all_logits) {
    if (b->is_gx) return es_gx_eval(b->gx, toks, n, n_past);
    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = toks[i]; batch.pos[i] = n_past + i;
        batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
        batch.logits[i] = all_logits ? 1 : (i == n - 1);
    }
    batch.n_tokens = n;
    int rc = llama_decode(b->lc, batch);
    llama_batch_free(batch);
    if (rc != 0) return NULL;
    if (all_logits)
        for (int i = 0; i < n; i++)
            memcpy(all_logits + (size_t)i * b->n_vocab, llama_get_logits_ith(b->lc, i),
                   sizeof(float) * (size_t)b->n_vocab);
    return llama_get_logits_ith(b->lc, -1);   // forces a sync
}

// ── Modes ────────────────────────────────────────────────────────────────────

// App default sampler settings (SettingsView.swift), fixed seed.
static const es_gx_sampling APP_SAMPLING = {
    .temp = 0.7f, .top_p = 0.95f, .top_k = 40, .min_p = 0.05f,
    .repeat_penalty = 1.1f, .repeat_last_n = 64, .seed = 42,
};

static struct llama_sampler *llama_app_sampler(void) {
    struct llama_sampler *c = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(c, llama_sampler_init_penalties(APP_SAMPLING.repeat_last_n,
                                                            APP_SAMPLING.repeat_penalty, 0.0f, 0.0f));
    llama_sampler_chain_add(c, llama_sampler_init_top_k(APP_SAMPLING.top_k));
    llama_sampler_chain_add(c, llama_sampler_init_top_p(APP_SAMPLING.top_p, 1));
    llama_sampler_chain_add(c, llama_sampler_init_min_p(APP_SAMPLING.min_p, 1));
    llama_sampler_chain_add(c, llama_sampler_init_temp(APP_SAMPLING.temp));
    llama_sampler_chain_add(c, llama_sampler_init_dist(APP_SAMPLING.seed));
    return c;
}

// FNV-1a over the generated text, so two builds can show they sampled the
// same continuation from the same seed.
static uint64_t g_out_fnv;
static void hash_piece(const char *piece, void *ud) {
    (void)ud;
    for (const unsigned char *p = (const unsigned char *)piece; *p; p++) {
        g_out_fnv ^= *p; g_out_fnv *= 1099511628211ULL;
    }
}

// Decode up to tg tokens after a prefill of pp tokens using the engine's own
// sampler. Returns the number of tokens produced, or -1.
static int decode_sampled(backend *b, int pp, int tg) {
    g_out_fnv = 1469598103934665603ULL;
    if (b->is_gx) {
        es_gx_set_sampling(b->gx, APP_SAMPLING);
        return es_gx_generate_stream(b->gx, tg, hash_piece, NULL);
    }
    struct llama_sampler *smpl = llama_app_sampler();
    int done = 0;
    for (; done < tg; done++) {
        int32_t tk = llama_sampler_sample(smpl, b->lc, -1);
        if (llama_vocab_is_eog(b->vocab, tk)) break;
        char piece[128] = {0};
        llama_token_to_piece(b->vocab, tk, piece, sizeof piece - 1, 0, false);
        hash_piece(piece, NULL);
        if (!be_eval(b, &tk, 1, pp + done, NULL)) { done = -1; break; }
    }
    llama_sampler_free(smpl);
    return done;
}

static int run_speed(backend *b, const char *model, const char *text,
                     int pp, int tg, int reps, int kv, int sampled) {
    int32_t *toks = malloc(sizeof(int32_t) * (size_t)(pp + 16));
    int32_t *all = malloc(sizeof(int32_t) * (strlen(text) + 16));
    int n_all = be_tokenize(b, text, all, (int)strlen(text) + 16, 1);
    if (n_all < pp) { fprintf(stderr, "text too short: %d tokens < pp %d\n", n_all, pp); return 1; }
    memcpy(toks, all, sizeof(int32_t) * (size_t)pp);
    free(all);

    for (int rep = -1; rep < reps; rep++) {      // rep -1 = warm-up, not reported
        be_reset(b);
        double t0 = now_ms();
        const float *lg = be_eval(b, toks, pp, 0, NULL);
        if (!lg) { fprintf(stderr, "prefill failed\n"); return 1; }
        double t_prefill = now_ms() - t0;
        int tk = argmax(lg, b->n_vocab);
        double t_first = now_ms() - t0;

        double t1 = now_ms();
        int done = tg;
        if (sampled) {
            done = decode_sampled(b, pp, tg);
            if (done <= 0) { fprintf(stderr, "sampled decode failed\n"); return 1; }
        } else {
            for (int g = 0; g < tg; g++) {
                lg = be_eval(b, &tk, 1, pp + g, NULL);
                if (!lg) { fprintf(stderr, "decode failed\n"); return 1; }
                tk = argmax(lg, b->n_vocab);
            }
        }
        double t_decode = now_ms() - t1;
        if (rep < 0) continue;
        printf("{\"mode\":\"speed\",\"backend\":\"%s\",\"model\":\"%s\",\"kv\":%d,"
               "\"sampler\":\"%s\",\"pp\":%d,\"tg\":%d,\"tg_done\":%d,\"rep\":%d,"
               "\"prefill_ms\":%.3f,\"prefill_tps\":%.3f,"
               "\"ttft_ms\":%.3f,\"decode_tps\":%.3f,\"out_fnv\":\"%016llx\",\"peak_footprint_mib\":%.1f,"
               "\"load1\":%.2f,\"power\":\"%s\"}\n",
               b->is_gx ? "gx" : "llama", model, kv, sampled ? "app" : "greedy", pp, tg, done, rep,
               t_prefill, pp / (t_prefill / 1e3), t_first, done / (t_decode / 1e3),
               sampled ? (unsigned long long)g_out_fnv : 0ULL,
               peak_footprint_mib(), load1(), power_source());
        fflush(stdout);
    }
    free(toks);
    return 0;
}

static int run_ppl(backend *b, const char *model, const char *text,
                   int chunk, int chunks, int kv) {
    size_t cap = strlen(text) + 16;
    int32_t *all = malloc(sizeof(int32_t) * cap);
    int n_all = be_tokenize(b, text, all, (int)cap, 0);
    if (n_all < chunk * chunks) {
        fprintf(stderr, "text too short: %d tokens < %d x %d\n", n_all, chunks, chunk);
        return 1;
    }
    // FNV-1a over the token ids used, so runs can prove they scored the same text.
    uint64_t fnv = 1469598103934665603ULL;
    for (int i = 0; i < chunk * chunks; i++) { fnv ^= (uint32_t)all[i]; fnv *= 1099511628211ULL; }
    float *all_logits = b->is_gx ? NULL : malloc(sizeof(float) * (size_t)chunk * (size_t)b->n_vocab);
    int32_t *buf = malloc(sizeof(int32_t) * (size_t)chunk);
    int half = chunk / 2;
    double sum = 0; long count = 0;
    double t0 = now_ms();

    for (int c = 0; c < chunks; c++) {
        memcpy(buf, all + (size_t)c * chunk, sizeof(int32_t) * (size_t)chunk);
        buf[0] = b->bos;
        be_reset(b);
        if (b->is_gx) {
            // Prefill tokens [0, half): logits predict token `half`.
            const float *lg = es_gx_eval(b->gx, buf, half, 0);
            for (int i = half; i < chunk; i++) {
                if (!lg) { fprintf(stderr, "eval failed\n"); return 1; }
                sum += nll(lg, b->n_vocab, buf[i]); count++;
                if (i + 1 < chunk) lg = es_gx_eval(b->gx, &buf[i], 1, i);
            }
        } else {
            if (!be_eval(b, buf, chunk, 0, all_logits)) { fprintf(stderr, "eval failed\n"); return 1; }
            // Logits at position i-1 predict token i.
            for (int i = half; i < chunk; i++) {
                sum += nll(all_logits + (size_t)(i - 1) * b->n_vocab, b->n_vocab, buf[i]); count++;
            }
        }
    }
    printf("{\"mode\":\"ppl\",\"backend\":\"%s\",\"model\":\"%s\",\"kv\":%d,\"chunk\":%d,"
           "\"chunks\":%d,\"corpus_tokens\":%d,\"tokens_fnv\":\"%016llx\",\"scored_tokens\":%ld,\"nll\":%.6f,\"ppl\":%.4f,\"elapsed_s\":%.1f,"
           "\"peak_footprint_mib\":%.1f,\"load1\":%.2f,\"power\":\"%s\"}\n",
           b->is_gx ? "gx" : "llama", model, kv, chunk, chunks, n_all, (unsigned long long)fnv, count, sum / count,
           exp(sum / count), (now_ms() - t0) / 1e3, peak_footprint_mib(), load1(), power_source());
    free(all); free(all_logits); free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s speed|ppl <model.gguf> <text.txt> [options]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1], *model = argv[2], *text_path = argv[3];
    int is_gx = 1, sampled = 0, pp = 512, tg = 128, reps = 5, ctx = 0, kv = 0, chunk = 512, chunks = 16;
    if ((argc - 4) % 2) { fprintf(stderr, "options take one value each\n"); return 1; }
    for (int i = 4; i < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if      (!strcmp(a, "--backend")) is_gx = strcmp(v, "llama") != 0;
        else if (!strcmp(a, "--pp"))      pp = atoi(v);
        else if (!strcmp(a, "--tg"))      tg = atoi(v);
        else if (!strcmp(a, "--reps"))    reps = atoi(v);
        else if (!strcmp(a, "--ctx"))     ctx = atoi(v);
        else if (!strcmp(a, "--kv"))      kv = atoi(v);
        else if (!strcmp(a, "--sampler")) sampled = !strcmp(v, "app");
        else if (!strcmp(a, "--chunk"))   chunk = atoi(v);
        else if (!strcmp(a, "--chunks"))  chunks = atoi(v);
        else { fprintf(stderr, "unknown option %s\n", a); return 1; }
    }
    int is_speed = !strcmp(mode, "speed");
    if (!is_speed && strcmp(mode, "ppl")) { fprintf(stderr, "unknown mode %s\n", mode); return 1; }
    if (ctx == 0) ctx = is_speed ? pp + tg + 16 : chunk;

    char *text = read_file(text_path);
    if (!text) { fprintf(stderr, "cannot read %s\n", text_path); return 1; }

    // Model label: file name without directories.
    const char *label = strrchr(model, '/'); label = label ? label + 1 : model;

    backend b;
    if (be_open(&b, model, is_gx, ctx, kv) != 0) { fprintf(stderr, "cannot load %s\n", model); return 1; }
    fprintf(stderr, "[bench_gx] backend=%s n_vocab=%d bos=%d n_ctx=%d\n",
            is_gx ? "gx" : "llama", b.n_vocab, b.bos, ctx);
    int rc = is_speed ? run_speed(&b, label, text, pp, tg, reps, kv, sampled)
                      : run_ppl(&b, label, text, chunk, chunks, kv);
    be_close(&b);
    free(text);
    return rc;
}
