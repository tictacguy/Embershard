// test_loader: es_gx_load must reject malformed GGUF files with NULL, never
// abort or overflow. Every case fails before the Metal backend is created, so
// the test needs no model and no GPU.
//
//   test_loader
#include "es_gx.h"
#include "gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char g_path[1024];
static int g_fail = 0;

// A GGUF with hyperparameters of a small valid llama model; each case then
// overrides one key.
static struct gguf_context *base(void) {
    struct gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 2);
    gguf_set_val_u32(g, "llama.embedding_length", 64);
    gguf_set_val_u32(g, "llama.attention.head_count", 4);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", 2);
    gguf_set_val_u32(g, "llama.feed_forward_length", 128);
    gguf_set_val_u32(g, "llama.context_length", 256);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    return g;
}

static void expect_reject(const char *name, struct gguf_context *g, int n_ctx) {
    if (!gguf_write_to_file(g, g_path, false)) {
        fprintf(stderr, "FAIL %s: could not write the test file\n", name); g_fail++;
    } else {
        es_gx_model *m = es_gx_load(g_path, n_ctx, 0);
        if (m) { fprintf(stderr, "FAIL %s: loaded\n", name); es_gx_free(m); g_fail++; }
        else   printf("ok   %s\n", name);
    }
    gguf_free(g);
}

static void expect_reject_bytes(const char *name, const void *bytes, size_t n) {
    FILE *f = fopen(g_path, "wb");
    if (!f || fwrite(bytes, 1, n, f) != n) { fprintf(stderr, "FAIL %s: write\n", name); g_fail++; if (f) fclose(f); return; }
    fclose(f);
    es_gx_model *m = es_gx_load(g_path, 0, 0);
    if (m) { fprintf(stderr, "FAIL %s: loaded\n", name); es_gx_free(m); g_fail++; }
    else   printf("ok   %s\n", name);
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    snprintf(g_path, sizeof(g_path), "%s/es_test_loader_%d.gguf", tmp && *tmp ? tmp : "/tmp", (int)getpid());

    // Files that are not GGUF at all.
    expect_reject_bytes("empty file", "", 0);
    expect_reject_bytes("not gguf", "this is not a model file\n", 25);
    { struct gguf_context *g = base();                       // truncated header
      gguf_write_to_file(g, g_path, false); gguf_free(g);
      FILE *f = fopen(g_path, "rb"); unsigned char buf[40]; size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;
      if (f) fclose(f);
      expect_reject_bytes("truncated", buf, n); }

    struct gguf_context *g;

    // Architecture.
    g = gguf_init_empty(); gguf_set_val_u32(g, "llama.block_count", 2);
    expect_reject("no architecture", g, 0);
    g = base(); gguf_set_val_u32(g, "general.architecture", 7);
    expect_reject("architecture is not a string", g, 0);
    g = base(); gguf_set_val_str(g, "general.architecture", "nonexistent");
    expect_reject("unknown architecture", g, 0);

    // Wrong types: the gguf getters would abort on these.
    g = base(); gguf_set_val_str(g, "llama.block_count", "2");
    expect_reject("block_count is a string", g, 0);
    g = base(); gguf_set_val_f32(g, "llama.attention.head_count", 4.0f);
    expect_reject("head_count is a float", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.rope.freq_base", 10000);
    expect_reject("freq_base is an integer", g, 0);
    g = base(); gguf_set_val_str(g, "split.count", "1");
    expect_reject("split.count is a string", g, 0);

    // Out-of-range values.
    g = base(); gguf_set_val_u32(g, "llama.block_count", 0);
    expect_reject("block_count 0", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.block_count", 0xFFFFFFFFu);
    expect_reject("block_count 2^32-1", g, 0);
    g = base(); gguf_set_val_i32(g, "llama.embedding_length", -64);
    expect_reject("embedding_length negative", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.attention.head_count_kv", 0);
    expect_reject("head_count_kv 0", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.attention.head_count_kv", 8);
    expect_reject("head_count_kv > head_count", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.attention.head_count_kv", 3);
    expect_reject("head_count not a multiple of head_count_kv", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.attention.key_length", 0x7FFFFFFFu);
    expect_reject("key_length 2^31-1 (head_dim * n_head_kv overflow)", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.rope.dimension_count", 1000);
    expect_reject("rope dimension > head_dim", g, 0);
    g = base(); gguf_set_val_u32(g, "llama.context_length", 0x80000000u);
    expect_reject("context_length 2^31 (negative as int)", g, 0);
    g = base(); gguf_set_val_f32(g, "llama.rope.freq_base", NAN);
    expect_reject("freq_base NaN", g, 0);
    g = base();
    expect_reject("requested n_ctx too large", g, 1 << 30);

    unlink(g_path);
    if (g_fail) { fprintf(stderr, "test_loader: %d failure(s)\n", g_fail); return 1; }
    printf("test_loader: all cases rejected cleanly\n");
    return 0;
}
