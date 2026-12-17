// test_sampler.c: es_top_k_desc against a full sort. No model needed.

#include "es_sample.h"

#include <stdio.h>
#include <stdlib.h>

static int cmp_desc(const void *a, const void *b) {
    float d = ((const es_cand *)b)->p - ((const es_cand *)a)->p;
    return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

// Returns 1 if c[0..K) holds the K largest values of w, in descending order,
// with ids that point at those values.
static int check(const float *w, int n, int K) {
    es_cand *ref = malloc(sizeof(es_cand) * (size_t)n), *got = malloc(sizeof(es_cand) * (size_t)K);
    for (int i = 0; i < n; i++) { ref[i].id = i; ref[i].p = w[i]; }
    qsort(ref, (size_t)n, sizeof(es_cand), cmp_desc);
    es_top_k_desc(w, n, got, K);
    int ok = 1;
    for (int i = 0; i < K && ok; i++)
        ok = got[i].p == ref[i].p && got[i].id >= 0 && got[i].id < n && w[got[i].id] == got[i].p;
    for (int i = 0; i < K && ok; i++)          // no index picked twice
        for (int j = i + 1; j < K && ok; j++) ok = got[i].id != got[j].id;
    free(ref); free(got);
    return ok;
}

int main(void) {
    int failed = 0, trials = 0;

    // Edge cases: K = n, K = 1, n = 1, all equal, already sorted, reversed.
    float one[1] = {3.0f};
    float eq[64], up[64], down[64];
    for (int i = 0; i < 64; i++) { eq[i] = 1.0f; up[i] = (float)i; down[i] = (float)(64 - i); }
    struct { const float *w; int n, K; } cases[] = {
        {one, 1, 1}, {eq, 64, 1}, {eq, 64, 64}, {eq, 64, 10},
        {up, 64, 64}, {up, 64, 1}, {up, 64, 7}, {down, 64, 7}, {down, 64, 64},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++, trials++)
        if (!check(cases[i].w, cases[i].n, cases[i].K)) { failed++; printf("edge case %zu failed\n", i); }

    // Random vocabularies up to Qwen 2.5 size, with and without many ties.
    srand(12345);
    for (int t = 0; t < 300; t++, trials++) {
        int n = 1 + rand() % 160000, K = 1 + rand() % 600;
        if (K > n) K = n;
        float *w = malloc(sizeof(float) * (size_t)n);
        for (int i = 0; i < n; i++)
            w[i] = t % 3 == 0 ? (float)(rand() % 50) : (float)rand() / (float)RAND_MAX * 40.0f - 20.0f;
        if (!check(w, n, K)) { failed++; printf("random trial %d (n=%d K=%d) failed\n", t, n, K); }
        free(w);
    }

    printf("%s: %d / %d trials passed\n", failed ? "FAIL" : "PASS", trials - failed, trials);
    return failed != 0;
}
