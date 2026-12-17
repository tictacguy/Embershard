// es_sample.c: candidate selection for the host-side sampler.

#include "es_sample.h"

#include <stdlib.h>

static int cmp_desc(const void *a, const void *b) {
    float d = ((const es_cand *)b)->p - ((const es_cand *)a)->p;
    return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

// A min-heap of size K holds the K largest values seen so far; the root is the
// smallest of them, so each new value is compared once against it.
void es_top_k_desc(const float *w, int n, es_cand *c, int K) {
    int size = 0;
    for (int i = 0; i < n; i++) {
        float p = w[i];
        int at;
        if (size < K) {                       // push and sift up
            at = size++;
            while (at > 0 && c[(at - 1) / 2].p > p) { c[at] = c[(at - 1) / 2]; at = (at - 1) / 2; }
        } else if (p > c[0].p) {              // replace the smallest and sift down
            at = 0;
            for (;;) {
                int l = 2 * at + 1, r = l + 1, m = at;
                float mp = p;
                if (l < K && c[l].p < mp) { m = l; mp = c[l].p; }
                if (r < K && c[r].p < mp) { m = r; }
                if (m == at) break;
                c[at] = c[m]; at = m;
            }
        } else continue;
        c[at].id = i; c[at].p = p;
    }
    qsort(c, (size_t)K, sizeof(es_cand), cmp_desc);
}
