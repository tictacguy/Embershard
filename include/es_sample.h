#ifndef ES_SAMPLE_H
#define ES_SAMPLE_H

// Candidate selection for the host-side sampler (used by es_gx).

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { int id; float p; } es_cand;

// Keep the K largest of w[0..n) in c[0..K), sorted by value, largest first,
// with c[i].id the index in w. O(n log K). 1 <= K <= n. Among exactly equal
// values the order is unspecified.
void es_top_k_desc(const float *w, int n, es_cand *c, int K);

#ifdef __cplusplus
}
#endif

#endif // ES_SAMPLE_H
