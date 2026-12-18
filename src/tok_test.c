// tok_test.c — validate es_tok against llama.cpp's tokenizer on a corpus.
// Usage: ./tok_test <model.gguf> [corpus.txt]
// With a corpus file, every line (newline included) is also tokenised by both
// and compared; the first mismatching lines are printed with their pieces.

#include "es_tok.h"
#include "llama.h"
#include "gguf.h"

#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <stdlib.h>

#define GREEN "\033[32m"
#define RED   "\033[31m"
#define RESET "\033[0m"

static const char *CORPUS[] = {
    "The capital of France is Paris.",
    "Hello, world!",
    "def foo(x):\n    return x * 2  # double it",
    "I don't think it's 1234567 apples, you're right.",
    "Multiple   spaces and\ttabs\nand\n\nnewlines",
    "Numbers: 42, 3.14159, 1000000 and -5",
    "Mix3d alpha123num CamelCase snake_case",
    "Café résumé naïve jalapeño",
    "Symbols: @#$%^&*()_+-=[]{}|;:,.<>?/",
    "https://example.com/path?q=1&x=2",
    "ÀÉÎ emoji-free but accented",
    "a  b   c    d",
};

static char *read_all(const char *path, long *len) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    if (*len < 0 || *len > INT_MAX - 16) { fclose(f); return NULL; }
    char *b = malloc((size_t)*len + 1);
    if (!b || fread(b, 1, (size_t)*len, f) != (size_t)*len) { fclose(f); free(b); return NULL; }
    b[*len] = 0; fclose(f); return b;
}

static void print_pieces(const struct llama_vocab *vocab, const int32_t *ids, int from, int to) {
    for (int i = from; i < to; i++) {
        char p[64] = {0}; llama_token_to_piece(vocab, ids[i], p, 63, 0, true);
        printf("%d[%s] ", ids[i], p);
    }
    printf("\n");
}

// Compare both tokenizers line by line over a corpus. Returns mismatching lines.
static int corpus_check(const struct llama_vocab *vocab, es_tok *t, const char *path) {
    long len = 0; char *text = read_all(path, &len);
    if (!text) { fprintf(stderr, RED "[FATAL]" RESET " cannot read %s\n", path); return -1; }
    int cap = 1 << 16, lines = 0, bad = 0, shown = 0;
    int32_t *ref = malloc(sizeof(int32_t) * cap), *ours = malloc(sizeof(int32_t) * cap);
    if (!ref || !ours) {
        fprintf(stderr, RED "[FATAL]" RESET " out of memory\n");
        free(ref); free(ours); free(text); return -1;
    }
    for (char *p = text; *p; ) {
        char *nl = strchr(p, '\n'); int n = nl ? (int)(nl - p) + 1 : (int)strlen(p);
        char save = p[n]; p[n] = 0;
        int nr = llama_tokenize(vocab, p, n, ref, cap, false, false);
        int no = es_tok_encode(t, p, ours, cap, false, false);
        if (nr < 0 || no < 0) {   // a line longer than the buffer: not comparable
            bad++;
            printf(RED "[XX]" RESET " line %d: more than %d tokens, not compared\n", lines + 1, cap);
            p[n] = save; p += n; lines++;
            continue;
        }
        int d = -1;
        for (int i = 0; i < (nr < no ? nr : no); i++) if (ref[i] != ours[i]) { d = i; break; }
        if (d < 0 && nr != no) d = nr < no ? nr : no;
        if (d >= 0) {
            bad++;
            if (shown++ < 3) {
                printf(RED "[XX]" RESET " line %d: \"%.70s\"\n", lines + 1, p);
                int lo = d > 3 ? d - 3 : 0;
                printf("     ref  @%d: ", d); print_pieces(vocab, ref,  lo, nr < d + 4 ? nr : d + 4);
                printf("     ours @%d: ", d); print_pieces(vocab, ours, lo, no < d + 4 ? no : d + 4);
            }
        }
        p[n] = save; p += n; lines++;
    }
    printf("corpus %s: %d / %d lines identical\n", path, lines - bad, lines);

    // Whole text in one call: catches differences at line boundaries
    // (runs of spaces and newlines) that the per-line pass cannot see.
    int wcap = (int)len + 16;
    int32_t *wr = malloc(sizeof(int32_t) * wcap), *wo = malloc(sizeof(int32_t) * wcap);
    if (!wr || !wo) {
        fprintf(stderr, RED "[FATAL]" RESET " out of memory\n");
        free(wr); free(wo); free(ref); free(ours); free(text); return -1;
    }
    int wnr = llama_tokenize(vocab, text, (int)len, wr, wcap, false, false);
    int wno = es_tok_encode(t, text, wo, wcap, false, false);
    if (wnr < 0 || wno < 0) {   // cannot happen with one slot per byte, but never compare garbage
        printf("corpus whole text: " RED "token buffer too small" RESET "\n");
        free(wr); free(wo); free(ref); free(ours); free(text);
        return bad + 1;
    }
    int wd = -1;
    for (int i = 0; i < (wnr < wno ? wnr : wno); i++) if (wr[i] != wo[i]) { wd = i; break; }
    if (wd < 0 && wnr != wno) wd = wnr < wno ? wnr : wno;
    printf("corpus whole text: ref %d tokens, ours %d tokens", wnr, wno);
    if (wd >= 0) {
        bad++;
        printf(", " RED "first difference at token %d" RESET "\n", wd);
        int lo = wd > 4 ? wd - 4 : 0;
        printf("     ref : "); print_pieces(vocab, wr, lo, wnr < wd + 4 ? wnr : wd + 4);
        printf("     ours: "); print_pieces(vocab, wo, lo, wno < wd + 4 ? wno : wd + 4);
    } else printf(", identical\n");
    free(wr); free(wo);
    free(ref); free(ours); free(text);
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 1; }
    const char *path = argv[1];

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;   // only the tokenizer is needed (also loads vocab-only GGUFs)
    struct llama_model *lm = llama_model_load_from_file(path, mp);
    if (!lm) { fprintf(stderr, RED "[FATAL]" RESET " llama load\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(lm);

    struct gguf_init_params gp = { .no_alloc = true, .ctx = NULL };
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { fprintf(stderr, RED "[FATAL]" RESET " gguf parse\n"); return 1; }
    es_tok *t = es_tok_create(g);
    if (!t) { fprintf(stderr, RED "[FATAL]" RESET " es_tok create\n"); return 1; }

    int n_cases = sizeof(CORPUS) / sizeof(CORPUS[0]);
    int pass = 0;
    for (int c = 0; c < n_cases; c++) {
        const char *s = CORPUS[c];
        int32_t ref[1024], ours[1024];
        int nr = llama_tokenize(vocab, s, (int)strlen(s), ref, 1024, true, true);
        int no = es_tok_encode(t, s, ours, 1024, es_tok_add_bos_default(t), true);

        int ok = (nr == no);
        int firstdiff = -1;
        if (ok) for (int i = 0; i < nr; i++) if (ref[i] != ours[i]) { ok = 0; firstdiff = i; break; }
        if (ok) pass++;

        printf("%s case %2d (%d tok): %.40s\n", ok ? GREEN "[ok]" RESET : RED "[XX]" RESET, c, nr, s);
        if (!ok) {
            printf("     ref (%d): ", nr); for (int i=0;i<nr;i++) printf("%d ", ref[i]); printf("\n");
            printf("    ours (%d): ", no); for (int i=0;i<no;i++) printf("%d ", ours[i]); printf("\n");
            if (firstdiff >= 0) printf("     first diff @ %d: ref=%d ours=%d\n", firstdiff, ref[firstdiff], ours[firstdiff]);
        }
    }

    printf("\n%s\n", pass==n_cases ? GREEN "  [PASS] tokenizer matches llama.cpp" RESET
                                   : RED   "  [PARTIAL] some cases differ" RESET);
    printf("  %d / %d cases identical\n", pass, n_cases);
    int corpus_bad = 0;
    if (argc > 2) { printf("\n"); corpus_bad = corpus_check(vocab, t, argv[2]); }
    if (corpus_bad < 0) corpus_bad = 1;   // the corpus could not be read

    es_tok_free(t); gguf_free(g);
    llama_model_free(lm); llama_backend_free();
    return (pass==n_cases && corpus_bad==0) ? 0 : 1;
}
