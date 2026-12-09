// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// llama.cpp reference encoder: quantref <type> <in.f32> <out.bin> [weights.f32 | -]
// Encodes rows of 256 with ggml-quants.c's `quantize_<type>`: unit importance
// weights, the given ones (256 floats), or none (`-`, the no-imatrix path).
//
// Build against a llama.cpp checkout ($LLAMA), without FMA contraction so the
// rounding matches Rust's:
//   cc -O2 -ffp-contract=off -I$LLAMA/ggml/include -I$LLAMA/ggml/src -c $LLAMA/ggml/src/ggml-quants.c -o q.o
//   cc -O2 -ffp-contract=off -I$LLAMA/ggml/include -I$LLAMA/ggml/src quantref.c q.o -o quantref
// then for each type T: `quantref T x.f32 T.bin` and `quantref T x.f32 T.noimatrix.bin -`.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-quants.h"

typedef size_t (*qfn)(const float *, void *, int64_t, int64_t, const float *);
struct t { const char * name; enum ggml_type type; size_t bytes; int64_t elems; qfn f; int init; };
#define T(n, e, blk, qk, f, init) { n, e, sizeof(blk), qk, f, init }
static const struct t TYPES[] = {
    T("Q2_K", GGML_TYPE_Q2_K, block_q2_K, QK_K, quantize_q2_K, 0),
    T("Q3_K", GGML_TYPE_Q3_K, block_q3_K, QK_K, quantize_q3_K, 0),
    T("Q4_K", GGML_TYPE_Q4_K, block_q4_K, QK_K, quantize_q4_K, 0),
    T("Q5_K", GGML_TYPE_Q5_K, block_q5_K, QK_K, quantize_q5_K, 0),
    T("Q6_K", GGML_TYPE_Q6_K, block_q6_K, QK_K, quantize_q6_K, 0),
    T("Q2_0", GGML_TYPE_Q2_0, block_q2_0, QK2_0, quantize_q2_0, 0),
    T("Q4_0", GGML_TYPE_Q4_0, block_q4_0, QK4_0, quantize_q4_0, 0),
    T("Q4_1", GGML_TYPE_Q4_1, block_q4_1, QK4_1, quantize_q4_1, 0),
    T("Q5_0", GGML_TYPE_Q5_0, block_q5_0, QK5_0, quantize_q5_0, 0),
    T("Q5_1", GGML_TYPE_Q5_1, block_q5_1, QK5_1, quantize_q5_1, 0),
    T("Q8_0", GGML_TYPE_Q8_0, block_q8_0, QK8_0, quantize_q8_0, 0),
    T("MXFP4", GGML_TYPE_MXFP4, block_mxfp4, QK_MXFP4, quantize_mxfp4, 0),
    T("NVFP4", GGML_TYPE_NVFP4, block_nvfp4, QK_NVFP4, quantize_nvfp4, 0),
    T("TQ1_0", GGML_TYPE_TQ1_0, block_tq1_0, QK_K, quantize_tq1_0, 0),
    T("TQ2_0", GGML_TYPE_TQ2_0, block_tq2_0, QK_K, quantize_tq2_0, 0),
    T("IQ4_NL", GGML_TYPE_IQ4_NL, block_iq4_nl, QK4_NL, quantize_iq4_nl, 0),
    T("IQ4_XS", GGML_TYPE_IQ4_XS, block_iq4_xs, QK_K, quantize_iq4_xs, 0),
    T("IQ2_XXS", GGML_TYPE_IQ2_XXS, block_iq2_xxs, QK_K, quantize_iq2_xxs, 2),
    T("IQ2_XS", GGML_TYPE_IQ2_XS, block_iq2_xs, QK_K, quantize_iq2_xs, 2),
    T("IQ2_S", GGML_TYPE_IQ2_S, block_iq2_s, QK_K, quantize_iq2_s, 2),
    T("IQ1_S", GGML_TYPE_IQ1_S, block_iq1_s, QK_K, quantize_iq1_s, 2),
    T("IQ1_M", GGML_TYPE_IQ1_M, block_iq1_m, QK_K, quantize_iq1_m, 2),
    T("IQ3_XXS", GGML_TYPE_IQ3_XXS, block_iq3_xxs, QK_K, quantize_iq3_xxs, 256),
    T("IQ3_S", GGML_TYPE_IQ3_S, block_iq3_s, QK_K, quantize_iq3_s, 512),
};
static const struct t * find_type(enum ggml_type e) {
    for (size_t i = 0; i < sizeof(TYPES) / sizeof(TYPES[0]); ++i) if (TYPES[i].type == e) return &TYPES[i];
    return NULL;
}
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "abort %s:%d %s\n", file, line, fmt); abort(); }
size_t ggml_type_size(enum ggml_type t) { return find_type(t)->bytes; }
size_t ggml_row_size(enum ggml_type t, int64_t ne) { const struct t * d = find_type(t); return d->bytes * ne / d->elems; }
const char * ggml_type_name(enum ggml_type t) { return find_type(t)->name; }
int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    const struct t * d = NULL;
    for (size_t i = 0; i < sizeof(TYPES) / sizeof(TYPES[0]); ++i) if (!strcmp(argv[1], TYPES[i].name)) d = &TYPES[i];
    if (!d) { fprintf(stderr, "unknown type %s\n", argv[1]); return 3; }
    FILE * f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    int64_t n = nb / 4; float * x = malloc(nb); if (fread(x, 1, nb, f) != (size_t)nb) return 4; fclose(f);
    float * w = malloc(256 * sizeof(float));
    for (int i = 0; i < 256; ++i) w[i] = 1.0f;
    if (argc > 4 && !strcmp(argv[4], "-")) { free(w); w = NULL; }
    else if (argc > 4) { FILE * g = fopen(argv[4], "rb"); if (fread(w, 4, 256, g) != 256) return 5; fclose(g); }
    if (d->init == 2) iq2xs_init_impl(d->type); else if (d->init) iq3xs_init_impl(d->init);
    int64_t rows = n / 256; size_t rs = ggml_row_size(d->type, 256);
    unsigned char * out = calloc(rows, rs);
    d->f(x, out, rows, 256, w);
    FILE * o = fopen(argv[3], "wb"); fwrite(out, 1, rs * rows, o); fclose(o);
    return 0;
}
