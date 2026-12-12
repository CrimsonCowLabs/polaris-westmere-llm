// What ggml's quants sources need from the rest of ggml, which the differential tests do not
// link: the lookup tables ggml-cpu.c owns, filled exactly as ggml_cpu_init() fills them, and
// the few ggml.c functions that only ggml-quants.c's row validation calls.
//
// It also checks at compile time that the kernels' C declarations fit ggml's slots.

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "pwl_kernels.h"

#include <stdio.h>
#include <stdlib.h>

// A wrong signature in pwl_kernels.h is a compile error here (build.rs compiles this file
// with -Werror=incompatible-pointer-types).
__attribute__((unused)) static const ggml_vec_dot_t pwl_check_mxfp4_q8_0 = pwl_vec_dot_mxfp4_q8_0;

// ggml-cpu.c
float ggml_table_f32_f16[1 << 16];
float ggml_table_f32_f8_e4m3[1 << 8];

void pwl_ref_init(void);
void pwl_ref_init(void) {
    // ggml_cpu_init()'s loops for the tables the reference reads without AVX/F16C.
    for (int i = 0; i < (1 << 16); ++i) {
        union {
            uint16_t u16;
            ggml_fp16_t fp16;
        } u = {i};
        ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
    }
    for (int i = 0; i < (1 << 8); ++i) {
        ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
    }
}

// ggml-impl.h's inline E8M0 conversion, for the conversion test.
float pwl_ref_e8m0_to_fp32_half(uint8_t x);
float pwl_ref_e8m0_to_fp32_half(uint8_t x) {
    return GGML_E8M0_TO_FP32_HALF(x);
}

// ggml.c: only reached on ggml-quants.c's validation and error paths, which the tests never
// take. Abort loudly if one ever is.
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "ggml_abort from the reference at %s:%d (%s)\n", file, line, fmt);
    abort();
}

static void pwl_ref_unreachable(const char * fn) {
    fprintf(stderr, "ggml reference called %s, which the shim does not provide\n", fn);
    abort();
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    (void) type; (void) ne;
    pwl_ref_unreachable(__func__);
    return 0;
}

size_t ggml_type_size(enum ggml_type type) {
    (void) type;
    pwl_ref_unreachable(__func__);
    return 0;
}

const char * ggml_type_name(enum ggml_type type) {
    (void) type;
    pwl_ref_unreachable(__func__);
    return NULL;
}
