// C declarations of the kernels in libpwl_kernels.a (kernels/src/lib.rs).
// Each one has the signature of the ggml-cpu function-pointer slot it replaces.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// A ggml_vec_dot_t: drop-in for ggml_vec_dot_mxfp4_q8_0 (bit-identical to the SSE4.2 build).
void pwl_vec_dot_mxfp4_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx,
                            const void * vy, size_t by, int nrc);

#ifdef __cplusplus
}
#endif
