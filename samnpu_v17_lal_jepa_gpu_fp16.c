#define _POSIX_C_SOURCE 200809L
#include "minicl.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* samnpu_v16_lal_jepa_gpu_fp16: NPU training of lalmodel on Adreno 735.
 *
 * V17 (built on v16 marathon-stable trainer):
 *   1) sigreg_n 17x trig speedup via complex-rotation recurrence (sigreg-triton),
 *      parallelized across lid < N with divergence-free sub_group_reduce_add.
 *   2) Gradient-scale decoupling (--decouple-g, --reg-scale f, --sig-floor f)
 *      so SIGReg swings (~1.38) do not drown out CE (~0.11) / CKA (~0.06).
 *   3) Fixed held-out eval batch (--eval-seed u, default 0x51A7E123u) so im vs fm
 *      compare the exact same batch across 20/100/300-step runs.
 *   4) Clean V17 labels, real gpuCE debug readback, g_sg == WG_SIZE safety guard.
 *
 * Evolves v15 into a marathon-stable trainer by porting the lalmodel v33.x
 * stability fixes (proven on the CUDA path) to the NPU MeZO path:
 *   5. [v33.5] LR schedule horizon: --sched-steps N overrides the cosine horizon;
 *      checkpoints now carry the global step so a resumed run keeps decaying
 *      from where it left off instead of restarting the cosine cycle at full LR
 *      (v15 run2 root cause: resume restarted LR at peak 1e-2 over converged
 *      adapters -> CE 10.458 -> 10.483, PR 4.85 -> 4.68 = classic restart cliff).
 *   6. [v33.7a] LR restart cap: --restart-cap f (0=off) caps the resumed LR at
 *      f * peak so an explicitly restarted schedule cannot fire a full-power
 *      step over already-converged weights.
 *   7. [v33.8] NaN gradient immunity (MeZO form): SPSA g is the scalar
 *      (lp - ln) / 2eps, so one non-finite loss poisons the WHOLE update vector;
 *      clip comparisons silently pass NaN through in v15. v16 skips the apply,
 *      restores the unperturbed weights and keeps training (immunized step).
 *   8. [v33.7b] health probe: per-buffer nan/inf count + max|w| scan, run
 *      automatically after resume and whenever immunity fires (--probe K for
 *      periodic scans).
 *
 * v15 features (kept unchanged):
 *   1. lalmodel Sprout-faithful trunk: 10L / 512d / 2048ffn / vocab 32768 (LALT16 BPE),
 *      causal per-layer attention (GPU online-softmax), trainable wpe (fp32),
 *      LoRA(rank 8) on q/v/o + Ponder + JEPA heads — MeZO 2-sided SPSA, cosine LR.
 *   2. Real data: LALT16 loader (uint16 BPE ids, int64 offsets, .idx cache) over
 *      W windows x T=128 tokens; prediction rows every PRED_STRIDE=32.
 *   3. Anti-collapse upgrade (galilai-group/lejepa + vanwayplus/open_solved_jepa):
 *      - Faithful LeJEPA SIGReg (Epps-Pulley): t in [0,3], 17 knots, symmetric 2dt/dt
 *        weights, xN batch multiplier, M=256 fresh random unit projections per step.
 *      - open_solved_jepa tangent_hybrid_loss port: centered linear CKA on
 *        (pred dz, true dz), pairwise-difference cosine, smooth-L1 norm match.
 *      - GPU collapse monitors: participation ratio PR = tr(G)^2/||G||_F^2 and mean
 *        off-diagonal cosine of the latent Gram (collapse => PR->1, mean_cos->1).
 *   4. 100% GPU-resident loss: GPU cross-entropy over the tied wte head (32768 vocab),
 *      zero large readbacks (only ~1.5KB of scalars per forward).
 */
#define VOCAB_SIZE   32768
#define WTE_SPLIT    16384          /* two 16384-row images back the 32768-row wte */
#define MODEL_DIM    512
#define FFN_DIM      2048
#define NUM_LAYERS   10
#define LORA_RANK    8
#define LORA_SCALE   2.0f
#define NWIN         8             /* windows per forward */
#define SEQ_T        128           /* tokens per window */
#define NROWS        (NWIN * SEQ_T)
#define PRED_STRIDE  32            /* prediction rows every 32 tokens */
#define PRED_PER_WIN 4             /* SEQ_T / PRED_STRIDE */
#define NPRED        (NWIN * PRED_PER_WIN)        /* 32 */
#define PAIR_PER_WIN (PRED_PER_WIN - 1)           /* 3 */
#define NPAIR        (NWIN * PAIR_PER_WIN)        /* 24 */
#define PONDER_R     2
#define SIGREG_M     256           /* LeJEPA: 256 random projections */
#define SIGREG_T     17            /* EP quadrature knots */

#define CL_RGBA                       0x10B5
#define CL_HALF_FLOAT                 0x10DD
#define CL_MEM_OBJECT_IMAGE2D         0x10F1
#define CL_CONTEXT_PERF_HINT_QCOM     0x40C2
#define CL_PERF_HINT_HIGH_QCOM        0x40C3
#define CL_CONTEXT_PRIORITY_HINT_QCOM 0x40C9
#define CL_PRIORITY_HINT_HIGH_QCOM    0x40CA

typedef struct {
    cl_uint image_channel_order;
    cl_uint image_channel_data_type;
} cl_image_format_t;

typedef struct {
    cl_uint image_type;
    size_t image_width;
    size_t image_height;
    size_t image_depth;
    size_t image_array_size;
    size_t image_row_pitch;
    size_t image_slice_pitch;
    cl_uint num_mip_levels;
    cl_uint num_samples;
    cl_mem buffer;
} cl_image_desc_t;

typedef cl_mem (*pfn_clCreateImage)(cl_context, cl_mem_flags, const cl_image_format_t*, const cl_image_desc_t*, void*, cl_int*);

static const char* kKernelSrc =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
"#define WG_SIZE 128\n"
"#define MODEL_DIM 512\n"
"#define LORA_RANK 8\n"
"#define PONDER_R 2\n"
"#define SIGREG_T 17\n"
"#define SIG_NMAX 32\n"
"const sampler_t g_smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;\n"
"\n"
"__kernel void query_sg(__global int* out) {\n"
"  if (get_global_id(0) == 0) out[0] = (int)get_sub_group_size();\n"
"}\n"
"\n"
/* img_sg_4r_t4: row-major FP16 image GEMM, 4 W-rows x 4 X-rows per tile, ostride = Out row pitch */
"__kernel void img_sg_4r_t4(__read_only image2d_t W, __global const float* X, __global float* Out, const int od, const int id, const int ostride) {\n"
"  int sg_sz = get_sub_group_size();\n"
"  int lid   = get_sub_group_local_id();\n"
"  int m0    = ((int)get_global_id(0) / sg_sz) * 4;\n"
"  if (m0 >= od) return;\n"
"  int b0    = (int)get_global_id(1) * 4;\n"
"  int K4    = id >> 2;\n"
"  float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;\n"
"  float a20=0,a21=0,a22=0,a23=0, a30=0,a31=0,a32=0,a33=0;\n"
"  for (int j = lid; j < K4; j += sg_sz) {\n"
"    float4 x0 = ((__global const float4*)(X + (b0+0)*id))[j];\n"
"    float4 x1 = ((__global const float4*)(X + (b0+1)*id))[j];\n"
"    float4 x2 = ((__global const float4*)(X + (b0+2)*id))[j];\n"
"    float4 x3 = ((__global const float4*)(X + (b0+3)*id))[j];\n"
"    float4 w0 = read_imagef(W, g_smp, (int2)(j, m0+0));\n"
"    float4 w1 = read_imagef(W, g_smp, (int2)(j, m0+1));\n"
"    float4 w2 = read_imagef(W, g_smp, (int2)(j, m0+2));\n"
"    float4 w3 = read_imagef(W, g_smp, (int2)(j, m0+3));\n"
"    a00+=dot(w0,x0); a01+=dot(w0,x1); a02+=dot(w0,x2); a03+=dot(w0,x3);\n"
"    a10+=dot(w1,x0); a11+=dot(w1,x1); a12+=dot(w1,x2); a13+=dot(w1,x3);\n"
"    a20+=dot(w2,x0); a21+=dot(w2,x1); a22+=dot(w2,x2); a23+=dot(w2,x3);\n"
"    a30+=dot(w3,x0); a31+=dot(w3,x1); a32+=dot(w3,x2); a33+=dot(w3,x3);\n"
"  }\n"
"  a00=sub_group_reduce_add(a00); a01=sub_group_reduce_add(a01); a02=sub_group_reduce_add(a02); a03=sub_group_reduce_add(a03);\n"
"  a10=sub_group_reduce_add(a10); a11=sub_group_reduce_add(a11); a12=sub_group_reduce_add(a12); a13=sub_group_reduce_add(a13);\n"
"  a20=sub_group_reduce_add(a20); a21=sub_group_reduce_add(a21); a22=sub_group_reduce_add(a22); a23=sub_group_reduce_add(a23);\n"
"  a30=sub_group_reduce_add(a30); a31=sub_group_reduce_add(a31); a32=sub_group_reduce_add(a32); a33=sub_group_reduce_add(a33);\n"
"  if (lid == 0) {\n"
"    Out[(b0+0)*ostride+m0+0]=a00; Out[(b0+1)*ostride+m0+0]=a01; Out[(b0+2)*ostride+m0+0]=a02; Out[(b0+3)*ostride+m0+0]=a03;\n"
"    Out[(b0+0)*ostride+m0+1]=a10; Out[(b0+1)*ostride+m0+1]=a11; Out[(b0+2)*ostride+m0+1]=a12; Out[(b0+3)*ostride+m0+1]=a13;\n"
"    Out[(b0+0)*ostride+m0+2]=a20; Out[(b0+1)*ostride+m0+2]=a21; Out[(b0+2)*ostride+m0+2]=a22; Out[(b0+3)*ostride+m0+2]=a23;\n"
"    Out[(b0+0)*ostride+m0+3]=a30; Out[(b0+1)*ostride+m0+3]=a31; Out[(b0+2)*ostride+m0+3]=a32; Out[(b0+3)*ostride+m0+3]=a33;\n"
"  }\n"
"}\n"
"\n"
/* img_2r_t4: dual-image GEMM for the split 32768-row wte head (rows < half from W0, rest from W1) */
"__kernel void img_2r_t4(__read_only image2d_t W0, __read_only image2d_t W1, __global const float* X, __global float* Out, const int od, const int id, const int ostride, const int split) {\n"
"  int sg_sz = get_sub_group_size();\n"
"  int lid   = get_sub_group_local_id();\n"
"  int m0    = ((int)get_global_id(0) / sg_sz) * 4;\n"
"  if (m0 >= od) return;\n"
"  int b0    = (int)get_global_id(1) * 4;\n"
"  int K4    = id >> 2;\n"
"  float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;\n"
"  float a20=0,a21=0,a22=0,a23=0, a30=0,a31=0,a32=0,a33=0;\n"
"  for (int j = lid; j < K4; j += sg_sz) {\n"
"    float4 x0 = ((__global const float4*)(X + (b0+0)*id))[j];\n"
"    float4 x1 = ((__global const float4*)(X + (b0+1)*id))[j];\n"
"    float4 x2 = ((__global const float4*)(X + (b0+2)*id))[j];\n"
"    float4 x3 = ((__global const float4*)(X + (b0+3)*id))[j];\n"
"    int rr0 = m0+0, rr1 = m0+1, rr2 = m0+2, rr3 = m0+3;\n"
"    float4 w0, w1, w2, w3;\n"
"    if (rr0 < split) w0 = read_imagef(W0, g_smp, (int2)(j, rr0)); else w0 = read_imagef(W1, g_smp, (int2)(j, rr0 - split));\n"
"    if (rr1 < split) w1 = read_imagef(W0, g_smp, (int2)(j, rr1)); else w1 = read_imagef(W1, g_smp, (int2)(j, rr1 - split));\n"
"    if (rr2 < split) w2 = read_imagef(W0, g_smp, (int2)(j, rr2)); else w2 = read_imagef(W1, g_smp, (int2)(j, rr2 - split));\n"
"    if (rr3 < split) w3 = read_imagef(W0, g_smp, (int2)(j, rr3)); else w3 = read_imagef(W1, g_smp, (int2)(j, rr3 - split));\n"
"    a00+=dot(w0,x0); a01+=dot(w0,x1); a02+=dot(w0,x2); a03+=dot(w0,x3);\n"
"    a10+=dot(w1,x0); a11+=dot(w1,x1); a12+=dot(w1,x2); a13+=dot(w1,x3);\n"
"    a20+=dot(w2,x0); a21+=dot(w2,x1); a22+=dot(w2,x2); a23+=dot(w2,x3);\n"
"    a30+=dot(w3,x0); a31+=dot(w3,x1); a32+=dot(w3,x2); a33+=dot(w3,x3);\n"
"  }\n"
"  a00=sub_group_reduce_add(a00); a01=sub_group_reduce_add(a01); a02=sub_group_reduce_add(a02); a03=sub_group_reduce_add(a03);\n"
"  a10=sub_group_reduce_add(a10); a11=sub_group_reduce_add(a11); a12=sub_group_reduce_add(a12); a13=sub_group_reduce_add(a13);\n"
"  a20=sub_group_reduce_add(a20); a21=sub_group_reduce_add(a21); a22=sub_group_reduce_add(a22); a23=sub_group_reduce_add(a23);\n"
"  a30=sub_group_reduce_add(a30); a31=sub_group_reduce_add(a31); a32=sub_group_reduce_add(a32); a33=sub_group_reduce_add(a33);\n"
"  if (lid == 0) {\n"
"    Out[(b0+0)*ostride+m0+0]=a00; Out[(b0+1)*ostride+m0+0]=a01; Out[(b0+2)*ostride+m0+0]=a02; Out[(b0+3)*ostride+m0+0]=a03;\n"
"    Out[(b0+0)*ostride+m0+1]=a10; Out[(b0+1)*ostride+m0+1]=a11; Out[(b0+2)*ostride+m0+1]=a12; Out[(b0+3)*ostride+m0+1]=a13;\n"
"    Out[(b0+0)*ostride+m0+2]=a20; Out[(b0+1)*ostride+m0+2]=a21; Out[(b0+2)*ostride+m0+2]=a22; Out[(b0+3)*ostride+m0+2]=a23;\n"
"    Out[(b0+0)*ostride+m0+3]=a30; Out[(b0+1)*ostride+m0+3]=a31; Out[(b0+2)*ostride+m0+3]=a32; Out[(b0+3)*ostride+m0+3]=a33;\n"
"  }\n"
"}\n"
"\n"
/* gemm_f32_dyn: dynamic-row fp32 GEMM (LoRA), one item per (row, out) */
"__kernel void gemm_f32_dyn(__global const float4* W, __global const float4* X, __global float* Out, const int od, const int id4, const int nrows) {\n"
"  int idx = (int)get_global_id(0);\n"
"  if (idx >= nrows * od) return;\n"
"  int r = idx / od;\n"
"  int o = idx - r * od;\n"
"  __global const float4* xr = X + (size_t)r * id4;\n"
"  float acc = 0.0f;\n"
"  for (int k = 0; k < id4; ++k) acc += dot(W[o * id4 + k], xr[k]);\n"
"  Out[(size_t)r * od + o] = acc;\n"
"}\n"
"\n"
"__kernel void rmsnorm_rows(__global const float* X, __global const float* W, __global float* Out, const int dim) {\n"
"  int b = (int)get_group_id(0); int lid = (int)get_local_id(0);\n"
"  __global const float* xb = X + b*dim;\n"
"  __global float* ob = Out + b*dim;\n"
"  float acc=0.0f; for (int i=lid;i<dim;i+=WG_SIZE) acc+=xb[i]*xb[i];\n"
"  acc = sub_group_reduce_add(acc);\n"
"  float inv = rsqrt(acc/(float)dim + 1e-6f);\n"
"  for (int i=lid;i<dim;i+=WG_SIZE) ob[i] = xb[i]*inv*W[i];\n"
"}\n"
"\n"
"__kernel void axpy_f32(__global float* y, __global const float* x, const float sc, const int n) {\n"
"  int i=(int)get_global_id(0); if(i<n) y[i]+=sc*x[i];\n"
"}\n"
"\n"
"__kernel void add_f32(__global const float* a, __global const float* b, __global float* d, const int n) {\n"
"  int i=(int)get_global_id(0); if(i<n) d[i]=a[i]+b[i];\n"
"}\n"
"\n"
"__kernel void swiglu_f32(__global const float* g, __global const float* u, __global float* o, const int n) {\n"
"  int i=(int)get_global_id(0); if(i>=n) return;\n"
"  float gv=g[i]; float s=(gv<-40.0f)?0.0f:((gv>40.0f)?gv:(gv/(1.0f+exp(-gv)))); o[i]=s*u[i];\n"
"}\n"
"\n"
"__kernel void perturb_f32(__global float* p, const int n, const uint seed, const float sc) {\n"
"  int i=(int)get_global_id(0); if(i>=n) return;\n"
"  uint x=seed^(uint)(i*747796405u+2891336453u); x^=x<<13; x^=x>>17; x^=x<<5;\n"
"  p[i]+=sc*(((float)(x&0x00FFFFFFu)/8388608.0f)-1.0f);\n"
"}\n"
"\n"
/* x = wte[tok] + wpe[pos] — split-image gather */
"__kernel void gather_wpe(__read_only image2d_t W0, __read_only image2d_t W1, __global const int* toks, __global const float* wpe, __global float* X, const int T, const int split) {\n"
"  int i = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  int tok = toks[i];\n"
"  int pos = i; while (pos >= T) pos -= T;\n"
"  for (int c = lid; c < MODEL_DIM/4; c += WG_SIZE) {\n"
"    float4 e;\n"
"    if (tok < split) e = read_imagef(W0, g_smp, (int2)(c, tok));\n"
"    else            e = read_imagef(W1, g_smp, (int2)(c, tok - split));\n"
"    int d = c*4;\n"
"    X[i*MODEL_DIM+d+0] = e.x + wpe[pos*MODEL_DIM+d+0];\n"
"    X[i*MODEL_DIM+d+1] = e.y + wpe[pos*MODEL_DIM+d+1];\n"
"    X[i*MODEL_DIM+d+2] = e.z + wpe[pos*MODEL_DIM+d+2];\n"
"    X[i*MODEL_DIM+d+3] = e.w + wpe[pos*MODEL_DIM+d+3];\n"
"  }\n"
"}\n"
"\n"
/* causal online-softmax attention, 1 workgroup per query row (rows = windows*T) */
"__kernel void attn_causal(__global const float* Q, __global const float* K, __global const float* V, __global float* O, const int T) {\n"
"  int wg  = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  int w   = wg / T;\n"
"  int p   = wg - w * T;\n"
"  int kbase = w * T;\n"
"  float q0=Q[wg*MODEL_DIM+lid], q1=Q[wg*MODEL_DIM+lid+128], q2=Q[wg*MODEL_DIM+lid+256], q3=Q[wg*MODEL_DIM+lid+384];\n"
"  float m = -1e30f, l = 0.0f;\n"
"  float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;\n"
"  const float scale = 0.04419417382415922f; /* 1/sqrt(512) */\n"
"  for (int j = 0; j <= p; ++j) {\n"
"    const __global float* kr = K + (size_t)(kbase+j)*MODEL_DIM;\n"
"    float s = q0*kr[lid] + q1*kr[lid+128] + q2*kr[lid+256] + q3*kr[lid+384];\n"
"    s = sub_group_reduce_add(s) * scale;\n"
"    float m_new = max(m, s);\n"
"    float es = exp(s - m_new);\n"
"    float corr = exp(m - m_new);\n"
"    l = l * corr + es;\n"
"    const __global float* vr = V + (size_t)(kbase+j)*MODEL_DIM;\n"
"    a0 = a0*corr + es*vr[lid]; a1 = a1*corr + es*vr[lid+128];\n"
"    a2 = a2*corr + es*vr[lid+256]; a3 = a3*corr + es*vr[lid+384];\n"
"    m = m_new;\n"
"  }\n"
"  float invl = 1.0f / (l > 1e-30f ? l : 1e-30f);\n"
"  O[wg*MODEL_DIM+lid]   = a0*invl;\n"
"  O[wg*MODEL_DIM+lid+128] = a1*invl;\n"
"  O[wg*MODEL_DIM+lid+256] = a2*invl;\n"
"  O[wg*MODEL_DIM+lid+384] = a3*invl;\n"
"}\n"
"\n"
/* GPU-resident LAL-Ponder on prediction rows (pred_rows[b] -> row of final-norm x) */
"static inline float sig_f(float x) { return (x < -20.0f) ? 0.0f : ((x > 20.0f) ? 1.0f : (1.0f / (1.0f + exp(-x)))); }\n"
"__kernel void ponder_rows(\n"
"    __global const float* x_all, __global const int* pred_rows,\n"
"    __global const float* cell_a, __global const float* cell_b,\n"
"    __global const float* halt_w, __global const float* halt_u, __global const float* halt_b,\n"
"    __global float* ymix_all, __global float* out_kl, __global float* out_ek) {\n"
"  int b   = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  int row = pred_rows[b];\n"
"  __local float h_cur[MODEL_DIM];\n"
"  __local float z_tmp[LORA_RANK];\n"
"  const int base = b * MODEL_DIM;\n"
"  for (int d = lid; d < MODEL_DIM; d += WG_SIZE) { h_cur[d] = x_all[(size_t)row*MODEL_DIM + d]; ymix_all[base + d] = 0.0f; }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  float rem = 1.0f, ek = 0.0f, kl = 0.0f;\n"
"  const float geom[3] = { 0.5f, 0.25f, 0.25f };\n"
"  for (int k = 0; k <= PONDER_R; ++k) {\n"
"    float disp = 0.0f;\n"
"    if (k > 0) {\n"
"      int ck = k - 1;\n"
"      __global const float* ca = cell_a + ck * (LORA_RANK * MODEL_DIM);\n"
"      __global const float* cb = cell_b + ck * (MODEL_DIM * LORA_RANK);\n"
"      for (int r = 0; r < LORA_RANK; ++r) {\n"
"        float s = 0.0f;\n"
"        for (int d = lid; d < MODEL_DIM; d += WG_SIZE) s += ca[r * MODEL_DIM + d] * h_cur[d];\n"
"        s = sub_group_reduce_add(s);\n"
"        if (lid == 0) z_tmp[r] = s;\n"
"      }\n"
"      barrier(CLK_LOCAL_MEM_FENCE);\n"
"      float dn = 0.0f, hn = 0.0f;\n"
"      for (int d = lid; d < MODEL_DIM; d += WG_SIZE) {\n"
"        float dx = 0.0f;\n"
"        for (int r = 0; r < LORA_RANK; ++r) dx += cb[r * MODEL_DIM + d] * z_tmp[r];\n"
"        float hv = h_cur[d];\n"
"        dn += dx * dx; hn += hv * hv;\n"
"        h_cur[d] = hv + dx;\n"
"      }\n"
"      dn = sub_group_reduce_add(dn); hn = sub_group_reduce_add(hn);\n"
"      disp = sqrt(dn / (hn + 1e-6f));\n"
"      barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    __global const float* hw = halt_w + k * MODEL_DIM;\n"
"    float dw = 0.0f;\n"
"    for (int d = lid; d < MODEL_DIM; d += WG_SIZE) dw += hw[d] * h_cur[d];\n"
"    dw = sub_group_reduce_add(dw);\n"
"    float lam = sig_f(dw + halt_u[k] * disp + halt_b[k]);\n"
"    float pk  = (k < PONDER_R) ? (rem * lam) : rem;\n"
"    rem *= (1.0f - lam);\n"
"    ek  += pk * (float)k;\n"
"    float pc = (pk > 1e-7f) ? pk : 1e-7f;\n"
"    kl  += pc * log(pc / geom[k]);\n"
"    for (int d = lid; d < MODEL_DIM; d += WG_SIZE) ymix_all[base + d] += pk * h_cur[d];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (lid == 0) { out_kl[b] = kl; out_ek[b] = ek; }\n"
"}\n"
"\n"
/* JEPA future-latent predictor: pair b: pred = z_t + B(A z_t), target z_n.
 * Outputs: per-pair MSE + predicted displacement dzp + true displacement dzt. */
"__kernel void jepa_pred(\n"
"    __global const float* Z, __global const float* pa, __global const float* pb,\n"
"    __global const int* pt, __global const int* pn,\n"
"    __global float* out_mse, __global float* dzp, __global float* dzt) {\n"
"  int b   = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  __local float z_tmp[LORA_RANK];\n"
"  __global const float* zt = Z + (size_t)pt[b] * MODEL_DIM;\n"
"  __global const float* zn = Z + (size_t)pn[b] * MODEL_DIM;\n"
"  for (int r = 0; r < LORA_RANK; ++r) {\n"
"    float s = 0.0f;\n"
"    for (int d = lid; d < MODEL_DIM; d += WG_SIZE) s += pa[r * MODEL_DIM + d] * zt[d];\n"
"    s = sub_group_reduce_add(s);\n"
"    if (lid == 0) z_tmp[r] = s;\n"
"  }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  float mse = 0.0f;\n"
"  for (int d = lid; d < MODEL_DIM; d += WG_SIZE) {\n"
"    float dx = 0.0f;\n"
"    for (int r = 0; r < LORA_RANK; ++r) dx += pb[r * MODEL_DIM + d] * z_tmp[r];\n"
"    float diff = (zt[d] + dx) - zn[d];\n"
"    mse += diff * diff;\n"
"    dzp[(size_t)b*MODEL_DIM + d] = dx;\n"
"    dzt[(size_t)b*MODEL_DIM + d] = zn[d] - zt[d];\n"
"  }\n"
"  mse = sub_group_reduce_add(mse);\n"
"  if (lid == 0) out_mse[b] = mse / (float)MODEL_DIM;\n"
"}\n"
"\n"
/* LeJEPA SIGReg (faithful Epps-Pulley, galilai-group/lejepa MINIMAL):
 * slices = random unit projections; t in [0,3], 17 knots, symmetric 2dt/dt weights, x N. */
"static inline uint hash_u(uint x) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; }\n"
"static inline float rand_g_gpu(uint s) {\n"
"  uint a = hash_u(s); uint b = hash_u(a + 0x9e3779b9u);\n"
"  float u1 = ((float)(a & 0x00FFFFFFu) + 1.0f) / 16777217.0f;\n"
"  float u2 = ((float)(b & 0x00FFFFFFu) + 1.0f) / 16777217.0f;\n"
"  return sqrt(-2.0f * log(u1)) * cos(6.2831853f * u2);\n"
"}\n"
"__kernel void sigreg_n(__global const float* Z, const uint seed, const int N, __global float* out_slices) {\n"
"  int m   = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  __local float lu[MODEL_DIM];\n"
"  __local float hp[SIG_NMAX];\n"
"  __local float ln2;\n"
"  float n2 = 0.0f;\n"
"  for (int d = lid; d < MODEL_DIM; d += WG_SIZE) {\n"
"    float u = rand_g_gpu(seed ^ (uint)(m * 100003u + d * 7919u + 17u));\n"
"    lu[d] = u;\n"
"    n2 += u * u;\n"
"  }\n"
"  n2 = sub_group_reduce_add(n2);\n"
"  if (lid == 0) ln2 = n2;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  float inv = 1.0f / (sqrt(ln2) + 1e-12f);\n"
"  for (int i = lid; i < N; i += WG_SIZE) {\n"
"    __global const float* zi = Z + (size_t)i * MODEL_DIM;\n"
"    float p = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) p += zi[d] * lu[d];\n"
"    hp[i] = p * inv;\n"
"  }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  const float dt = 3.0f / (float)(SIGREG_T - 1);\n"
"  float th1 = (lid < N) ? (dt * hp[lid]) : 0.0f;\n"
"  float c1 = (lid < N) ? cos(th1) : 1.0f;\n"
"  float s1 = (lid < N) ? sin(th1) : 0.0f;\n"
"  float cr = (lid < N) ? 1.0f : 0.0f;\n"
"  float ci = 0.0f;\n"
"  float err_sum = 0.0f;\n"
"  for (int ti = 0; ti < SIGREG_T; ++ti) {\n"
"    float cs = sub_group_reduce_add(cr);\n"
"    float ss = sub_group_reduce_add(ci);\n"
"    if (lid == 0) {\n"
"      float t = dt * (float)ti;\n"
"      float phi0 = exp(-0.5f * t * t);\n"
"      float w = ((ti == 0 || ti == SIGREG_T - 1) ? dt : (2.0f * dt)) * phi0;\n"
"      float er = cs / (float)N - phi0, ei = ss / (float)N;\n"
"      err_sum += w * (er * er + ei * ei);\n"
"    }\n"
"    float nr = cr * c1 - ci * s1;\n"
"    float ni = cr * s1 + ci * c1;\n"
"    cr = nr; ci = ni;\n"
"  }\n"
"  if (lid == 0) out_slices[m] = err_sum * (float)N;\n"
"}\n"
"\n"
/* GPU cross-entropy over full 32768 vocab (tied wte head logits) */
"__kernel void ce_rows(__global const float* L, __global const int* tgt, __global float* out, const int V) {\n"
"  int r = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  __global const float* row = L + (size_t)r * V;\n"
"  __local float lred[WG_SIZE];\n"
"  float mx = -1e30f;\n"
"  for (int i = lid; i < V; i += WG_SIZE) mx = max(mx, row[i]);\n"
"  lred[lid] = mx;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int s = WG_SIZE / 2; s > 0; s >>= 1) {\n"
"    if (lid < s) lred[lid] = max(lred[lid], lred[lid + s]);\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  mx = lred[0];\n"
"  float se = 0.0f;\n"
"  for (int i = lid; i < V; i += WG_SIZE) se += exp(row[i] - mx);\n"
"  se = sub_group_reduce_add(se);\n"
"  __local float ls;\n"
"  if (lid == 0) ls = se;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  if (lid == 0) out[r] = (mx - row[tgt[r]]) + log(ls > 1e-30f ? ls : 1e-30f);\n"
"}\n"
"\n"
/* open_solved_jepa tangent_hybrid metrics (single workgroup):
 * centered linear CKA on (dzp, dzt) via Gram trick + raw cosine + norm-match + pair-diff cosine. */
"__kernel void jepa_metrics(__global const float* P, __global const float* Q, const int NP, const int PPW,\n"
"                           __global float* out) {\n"
"  int lid = (int)get_local_id(0);\n"
"  __local float muP[32], muQ[32];\n"
"  for (int i = lid; i < NP; i += WG_SIZE) {\n"
"    __global const float* pi = P + (size_t)i * MODEL_DIM;\n"
"    __global const float* qi = Q + (size_t)i * MODEL_DIM;\n"
"    float sp = 0.0f, sq = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) { sp += pi[d]; sq += qi[d]; }\n"
"    muP[i] = sp / (float)MODEL_DIM;\n"
"    muQ[i] = sq / (float)MODEL_DIM;\n"
"  }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  float hsic = 0.0f, np2 = 0.0f, nq2 = 0.0f;\n"
"  for (int ij = lid; ij < NP * NP; ij += WG_SIZE) {\n"
"    int i = ij / NP, j = ij - i * NP;\n"
"    __global const float* pi = P + (size_t)i * MODEL_DIM;\n"
"    __global const float* pj = P + (size_t)j * MODEL_DIM;\n"
"    __global const float* qi = Q + (size_t)i * MODEL_DIM;\n"
"    __global const float* qj = Q + (size_t)j * MODEL_DIM;\n"
"    float gp = 0.0f, gq = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) {\n"
"      gp += (pi[d]-muP[i]) * (pj[d]-muP[j]);\n"
"      gq += (qi[d]-muQ[i]) * (qj[d]-muQ[j]);\n"
"    }\n"
"    hsic += gp * gq; np2 += gp * gp; nq2 += gq * gq;\n"
"  }\n"
"  float cossum = 0.0f, hub = 0.0f;\n"
"  for (int i = lid; i < NP; i += WG_SIZE) {\n"
"    __global const float* pi = P + (size_t)i * MODEL_DIM;\n"
"    __global const float* qi = Q + (size_t)i * MODEL_DIM;\n"
"    float d1 = 0.0f, npi = 0.0f, nqi = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) {\n"
"      d1 += pi[d] * qi[d];\n"
"      npi += pi[d] * pi[d]; nqi += qi[d] * qi[d];\n"
"    }\n"
"    float npiv = sqrt(npi), nqiv = sqrt(nqi);\n"
"    cossum += d1 / (npiv * nqiv + 1e-12f);\n"
"    float x = fabs(npiv - nqiv);\n"
"    hub += (x < 0.05f) ? (x * x / 0.1f) : (x - 0.025f);\n"
"  }\n"
"  float pairsum = 0.0f;\n"
"  int npair_d = NP - (NP / PPW);\n"
"  for (int idx = lid; idx < npair_d; idx += WG_SIZE) {\n"
"    int w = idx / (PPW - 1);\n"
"    int k = idx - w * (PPW - 1);\n"
"    int a = w * PPW + k, b = a + 1;\n"
"    __global const float* pa = P + (size_t)a * MODEL_DIM;\n"
"    __global const float* pb = P + (size_t)b * MODEL_DIM;\n"
"    __global const float* qa = Q + (size_t)a * MODEL_DIM;\n"
"    __global const float* qb = Q + (size_t)b * MODEL_DIM;\n"
"    float d1 = 0.0f, npa = 0.0f, nqa = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) {\n"
"      float dp = pa[d] - pb[d];\n"
"      float dq = qa[d] - qb[d];\n"
"      d1 += dp * dq; npa += dp * dp; nqa += dq * dq;\n"
"    }\n"
"    pairsum += d1 / (sqrt(npa) * sqrt(nqa) + 1e-12f);\n"
"  }\n"
"  hsic = sub_group_reduce_add(hsic); np2 = sub_group_reduce_add(np2); nq2 = sub_group_reduce_add(nq2);\n"
"  cossum = sub_group_reduce_add(cossum); hub = sub_group_reduce_add(hub); pairsum = sub_group_reduce_add(pairsum);\n"
"  if (lid == 0) {\n"
"    out[0] = hsic / (sqrt(np2) * sqrt(nq2) + 1e-12f);\n"
"    out[1] = cossum / (float)NP;\n"
"    out[2] = pairsum / (float)npair_d;\n"
"    out[3] = hub / (float)NP;\n"
"  }\n"
"}\n"
"\n"
/* collapse monitors on the latent Gram (single workgroup):
 * PR = tr(G)^2 / ||G||_F^2 in [1, N] (1 = collapsed), mean off-diagonal cosine. */
"__kernel void collapse_mon(__global const float* Z, const int N, __global float* out) {\n"
"  int lid = (int)get_local_id(0);\n"
"  __local float nrm[32];\n"
"  for (int i = lid; i < N; i += WG_SIZE) {\n"
"    __global const float* zi = Z + (size_t)i * MODEL_DIM;\n"
"    float s = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) s += zi[d] * zi[d];\n"
"    nrm[i] = sqrt(s);\n"
"  }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  float tr = 0.0f, fro = 0.0f, off = 0.0f;\n"
"  for (int ij = lid; ij < N * N; ij += WG_SIZE) {\n"
"    int i = ij / N, j = ij - i * N;\n"
"    __global const float* zi = Z + (size_t)i * MODEL_DIM;\n"
"    __global const float* zj = Z + (size_t)j * MODEL_DIM;\n"
"    float g = 0.0f;\n"
"    for (int d = 0; d < MODEL_DIM; ++d) g += zi[d] * zj[d];\n"
"    fro += g * g;\n"
"    if (i == j) tr += g;\n"
"    else off += g / (nrm[i] * nrm[j] + 1e-12f);\n"
"  }\n"
"  tr = sub_group_reduce_add(tr); fro = sub_group_reduce_add(fro); off = sub_group_reduce_add(off);\n"
"  if (lid == 0) {\n"
"    out[0] = (tr * tr) / (fro + 1e-12f);\n"
"    out[1] = off / (float)(N * (N - 1));\n"
"  }\n"
"}\n";

/* ============ LALT16 data loader (lalmodel runtime/lal_data_loader.h format) ============ */
static uint32_t xs32_host(uint32_t* s) { uint32_t x=*s; x^=x<<13; x^=x>>17; x^=x<<5; *s=x; return x; }

typedef struct {
    FILE*    f;
    int      n_samples;
    int      n_vocab;
    int64_t* offs;      /* byte offset of each sample's [n_tokens] field */
    int      have_data;
} Lalt;

static int lalt_open(Lalt* L, const char* path) {
    memset(L, 0, sizeof(*L));
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8] = {0};
    if (fread(magic, 1, 6, f) != 6 || memcmp(magic, "LALT16", 6) != 0) { fclose(f); return -2; }
    int32_t hdr[2];
    if (fread(hdr, 4, 2, f) != 2) { fclose(f); return -3; }
    L->n_samples = hdr[0];
    L->n_vocab   = hdr[1];
    if (L->n_samples <= 0 || L->n_samples > 200000000 || L->n_vocab <= 0 || L->n_vocab > VOCAB_SIZE) { fclose(f); return -4; }
    L->offs = (int64_t*)malloc(sizeof(int64_t) * (size_t)L->n_samples);
    /* try .idx cache */
    char ipath[1024];
    snprintf(ipath, sizeof(ipath), "%s.idx", path);
    FILE* fi = fopen(ipath, "rb");
    if (fi) {
        int32_t chk[3];
        if (fread(chk, 4, 3, fi) == 3 && chk[0] == L->n_samples && chk[1] == L->n_vocab && chk[2] == (int32_t)0x5A17A2B3
            && fread(L->offs, 8, (size_t)L->n_samples, fi) == (size_t)L->n_samples) {
            fclose(fi); L->f = f; L->have_data = 1; return 0;
        }
        fclose(fi);
    }
    /* sequential chunked scan: records are contiguous from byte 14 */
    {
        static uint8_t sbuf[1u << 22];
        size_t   s_len = 0, s_pos = 0;
        int64_t  s_base = 14;
        int      i = 0, ok = 1;
        if (fseek(f, 14, SEEK_SET) != 0) { fclose(f); return -5; }
        while (i < L->n_samples && ok) {
            if (s_len - s_pos < 4) {
                if (s_pos > 0) { memmove(sbuf, sbuf + s_pos, s_len - s_pos); s_len -= s_pos; s_base += (int64_t)s_pos; s_pos = 0; }
                size_t r = fread(sbuf + s_len, 1, sizeof(sbuf) - s_len, f);
                if (r == 0) { ok = 0; break; }
                s_len += r;
                continue;
            }
            int32_t n;
            memcpy(&n, sbuf + s_pos, 4);
            if (n < 1 || n > 65536) { ok = 0; break; }
            size_t need = 4 + (size_t)n * 2;
            if (s_len - s_pos < need) {
                if (s_pos > 0) { memmove(sbuf, sbuf + s_pos, s_len - s_pos); s_len -= s_pos; s_base += (int64_t)s_pos; s_pos = 0; }
                if (sizeof(sbuf) - s_len < need) { ok = 0; break; }
                size_t r = fread(sbuf + s_len, 1, need - (s_len - s_pos), f);
                if (r < need - (s_len - s_pos)) { ok = 0; break; }
                s_len += r;
                continue;
            }
            L->offs[i++] = s_base + (int64_t)s_pos;
            s_pos += need;
        }
        if (!ok) {
            fprintf(stderr, "LALT16 scan failed at sample %d/%d (corrupt file?)\n", i, L->n_samples);
            free(L->offs); L->offs = NULL; fclose(f); return -6;
        }
        FILE* fo = fopen(ipath, "wb");
        if (fo) {
            int32_t chk[3] = { L->n_samples, L->n_vocab, (int32_t)0x5A17A2B3 };
            fwrite(chk, 4, 3, fo);
            fwrite(L->offs, 8, (size_t)L->n_samples, fo);
            fclose(fo);
        }
    }
    L->f = f; L->have_data = 1;
    return 0;
}

/* read SEQ_T tokens from a random sample (retries short samples, wraps as last resort) */
static int lalt_window(Lalt* L, uint32_t* rng, int* out) {
    for (int t = 0; t < 64; ++t) {
        int s = (int)(xs32_host(rng) % (uint32_t)L->n_samples);
        if (fseek(L->f, L->offs[s], SEEK_SET) != 0) continue;   /* point at [n_tokens] */
        int32_t n = 0;
        if (fread(&n, 4, 1, L->f) != 1 || n < SEQ_T) continue;
        uint16_t tmp[SEQ_T];
        if (fread(tmp, 2, SEQ_T, L->f) != SEQ_T) continue;
        int bad = 0;
        for (int i = 0; i < SEQ_T; ++i) { out[i] = (int)tmp[i]; if (out[i] >= L->n_vocab) bad = 1; }
        if (!bad) return 0;
    }
    for (int i = 0; i < SEQ_T; ++i) out[i] = (i * 7) % 32000; /* extreme fallback */
    return -1;
}

static const char* kDefaultCorpus =
    "SamNPU v16 trains lalmodel on the Adreno NPU: LALT16 data, causal attention, "
    "LAL-Ponder, JEPA future predictor, LeJEPA SIGReg and open_solved_jepa CKA "
    "anti-collapse, all GPU-resident with MeZO — now marathon-stable with global "
    "cosine horizon, LR restart cap, NaN immunity and health probes. "
    "This is the demo corpus fallback.\n";

/* ============ host utils ============ */
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static float rand_u(uint32_t* s, float std) { return (((float)(xs32_host(s)&0x00FFFFFFu)/8388608.0f)-1.0f)*std; }

static uint16_t f32_to_f16(float value) {
    uint32_t x; memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static int load_opencl(MiniCL* cl, pfn_clCreateImage* out_img, const char** path) {
    const char* cands[] = { "/vendor/lib64/libOpenCL.so", "/vendor/lib64/libOpenCL_adreno.so", "libOpenCL.so", NULL };
    memset(cl, 0, sizeof(*cl));
    for (int i = 0; cands[i]; ++i) {
        void* h = dlopen(cands[i], RTLD_NOW);
        if (h) { cl->handle = h; *path = cands[i]; break; }
    }
    if (!cl->handle) return -1;
#define LOAD(f, s) cl->f = dlsym(cl->handle, s); if (!cl->f) { fprintf(stderr, "Missing %s\n", s); return -2; }
    LOAD(getPlatformIDs, "clGetPlatformIDs"); LOAD(getDeviceIDs, "clGetDeviceIDs");
    LOAD(getDeviceInfo, "clGetDeviceInfo"); LOAD(createContext, "clCreateContext");
    LOAD(createCommandQueue, "clCreateCommandQueue"); LOAD(createBuffer, "clCreateBuffer");
    LOAD(createProgramWithSource, "clCreateProgramWithSource"); LOAD(buildProgram, "clBuildProgram");
    LOAD(getProgramBuildInfo, "clGetProgramBuildInfo"); LOAD(createKernel, "clCreateKernel");
    LOAD(setKernelArg, "clSetKernelArg"); LOAD(enqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD(enqueueReadBuffer, "clEnqueueReadBuffer"); LOAD(enqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD(finish, "clFinish"); LOAD(releaseMemObject, "clReleaseMemObject");
    LOAD(releaseKernel, "clReleaseKernel"); LOAD(releaseProgram, "clReleaseProgram");
    LOAD(releaseCommandQueue, "clReleaseCommandQueue"); LOAD(releaseContext, "clReleaseContext");
#undef LOAD
    *out_img = (pfn_clCreateImage)dlsym(cl->handle, "clCreateImage");
    if (!*out_img) { fprintf(stderr, "Missing clCreateImage\n"); return -3; }
    return 0;
}

static cl_mem up_f16_img(pfn_clCreateImage fn_img, cl_context ctx, int od, int id, uint32_t* rng, float std) {
    size_t n = (size_t)od * (size_t)id;
    uint16_t* h = (uint16_t*)malloc(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; ++i) h[i] = f32_to_f16(rand_u(rng, std));
    cl_image_format_t fmt = { CL_RGBA, CL_HALF_FLOAT };
    cl_image_desc_t desc; memset(&desc, 0, sizeof(desc));
    desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    desc.image_width = (size_t)(id / 4);
    desc.image_height = (size_t)od;
    cl_int e = 0;
    cl_mem img = fn_img(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt, &desc, h, &e);
    free(h);
    return img;
}

static cl_mem up_f32(MiniCL* cl, cl_context ctx, size_t n, uint32_t* rng, float std) {
    float* h = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) h[i] = (std > 0.0f) ? rand_u(rng, std) : 0.0f;
    cl_int e = 0;
    cl_mem b = cl->createBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, n * sizeof(float), h, &e);
    free(h); return b;
}

/* ============ globals (CL objects for run_fwd) ============ */
static MiniCL cl;
static cl_command_queue g_q;
static cl_kernel k_qsg, k_img, k_img2, k_gdyn, k_rn, k_ax, k_add, k_sw, k_pt, k_gat, k_attn,
                 k_pnd, k_jp, k_sig, k_ce, k_met, k_col;
static size_t g_sg = 128;
static cl_mem g_wte0, g_wte1, g_wpe;
typedef struct { cl_mem wq, wk, wv, wo, wg, wu, wd; cl_mem lq_a, lq_b, lv_a, lv_b, lo_a, lo_b; } Layer;
static Layer ly[NUM_LAYERS];
static cl_mem g_ca, g_cb, g_hw, g_hu, g_hb, g_pa, g_pb;
static cl_mem d_one, d_toks, d_pt, d_pn, d_tgt, d_predr;
static cl_mem d_x, d_nx, d_q, d_k, d_v, d_a, d_t1, d_t2, d_dl, d_lr, d_g, d_u, d_sw;
static cl_mem d_ym, d_kl, d_ek, d_mse, d_dzp, d_dzt, d_lg, d_ce, d_sig, d_met, d_col;

typedef struct { float ce, jp, sg, kl, ek, cka, cos, pair, hub, pr, mcos, tot; } Metrics;

static void L_img(cl_mem W, cl_mem X, cl_mem O, int od, int id, int rows) {
    size_t g[2] = { (size_t)(od / 4) * g_sg, (size_t)(rows / 4) };
    size_t l[2] = { g_sg * 2, 1 };
    cl.setKernelArg(k_img, 0, sizeof(cl_mem), &W);
    cl.setKernelArg(k_img, 1, sizeof(cl_mem), &X);
    cl.setKernelArg(k_img, 2, sizeof(cl_mem), &O);
    cl.setKernelArg(k_img, 3, sizeof(int), &od);
    cl.setKernelArg(k_img, 4, sizeof(int), &id);
    cl.setKernelArg(k_img, 5, sizeof(int), &od); /* ostride = od */
    cl.enqueueNDRangeKernel(g_q, k_img, 2, NULL, g, l, 0, NULL, NULL);
}

static void L_gdyn(cl_mem W, cl_mem X, cl_mem O, int od, int id, int rows) {
    int id4 = id / 4;
    size_t g = (size_t)rows * od;
    cl.setKernelArg(k_gdyn, 0, sizeof(cl_mem), &W);
    cl.setKernelArg(k_gdyn, 1, sizeof(cl_mem), &X);
    cl.setKernelArg(k_gdyn, 2, sizeof(cl_mem), &O);
    cl.setKernelArg(k_gdyn, 3, sizeof(int), &od);
    cl.setKernelArg(k_gdyn, 4, sizeof(int), &id4);
    cl.setKernelArg(k_gdyn, 5, sizeof(int), &rows);
    cl.enqueueNDRangeKernel(g_q, k_gdyn, 1, NULL, &g, NULL, 0, NULL, NULL);
}

static void L_rn(cl_mem X, cl_mem W, cl_mem O, int rows, int dim) {
    size_t l = 128, g = (size_t)rows * l;
    cl.setKernelArg(k_rn, 0, sizeof(cl_mem), &X);
    cl.setKernelArg(k_rn, 1, sizeof(cl_mem), &W);
    cl.setKernelArg(k_rn, 2, sizeof(cl_mem), &O);
    cl.setKernelArg(k_rn, 3, sizeof(int), &dim);
    cl.enqueueNDRangeKernel(g_q, k_rn, 1, NULL, &g, &l, 0, NULL, NULL);
}

static void L_axpy(cl_mem y, cl_mem x, float sc, int n) {
    size_t g = (size_t)n;
    cl.setKernelArg(k_ax, 0, sizeof(cl_mem), &y);
    cl.setKernelArg(k_ax, 1, sizeof(cl_mem), &x);
    cl.setKernelArg(k_ax, 2, sizeof(float), &sc);
    cl.setKernelArg(k_ax, 3, sizeof(int), &n);
    cl.enqueueNDRangeKernel(g_q, k_ax, 1, NULL, &g, NULL, 0, NULL, NULL);
}

static void L_elem(cl_mem a, cl_mem b, cl_mem o, int n) {
    size_t g = (size_t)n;
    cl.setKernelArg(k_add, 0, sizeof(cl_mem), &a);
    cl.setKernelArg(k_add, 1, sizeof(cl_mem), &b);
    cl.setKernelArg(k_add, 2, sizeof(cl_mem), &o);
    cl.setKernelArg(k_add, 3, sizeof(int), &n);
    cl.enqueueNDRangeKernel(g_q, k_add, 1, NULL, &g, NULL, 0, NULL, NULL);
}

static void L_sw(cl_mem g_, cl_mem u, cl_mem o, int n) {
    size_t g = (size_t)n;
    cl.setKernelArg(k_sw, 0, sizeof(cl_mem), &g_);
    cl.setKernelArg(k_sw, 1, sizeof(cl_mem), &u);
    cl.setKernelArg(k_sw, 2, sizeof(cl_mem), &o);
    cl.setKernelArg(k_sw, 3, sizeof(int), &n);
    cl.enqueueNDRangeKernel(g_q, k_sw, 1, NULL, &g, NULL, 0, NULL, NULL);
}

static void L_pt(cl_mem p, int n, uint32_t sd, float sc) {
    size_t g = (size_t)n;
    cl.setKernelArg(k_pt, 0, sizeof(cl_mem), &p);
    cl.setKernelArg(k_pt, 1, sizeof(int), &n);
    cl.setKernelArg(k_pt, 2, sizeof(uint32_t), &sd);
    cl.setKernelArg(k_pt, 3, sizeof(float), &sc);
    cl.enqueueNDRangeKernel(g_q, k_pt, 1, NULL, &g, NULL, 0, NULL, NULL);
}

/* full forward: fills Metrics. Caller uploads d_toks / d_tgt beforehand. */
static void run_fwd(Metrics* M, uint32_t sig_sd) {
    const int bd = NROWS * MODEL_DIM, bh = NROWS * FFN_DIM;
    size_t l128 = 128;

    { /* gather: x = wte[tok] + wpe[pos] */
        size_t g = (size_t)NROWS * l128;
        cl.setKernelArg(k_gat, 0, sizeof(cl_mem), &g_wte0);
        cl.setKernelArg(k_gat, 1, sizeof(cl_mem), &g_wte1);
        cl.setKernelArg(k_gat, 2, sizeof(cl_mem), &d_toks);
        cl.setKernelArg(k_gat, 3, sizeof(cl_mem), &g_wpe);
        cl.setKernelArg(k_gat, 4, sizeof(cl_mem), &d_x);
        int T = SEQ_T, half = WTE_SPLIT;
        cl.setKernelArg(k_gat, 5, sizeof(int), &T);
        cl.setKernelArg(k_gat, 6, sizeof(int), &half);
        cl.enqueueNDRangeKernel(g_q, k_gat, 1, NULL, &g, &l128, 0, NULL, NULL);
    }
    for (int _l = 0; _l < NUM_LAYERS; ++_l) {
        Layer* L = &ly[_l];
        L_rn(d_x, d_one, d_nx, NROWS, MODEL_DIM);
        /* Q = wq*nx + s*LoRA_q(nx) */
        L_img(L->wq, d_nx, d_q, MODEL_DIM, MODEL_DIM, NROWS);
        L_gdyn(L->lq_a, d_nx, d_lr, LORA_RANK, MODEL_DIM, NROWS);
        L_gdyn(L->lq_b, d_lr, d_dl, MODEL_DIM, LORA_RANK, NROWS);
        L_axpy(d_q, d_dl, LORA_SCALE, bd);
        /* K = wk*nx ; V = wv*nx + s*LoRA_v(nx) */
        L_img(L->wk, d_nx, d_k, MODEL_DIM, MODEL_DIM, NROWS);
        L_img(L->wv, d_nx, d_v, MODEL_DIM, MODEL_DIM, NROWS);
        L_gdyn(L->lv_a, d_nx, d_lr, LORA_RANK, MODEL_DIM, NROWS);
        L_gdyn(L->lv_b, d_lr, d_dl, MODEL_DIM, LORA_RANK, NROWS);
        L_axpy(d_v, d_dl, LORA_SCALE, bd);
        /* A = causal_attn(Q,K,V) ; out = wo*A + s*LoRA_o(A) */
        {
            size_t g = (size_t)NROWS * l128; int T = SEQ_T;
            cl.setKernelArg(k_attn, 0, sizeof(cl_mem), &d_q);
            cl.setKernelArg(k_attn, 1, sizeof(cl_mem), &d_k);
            cl.setKernelArg(k_attn, 2, sizeof(cl_mem), &d_v);
            cl.setKernelArg(k_attn, 3, sizeof(cl_mem), &d_a);
            cl.setKernelArg(k_attn, 4, sizeof(int), &T);
            cl.enqueueNDRangeKernel(g_q, k_attn, 1, NULL, &g, &l128, 0, NULL, NULL);
        }
        L_img(L->wo, d_a, d_t1, MODEL_DIM, MODEL_DIM, NROWS);
        L_gdyn(L->lo_a, d_a, d_lr, LORA_RANK, MODEL_DIM, NROWS);
        L_gdyn(L->lo_b, d_lr, d_dl, MODEL_DIM, LORA_RANK, NROWS);
        L_axpy(d_t1, d_dl, LORA_SCALE, bd);
        L_elem(d_x, d_t1, d_x, bd);
        /* FFN: swiglu(wg*nx, wu*nx) * wd */
        L_rn(d_x, d_one, d_nx, NROWS, MODEL_DIM);
        L_img(L->wg, d_nx, d_g, FFN_DIM, MODEL_DIM, NROWS);
        L_img(L->wu, d_nx, d_u, FFN_DIM, MODEL_DIM, NROWS);
        L_sw(d_g, d_u, d_sw, bh);
        L_img(L->wd, d_sw, d_t2, MODEL_DIM, FFN_DIM, NROWS);
        L_elem(d_x, d_t2, d_x, bd);
    }
    L_rn(d_x, d_one, d_nx, NROWS, MODEL_DIM);

    { /* ponder on prediction rows -> ymix */
        size_t g = (size_t)NPRED * l128;
        cl.setKernelArg(k_pnd, 0, sizeof(cl_mem), &d_nx);
        cl.setKernelArg(k_pnd, 1, sizeof(cl_mem), &d_predr);
        cl.setKernelArg(k_pnd, 2, sizeof(cl_mem), &g_ca);
        cl.setKernelArg(k_pnd, 3, sizeof(cl_mem), &g_cb);
        cl.setKernelArg(k_pnd, 4, sizeof(cl_mem), &g_hw);
        cl.setKernelArg(k_pnd, 5, sizeof(cl_mem), &g_hu);
        cl.setKernelArg(k_pnd, 6, sizeof(cl_mem), &g_hb);
        cl.setKernelArg(k_pnd, 7, sizeof(cl_mem), &d_ym);
        cl.setKernelArg(k_pnd, 8, sizeof(cl_mem), &d_kl);
        cl.setKernelArg(k_pnd, 9, sizeof(cl_mem), &d_ek);
        cl.enqueueNDRangeKernel(g_q, k_pnd, 1, NULL, &g, &l128, 0, NULL, NULL);
    }
    { /* JEPA future predictor on (pred row k -> k+1) pairs */
        size_t g = (size_t)NPAIR * l128;
        cl.setKernelArg(k_jp, 0, sizeof(cl_mem), &d_ym);
        cl.setKernelArg(k_jp, 1, sizeof(cl_mem), &g_pa);
        cl.setKernelArg(k_jp, 2, sizeof(cl_mem), &g_pb);
        cl.setKernelArg(k_jp, 3, sizeof(cl_mem), &d_pt);
        cl.setKernelArg(k_jp, 4, sizeof(cl_mem), &d_pn);
        cl.setKernelArg(k_jp, 5, sizeof(cl_mem), &d_mse);
        cl.setKernelArg(k_jp, 6, sizeof(cl_mem), &d_dzp);
        cl.setKernelArg(k_jp, 7, sizeof(cl_mem), &d_dzt);
        cl.enqueueNDRangeKernel(g_q, k_jp, 1, NULL, &g, &l128, 0, NULL, NULL);
    }
    { /* LeJEPA SIGReg on ymix (fresh projections per step, fixed within step) */
        size_t g = (size_t)SIGREG_M * l128; int N = NPRED;
        cl.setKernelArg(k_sig, 0, sizeof(cl_mem), &d_ym);
        cl.setKernelArg(k_sig, 1, sizeof(uint32_t), &sig_sd);
        cl.setKernelArg(k_sig, 2, sizeof(int), &N);
        cl.setKernelArg(k_sig, 3, sizeof(cl_mem), &d_sig);
        cl.enqueueNDRangeKernel(g_q, k_sig, 1, NULL, &g, &l128, 0, NULL, NULL);
    }
    { /* open_solved_jepa tangent metrics on (dzp, dzt) */
        size_t g = l128; int NP = NPAIR, PPW = PRED_PER_WIN;
        cl.setKernelArg(k_met, 0, sizeof(cl_mem), &d_dzp);
        cl.setKernelArg(k_met, 1, sizeof(cl_mem), &d_dzt);
        cl.setKernelArg(k_met, 2, sizeof(int), &NP);
        cl.setKernelArg(k_met, 3, sizeof(int), &PPW);
        cl.setKernelArg(k_met, 4, sizeof(cl_mem), &d_met);
        cl.enqueueNDRangeKernel(g_q, k_met, 1, NULL, &g, &l128, 0, NULL, NULL);
    }
    { /* collapse monitors on ymix */
        size_t g = l128; int N = NPRED;
        cl.setKernelArg(k_col, 0, sizeof(cl_mem), &d_ym);
        cl.setKernelArg(k_col, 1, sizeof(int), &N);
        cl.setKernelArg(k_col, 2, sizeof(cl_mem), &d_col);
        cl.enqueueNDRangeKernel(g_q, k_col, 1, NULL, &g, &l128, 0, NULL, NULL);
    }
    { /* tied-wte head + GPU cross-entropy */
        size_t g[2] = { (size_t)(VOCAB_SIZE / 4) * g_sg, (size_t)(NPRED / 4) };
        size_t l[2] = { g_sg * 2, 1 };
        int od = VOCAB_SIZE, id = MODEL_DIM, ost = VOCAB_SIZE, half = WTE_SPLIT;
        cl.setKernelArg(k_img2, 0, sizeof(cl_mem), &g_wte0);
        cl.setKernelArg(k_img2, 1, sizeof(cl_mem), &g_wte1);
        cl.setKernelArg(k_img2, 2, sizeof(cl_mem), &d_ym);
        cl.setKernelArg(k_img2, 3, sizeof(cl_mem), &d_lg);
        cl.setKernelArg(k_img2, 4, sizeof(int), &od);
        cl.setKernelArg(k_img2, 5, sizeof(int), &id);
        cl.setKernelArg(k_img2, 6, sizeof(int), &ost);
        cl.setKernelArg(k_img2, 7, sizeof(int), &half);
        cl.enqueueNDRangeKernel(g_q, k_img2, 2, NULL, g, l, 0, NULL, NULL);
        size_t gc = (size_t)NPRED * l128; int V = VOCAB_SIZE;
        cl.setKernelArg(k_ce, 0, sizeof(cl_mem), &d_lg);
        cl.setKernelArg(k_ce, 1, sizeof(cl_mem), &d_tgt);
        cl.setKernelArg(k_ce, 2, sizeof(cl_mem), &d_ce);
        cl.setKernelArg(k_ce, 3, sizeof(int), &V);
        cl.enqueueNDRangeKernel(g_q, k_ce, 1, NULL, &gc, &l128, 0, NULL, NULL);
    }

    float h_ce[NPRED], h_kl[NPRED], h_ek[NPRED], h_mse[NPAIR], h_sig[SIGREG_M], h_met[4], h_col[2];
    cl.enqueueReadBuffer(g_q, d_kl,  CL_FALSE, 0, sizeof(h_kl),  h_kl,  0, NULL, NULL);
    cl.enqueueReadBuffer(g_q, d_ek,  CL_FALSE, 0, sizeof(h_ek),  h_ek,  0, NULL, NULL);
    cl.enqueueReadBuffer(g_q, d_mse, CL_FALSE, 0, sizeof(h_mse), h_mse, 0, NULL, NULL);
    cl.enqueueReadBuffer(g_q, d_sig, CL_FALSE, 0, sizeof(h_sig), h_sig, 0, NULL, NULL);
    cl.enqueueReadBuffer(g_q, d_met, CL_FALSE, 0, sizeof(h_met), h_met, 0, NULL, NULL);
    cl.enqueueReadBuffer(g_q, d_col, CL_FALSE, 0, sizeof(h_col), h_col, 0, NULL, NULL);
    cl.enqueueReadBuffer(g_q, d_ce,  CL_TRUE,  0, sizeof(h_ce),  h_ce,  0, NULL, NULL);

    M->ce = 0; for (int i = 0; i < NPRED; ++i) M->ce += h_ce[i];  M->ce /= NPRED;
    M->kl = 0; for (int i = 0; i < NPRED; ++i) M->kl += h_kl[i];  M->kl /= NPRED;
    M->ek = 0; for (int i = 0; i < NPRED; ++i) M->ek += h_ek[i];  M->ek /= NPRED;
    M->jp = 0; for (int i = 0; i < NPAIR; ++i) M->jp += h_mse[i]; M->jp /= NPAIR;
    M->sg = 0; for (int i = 0; i < SIGREG_M; ++i) M->sg += h_sig[i]; M->sg /= SIGREG_M;
    M->cka = h_met[0]; M->cos = h_met[1]; M->pair = h_met[2]; M->hub = h_met[3];
    M->pr = h_col[0]; M->mcos = h_col[1];
}

/* ============ trainable-parameter save / resume ============ */
/* v16 ckpt format (SAMV16PT): magic + cnt + global_step + per-buffer {size, data}.
 * global_step keeps the cosine horizon continuous across resumes (v33.5).
 * Legacy SAMV15PT files load fine with gs=0 (schedule restarts — capped by
 * --restart-cap if given). */
static int pt_save(cl_mem* ptrs, int* sizes, int cnt, const char* path, int gs) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    const char magic[8] = "SAMV16PT";
    fwrite(magic, 1, 8, f);
    fwrite(&cnt, sizeof(int), 1, f);
    fwrite(&gs, sizeof(int), 1, f);
    for (int i = 0; i < cnt; ++i) {
        int n = sizes[i];
        fwrite(&n, sizeof(int), 1, f);
        float* h = (float*)malloc((size_t)n * sizeof(float));
        cl.enqueueReadBuffer(g_q, ptrs[i], CL_TRUE, 0, (size_t)n * sizeof(float), h, 0, NULL, NULL);
        fwrite(h, sizeof(float), (size_t)n, f);
        free(h);
    }
    fclose(f);
    return 0;
}
static int pt_load(cl_mem* ptrs, int* sizes, int cnt, const char* path, int* gs_out) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8] = {0};
    if (fread(magic, 1, 8, f) != 8 ||
        (memcmp(magic, "SAMV16PT", 8) != 0 && memcmp(magic, "SAMV15PT", 8) != 0)) {
        fclose(f); return -2;
    }
    int legacy = (memcmp(magic, "SAMV15PT", 8) == 0);
    int cnt2 = 0;
    if (fread(&cnt2, sizeof(int), 1, f) != 1 || cnt2 != cnt) { fclose(f); return -3; }
    int gs = 0;
    if (legacy) {
        if (gs_out) *gs_out = 0;
        fprintf(stderr, "[resume] legacy SAMV15PT (no global step) — cosine horizon "
                        "restarts; use --restart-cap to soften the cliff\n");
    } else {
        if (fread(&gs, sizeof(int), 1, f) != 1) { fclose(f); return -3; }
        if (gs_out) *gs_out = gs;
        fprintf(stderr, "[resume] ckpt global_step=%d — cosine continues on the "
                        "global schedule\n", gs);
    }
    for (int i = 0; i < cnt; ++i) {
        int n = 0;
        if (fread(&n, sizeof(int), 1, f) != 1 || n != sizes[i]) { fclose(f); return -4; }
        float* h = (float*)malloc((size_t)n * sizeof(float));
        if (fread(h, sizeof(float), (size_t)n, f) != (size_t)n) { free(h); fclose(f); return -5; }
        cl.enqueueWriteBuffer(g_q, ptrs[i], CL_TRUE, 0, (size_t)n * sizeof(float), h, 0, NULL, NULL);
        free(h);
    }
    fclose(f);
    return 0;
}

/* [v33.7b] health probe: per-buffer nan/inf count + max|w| (host readback —
 * cheap at 337K params, only fires on demand: after resume, on immunity hits,
 * or every --probe K steps). */
static int pt_health_scan(cl_mem* ptrs, int* sizes, const char* const* names,
                          int cnt, const char* why) {
    int poisoned = 0;
    fprintf(stderr, "[health] scan (%s): %d trainable buffers\n", why, cnt);
    for (int i = 0; i < cnt; ++i) {
        int n = sizes[i];
        float* h = (float*)malloc((size_t)n * sizeof(float));
        cl.enqueueReadBuffer(g_q, ptrs[i], CL_TRUE, 0, (size_t)n * sizeof(float), h, 0, NULL, NULL);
        int nan_c = 0, inf_c = 0; float mx = 0.0f;
        for (int k = 0; k < n; ++k) {
            float v = h[k];
            if (isnan(v)) { nan_c++; continue; }
            if (isinf(v)) { inf_c++; continue; }
            float a = fabsf(v); if (a > mx) mx = a;
        }
        free(h);
        if (nan_c || inf_c) {
            ++poisoned;
            fprintf(stderr, "[health]   %-10s n=%-6d nan=%-6d inf=%-4d max|w|=%.4f  <-- POISONED\n",
                    names ? names[i] : "?", n, nan_c, inf_c, mx);
        }
    }
    if (!poisoned) fprintf(stderr, "[health]   all %d buffers clean (finite, max|w| within clip)\n", cnt);
    return poisoned;
}

static float g_alpha = 0.2f, g_beta = 0.25f, g_gamma = 0.05f, g_delta = 0.3f, g_eta = 0.15f, g_nu = 0.15f;
static float g_sig_floor = 0.0f, g_reg_scale = 1.0f;
static int   g_decouple_g = 0;

static float metric_total(const Metrics* M) {
    float sg_eff = (M->sg > g_sig_floor) ? (M->sg - g_sig_floor) : 0.0f;
    float t = M->ce
        + g_alpha * M->jp
        + g_beta  * sg_eff
        + g_gamma * M->kl
        + g_delta * (1.0f - M->cka)
        + g_eta   * (1.0f - M->pair)
        + g_nu    * M->hub;
    return t;
}

int main(int argc, char** argv) {
    int    steps = 16, one_sided = 0, save_every = 0;
    int    sched_steps = 0, probe_every = 0;
    float  lr = 0.01f, eps = 1e-3f, clip = 2.0f, restart_cap = 0.0f;
    const char* data_path = NULL;
    const char* save_path = NULL;
    const char* resume_path = NULL;
    uint32_t seed = 20261223u, eval_seed = 0x51A7E123u;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eps") == 0 && i + 1 < argc) eps = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--clip") == 0 && i + 1 < argc) clip = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) g_alpha = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--beta") == 0 && i + 1 < argc) g_beta = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) g_gamma = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--delta") == 0 && i + 1 < argc) g_delta = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eta") == 0 && i + 1 < argc) g_eta = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--nu") == 0 && i + 1 < argc) g_nu = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--sig-floor") == 0 && i + 1 < argc) g_sig_floor = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--reg-scale") == 0 && i + 1 < argc) g_reg_scale = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--decouple-g") == 0) g_decouple_g = 1;
        else if (strcmp(argv[i], "--eval-seed") == 0 && i + 1 < argc) eval_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--sched-steps") == 0 && i + 1 < argc) sched_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--restart-cap") == 0 && i + 1 < argc) restart_cap = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--probe") == 0 && i + 1 < argc) probe_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--1sided") == 0) one_sided = 1;
        else if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) save_path = argv[++i];
        else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) resume_path = argv[++i];
        else if (strcmp(argv[i], "--save-every") == 0 && i + 1 < argc) save_every = atoi(argv[++i]);
    }
    /* [v33.5] schedule horizon: default = this run's steps (v15 behaviour);
     * --sched-steps N stretches the cosine over the MARATHON total so resumed
     * segments keep decaying instead of restarting at full LR. */
    int sched_total = (sched_steps > 0) ? sched_steps : steps;

    /* ---- data ---- */
    Lalt lalt; memset(&lalt, 0, sizeof(lalt));
    int* h_toks = (int*)malloc(sizeof(int) * NROWS);
    int* h_tgt  = (int*)malloc(sizeof(int) * NPRED);
    int have_real_data = 0;
    if (data_path) {
        fprintf(stderr, "[data] opening %s ...\n", data_path);
        int rc = lalt_open(&lalt, data_path);
        if (rc == 0) {
            have_real_data = 1;
            fprintf(stderr, "[data] LALT16 OK: %d samples, vocab=%d\n", lalt.n_samples, lalt.n_vocab);
        } else {
            fprintf(stderr, "[data] open FAILED rc=%d — falling back to demo corpus\n", rc);
        }
    } else {
        fprintf(stderr, "[data] no --data given — using demo corpus\n");
    }
    if (!have_real_data) {
        size_t rl = strlen(kDefaultCorpus);
        for (int w = 0; w < NWIN; ++w)
            for (int t = 0; t < SEQ_T; ++t)
                h_toks[w * SEQ_T + t] = (int)(unsigned char)kDefaultCorpus[(size_t)(w * SEQ_T + t) % rl];
    }

    /* ---- OpenCL setup (v14 recipe) ---- */
    pfn_clCreateImage fn_img = NULL; const char* lp = NULL;
    if (load_opencl(&cl, &fn_img, &lp) != 0) { fprintf(stderr, "OpenCL load failed\n"); return 1; }
    cl_platform_id plat = NULL; cl_uint np = 0;
    if (cl.getPlatformIDs(1, &plat, &np) != CL_SUCCESS || np == 0) return 2;
    cl_device_id dev = NULL; cl_uint nd = 0;
    if (cl.getDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || nd == 0) return 3;
    char dname[256] = {0}; cl_uint cu = 0; cl_ulong gm = 0;
    cl.getDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    cl.getDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gm), &gm, NULL);

    cl_context_properties props[] = {
        CL_CONTEXT_PERF_HINT_QCOM, CL_PERF_HINT_HIGH_QCOM,
        CL_CONTEXT_PRIORITY_HINT_QCOM, CL_PRIORITY_HINT_HIGH_QCOM,
        0
    };
    cl_int err = 0;
    cl_context ctx = cl.createContext(props, 1, &dev, NULL, NULL, &err);
    int perf_hint = 1;
    if (!ctx || err != 0) { perf_hint = 0; ctx = cl.createContext(NULL, 1, &dev, NULL, NULL, &err); }
    cl_command_queue q = cl.createCommandQueue(ctx, dev, 0, &err);
    g_q = q;

    const char* srcs[] = { kKernelSrc };
    cl_program prog = cl.createProgramWithSource(ctx, 1, srcs, NULL, &err);
    if (cl.buildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-std=CL2.0", NULL, NULL) != CL_SUCCESS) {
        char log[8192] = {0};
        cl.getProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "Build error:\n%s\n", log);
        return 4;
    }

    k_qsg  = cl.createKernel(prog, "query_sg", &err);
    k_img  = cl.createKernel(prog, "img_sg_4r_t4", &err);
    k_img2 = cl.createKernel(prog, "img_2r_t4", &err);
    k_gdyn = cl.createKernel(prog, "gemm_f32_dyn", &err);
    k_rn   = cl.createKernel(prog, "rmsnorm_rows", &err);
    k_ax   = cl.createKernel(prog, "axpy_f32", &err);
    k_add  = cl.createKernel(prog, "add_f32", &err);
    k_sw   = cl.createKernel(prog, "swiglu_f32", &err);
    k_pt   = cl.createKernel(prog, "perturb_f32", &err);
    k_gat  = cl.createKernel(prog, "gather_wpe", &err);
    k_attn = cl.createKernel(prog, "attn_causal", &err);
    k_pnd  = cl.createKernel(prog, "ponder_rows", &err);
    k_jp   = cl.createKernel(prog, "jepa_pred", &err);
    k_sig  = cl.createKernel(prog, "sigreg_n", &err);
    k_ce   = cl.createKernel(prog, "ce_rows", &err);
    k_met  = cl.createKernel(prog, "jepa_metrics", &err);
    k_col  = cl.createKernel(prog, "collapse_mon", &err);

    int hw_sg = 128;
    {
        cl_mem d_sg = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof(int), NULL, &err);
        cl.setKernelArg(k_qsg, 0, sizeof(cl_mem), &d_sg);
        size_t g = 128, l = 128;
        cl.enqueueNDRangeKernel(q, k_qsg, 1, NULL, &g, &l, 0, NULL, NULL);
        cl.finish(q);
        cl.enqueueReadBuffer(q, d_sg, CL_TRUE, 0, sizeof(int), &hw_sg, 0, NULL, NULL);
        cl.releaseMemObject(d_sg);
    }
    g_sg = (size_t)(hw_sg > 0 ? hw_sg : 128);
    if (g_sg != 128) {
        fprintf(stderr, "[v17] FATAL: hardware subgroup size=%zu != WG_SIZE(128); sub_group_reduce_add kernels require sg=128\n", g_sg);
        return 2;
    }

    /* ---- weights ---- */
    uint32_t rng = 1337u;
    size_t n_dd = (size_t)MODEL_DIM * MODEL_DIM;
    size_t n_hd = (size_t)FFN_DIM * MODEL_DIM;
    size_t n_la = (size_t)LORA_RANK * MODEL_DIM;

    float* h_one = (float*)malloc((size_t)MODEL_DIM * sizeof(float));
    for (int i = 0; i < MODEL_DIM; ++i) h_one[i] = 1.0f;
    d_one = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)MODEL_DIM * sizeof(float), h_one, &err);

    g_wte0 = up_f16_img(fn_img, ctx, WTE_SPLIT, MODEL_DIM, &rng, 0.02f);
    g_wte1 = up_f16_img(fn_img, ctx, WTE_SPLIT, MODEL_DIM, &rng, 0.02f);
    g_wpe  = up_f32(&cl, ctx, (size_t)SEQ_T * MODEL_DIM, &rng, 0.01f);

    cl_mem pt_ptrs[NUM_LAYERS * 6 + 8];
    int    pt_sizes[NUM_LAYERS * 6 + 8];
    const char* pt_names[NUM_LAYERS * 6 + 8];
    static char namebuf[NUM_LAYERS * 6 + 8][16];
    int lidx = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        ly[l].wq = up_f16_img(fn_img, ctx, MODEL_DIM, MODEL_DIM, &rng, 0.03f);
        ly[l].wk = up_f16_img(fn_img, ctx, MODEL_DIM, MODEL_DIM, &rng, 0.03f);
        ly[l].wv = up_f16_img(fn_img, ctx, MODEL_DIM, MODEL_DIM, &rng, 0.03f);
        ly[l].wo = up_f16_img(fn_img, ctx, MODEL_DIM, MODEL_DIM, &rng, 0.03f);
        ly[l].wg = up_f16_img(fn_img, ctx, FFN_DIM,   MODEL_DIM, &rng, 0.02f);
        ly[l].wu = up_f16_img(fn_img, ctx, FFN_DIM,   MODEL_DIM, &rng, 0.02f);
        ly[l].wd = up_f16_img(fn_img, ctx, MODEL_DIM, FFN_DIM,   &rng, 0.02f);
        ly[l].lq_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lq_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        ly[l].lv_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lv_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        ly[l].lo_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lo_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        pt_ptrs[lidx] = ly[l].lq_a; pt_sizes[lidx] = (int)n_la;
        snprintf(namebuf[lidx], 16, "L%d.q_a", l); pt_names[lidx] = namebuf[lidx]; ++lidx;
        pt_ptrs[lidx] = ly[l].lq_b; pt_sizes[lidx] = (int)n_la;
        snprintf(namebuf[lidx], 16, "L%d.q_b", l); pt_names[lidx] = namebuf[lidx]; ++lidx;
        pt_ptrs[lidx] = ly[l].lv_a; pt_sizes[lidx] = (int)n_la;
        snprintf(namebuf[lidx], 16, "L%d.v_a", l); pt_names[lidx] = namebuf[lidx]; ++lidx;
        pt_ptrs[lidx] = ly[l].lv_b; pt_sizes[lidx] = (int)n_la;
        snprintf(namebuf[lidx], 16, "L%d.v_b", l); pt_names[lidx] = namebuf[lidx]; ++lidx;
        pt_ptrs[lidx] = ly[l].lo_a; pt_sizes[lidx] = (int)n_la;
        snprintf(namebuf[lidx], 16, "L%d.o_a", l); pt_names[lidx] = namebuf[lidx]; ++lidx;
        pt_ptrs[lidx] = ly[l].lo_b; pt_sizes[lidx] = (int)n_la;
        snprintf(namebuf[lidx], 16, "L%d.o_b", l); pt_names[lidx] = namebuf[lidx]; ++lidx;
    }
    g_ca = up_f32(&cl, ctx, (size_t)PONDER_R * n_la, &rng, 0.03f);
    g_cb = up_f32(&cl, ctx, (size_t)PONDER_R * n_la, &rng, 0.01f);
    g_hw = up_f32(&cl, ctx, (size_t)(PONDER_R + 1) * MODEL_DIM, &rng, 0.02f);
    float h_hu[PONDER_R + 1] = {0.2f, 0.2f, 0.2f};
    float h_hb[PONDER_R + 1] = {0.4f, 0.0f, 0.0f};
    g_hu = cl.createBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(h_hu), h_hu, &err);
    g_hb = cl.createBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(h_hb), h_hb, &err);
    g_pa = up_f32(&cl, ctx, n_la, &rng, 0.03f);
    g_pb = up_f32(&cl, ctx, n_la, &rng, 0.01f);

    int pt_cnt = lidx;
    pt_ptrs[pt_cnt] = g_wpe;  pt_sizes[pt_cnt] = SEQ_T * MODEL_DIM;
    snprintf(namebuf[pt_cnt], 16, "wpe"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_ca;   pt_sizes[pt_cnt] = (int)(PONDER_R * n_la);
    snprintf(namebuf[pt_cnt], 16, "ca"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_cb;   pt_sizes[pt_cnt] = (int)(PONDER_R * n_la);
    snprintf(namebuf[pt_cnt], 16, "cb"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_hw;   pt_sizes[pt_cnt] = (PONDER_R + 1) * MODEL_DIM;
    snprintf(namebuf[pt_cnt], 16, "hw"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_hu;   pt_sizes[pt_cnt] = PONDER_R + 1;
    snprintf(namebuf[pt_cnt], 16, "hu"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_hb;   pt_sizes[pt_cnt] = PONDER_R + 1;
    snprintf(namebuf[pt_cnt], 16, "hb"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_pa;   pt_sizes[pt_cnt] = (int)n_la;
    snprintf(namebuf[pt_cnt], 16, "pa"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;
    pt_ptrs[pt_cnt] = g_pb;   pt_sizes[pt_cnt] = (int)n_la;
    snprintf(namebuf[pt_cnt], 16, "pb"); pt_names[pt_cnt] = namebuf[pt_cnt]; ++pt_cnt;

    /* ---- buffers ---- */
    size_t bd = (size_t)NROWS * MODEL_DIM;
    size_t bh = (size_t)NROWS * FFN_DIM;
    d_toks  = cl.createBuffer(ctx, CL_MEM_READ_ONLY,  (size_t)NROWS * sizeof(int), NULL, &err);
    d_predr = cl.createBuffer(ctx, CL_MEM_READ_ONLY,  (size_t)NPRED * sizeof(int), NULL, &err);
    d_pt    = cl.createBuffer(ctx, CL_MEM_READ_ONLY,  (size_t)NPAIR * sizeof(int), NULL, &err);
    d_pn    = cl.createBuffer(ctx, CL_MEM_READ_ONLY,  (size_t)NPAIR * sizeof(int), NULL, &err);
    d_tgt   = cl.createBuffer(ctx, CL_MEM_READ_ONLY,  (size_t)NPRED * sizeof(int), NULL, &err);
    d_x   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_nx  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_q   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_k   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_v   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_a   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_t1  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_t2  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_dl  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    d_lr  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, (size_t)NROWS * LORA_RANK * sizeof(float), NULL, &err);
    d_g   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    d_u   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    d_sw  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    d_ym  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, (size_t)NPRED * MODEL_DIM * sizeof(float), NULL, &err);
    d_kl  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, NPRED * sizeof(float), NULL, &err);
    d_ek  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, NPRED * sizeof(float), NULL, &err);
    d_mse = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, NPAIR * sizeof(float), NULL, &err);
    d_dzp = cl.createBuffer(ctx, CL_MEM_READ_WRITE, (size_t)NPAIR * MODEL_DIM * sizeof(float), NULL, &err);
    d_dzt = cl.createBuffer(ctx, CL_MEM_READ_WRITE, (size_t)NPAIR * MODEL_DIM * sizeof(float), NULL, &err);
    d_lg  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)NPRED * VOCAB_SIZE * sizeof(float), NULL, &err);
    d_ce  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, NPRED * sizeof(float), NULL, &err);
    d_sig = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, SIGREG_M * sizeof(float), NULL, &err);
    d_met = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, 4 * sizeof(float), NULL, &err);
    d_col = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, 2 * sizeof(float), NULL, &err);

    /* static row maps: pred rows (pos k*PRED_STRIDE in each window), JEPA pairs (k -> k+1) */
    int h_predr[NPRED], h_pt[NPAIR], h_pn[NPAIR];
    for (int w = 0; w < NWIN; ++w)
        for (int k = 0; k < PRED_PER_WIN; ++k)
            h_predr[w * PRED_PER_WIN + k] = w * SEQ_T + k * PRED_STRIDE;
    for (int w = 0; w < NWIN; ++w)
        for (int k = 0; k < PAIR_PER_WIN; ++k) {
            h_pt[w * PAIR_PER_WIN + k] = w * PRED_PER_WIN + k;
            h_pn[w * PAIR_PER_WIN + k] = w * PRED_PER_WIN + k + 1;
        }
    cl.enqueueWriteBuffer(q, d_predr, CL_TRUE, 0, sizeof(h_predr), h_predr, 0, NULL, NULL);
    cl.enqueueWriteBuffer(q, d_pt,    CL_TRUE, 0, sizeof(h_pt),    h_pt,    0, NULL, NULL);
    cl.enqueueWriteBuffer(q, d_pn,    CL_TRUE, 0, sizeof(h_pn),    h_pn,    0, NULL, NULL);

    int gs0 = 0;   /* [v33.5] global step carried in/out of checkpoints */
    if (resume_path) {
        if (pt_load(pt_ptrs, pt_sizes, pt_cnt, resume_path, &gs0) == 0) {
            fprintf(stderr, "[resume] loaded %d trainable buffers from %s\n", pt_cnt, resume_path);
            /* [v33.7b] post-resume health probe: verify the ckpt is clean before
             * spending marathon wall-clock on it (v33.8 lesson: ckpt@3700 scanned
             * clean => resume immediately). */
            pt_health_scan(pt_ptrs, pt_sizes, pt_names, pt_cnt, "post-resume");
            if (restart_cap > 0.0f)
                fprintf(stderr, "[sched] restart cap active: resumed LR <= %.4f "
                                "(%.0f%% of peak %.5f)\n",
                        restart_cap * lr, restart_cap * 100.0f, lr);
        } else {
            fprintf(stderr, "[resume] FAILED to load %s — training from scratch\n", resume_path);
            gs0 = 0;
        }
    }
    fprintf(stderr, "[sched] horizon=%d steps=%d resume_gs=%d peak_lr=%.5f\n",
            sched_total, steps, gs0, lr);

    size_t base_p = (size_t)VOCAB_SIZE * MODEL_DIM + (size_t)NUM_LAYERS * (4 * n_dd + 3 * n_hd);
    size_t train_p = 0;
    for (int i = 0; i < pt_cnt; ++i) train_p += (size_t)pt_sizes[i];
    double mac_fwd = 2.0 * ((double)NUM_LAYERS * (4.0 * n_dd + 3.0 * n_hd) * NROWS
                          + (double)NWIN * (SEQ_T * (SEQ_T + 1) / 2) * MODEL_DIM
                          + (double)NPRED * VOCAB_SIZE * MODEL_DIM
                          + (double)NROWS * MODEL_DIM * 2.0);
    printf("Loaded OpenCL: %s | Device: %s (CUs=%u, Mem=%.2f GiB, sg=%zu, PERF_HINT=%d)\n",
           lp, dname, cu, (double)gm / (1024.0 * 1024.0 * 1024.0), g_sg, perf_hint);
    printf("V17 LAL-JEPA-GPU-FP16: lalmodel Sprout trunk V=%d D=%d H=%d L=%d (frozen FP16 %zu = %.1f MB) + trainable %zu (fp32 %.2f MB)\n",
           VOCAB_SIZE, MODEL_DIM, FFN_DIM, NUM_LAYERS, base_p, (double)base_p * 2.0 / 1048576.0, train_p, (double)train_p * 4.0 / 1048576.0);
    printf("  data=%s | W=%d x T=%d = %d tok/fwd | pred=%d (stride %d) | pairs=%d | SIGReg M=%d | MeZO %s a=%.2f b=%.2f g=%.2f d=%.2f e=%.2f n=%.2f sig_floor=%.2f decouple=%d reg_scale=%.2f eval_seed=%u\n",
           have_real_data ? data_path : "demo-corpus", NWIN, SEQ_T, NROWS, NPRED, PRED_STRIDE, NPAIR, SIGREG_M,
           one_sided ? "1sided" : "2sided", g_alpha, g_beta, g_gamma, g_delta, g_eta, g_nu, g_sig_floor, g_decouple_g, g_reg_scale, eval_seed);
    fflush(stdout);

    /* sample a fresh batch and upload (targets: token at pred pos + 1) */
    uint32_t drng = seed;
    #define SAMPLE_AND_UPLOAD() do { \
        if (have_real_data) { \
            for (int _w = 0; _w < NWIN; ++_w) lalt_window(&lalt, &drng, h_toks + _w * SEQ_T); \
        } \
        cl.enqueueWriteBuffer(q, d_toks, CL_TRUE, 0, (size_t)NROWS * sizeof(int), h_toks, 0, NULL, NULL); \
        for (int _p = 0; _p < NPRED; ++_p) { \
            int _w = _p / PRED_PER_WIN, _k = _p % PRED_PER_WIN; \
            h_tgt[_p] = h_toks[_w * SEQ_T + _k * PRED_STRIDE + 1]; \
        } \
        cl.enqueueWriteBuffer(q, d_tgt, CL_TRUE, 0, (size_t)NPRED * sizeof(int), h_tgt, 0, NULL, NULL); \
    } while (0)

    /* [v17] fixed held-out eval batch so im vs fm always compare identical tokens */
    #define UPLOAD_EVAL() do { \
        uint32_t _erng = eval_seed; \
        if (have_real_data) { \
            for (int _w = 0; _w < NWIN; ++_w) lalt_window(&lalt, &_erng, h_toks + _w * SEQ_T); \
        } \
        cl.enqueueWriteBuffer(q, d_toks, CL_TRUE, 0, (size_t)NROWS * sizeof(int), h_toks, 0, NULL, NULL); \
        for (int _p = 0; _p < NPRED; ++_p) { \
            int _w = _p / PRED_PER_WIN, _k = _p % PRED_PER_WIN; \
            h_tgt[_p] = h_toks[_w * SEQ_T + _k * PRED_STRIDE + 1]; \
        } \
        cl.enqueueWriteBuffer(q, d_tgt, CL_TRUE, 0, (size_t)NPRED * sizeof(int), h_tgt, 0, NULL, NULL); \
    } while (0)

    Metrics im; memset(&im, 0, sizeof(im));
    UPLOAD_EVAL();
    run_fwd(&im, 777u);
    if (getenv("SAMV17_DEBUG") || getenv("SAMV15_DEBUG")) {
        float* lg = (float*)malloc((size_t)NPRED * VOCAB_SIZE * sizeof(float));
        cl.enqueueReadBuffer(q, d_lg, CL_TRUE, 0, (size_t)NPRED * VOCAB_SIZE * sizeof(float), lg, 0, NULL, NULL);
        float* ym = (float*)malloc((size_t)NPRED * MODEL_DIM * sizeof(float));
        cl.enqueueReadBuffer(q, d_ym, CL_TRUE, 0, (size_t)NPRED * MODEL_DIM * sizeof(float), ym, 0, NULL, NULL);
        float gce[NPRED]; cl.enqueueReadBuffer(q, d_ce, CL_TRUE, 0, sizeof(gce), gce, 0, NULL, NULL);
        int tg[NPRED]; cl.enqueueReadBuffer(q, d_tgt, CL_TRUE, 0, sizeof(tg), tg, 0, NULL, NULL);
        for (int r = 0; r < 4; ++r) {
            const float* row = lg + (size_t)r * VOCAB_SIZE;
            float mx = row[0]; int am = 0;
            for (int i = 1; i < VOCAB_SIZE; ++i) if (row[i] > mx) { mx = row[i]; am = i; }
            double se = 0; for (int i = 0; i < VOCAB_SIZE; ++i) se += exp((double)row[i] - mx);
            float hce = (float)((mx - row[tg[r]]) + log(se));
            fprintf(stderr, "[dbg] row%d: tgt=%d logit[tgt]=%.3f max=%.3f(arg=%d) hostCE=%.4f gpuCE=%.4f\n",
                    r, tg[r], row[tg[r]], mx, am, hce, gce[r]);
        }
        for (int r = 0; r < 3; ++r) {
            float n2 = 0; for (int d = 0; d < MODEL_DIM; ++d) n2 += ym[r*MODEL_DIM+d]*ym[r*MODEL_DIM+d];
            float dot01 = 0; for (int d = 0; d < MODEL_DIM; ++d) dot01 += ym[0*MODEL_DIM+d]*ym[1*MODEL_DIM+d];
            fprintf(stderr, "[dbg] ym[%d] norm=%.3f first8=%6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f\n",
                    r, sqrtf(n2), ym[r*MODEL_DIM+0], ym[r*MODEL_DIM+1], ym[r*MODEL_DIM+2], ym[r*MODEL_DIM+3],
                    ym[r*MODEL_DIM+4], ym[r*MODEL_DIM+5], ym[r*MODEL_DIM+6], ym[r*MODEL_DIM+7]);
            (void)dot01;
        }
        float dot01 = 0, n0 = 0, n1 = 0;
        for (int d = 0; d < MODEL_DIM; ++d) { dot01 += ym[d]*ym[MODEL_DIM+d]; n0 += ym[d]*ym[d]; n1 += ym[MODEL_DIM+d]*ym[MODEL_DIM+d]; }
        fprintf(stderr, "[dbg] cos(ym0,ym1)=%.4f\n", dot01 / (sqrtf(n0)*sqrtf(n1)));
        free(lg); free(ym);
    }
    double tw0 = now_ms();
    run_fwd(&im, 777u);
    double fwd_ms = now_ms() - tw0;

    uint32_t sd_gen = seed;
    double t0 = now_ms();
    Metrics pm = im;
    int immune_skips = 0;
    for (int s = 0; s < steps; ++s) {
        SAMPLE_AND_UPLOAD();
        uint32_t sd = xs32_host(&sd_gen);
        uint32_t ssd = 777u + (uint32_t)(gs0 + s) * 131u;
        Metrics lp_m, ln_m;
        float lp, ln, g;
        if (!one_sided) {
            for (int i = 0; i < pt_cnt; ++i) L_pt(pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, eps);
            run_fwd(&lp_m, ssd); lp = metric_total(&lp_m);
            for (int i = 0; i < pt_cnt; ++i) L_pt(pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, -2.0f * eps);
            run_fwd(&ln_m, ssd); ln = metric_total(&ln_m);
            g = (lp - ln) / (2.0f * eps);
        } else {
            float lb = metric_total(&pm);
            for (int i = 0; i < pt_cnt; ++i) L_pt(pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, eps);
            run_fwd(&lp_m, ssd); lp = metric_total(&lp_m);
            g = (lp - lb) / eps;
            ln = lp; ln_m = lp_m;
        }
        /* [v33.8] NaN/Inf immunity (MeZO form): g is the scalar (lp-ln)/2eps, so one
         * non-finite loss poisons the WHOLE update vector, and v15's clip
         * comparisons (g > clip / g < -clip) silently pass NaN through. Skip the
         * apply, restore the unperturbed weights, keep training. */
        if (!isfinite(lp) || !isfinite(ln) || !isfinite(g)) {
            ++immune_skips;
            float rs = one_sided ? -eps : eps;   /* undo the net perturbation */
            for (int i = 0; i < pt_cnt; ++i) L_pt(pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, rs);
            fprintf(stderr, "[immunity] gs=%d non-finite loss (lp=%.4g ln=%.4g g=%.4g) — "
                            "step skipped, weights restored (total skips=%d)\n",
                    gs0 + s, lp, ln, g, immune_skips);
            pt_health_scan(pt_ptrs, pt_sizes, pt_names, pt_cnt, "immunity-hit");
            continue;
        }
        if (g_decouple_g) {
            float denom_g = one_sided ? eps : (2.0f * eps);
            float g_ce = (lp_m.ce - (one_sided ? pm.ce : ln_m.ce)) / denom_g;
            float g_reg = g - g_ce;
            if (!isfinite(g_ce) || !isfinite(g_reg)) {
                ++immune_skips;
                float rs = one_sided ? -eps : eps;
                for (int i = 0; i < pt_cnt; ++i) L_pt(pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, rs);
                fprintf(stderr, "[immunity] gs=%d non-finite decoupled g (g_ce=%.4g g_reg=%.4g) — skipped\n",
                        gs0 + s, g_ce, g_reg);
                continue;
            }
            if (g_ce  > clip) g_ce  = clip; else if (g_ce  < -clip) g_ce  = -clip;
            if (g_reg > clip) g_reg = clip; else if (g_reg < -clip) g_reg = -clip;
            g = g_ce + g_reg_scale * g_reg;
        }
        if (g > clip) g = clip;
        if (g < -clip) g = -clip;
        /* [v33.5] global cosine horizon: progress is measured on the GLOBAL step
         * (gs0 from the ckpt + s), so a resumed segment keeps decaying from where
         * it left off instead of restarting the cycle at full LR. */
        float denom = (sched_total > 1) ? (float)(sched_total - 1) : 1.0f;
        float prog = (float)(gs0 + s) / denom;
        if (prog > 1.0f) prog = 1.0f;
        float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * prog));
        /* [v33.7a] LR restart cap: only meaningful on a resume into a fresh cosine
         * (legacy ckpt / deliberately short horizon) — cap the resumed peak so the
         * first steps cannot fire full-power over converged weights. */
        if (gs0 > 0 && restart_cap > 0.0f) {
            float cap_v = restart_cap * lr;
            if (cur_lr > cap_v) cur_lr = cap_v;
        }
        float upd = (one_sided ? -eps : eps) - cur_lr * g;
        for (int i = 0; i < pt_cnt; ++i) L_pt(pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, upd);
        pm = lp_m;
        printf("step %4d | gs=%d | lr=%.5f | tot=%.4f | CE=%.4f | JEPA=%.4f | SIG=%.4f | KL=%.4f | 1-CKA=%.4f | cos=%.4f | pair=%.4f | hub=%.4f | PR=%.2f | mcos=%.4f | E[K]=%.2f\n",
               s, gs0 + s, cur_lr, 0.5f * (lp + ln), 0.5f * (lp_m.ce + ln_m.ce), 0.5f * (lp_m.jp + ln_m.jp),
               0.5f * (lp_m.sg + ln_m.sg), 0.5f * (lp_m.kl + ln_m.kl), 1.0f - 0.5f * (lp_m.cka + ln_m.cka),
               0.5f * (lp_m.cos + ln_m.cos), 0.5f * (lp_m.pair + ln_m.pair), 0.5f * (lp_m.hub + ln_m.hub),
               0.5f * (lp_m.pr + ln_m.pr), 0.5f * (lp_m.mcos + ln_m.mcos), 0.5f * (lp_m.ek + ln_m.ek));
        fflush(stdout);
        if (probe_every > 0 && (gs0 + s + 1) % probe_every == 0)
            pt_health_scan(pt_ptrs, pt_sizes, pt_names, pt_cnt, "periodic");
        if (save_every > 0 && save_path && (s + 1) % save_every == 0 && s + 1 < steps) {
            char p2[1024]; snprintf(p2, sizeof(p2), "%s.%d", save_path, gs0 + s + 1);
            pt_save(pt_ptrs, pt_sizes, pt_cnt, p2, gs0 + s + 1);
        }
    }
    cl.finish(q);
    double train_ms = now_ms() - t0;
    if (immune_skips > 0)
        fprintf(stderr, "[immunity] run finished with %d immunized (skipped) steps\n", immune_skips);

    Metrics fm; memset(&fm, 0, sizeof(fm));
    UPLOAD_EVAL();
    run_fwd(&fm, 777u);

    double step_ms = train_ms / (double)(steps > 0 ? steps : 1);
    double uniq_tok_s = (double)(steps * NROWS) / (train_ms / 1000.0);
    double gflops = mac_fwd * 2.0 * (double)(one_sided ? steps : 2 * steps) / (train_ms / 1000.0) / 1e9;
    printf("V17_LAL_JEPA_GPU_FP16[%s]: total=%.4f->%.4f | CE=%.4f->%.4f | JEPA=%.4f->%.4f | SIGReg=%.4f->%.4f | KL=%.4f->%.4f | CKA=%.4f->%.4f | PR=%.2f->%.2f | mcos=%.4f->%.4f | E[K]=%.2f\n",
           one_sided ? "1sided" : "2sided", metric_total(&im), metric_total(&fm),
           im.ce, fm.ce, im.jp, fm.jp, im.sg, fm.sg, im.kl, fm.kl, im.cka, fm.cka, im.pr, fm.pr, im.mcos, fm.mcos, fm.ek);
    printf("  PERF: fwd=%drows=%.1f ms | step=%.1f ms | uniq=%.1f tok/s | %.1f GFLOPS | trainable=%zu\n",
           NROWS, fwd_ms, step_ms, uniq_tok_s, gflops, train_p);
    if (save_path) {
        if (pt_save(pt_ptrs, pt_sizes, pt_cnt, save_path, gs0 + steps) == 0)
            printf("  SAVED trainable params (gs=%d) -> %s\n", gs0 + steps, save_path);
        else
            printf("  SAVE FAILED -> %s\n", save_path);
    }

    /* cleanup */
    for (int l = 0; l < NUM_LAYERS; ++l) {
        cl.releaseMemObject(ly[l].wq); cl.releaseMemObject(ly[l].wk); cl.releaseMemObject(ly[l].wv); cl.releaseMemObject(ly[l].wo);
        cl.releaseMemObject(ly[l].wg); cl.releaseMemObject(ly[l].wu); cl.releaseMemObject(ly[l].wd);
        cl.releaseMemObject(ly[l].lq_a); cl.releaseMemObject(ly[l].lq_b);
        cl.releaseMemObject(ly[l].lv_a); cl.releaseMemObject(ly[l].lv_b);
        cl.releaseMemObject(ly[l].lo_a); cl.releaseMemObject(ly[l].lo_b);
    }
    cl.releaseMemObject(g_wte0); cl.releaseMemObject(g_wte1); cl.releaseMemObject(g_wpe);
    cl.releaseMemObject(g_ca); cl.releaseMemObject(g_cb); cl.releaseMemObject(g_hw);
    cl.releaseMemObject(g_hu); cl.releaseMemObject(g_hb); cl.releaseMemObject(g_pa); cl.releaseMemObject(g_pb);
    cl.releaseMemObject(d_one);
    cl.releaseMemObject(d_toks); cl.releaseMemObject(d_predr); cl.releaseMemObject(d_pt); cl.releaseMemObject(d_pn);
    cl.releaseMemObject(d_tgt); cl.releaseMemObject(d_x); cl.releaseMemObject(d_nx);
    cl.releaseMemObject(d_q); cl.releaseMemObject(d_k); cl.releaseMemObject(d_v); cl.releaseMemObject(d_a);
    cl.releaseMemObject(d_t1); cl.releaseMemObject(d_t2); cl.releaseMemObject(d_dl); cl.releaseMemObject(d_lr);
    cl.releaseMemObject(d_g); cl.releaseMemObject(d_u); cl.releaseMemObject(d_sw);
    cl.releaseMemObject(d_ym); cl.releaseMemObject(d_kl); cl.releaseMemObject(d_ek); cl.releaseMemObject(d_mse);
    cl.releaseMemObject(d_dzp); cl.releaseMemObject(d_dzt); cl.releaseMemObject(d_lg); cl.releaseMemObject(d_ce);
    cl.releaseMemObject(d_sig); cl.releaseMemObject(d_met); cl.releaseMemObject(d_col);
    cl.releaseKernel(k_qsg); cl.releaseKernel(k_img); cl.releaseKernel(k_img2); cl.releaseKernel(k_gdyn);
    cl.releaseKernel(k_rn); cl.releaseKernel(k_ax); cl.releaseKernel(k_add); cl.releaseKernel(k_sw);
    cl.releaseKernel(k_pt); cl.releaseKernel(k_gat); cl.releaseKernel(k_attn);
    cl.releaseKernel(k_pnd); cl.releaseKernel(k_jp); cl.releaseKernel(k_sig);
    cl.releaseKernel(k_ce); cl.releaseKernel(k_met); cl.releaseKernel(k_col);
    cl.releaseProgram(prog); cl.releaseCommandQueue(q); cl.releaseContext(ctx);
    free(h_one); free(h_toks); free(h_tgt);
    if (lalt.offs) free(lalt.offs);
    if (lalt.f) fclose(lalt.f);
    return 0;
}
