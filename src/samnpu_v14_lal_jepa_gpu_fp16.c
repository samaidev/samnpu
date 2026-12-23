#define _POSIX_C_SOURCE 200809L
#include "minicl.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* samnpu_v14_lal_jepa_gpu_fp16: 100% GPU-resident, zero-roundtrip lossless FP16 on Adreno 735
 * Moves LAL-Ponder, JEPA future predictor, and LeJEPA SIGReg (Epps-Pulley) entirely onto OpenCL GPU kernels:
 *   - Eliminates v13's +7.5 ms host h0 readback / CPU loops / y_mix writeback
 *   - All parameters (LoRA + Ponder + JEPA) perturbed on-GPU by the exact same MeZO seed
 *   - Zero ternary quantization, zero EMA teacher, zero stop-grad hacks
 */
#define VOCAB_SIZE   256
#define MODEL_DIM    768
#define FFN_DIM      2048
#define NUM_LAYERS   15
#define LORA_RANK    8
#define LORA_SCALE   2.0f
#define BATCH        8
#define PONDER_R     2
#define SIGREG_M     32
#define SIGREG_T     17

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
"#define MODEL_DIM 768\n"
"#define LORA_RANK 8\n"
"#define BATCH 8\n"
"#define PONDER_R 2\n"
"#define SIGREG_M 32\n"
"#define SIGREG_T 17\n"
"const sampler_t g_smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;\n"
"\n"
"__kernel void query_sg(__global int* out) {\n"
"  if (get_global_id(0) == 0) out[0] = (int)get_sub_group_size();\n"
"}\n"
"\n"
"__kernel void img_sg_4r_t4(__read_only image2d_t W, __global const float* X, __global float* Out, const int od, const int id) {\n"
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
"    Out[(b0+0)*od+m0+0]=a00; Out[(b0+1)*od+m0+0]=a01; Out[(b0+2)*od+m0+0]=a02; Out[(b0+3)*od+m0+0]=a03;\n"
"    Out[(b0+0)*od+m0+1]=a10; Out[(b0+1)*od+m0+1]=a11; Out[(b0+2)*od+m0+1]=a12; Out[(b0+3)*od+m0+1]=a13;\n"
"    Out[(b0+0)*od+m0+2]=a20; Out[(b0+1)*od+m0+2]=a21; Out[(b0+2)*od+m0+2]=a22; Out[(b0+3)*od+m0+2]=a23;\n"
"    Out[(b0+0)*od+m0+3]=a30; Out[(b0+1)*od+m0+3]=a31; Out[(b0+2)*od+m0+3]=a32; Out[(b0+3)*od+m0+3]=a33;\n"
"  }\n"
"}\n"
"\n"
"__kernel void gemm_f32_b8(__global const float4* W, __global const float4* X, __global float* Out, const int od, const int id4) {\n"
"  int row = (int)get_global_id(0); if (row >= od) return;\n"
"  __global const float4* wr = W + row * id4;\n"
"  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\n"
"  for (int k = 0; k < id4; ++k) {\n"
"    float4 wv = wr[k];\n"
"    a0+=dot(wv,X[0*id4+k]); a1+=dot(wv,X[1*id4+k]);\n"
"    a2+=dot(wv,X[2*id4+k]); a3+=dot(wv,X[3*id4+k]);\n"
"    a4+=dot(wv,X[4*id4+k]); a5+=dot(wv,X[5*id4+k]);\n"
"    a6+=dot(wv,X[6*id4+k]); a7+=dot(wv,X[7*id4+k]);\n"
"  }\n"
"  Out[0*od+row]=a0; Out[1*od+row]=a1; Out[2*od+row]=a2; Out[3*od+row]=a3;\n"
"  Out[4*od+row]=a4; Out[5*od+row]=a5; Out[6*od+row]=a6; Out[7*od+row]=a7;\n"
"}\n"
"\n"
"__kernel void rmsnorm_f32_b8(__global const float* X, __global const float* W, __global float* Out, const int dim) {\n"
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
/* GPU-resident LAL-Ponder (K in {0, 1, 2}): 1 workgroup per token (BATCH=8 groups, 128 threads/group) */
"static inline float sig_f(float x) { return (x < -20.0f) ? 0.0f : ((x > 20.0f) ? 1.0f : (1.0f / (1.0f + exp(-x)))); }\n"
"__kernel void ponder_b8(\n"
"    __global const float* h0_all,\n"
"    __global const float* cell_a, __global const float* cell_b,\n"
"    __global const float* halt_w, __global const float* halt_u, __global const float* halt_b,\n"
"    __global float* ymix_all, __global float* out_kl, __global float* out_ek) {\n"
"  int b   = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  __local float h_cur[MODEL_DIM];\n"
"  __local float z_tmp[LORA_RANK];\n"
"  const int base = b * MODEL_DIM;\n"
"  for (int d = lid; d < MODEL_DIM; d += WG_SIZE) { h_cur[d] = h0_all[base + d]; ymix_all[base + d] = 0.0f; }\n"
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
/* GPU-resident JEPA future latent predictor MSE: predicts ymix[b+1] from ymix[b] */
"__kernel void jepa_pred_b8(\n"
"    __global const float* Z, __global const float* pa, __global const float* pb,\n"
"    __global float* out_mse) {\n"
"  int b   = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  __local float z_tmp[LORA_RANK];\n"
"  __global const float* zt = Z + b * MODEL_DIM;\n"
"  __global const float* zn = Z + (b + 1) * MODEL_DIM;\n"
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
"  }\n"
"  mse = sub_group_reduce_add(mse);\n"
"  if (lid == 0) out_mse[b] = mse / (float)MODEL_DIM;\n"
"}\n"
"\n"
/* GPU-resident LeJEPA SIGReg (Epps-Pulley): SIGREG_M=32 groups, 128 threads/group */
"static inline uint hash_u(uint x) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; }\n"
"static inline float rand_g_gpu(uint s) {\n"
"  uint a = hash_u(s); uint b = hash_u(a + 0x9e3779b9u);\n"
"  float u1 = ((float)(a & 0x00FFFFFFu) + 1.0f) / 16777217.0f;\n"
"  float u2 = ((float)(b & 0x00FFFFFFu) + 1.0f) / 16777217.0f;\n"
"  return sqrt(-2.0f * log(u1)) * cos(6.2831853f * u2);\n"
"}\n"
"__kernel void sigreg_b8(__global const float* Z, const uint seed, __global float* out_slices) {\n"
"  int m   = (int)get_group_id(0);\n"
"  int lid = (int)get_local_id(0);\n"
"  float p0=0,p1=0,p2=0,p3=0,p4=0,p5=0,p6=0,p7=0, n2=0;\n"
"  for (int d = lid; d < MODEL_DIM; d += WG_SIZE) {\n"
"    float u = rand_g_gpu(seed ^ (uint)(m * 100003u + d * 7919u + 17u));\n"
"    n2 += u * u;\n"
"    p0 += Z[0*MODEL_DIM+d]*u; p1 += Z[1*MODEL_DIM+d]*u;\n"
"    p2 += Z[2*MODEL_DIM+d]*u; p3 += Z[3*MODEL_DIM+d]*u;\n"
"    p4 += Z[4*MODEL_DIM+d]*u; p5 += Z[5*MODEL_DIM+d]*u;\n"
"    p6 += Z[6*MODEL_DIM+d]*u; p7 += Z[7*MODEL_DIM+d]*u;\n"
"  }\n"
"  n2 = sub_group_reduce_add(n2);\n"
"  p0=sub_group_reduce_add(p0); p1=sub_group_reduce_add(p1); p2=sub_group_reduce_add(p2); p3=sub_group_reduce_add(p3);\n"
"  p4=sub_group_reduce_add(p4); p5=sub_group_reduce_add(p5); p6=sub_group_reduce_add(p6); p7=sub_group_reduce_add(p7);\n"
"  if (lid == 0) {\n"
"    float inv = 1.0f / (sqrt(n2) + 1e-8f);\n"
"    float hp[8] = { p0*inv, p1*inv, p2*inv, p3*inv, p4*inv, p5*inv, p6*inv, p7*inv };\n"
"    const float t_min = 0.2f, dt = (4.0f - 0.2f) / (float)(SIGREG_T - 1);\n"
"    float err_sum = 0.0f;\n"
"    for (int ti = 0; ti < SIGREG_T; ++ti) {\n"
"      float t = t_min + dt * (float)ti;\n"
"      float phi0 = exp(-0.5f * t * t);\n"
"      float trap = (ti == 0 || ti == SIGREG_T - 1) ? 0.5f : 1.0f;\n"
"      float w = trap * dt * phi0;\n"
"      float cs = 0.0f, ss = 0.0f;\n"
"      for (int i = 0; i < 8; ++i) { float th = t * hp[i]; cs += cos(th); ss += sin(th); }\n"
"      float er = cs * 0.125f - phi0, ei = ss * 0.125f;\n"
"      err_sum += w * (er * er + ei * ei);\n"
"    }\n"
"    out_slices[m] = err_sum;\n"
"  }\n"
"}\n";

static const char* kDefaultCorpus =
    "SamNPU v14 runs lossless FP16 Adreno 735 trunk + GPU-resident LAL-Ponder + GPU-resident LeJEPA SIGReg with zero round-trips.\n";

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static uint32_t xs32(uint32_t* s) { uint32_t x=*s; x^=x<<13; x^=x>>17; x^=x<<5; *s=x; return x; }
static float rand_u(uint32_t* s, float std) { return (((float)(xs32(s)&0x00FFFFFFu)/8388608.0f)-1.0f)*std; }

static uint16_t f32_to_f16(float value) {
    uint32_t x; memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float host_ce(const float* lg, int v, int tgt) {
    float m = lg[0];
    for (int i = 1; i < v; ++i) if (lg[i] > m) m = lg[i];
    float s = 0.0f;
    for (int i = 0; i < v; ++i) s += expf(lg[i] - m);
    float p = expf(lg[tgt] - m) / (s > 0.0f ? s : 1.0f);
    return -logf(p > 1e-12f ? p : 1e-12f);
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
    cl_image_desc_t desc = {0};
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

static void launch_img_4r(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem Wimg, cl_mem X, cl_mem O, int od, int id, size_t sg) {
    size_t g[2] = { (size_t)(od / 4) * sg, (size_t)(BATCH / 4) };
    size_t l[2] = { sg * 2, 1 };
    cl->setKernelArg(k, 0, sizeof(cl_mem), &Wimg);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &X);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &O);
    cl->setKernelArg(k, 3, sizeof(int), &od);
    cl->setKernelArg(k, 4, sizeof(int), &id);
    cl->enqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, NULL);
}

static void launch_g32(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem W, cl_mem X, cl_mem O, int od, int id) {
    int id4 = id / 4;
    size_t g = (size_t)od;
    size_t l = (g % 64 == 0) ? 64 : 0;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &W);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &X);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &O);
    cl->setKernelArg(k, 3, sizeof(int), &od);
    cl->setKernelArg(k, 4, sizeof(int), &id4);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, l ? &l : NULL, 0, NULL, NULL);
}

static void launch_rn(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem X, cl_mem W, cl_mem O, int dim) {
    size_t l = 128, g = (size_t)BATCH * l;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &X);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &W);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &O);
    cl->setKernelArg(k, 3, sizeof(int), &dim);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
}

static void launch_axpy(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem y, cl_mem x, float sc, int n) {
    size_t g = (size_t)n;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &y);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &x);
    cl->setKernelArg(k, 2, sizeof(float), &sc);
    cl->setKernelArg(k, 3, sizeof(int), &n);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, NULL, 0, NULL, NULL);
}

static void launch_elem(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem a, cl_mem b, cl_mem o, int n) {
    size_t g = (size_t)n;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &a);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &b);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &o);
    cl->setKernelArg(k, 3, sizeof(int), &n);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, NULL, 0, NULL, NULL);
}

static void launch_pt(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem p, int n, uint32_t sd, float sc) {
    size_t g = (size_t)n;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &p);
    cl->setKernelArg(k, 1, sizeof(int), &n);
    cl->setKernelArg(k, 2, sizeof(uint32_t), &sd);
    cl->setKernelArg(k, 3, sizeof(float), &sc);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, NULL, 0, NULL, NULL);
}

typedef struct {
    cl_mem wq, wo, wg, wu, wd;
    cl_mem lq_a, lq_b, lv_a, lv_b, lo_a, lo_b;
} Layer;

int main(int argc, char** argv) {
    int steps = 16;
    int one_sided = 0;
    float lr = 0.01f, alpha = 0.2f, beta = 0.5f, gamma = 0.05f;
    const char* data_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) alpha = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--beta") == 0 && i + 1 < argc) beta = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) gamma = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--1sided") == 0) one_sided = 1;
        else if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
    }

    unsigned char raw[4096]; memset(raw, 0, sizeof(raw));
    if (data_path) {
        FILE* f = fopen(data_path, "rb");
        if (f) { size_t nr = fread(raw, 1, sizeof(raw) - 1, f); (void)nr; fclose(f); }
        else strncpy((char*)raw, kDefaultCorpus, sizeof(raw) - 1);
    } else strncpy((char*)raw, kDefaultCorpus, sizeof(raw) - 1);
    size_t rlen = strlen((char*)raw);
    int toks[BATCH + 1];
    for (int i = 0; i < BATCH + 1; ++i) toks[i] = (int)raw[i % (rlen > 0 ? rlen : 1)];

    MiniCL cl; pfn_clCreateImage fn_img = NULL; const char* lp = NULL;
    if (load_opencl(&cl, &fn_img, &lp) != 0) { fprintf(stderr, "OpenCL load failed\n"); return 1; }
    cl_platform_id plat = NULL; cl_uint np = 0;
    if (cl.getPlatformIDs(1, &plat, &np) != CL_SUCCESS || np == 0) return 2;
    cl_device_id dev = NULL; cl_uint nd = 0;
    if (cl.getDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || nd == 0) return 3;
    char dname[256] = {0}; cl_uint cu = 0;
    cl.getDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);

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

    const char* srcs[] = { kKernelSrc };
    cl_program prog = cl.createProgramWithSource(ctx, 1, srcs, NULL, &err);
    if (cl.buildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-std=CL2.0", NULL, NULL) != CL_SUCCESS) {
        char log[8192] = {0};
        cl.getProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "Build error:\n%s\n", log);
        return 4;
    }

    cl_kernel k_qsg = cl.createKernel(prog, "query_sg", &err);
    cl_kernel k_img = cl.createKernel(prog, "img_sg_4r_t4", &err);
    cl_kernel k_g32 = cl.createKernel(prog, "gemm_f32_b8", &err);
    cl_kernel k_rn  = cl.createKernel(prog, "rmsnorm_f32_b8", &err);
    cl_kernel k_ax  = cl.createKernel(prog, "axpy_f32", &err);
    cl_kernel k_add = cl.createKernel(prog, "add_f32", &err);
    cl_kernel k_sw  = cl.createKernel(prog, "swiglu_f32", &err);
    cl_kernel k_pt  = cl.createKernel(prog, "perturb_f32", &err);
    cl_kernel k_pnd = cl.createKernel(prog, "ponder_b8", &err);
    cl_kernel k_jp  = cl.createKernel(prog, "jepa_pred_b8", &err);
    cl_kernel k_sig = cl.createKernel(prog, "sigreg_b8", &err);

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
    size_t sg = (size_t)(hw_sg > 0 ? hw_sg : 128);

    uint32_t rng = 1337u;
    size_t n_vd = (size_t)VOCAB_SIZE * MODEL_DIM;
    size_t n_dd = (size_t)MODEL_DIM * MODEL_DIM;
    size_t n_hd = (size_t)FFN_DIM * MODEL_DIM;
    size_t n_la = (size_t)LORA_RANK * MODEL_DIM;

    float* h_emb = (float*)malloc(n_vd * sizeof(float));
    float* h_x0  = (float*)malloc((size_t)BATCH * MODEL_DIM * sizeof(float));
    float* h_one = (float*)malloc((size_t)MODEL_DIM * sizeof(float));
    for (size_t i = 0; i < n_vd; ++i) h_emb[i] = rand_u(&rng, 0.04f);
    for (int i = 0; i < MODEL_DIM; ++i) h_one[i] = 1.0f;
    for (int b = 0; b < BATCH; ++b) memcpy(h_x0 + b * MODEL_DIM, h_emb + toks[b] * MODEL_DIM, (size_t)MODEL_DIM * sizeof(float));

    cl_mem d_one  = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)MODEL_DIM * sizeof(float), h_one, &err);
    cl_mem d_head = up_f16_img(fn_img, ctx, VOCAB_SIZE, MODEL_DIM, &rng, 0.04f);

    Layer ly[NUM_LAYERS];
    cl_mem pt_ptrs[NUM_LAYERS * 6 + 7];
    int    pt_sizes[NUM_LAYERS * 6 + 7];
    int lidx = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        ly[l].wq = up_f16_img(fn_img, ctx, MODEL_DIM, MODEL_DIM, &rng, 0.03f);
        ly[l].wo = up_f16_img(fn_img, ctx, MODEL_DIM, MODEL_DIM, &rng, 0.03f);
        ly[l].wg = up_f16_img(fn_img, ctx, FFN_DIM,   MODEL_DIM, &rng, 0.02f);
        ly[l].wu = up_f16_img(fn_img, ctx, FFN_DIM,   MODEL_DIM, &rng, 0.02f);
        ly[l].wd = up_f16_img(fn_img, ctx, MODEL_DIM, FFN_DIM,   &rng, 0.02f);
        for (size_t k = 0; k < 2 * n_dd; ++k) (void)rand_u(&rng, 0.03f);
        ly[l].lq_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lq_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        ly[l].lv_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lv_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        ly[l].lo_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lo_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        pt_ptrs[lidx] = ly[l].lq_a; pt_sizes[lidx++] = (int)n_la;
        pt_ptrs[lidx] = ly[l].lq_b; pt_sizes[lidx++] = (int)n_la;
        pt_ptrs[lidx] = ly[l].lv_a; pt_sizes[lidx++] = (int)n_la;
        pt_ptrs[lidx] = ly[l].lv_b; pt_sizes[lidx++] = (int)n_la;
        pt_ptrs[lidx] = ly[l].lo_a; pt_sizes[lidx++] = (int)n_la;
        pt_ptrs[lidx] = ly[l].lo_b; pt_sizes[lidx++] = (int)n_la;
    }

    /* GPU-resident Ponder + JEPA weights */
    cl_mem d_ca = up_f32(&cl, ctx, (size_t)PONDER_R * n_la, &rng, 0.03f);
    cl_mem d_cb = up_f32(&cl, ctx, (size_t)PONDER_R * n_la, &rng, 0.01f);
    cl_mem d_hw = up_f32(&cl, ctx, (size_t)(PONDER_R + 1) * MODEL_DIM, &rng, 0.02f);
    float h_hu[PONDER_R + 1] = {0.2f, 0.2f, 0.2f};
    float h_hb[PONDER_R + 1] = {0.4f, 0.0f, 0.0f};
    cl_mem d_hu = cl.createBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(h_hu), h_hu, &err);
    cl_mem d_hb = cl.createBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(h_hb), h_hb, &err);
    cl_mem d_pa = up_f32(&cl, ctx, n_la, &rng, 0.03f);
    cl_mem d_pb = up_f32(&cl, ctx, n_la, &rng, 0.01f);

    int pt_cnt = lidx;
    pt_ptrs[pt_cnt] = d_ca; pt_sizes[pt_cnt++] = (int)(PONDER_R * n_la);
    pt_ptrs[pt_cnt] = d_cb; pt_sizes[pt_cnt++] = (int)(PONDER_R * n_la);
    pt_ptrs[pt_cnt] = d_hw; pt_sizes[pt_cnt++] = (PONDER_R + 1) * MODEL_DIM;
    pt_ptrs[pt_cnt] = d_hu; pt_sizes[pt_cnt++] = PONDER_R + 1;
    pt_ptrs[pt_cnt] = d_hb; pt_sizes[pt_cnt++] = PONDER_R + 1;
    pt_ptrs[pt_cnt] = d_pa; pt_sizes[pt_cnt++] = (int)n_la;
    pt_ptrs[pt_cnt] = d_pb; pt_sizes[pt_cnt++] = (int)n_la;

    size_t base_p = n_vd * 2 + (size_t)NUM_LAYERS * (4 * n_dd + 3 * n_hd);
    printf("Loaded OpenCL: %s | Device: %s (CUs=%u, sg=%zu, PERF_HINT=%d)\n", lp, dname, cu, sg, perf_hint);
    printf("V14 LAL-JEPA-GPU-FP16: Base=%zu (203.25 MB FP16 lossless) | 100%% GPU-resident Ponder+JEPA+SIGReg | a=%.2f b=%.2f g=%.2f\n",
           base_p, alpha, beta, gamma);

    size_t bd = (size_t)BATCH * MODEL_DIM;
    size_t bh = (size_t)BATCH * FFN_DIM;
    size_t bv = (size_t)BATCH * VOCAB_SIZE;
    cl_mem d_x   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_nx  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_ym  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_t1  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_t2  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_dl  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_lr  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, (size_t)BATCH * LORA_RANK * sizeof(float), NULL, &err);
    cl_mem d_g   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    cl_mem d_u   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    cl_mem d_sw  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    cl_mem d_lg  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, bv * sizeof(float), NULL, &err);
    cl_mem d_kl  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, BATCH * sizeof(float), NULL, &err);
    cl_mem d_ek  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, BATCH * sizeof(float), NULL, &err);
    cl_mem d_jp  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, (BATCH - 1) * sizeof(float), NULL, &err);
    cl_mem d_sig = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, SIGREG_M * sizeof(float), NULL, &err);

    float h_lg[BATCH * VOCAB_SIZE], h_kl[BATCH], h_ek[BATCH], h_jp[BATCH - 1], h_sig[SIGREG_M];

    #define FORWARD_V14(OUT_TOT, OUT_CE, OUT_JEPA, OUT_SIG, OUT_KL, OUT_EK, SIG_SD) do { \
        cl.enqueueWriteBuffer(q, d_x, CL_FALSE, 0, bd * sizeof(float), h_x0, 0, NULL, NULL); \
        for (int _l = 0; _l < NUM_LAYERS; ++_l) { \
            Layer* L = &ly[_l]; \
            launch_rn(&cl, q, k_rn, d_x, d_one, d_nx, MODEL_DIM); \
            launch_img_4r(&cl, q, k_img, L->wq, d_nx, d_t1, MODEL_DIM, MODEL_DIM, sg); \
            launch_g32(&cl, q, k_g32, L->lq_a, d_nx, d_lr, LORA_RANK, MODEL_DIM); \
            launch_g32(&cl, q, k_g32, L->lq_b, d_lr, d_dl, MODEL_DIM, LORA_RANK); \
            launch_axpy(&cl, q, k_ax, d_t1, d_dl, LORA_SCALE, (int)bd); \
            launch_img_4r(&cl, q, k_img, L->wo, d_t1, d_t2, MODEL_DIM, MODEL_DIM, sg); \
            launch_g32(&cl, q, k_g32, L->lo_a, d_t1, d_lr, LORA_RANK, MODEL_DIM); \
            launch_g32(&cl, q, k_g32, L->lo_b, d_lr, d_dl, MODEL_DIM, LORA_RANK); \
            launch_axpy(&cl, q, k_ax, d_t2, d_dl, LORA_SCALE, (int)bd); \
            launch_elem(&cl, q, k_add, d_x, d_t2, d_x, (int)bd); \
            launch_rn(&cl, q, k_rn, d_x, d_one, d_nx, MODEL_DIM); \
            launch_img_4r(&cl, q, k_img, L->wg, d_nx, d_g, FFN_DIM, MODEL_DIM, sg); \
            launch_img_4r(&cl, q, k_img, L->wu, d_nx, d_u, FFN_DIM, MODEL_DIM, sg); \
            launch_elem(&cl, q, k_sw, d_g, d_u, d_sw, (int)bh); \
            launch_img_4r(&cl, q, k_img, L->wd, d_sw, d_t2, MODEL_DIM, FFN_DIM, sg); \
            launch_elem(&cl, q, k_add, d_x, d_t2, d_x, (int)bd); \
        } \
        launch_rn(&cl, q, k_rn, d_x, d_one, d_nx, MODEL_DIM); \
        /* 100% GPU-resident Ponder -> JEPA -> SIGReg -> Head (ZERO h0/ymix round-trip!) */ \
        { \
            size_t _gp = (size_t)BATCH * 128, _lp = 128; \
            cl.setKernelArg(k_pnd, 0, sizeof(cl_mem), &d_nx); \
            cl.setKernelArg(k_pnd, 1, sizeof(cl_mem), &d_ca); \
            cl.setKernelArg(k_pnd, 2, sizeof(cl_mem), &d_cb); \
            cl.setKernelArg(k_pnd, 3, sizeof(cl_mem), &d_hw); \
            cl.setKernelArg(k_pnd, 4, sizeof(cl_mem), &d_hu); \
            cl.setKernelArg(k_pnd, 5, sizeof(cl_mem), &d_hb); \
            cl.setKernelArg(k_pnd, 6, sizeof(cl_mem), &d_ym); \
            cl.setKernelArg(k_pnd, 7, sizeof(cl_mem), &d_kl); \
            cl.setKernelArg(k_pnd, 8, sizeof(cl_mem), &d_ek); \
            cl.enqueueNDRangeKernel(q, k_pnd, 1, NULL, &_gp, &_lp, 0, NULL, NULL); \
            size_t _gj = (size_t)(BATCH - 1) * 128; \
            cl.setKernelArg(k_jp, 0, sizeof(cl_mem), &d_ym); \
            cl.setKernelArg(k_jp, 1, sizeof(cl_mem), &d_pa); \
            cl.setKernelArg(k_jp, 2, sizeof(cl_mem), &d_pb); \
            cl.setKernelArg(k_jp, 3, sizeof(cl_mem), &d_jp); \
            cl.enqueueNDRangeKernel(q, k_jp, 1, NULL, &_gj, &_lp, 0, NULL, NULL); \
            size_t _gs = (size_t)SIGREG_M * 128; uint32_t _ssd = (SIG_SD); \
            cl.setKernelArg(k_sig, 0, sizeof(cl_mem), &d_ym); \
            cl.setKernelArg(k_sig, 1, sizeof(uint32_t), &_ssd); \
            cl.setKernelArg(k_sig, 2, sizeof(cl_mem), &d_sig); \
            cl.enqueueNDRangeKernel(q, k_sig, 1, NULL, &_gs, &_lp, 0, NULL, NULL); \
        } \
        launch_img_4r(&cl, q, k_img, d_head, d_ym, d_lg, VOCAB_SIZE, MODEL_DIM, sg); \
        cl.enqueueReadBuffer(q, d_kl,  CL_FALSE, 0, sizeof(h_kl),  h_kl,  0, NULL, NULL); \
        cl.enqueueReadBuffer(q, d_ek,  CL_FALSE, 0, sizeof(h_ek),  h_ek,  0, NULL, NULL); \
        cl.enqueueReadBuffer(q, d_jp,  CL_FALSE, 0, sizeof(h_jp),  h_jp,  0, NULL, NULL); \
        cl.enqueueReadBuffer(q, d_sig, CL_FALSE, 0, sizeof(h_sig), h_sig, 0, NULL, NULL); \
        cl.enqueueReadBuffer(q, d_lg,  CL_TRUE,  0, sizeof(h_lg),  h_lg,  0, NULL, NULL); \
        float _ce=0, _kl=0, _ek=0, _jp=0, _sg=0; \
        for (int _b=0; _b<BATCH; ++_b) { _ce += host_ce(h_lg + _b*VOCAB_SIZE, VOCAB_SIZE, toks[_b+1]); _kl += h_kl[_b]; _ek += h_ek[_b]; } \
        for (int _b=0; _b<BATCH-1; ++_b) _jp += h_jp[_b]; \
        for (int _m=0; _m<SIGREG_M; ++_m) _sg += h_sig[_m]; \
        OUT_CE = _ce / BATCH; OUT_KL = _kl / BATCH; OUT_EK = _ek / BATCH; \
        OUT_JEPA = _jp / (BATCH - 1); OUT_SIG = _sg / SIGREG_M; \
        OUT_TOT = (OUT_CE) + alpha*(OUT_JEPA) + beta*(OUT_SIG) + gamma*(OUT_KL); \
    } while (0)

    float i_tot=0,i_ce=0,i_jp=0,i_sg=0,i_kl=0,i_ek=0;
    FORWARD_V14(i_tot, i_ce, i_jp, i_sg, i_kl, i_ek, 777u);
    double tw0 = now_ms();
    FORWARD_V14(i_tot, i_ce, i_jp, i_sg, i_kl, i_ek, 777u);
    double fwd_ms = now_ms() - tw0;

    uint32_t sd_gen = 20261223u;
    const float eps = 1e-3f, clip = 2.0f;
    double t0 = now_ms();
    if (!one_sided) {
        for (int s = 0; s < steps; ++s) {
            uint32_t sd = xs32(&sd_gen);
            uint32_t ssd = 777u + (uint32_t)s * 131u;
            for (int i = 0; i < pt_cnt; ++i) launch_pt(&cl, q, k_pt, pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, eps);
            float lp=0,c1,j1,s1,k1,e1; FORWARD_V14(lp, c1, j1, s1, k1, e1, ssd);
            for (int i = 0; i < pt_cnt; ++i) launch_pt(&cl, q, k_pt, pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, -2.0f * eps);
            float ln=0,c2,j2,s2,k2,e2; FORWARD_V14(ln, c2, j2, s2, k2, e2, ssd);
            float g = (lp - ln) / (2.0f * eps);
            if (g > clip) g = clip;
            if (g < -clip) g = -clip;
            float denom = (steps > 1) ? (float)(steps - 1) : 1.0f;
            float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * (float)s / denom));
            float upd = eps - cur_lr * g;
            for (int i = 0; i < pt_cnt; ++i) launch_pt(&cl, q, k_pt, pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, upd);
        }
        cl.finish(q);
    } else {
        float l_base = i_tot;
        for (int s = 0; s < steps; ++s) {
            uint32_t sd = xs32(&sd_gen);
            uint32_t ssd = 777u + (uint32_t)s * 131u;
            for (int i = 0; i < pt_cnt; ++i) launch_pt(&cl, q, k_pt, pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, eps);
            float lp=0,c1,j1,s1,k1,e1; FORWARD_V14(lp, c1, j1, s1, k1, e1, ssd);
            float g = (lp - l_base) / eps;
            if (g > clip) g = clip;
            if (g < -clip) g = -clip;
            float denom = (steps > 1) ? (float)(steps - 1) : 1.0f;
            float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * (float)s / denom));
            float upd = -eps - cur_lr * g;
            for (int i = 0; i < pt_cnt; ++i) launch_pt(&cl, q, k_pt, pt_ptrs[i], pt_sizes[i], sd ^ (uint32_t)i, upd);
            l_base = lp;
        }
        cl.finish(q);
    }
    double train_ms = now_ms() - t0;

    float f_tot=0,f_ce=0,f_jp=0,f_sg=0,f_kl=0,f_ek=0;
    FORWARD_V14(f_tot, f_ce, f_jp, f_sg, f_kl, f_ek, 777u);

    int fwd_mult = one_sided ? 1 : 2;
    double fwd_tok_s = (double)(steps * BATCH * fwd_mult) / (train_ms / 1000.0);
    double uniq_tok_s = (double)(steps * BATCH) / (train_ms / 1000.0);
    double eff_flops = 2.0 * (double)(NUM_LAYERS * (2*n_dd + 3*n_hd) + n_vd) * (double)(BATCH * fwd_mult * steps);
    printf("V14_LAL_JEPA_GPU_FP16[%s]: total=%.4f->%.4f | CE=%.4f->%.4f | JEPA=%.4f->%.4f | SIGReg=%.4f->%.4f | KL=%.4f->%.4f | E[K]=%.2f\n",
           one_sided ? "1sided" : "2sided",
           i_tot, f_tot, i_ce, f_ce, i_jp, f_jp, i_sg, f_sg, i_kl, f_kl, f_ek);
    printf("  PERF: fwd_b8=%.1f ms | total=%.1f ms (%.1f ms/step) | fwd=%.1f tok/s | uniq=%.1f tok/s | %.1f GFLOPS\n",
           fwd_ms, train_ms, train_ms / (double)steps, fwd_tok_s, uniq_tok_s, eff_flops / (train_ms * 1e6));

    for (int l = 0; l < NUM_LAYERS; ++l) {
        cl.releaseMemObject(ly[l].wq); cl.releaseMemObject(ly[l].wo);
        cl.releaseMemObject(ly[l].wg); cl.releaseMemObject(ly[l].wu); cl.releaseMemObject(ly[l].wd);
        cl.releaseMemObject(ly[l].lq_a); cl.releaseMemObject(ly[l].lq_b);
        cl.releaseMemObject(ly[l].lv_a); cl.releaseMemObject(ly[l].lv_b);
        cl.releaseMemObject(ly[l].lo_a); cl.releaseMemObject(ly[l].lo_b);
    }
    cl.releaseMemObject(d_ca); cl.releaseMemObject(d_cb); cl.releaseMemObject(d_hw);
    cl.releaseMemObject(d_hu); cl.releaseMemObject(d_hb); cl.releaseMemObject(d_pa); cl.releaseMemObject(d_pb);
    cl.releaseMemObject(d_one); cl.releaseMemObject(d_head);
    cl.releaseMemObject(d_x); cl.releaseMemObject(d_nx); cl.releaseMemObject(d_ym);
    cl.releaseMemObject(d_t1); cl.releaseMemObject(d_t2); cl.releaseMemObject(d_dl);
    cl.releaseMemObject(d_lr); cl.releaseMemObject(d_g); cl.releaseMemObject(d_u);
    cl.releaseMemObject(d_sw); cl.releaseMemObject(d_lg);
    cl.releaseMemObject(d_kl); cl.releaseMemObject(d_ek); cl.releaseMemObject(d_jp); cl.releaseMemObject(d_sig);
    cl.releaseKernel(k_qsg); cl.releaseKernel(k_img); cl.releaseKernel(k_g32); cl.releaseKernel(k_rn);
    cl.releaseKernel(k_ax); cl.releaseKernel(k_add); cl.releaseKernel(k_sw); cl.releaseKernel(k_pt);
    cl.releaseKernel(k_pnd); cl.releaseKernel(k_jp); cl.releaseKernel(k_sig);
    cl.releaseProgram(prog); cl.releaseCommandQueue(q); cl.releaseContext(ctx);
    free(h_emb); free(h_x0); free(h_one);
    return 0;
}
