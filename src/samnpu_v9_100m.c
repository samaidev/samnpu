#define _POSIX_C_SOURCE 200809L
#include "minicl.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* v9_100m: Unified 106.56M INT4 (uchar4, 50.81 MB, 94.9 GF/s) & INT2 (uchar, 25.41 MB, 118.4 GF/s)
 * + 553K FP32 LoRA, BATCH=8, lws=128, optional --1sided forward-difference MeZO.
 */
#define VOCAB_SIZE   256
#define MODEL_DIM    768
#define FFN_DIM      2048
#define NUM_LAYERS   15
#define LORA_RANK    8
#define LORA_SCALE   2.0f
#define BATCH        8

static const char* kKernelSrc =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#define WG_SIZE 128\n"
"\n"
"/* Winning INT4 kernel: uchar4 (8 nibbles/load), symmetric -7..7, deferred per-row scale, B=8 */\n"
"__kernel void gemm_i4_u4_b8(\n"
"    __global const uchar4* W4p, __global const float* Wscale,\n"
"    __global const half4* X4, __global float* Out, const int od, const int id4) {\n"
"  int row = (int)get_global_id(0); if (row >= od) return;\n"
"  int id8 = id4 >> 1;\n"
"  __global const uchar4* wr = W4p + row * id8;\n"
"  float sc = Wscale[row];\n"
"  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\n"
"  for (int k = 0; k < id8; ++k) {\n"
"    uchar4 p = wr[k];\n"
"    int k0 = k * 2; int k1 = k0 + 1;\n"
"    float4 w0 = (float4)((float)(p.x & 15) - 7.0f, (float)(p.x >> 4) - 7.0f,\n"
"                         (float)(p.y & 15) - 7.0f, (float)(p.y >> 4) - 7.0f);\n"
"    float4 w1 = (float4)((float)(p.z & 15) - 7.0f, (float)(p.z >> 4) - 7.0f,\n"
"                         (float)(p.w & 15) - 7.0f, (float)(p.w >> 4) - 7.0f);\n"
"    a0+=dot(w0,convert_float4(X4[0*id4+k0]))+dot(w1,convert_float4(X4[0*id4+k1]));\n"
"    a1+=dot(w0,convert_float4(X4[1*id4+k0]))+dot(w1,convert_float4(X4[1*id4+k1]));\n"
"    a2+=dot(w0,convert_float4(X4[2*id4+k0]))+dot(w1,convert_float4(X4[2*id4+k1]));\n"
"    a3+=dot(w0,convert_float4(X4[3*id4+k0]))+dot(w1,convert_float4(X4[3*id4+k1]));\n"
"    a4+=dot(w0,convert_float4(X4[4*id4+k0]))+dot(w1,convert_float4(X4[4*id4+k1]));\n"
"    a5+=dot(w0,convert_float4(X4[5*id4+k0]))+dot(w1,convert_float4(X4[5*id4+k1]));\n"
"    a6+=dot(w0,convert_float4(X4[6*id4+k0]))+dot(w1,convert_float4(X4[6*id4+k1]));\n"
"    a7+=dot(w0,convert_float4(X4[7*id4+k0]))+dot(w1,convert_float4(X4[7*id4+k1]));\n"
"  }\n"
"  Out[0*od+row]=a0*sc; Out[1*od+row]=a1*sc; Out[2*od+row]=a2*sc; Out[3*od+row]=a3*sc;\n"
"  Out[4*od+row]=a4*sc; Out[5*od+row]=a5*sc; Out[6*od+row]=a6*sc; Out[7*od+row]=a7*sc;\n"
"}\n"
"\n"
"/* Winning INT2 kernel: uchar (4 x 2-bit weights/byte), symmetric -1.5..+1.5, deferred scale, B=8 */\n"
"__kernel void gemm_i2_u1_b8(\n"
"    __global const uchar* W2p, __global const float* Wscale,\n"
"    __global const half4* X4, __global float* Out, const int od, const int id4) {\n"
"  int row = (int)get_global_id(0); if (row >= od) return;\n"
"  __global const uchar* wr = W2p + row * id4;\n"
"  float sc = Wscale[row];\n"
"  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\n"
"  for (int k = 0; k < id4; ++k) {\n"
"    uchar p = wr[k];\n"
"    float4 wv = (float4)((float)(p & 3) - 1.5f, (float)((p >> 2) & 3) - 1.5f,\n"
"                         (float)((p >> 4) & 3) - 1.5f, (float)((p >> 6) & 3) - 1.5f);\n"
"    a0+=dot(wv,convert_float4(X4[0*id4+k])); a1+=dot(wv,convert_float4(X4[1*id4+k]));\n"
"    a2+=dot(wv,convert_float4(X4[2*id4+k])); a3+=dot(wv,convert_float4(X4[3*id4+k]));\n"
"    a4+=dot(wv,convert_float4(X4[4*id4+k])); a5+=dot(wv,convert_float4(X4[5*id4+k]));\n"
"    a6+=dot(wv,convert_float4(X4[6*id4+k])); a7+=dot(wv,convert_float4(X4[7*id4+k]));\n"
"  }\n"
"  Out[0*od+row]=a0*sc; Out[1*od+row]=a1*sc; Out[2*od+row]=a2*sc; Out[3*od+row]=a3*sc;\n"
"  Out[4*od+row]=a4*sc; Out[5*od+row]=a5*sc; Out[6*od+row]=a6*sc; Out[7*od+row]=a7*sc;\n"
"}\n"
"\n"
"/* Unrolled FP32 LoRA GEMM, B=8 */\n"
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
"__kernel void rmsnorm_dual_b8(__global const float* X, __global const float* W, __global float* OutF, __global half* OutH, const int dim) {\n"
"  int b = (int)get_group_id(0); int lid = (int)get_local_id(0);\n"
"  __global const float* xb = X + b*dim;\n"
"  __global float* ofb = OutF + b*dim;\n"
"  __global half* ohb = OutH + b*dim;\n"
"  float acc=0.0f; for (int i=lid;i<dim;i+=WG_SIZE) acc+=xb[i]*xb[i];\n"
"  __local float red[WG_SIZE]; red[lid]=acc; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int s=WG_SIZE/2;s>0;s>>=1){ if(lid<s) red[lid]+=red[lid+s]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  float inv = rsqrt(red[0]/(float)dim + 1e-6f);\n"
"  for (int i=lid;i<dim;i+=WG_SIZE){ float v=xb[i]*inv*W[i]; ofb[i]=v; ohb[i]=(half)v; }\n"
"}\n"
"\n"
"__kernel void axpy_dual_f32(__global float* y, __global const float* x, __global half* yh, const float sc, const int n) {\n"
"  int i=(int)get_global_id(0); if(i<n){ float v=y[i]+sc*x[i]; y[i]=v; yh[i]=(half)v; }\n"
"}\n"
"\n"
"__kernel void add_f32(__global const float* a, __global const float* b, __global float* d, const int n) {\n"
"  int i=(int)get_global_id(0); if(i<n) d[i]=a[i]+b[i];\n"
"}\n"
"\n"
"__kernel void swiglu_to_h16(__global const float* g, __global const float* u, __global half* o, const int n) {\n"
"  int i=(int)get_global_id(0); if(i>=n) return;\n"
"  float gv=g[i]; float s=(gv<-40.0f)?0.0f:((gv>40.0f)?gv:(gv/(1.0f+exp(-gv)))); o[i]=(half)(s*u[i]);\n"
"}\n"
"\n"
"__kernel void perturb_f32(__global float* p, const int n, const uint seed, const float sc) {\n"
"  int i=(int)get_global_id(0); if(i>=n) return;\n"
"  uint x=seed^(uint)(i*747796405u+2891336453u); x^=x<<13; x^=x>>17; x^=x<<5;\n"
"  p[i]+=sc*(((float)(x&0x00FFFFFFu)/8388608.0f)-1.0f);\n"
"}\n";

static const char* kDefaultCorpus =
    "SamNPU v9 unifies INT4 uchar4 (94.9 GFLOPS) and INT2 (118.4 GFLOPS) 106M LLM LoRA MeZO training on Qualcomm Adreno 735. 中文和英文都可以直接字节分词训练。\n";

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static uint32_t xs32(uint32_t* s) { uint32_t x=*s; x^=x<<13; x^=x>>17; x^=x<<5; *s=x; return x; }
static float rand_u(uint32_t* s, float std) { return (((float)(xs32(s)&0x00FFFFFFu)/8388608.0f)-1.0f)*std; }

static int load_opencl(MiniCL* cl, const char** path) {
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
    return 0;
}

typedef struct { cl_mem w, sc; } QMat;

static QMat up_qmat(MiniCL* cl, cl_context ctx, int od, int id, int bits, uint32_t* rng, float std) {
    size_t n = (size_t)od * (size_t)id;
    size_t bytes = (bits == 2) ? (n / 4) : (n / 2);
    uint8_t* hp = (uint8_t*)malloc(bytes);
    float* hsc  = (float*)malloc((size_t)od * sizeof(float));
    if (bits == 2) {
        for (int r = 0; r < od; ++r) {
            hsc[r] = std / 1.5f;
            for (int k = 0; k < id; k += 4) {
                uint32_t v = xs32(rng);
                hp[((size_t)r * id + k) / 4] = (uint8_t)(v & 0xFFu);
            }
        }
    } else {
        for (int r = 0; r < od; ++r) {
            hsc[r] = std / 7.0f;
            for (int k = 0; k < id; k += 2) {
                int q0 = (int)(xs32(rng) % 15u); /* 0..14 -> -7..7 symmetric */
                int q1 = (int)(xs32(rng) % 15u);
                hp[((size_t)r * id + k) / 2] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            }
        }
    }
    cl_int e = 0;
    QMat m;
    m.w  = cl->createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, hp, &e);
    m.sc = cl->createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)od * sizeof(float), hsc, &e);
    free(hp); free(hsc);
    return m;
}

static cl_mem up_f32(MiniCL* cl, cl_context ctx, size_t n, uint32_t* rng, float std) {
    float* h = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) h[i] = (std > 0.0f) ? rand_u(rng, std) : 0.0f;
    cl_int e = 0;
    cl_mem b = cl->createBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, n * sizeof(float), h, &e);
    free(h); return b;
}

static void launch_q(MiniCL* cl, cl_command_queue q, cl_kernel k, QMat M, cl_mem X, cl_mem O, int od, int id) {
    int id4 = id / 4;
    size_t g = (size_t)od;
    size_t l = (g % 128 == 0) ? 128 : ((g % 64 == 0) ? 64 : 0);
    cl->setKernelArg(k, 0, sizeof(cl_mem), &M.w);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &M.sc);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &X);
    cl->setKernelArg(k, 3, sizeof(cl_mem), &O);
    cl->setKernelArg(k, 4, sizeof(int), &od);
    cl->setKernelArg(k, 5, sizeof(int), &id4);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, l ? &l : NULL, 0, NULL, NULL);
}

static void launch_f32(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem W, cl_mem X, cl_mem O, int od, int id) {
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

static void launch_rn_dual(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem X, cl_mem W, cl_mem OF, cl_mem OH, int dim) {
    size_t l = 128, g = (size_t)BATCH * l;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &X);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &W);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &OF);
    cl->setKernelArg(k, 3, sizeof(cl_mem), &OH);
    cl->setKernelArg(k, 4, sizeof(int), &dim);
    cl->enqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL);
}

static void launch_axpy_dual(MiniCL* cl, cl_command_queue q, cl_kernel k, cl_mem y, cl_mem x, cl_mem yh, float sc, int n) {
    size_t g = (size_t)n;
    cl->setKernelArg(k, 0, sizeof(cl_mem), &y);
    cl->setKernelArg(k, 1, sizeof(cl_mem), &x);
    cl->setKernelArg(k, 2, sizeof(cl_mem), &yh);
    cl->setKernelArg(k, 3, sizeof(float), &sc);
    cl->setKernelArg(k, 4, sizeof(int), &n);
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

static float host_ce(const float* lg, int v, int tgt) {
    float m = lg[0];
    for (int i = 1; i < v; ++i) if (lg[i] > m) m = lg[i];
    float s = 0.0f;
    for (int i = 0; i < v; ++i) s += expf(lg[i] - m);
    float p = expf(lg[tgt] - m) / (s > 0.0f ? s : 1.0f);
    return -logf(p > 1e-12f ? p : 1e-12f);
}

typedef struct {
    QMat wq, wk, wv, wo, wg, wu, wd;
    cl_mem lq_a, lq_b, lv_a, lv_b, lo_a, lo_b;
} Layer;

int main(int argc, char** argv) {
    int steps = 16;
    int bits = 4;
    int one_sided = 0;
    float lr = 0.02f;
    const char* data_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
        else if (strcmp(argv[i], "--1sided") == 0) one_sided = 1;
    }
    if (bits != 2 && bits != 4) bits = 4;

    unsigned char raw[4096]; memset(raw, 0, sizeof(raw));
    if (data_path) {
        FILE* f = fopen(data_path, "rb");
        if (f) { size_t nr = fread(raw, 1, sizeof(raw) - 1, f); (void)nr; fclose(f); }
        else strncpy((char*)raw, kDefaultCorpus, sizeof(raw) - 1);
    } else strncpy((char*)raw, kDefaultCorpus, sizeof(raw) - 1);
    size_t rlen = strlen((char*)raw);
    int toks[BATCH + 1];
    for (int i = 0; i < BATCH + 1; ++i) toks[i] = (int)raw[i % (rlen > 0 ? rlen : 1)];

    MiniCL cl; const char* lp = NULL;
    if (load_opencl(&cl, &lp) != 0) { fprintf(stderr, "OpenCL load failed\n"); return 1; }
    cl_platform_id plat = NULL; cl_uint np = 0;
    if (cl.getPlatformIDs(1, &plat, &np) != CL_SUCCESS || np == 0) return 2;
    cl_device_id dev = NULL; cl_uint nd = 0;
    if (cl.getDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || nd == 0) return 3;
    char dname[256] = {0}; cl_uint cu = 0; cl_ulong gm = 0;
    cl.getDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    cl.getDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    cl.getDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gm), &gm, NULL);

    cl_int err = 0;
    cl_context ctx = cl.createContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = cl.createCommandQueue(ctx, dev, 0, &err);
    const char* srcs[] = { kKernelSrc };
    cl_program prog = cl.createProgramWithSource(ctx, 1, srcs, NULL, &err);
    if (cl.buildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-mad-enable", NULL, NULL) != CL_SUCCESS) {
        char log[4096] = {0};
        cl.getProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        fprintf(stderr, "Build error:\n%s\n", log);
        return 4;
    }

    cl_kernel k_q   = cl.createKernel(prog, bits == 2 ? "gemm_i2_u1_b8" : "gemm_i4_u4_b8", &err);
    cl_kernel k_g32 = cl.createKernel(prog, "gemm_f32_b8", &err);
    cl_kernel k_rn  = cl.createKernel(prog, "rmsnorm_dual_b8", &err);
    cl_kernel k_ax  = cl.createKernel(prog, "axpy_dual_f32", &err);
    cl_kernel k_add = cl.createKernel(prog, "add_f32", &err);
    cl_kernel k_sw  = cl.createKernel(prog, "swiglu_to_h16", &err);
    cl_kernel k_pt  = cl.createKernel(prog, "perturb_f32", &err);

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

    cl_mem d_one = cl.createBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)MODEL_DIM * sizeof(float), h_one, &err);
    QMat d_head = up_qmat(&cl, ctx, VOCAB_SIZE, MODEL_DIM, bits, &rng, 0.04f);

    Layer ly[NUM_LAYERS];
    cl_mem lora_ptrs[NUM_LAYERS * 6];
    int lidx = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        ly[l].wq = up_qmat(&cl, ctx, MODEL_DIM, MODEL_DIM, bits, &rng, 0.03f);
        ly[l].wk = up_qmat(&cl, ctx, MODEL_DIM, MODEL_DIM, bits, &rng, 0.03f);
        ly[l].wv = up_qmat(&cl, ctx, MODEL_DIM, MODEL_DIM, bits, &rng, 0.03f);
        ly[l].wo = up_qmat(&cl, ctx, MODEL_DIM, MODEL_DIM, bits, &rng, 0.03f);
        ly[l].wg = up_qmat(&cl, ctx, FFN_DIM, MODEL_DIM, bits, &rng, 0.02f);
        ly[l].wu = up_qmat(&cl, ctx, FFN_DIM, MODEL_DIM, bits, &rng, 0.02f);
        ly[l].wd = up_qmat(&cl, ctx, MODEL_DIM, FFN_DIM, bits, &rng, 0.02f);
        ly[l].lq_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lq_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        ly[l].lv_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lv_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        ly[l].lo_a = up_f32(&cl, ctx, n_la, &rng, 0.04f);
        ly[l].lo_b = up_f32(&cl, ctx, n_la, &rng, 0.01f);
        lora_ptrs[lidx++] = ly[l].lq_a; lora_ptrs[lidx++] = ly[l].lq_b;
        lora_ptrs[lidx++] = ly[l].lv_a; lora_ptrs[lidx++] = ly[l].lv_b;
        lora_ptrs[lidx++] = ly[l].lo_a; lora_ptrs[lidx++] = ly[l].lo_b;
    }

    size_t base_p = n_vd * 2 + (size_t)NUM_LAYERS * (4 * n_dd + 3 * n_hd);
    size_t lora_p = (size_t)lidx * n_la;
    double base_mb = (double)base_p * ((double)bits / 8.0) / (1024.0 * 1024.0);
    printf("Loaded OpenCL: %s | Device: %s (CUs=%u, Mem=%.2f GiB)\n", lp, dname, cu, (double)gm / (1024.0*1024.0*1024.0));
    printf("Model: V=%d D=%d H=%d L=%d BATCH=%d | Base=%zu (%.2f MB INT%d) | LoRA=%zu (%.1f KB FP32)\n",
           VOCAB_SIZE, MODEL_DIM, FFN_DIM, NUM_LAYERS, BATCH, base_p, base_mb, bits, lora_p, (double)lora_p * 4.0 / 1024.0);

    size_t bd = (size_t)BATCH * MODEL_DIM;
    size_t bh = (size_t)BATCH * FFN_DIM;
    size_t bv = (size_t)BATCH * VOCAB_SIZE;
    cl_mem d_x   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_nx  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_nxh = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(uint16_t), NULL, &err);
    cl_mem d_t1  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_t1h = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(uint16_t), NULL, &err);
    cl_mem d_t2  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_dl  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bd * sizeof(float), NULL, &err);
    cl_mem d_lr  = cl.createBuffer(ctx, CL_MEM_READ_WRITE, (size_t)BATCH * LORA_RANK * sizeof(float), NULL, &err);
    cl_mem d_g   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    cl_mem d_u   = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(float), NULL, &err);
    cl_mem d_swh = cl.createBuffer(ctx, CL_MEM_READ_WRITE, bh * sizeof(uint16_t), NULL, &err);
    cl_mem d_lg  = cl.createBuffer(ctx, CL_MEM_WRITE_ONLY, bv * sizeof(float), NULL, &err);
    float* h_lg  = (float*)malloc(bv * sizeof(float));

    #define FORWARD_B8(OUT_L) do { \
        cl.enqueueWriteBuffer(q, d_x, CL_FALSE, 0, bd * sizeof(float), h_x0, 0, NULL, NULL); \
        for (int _l = 0; _l < NUM_LAYERS; ++_l) { \
            Layer* L = &ly[_l]; \
            launch_rn_dual(&cl, q, k_rn, d_x, d_one, d_nx, d_nxh, MODEL_DIM); \
            launch_q(&cl, q, k_q, L->wq, d_nxh, d_t1, MODEL_DIM, MODEL_DIM); \
            launch_f32(&cl, q, k_g32, L->lq_a, d_nx, d_lr, LORA_RANK, MODEL_DIM); \
            launch_f32(&cl, q, k_g32, L->lq_b, d_lr, d_dl, MODEL_DIM, LORA_RANK); \
            launch_axpy_dual(&cl, q, k_ax, d_t1, d_dl, d_t1h, LORA_SCALE, (int)bd); \
            launch_q(&cl, q, k_q, L->wo, d_t1h, d_t2, MODEL_DIM, MODEL_DIM); \
            launch_f32(&cl, q, k_g32, L->lo_a, d_t1, d_lr, LORA_RANK, MODEL_DIM); \
            launch_f32(&cl, q, k_g32, L->lo_b, d_lr, d_dl, MODEL_DIM, LORA_RANK); \
            launch_axpy_dual(&cl, q, k_ax, d_t2, d_dl, d_t1h, LORA_SCALE, (int)bd); \
            launch_elem(&cl, q, k_add, d_x, d_t2, d_x, (int)bd); \
            launch_rn_dual(&cl, q, k_rn, d_x, d_one, d_nx, d_nxh, MODEL_DIM); \
            launch_q(&cl, q, k_q, L->wg, d_nxh, d_g, FFN_DIM, MODEL_DIM); \
            launch_q(&cl, q, k_q, L->wu, d_nxh, d_u, FFN_DIM, MODEL_DIM); \
            launch_elem(&cl, q, k_sw, d_g, d_u, d_swh, (int)bh); \
            launch_q(&cl, q, k_q, L->wd, d_swh, d_t2, MODEL_DIM, FFN_DIM); \
            launch_elem(&cl, q, k_add, d_x, d_t2, d_x, (int)bd); \
        } \
        launch_rn_dual(&cl, q, k_rn, d_x, d_one, d_nx, d_nxh, MODEL_DIM); \
        launch_q(&cl, q, k_q, d_head, d_nxh, d_lg, VOCAB_SIZE, MODEL_DIM); \
        cl.enqueueReadBuffer(q, d_lg, CL_TRUE, 0, bv * sizeof(float), h_lg, 0, NULL, NULL); \
        float _tot = 0.0f; \
        for (int _b = 0; _b < BATCH; ++_b) _tot += host_ce(h_lg + _b * VOCAB_SIZE, VOCAB_SIZE, toks[_b + 1]); \
        OUT_L = _tot / (float)BATCH; \
    } while (0)

    float init_loss = 0.0f, final_loss = 0.0f;
    double tw0 = now_ms();
    FORWARD_B8(init_loss);
    double fwd_ms = now_ms() - tw0;

    uint32_t sd_gen = 20261222u;
    const float eps = 1e-3f, clip = 2.0f;
    float cur_base_loss = init_loss;
    double t0 = now_ms();
    for (int s = 0; s < steps; ++s) {
        uint32_t sd = xs32(&sd_gen);
        float g = 0.0f;
        if (one_sided) {
            for (int i = 0; i < lidx; ++i) launch_pt(&cl, q, k_pt, lora_ptrs[i], (int)n_la, sd, eps);
            float lp = 0.0f; FORWARD_B8(lp);
            for (int i = 0; i < lidx; ++i) launch_pt(&cl, q, k_pt, lora_ptrs[i], (int)n_la, sd, -eps);
            g = (lp - cur_base_loss) / eps;
            if (lp < cur_base_loss) cur_base_loss = lp;
        } else {
            for (int i = 0; i < lidx; ++i) launch_pt(&cl, q, k_pt, lora_ptrs[i], (int)n_la, sd, eps);
            float lp = 0.0f; FORWARD_B8(lp);
            for (int i = 0; i < lidx; ++i) launch_pt(&cl, q, k_pt, lora_ptrs[i], (int)n_la, sd, -2.0f * eps);
            float ln = 0.0f; FORWARD_B8(ln);
            for (int i = 0; i < lidx; ++i) launch_pt(&cl, q, k_pt, lora_ptrs[i], (int)n_la, sd, eps);
            g = (lp - ln) / (2.0f * eps);
        }
        if (g > clip) g = clip;
        if (g < -clip) g = -clip;
        float denom = (steps > 1) ? (float)(steps - 1) : 1.0f;
        float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * (float)s / denom));
        for (int i = 0; i < lidx; ++i) launch_pt(&cl, q, k_pt, lora_ptrs[i], (int)n_la, sd, -cur_lr * g);
        cl.finish(q);
    }
    double train_ms = now_ms() - t0;
    FORWARD_B8(final_loss);

    int fwd_per_step = one_sided ? 1 : 2;
    double fwd_tok_s = (double)(steps * BATCH * fwd_per_step) / (train_ms / 1000.0);
    double uniq_tok_s = (double)(steps * BATCH) / (train_ms / 1000.0);
    double eff_flops = 2.0 * (double)(NUM_LAYERS * (2*n_dd + 3*n_hd) + n_vd) * (double)(BATCH * fwd_per_step * steps);
    printf("V9_106M_INT%d_B8[%s]: init_loss=%.4f -> final_loss=%.4f | fwd_b8=%.1f ms | total=%.1f ms (%.1f ms/step) | fwd=%.1f tok/s | uniq=%.1f tok/s | %.1f GFLOPS\n",
           bits, one_sided ? "1sided" : "2sided", init_loss, final_loss, fwd_ms, train_ms, train_ms / (double)steps, fwd_tok_s, uniq_tok_s, eff_flops / (train_ms * 1e6));

    return 0;
}
