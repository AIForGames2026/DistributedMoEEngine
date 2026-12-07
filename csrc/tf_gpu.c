/* GPU matmuls (TASK-10) and attention (TASK-12) on the CUDA driver API. See include/tf_gpu.h. */
#include <cuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tf_gpu.h"

#define MAX_MAPS 8
#define TOKENS_PER_PASS 8 /* must match kernels.cu */
#define ATT_HD 128 /* must match kernels.cu */
#define ATT_QT 32
#define ATT_W_Q 64 /* tf_attention_wide */
#define ATT_W_SMEM ((2 * 64 * 132 + 64 * ATT_HD) * 4)
#define ATT_TC_Q 64 /* tf_attention_tc, with 2 threads per row */
#define ATT_DEC_ROWS 16 /* tf_attention_decode16 */
#define A2_HD 256 /* tf_attention256 (TASK-29) */
#define A2_QT 16
#define A2_SMEM ((A2_QT + 2 * 32) * A2_HD * 4)
#define T2_Q 64 /* tf_attention_tc256 */
#define T2_SMEM (4 * 32 * (A2_HD + 8) * 2)
#define DR_DK 128 /* tf_delta_rule */
#define MM_BM 128 /* tf_mm_q8 and tf_mm_f32 */
#define MM_BN 64
#define MV_TOK 8 /* tf_mv_q8 and tf_mv_f32 */
/* An expert with at most this many rows takes the matrix-vector (or 8-row Q4_K) kernels. */
#define SMALL_ROWS MV_TOK
#define TM_BM 64 /* tf_tm_q8 */
#define TM_BN 64
#define QF_TYPES 202 /* type ids below this: ggml's, and TASK-58's 200 and 201; blocks.cuh */
#define QF_BF16 30
/* Calls that move at most this much go through pinned memory and wait once. */
#define XFER_SMALL (1 << 20)
#define XFER_OUTS 8

/* TASK-54: head and state sizes with KDA and Mamba-2 kernels, and scratch buffers for one call. */
#define SSM_SIZES 4
static const int ssm_sizes[SSM_SIZES] = {16, 32, 64, 128};
#define SCRATCH 13
#define GA_B 64 /* must match parts.cuh */
/* Scores held at once; a call with more runs its tokens in batches. */
#define GA_SCORE_BYTES ((size_t)128 << 20)

struct tf_buf {
    CUdeviceptr p;
    size_t bytes;
};

/* A device copy of weights, known by their host address. */
struct tf_const {
    const void *host;
    size_t len;
    CUdeviceptr dev;
};

struct tf_gpu {
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction q8_0_matmul;
    CUfunction attention_merge;
    CUfunction silu_mul;
    CUfunction mm_q8, mm_f32, mv_q8, mv_f32, mv_gateup, gather, combine;
    /* Attention kernels, one of each per KV cache format (TASK-27): f32, bf16, fp8, bf16 keys with fp8 values. */
    CUfunction attention[4], attention_wide[4], attention_tc[4], attention_tc128[4], attention_dec8[4], attention_dec16[4];
    /* 256-dim heads (TASK-29): f32 and tensor-core kernels per format and their merge; a256_ok and
     * t256_ok once their shared memory is granted. */
    CUfunction attention256[4], attention_tc256[4], attention_merge256, delta_rule;
    int a256_ok, t256_ok;
    /* QSA (TASK-31): block scores, the kept blocks, and attention over them; with their inputs
     * (queries, indexer queries, tile tables, kept blocks), outputs, and scores. */
    CUfunction qsa_scores, qsa_topk, qsa_attention;
    CUdeviceptr qsa_in, qsa_out, qsa_sc;
    size_t qsa_in_bytes, qsa_out_bytes, qsa_sc_bytes;
    CUfunction tm_q8, rowscale, silu_rows;
    CUfunction q4k_grouped, q4k_grouped_wide, silu_mul_clamp, relu2, gelu_mul;
    /* TASK-36: matrix-vector and tensor-core kernels per ggml type id, where one exists. */
    CUfunction qmv[QF_TYPES], qtm[QF_TYPES];
    /* TF_MM_KERNEL: 1 the first Q8_0 kernel, 2 tiled f32 kernels, 0 tensor cores where they apply. */
    int mm_kernel;
    int tc_ok;
    /* 1: tf_attention, 0 or 2: tf_attention_wide when the device allows it (TF_ATT_KERNEL). */
    int att_kernel;
    int wide_ok;
    tf_gpu_info info;
    /* Scratch for inputs and outputs, grown on demand. */
    CUdeviceptr x;
    size_t x_bytes;
    CUdeviceptr y;
    size_t y_bytes;
    /* Attention: queries, outputs, tile tables, and the splits' partial results. */
    CUdeviceptr aq, aout, tiles, pm, pl, pacc;
    size_t aq_bytes, aout_bytes, tiles_bytes, pm_bytes, pl_bytes, pacc_bytes;
    /* Gated delta rule: per-token inputs and outputs. */
    CUdeviceptr dr_in, dr_out;
    size_t dr_in_bytes, dr_out_bytes;
    /* Experts: inputs, gate and up outputs, and results for a whole layer. */
    CUdeviceptr ex, eg, eu, ey, exg, eo, meta;
    size_t ex_bytes, eg_bytes, eu_bytes, ey_bytes, exg_bytes, eo_bytes, meta_bytes;
    /* Per-row input scales for the tensor-core matmul: inputs, and expert gate outputs. */
    CUdeviceptr up, up2;
    size_t up_bytes, up2_bytes;
    /* Host side of `meta`: weight tables and row maps, copied in one go. */
    unsigned char *host_meta;
    size_t host_meta_bytes;
    /* Pinned staging for small calls, and the outputs to hand back after the wait. */
    unsigned char *pin;
    int xfer_on, xfer_outs;
    size_t xfer_used;
    void *xfer_dst[XFER_OUTS];
    size_t xfer_off[XFER_OUTS], xfer_len[XFER_OUTS];
    /* TASK-54: any-size attention, MLA, KDA, Mamba-2 and gpt-oss's experts. */
    CUfunction ga_scores[3], ga_values[3], ga_softmax, ga_merge, dsa_reduce, regroup;
    CUfunction ssm_conv, ssm_shift, ssm_norm, kda_prepare, swiglu_oai, expert_bias;
    CUfunction kda_rule[SSM_SIZES], mamba_scan[SSM_SIZES];
    struct tf_buf scratch[SCRATCH];
    struct tf_const *consts;
    int n_consts, cap_consts;
    /* Regions registered in place (integrated) or copied (discrete). */
    void *registered[MAX_MAPS];
    CUdeviceptr copied[MAX_MAPS];
    int n_registered, n_copied;
};

static int fail(CUresult r, const char *what, char *err, size_t len)
{
    const char *s = NULL;
    cuGetErrorString(r, &s);
    if (err && len)
        snprintf(err, len, "%s: %s", what, s ? s : "unknown error");
    return -(int)r;
}

/* Values per block of each ggml type with kernels here (blocks.cuh), by type id; 0 for none. */
static const struct
{
    int type, qk;
    const char *name;
} qf_formats[] = {
    {1, 1, "f16"},        {30, 1, "bf16"},      {2, 32, "q4_0"},      {3, 32, "q4_1"},      {6, 32, "q5_0"},
    {7, 32, "q5_1"},      {8, 32, "q8_0"},      {10, 256, "q2_k"},    {11, 256, "q3_k"},    {12, 256, "q4_k"},
    {13, 256, "q5_k"},    {14, 256, "q6_k"},    {16, 256, "iq2_xxs"}, {17, 256, "iq2_xs"},  {22, 256, "iq2_s"},
    {18, 256, "iq3_xxs"}, {21, 256, "iq3_s"},   {19, 256, "iq1_s"},   {29, 256, "iq1_m"},   {20, 32, "iq4_nl"},
    {23, 256, "iq4_xs"},  {39, 32, "mxfp4"},    {40, 64, "nvfp4"},    {200, 32, "fp8"},     {201, 16, "nvfp4_f32"},
};

static int qf_qk(int type)
{
    for (size_t i = 0; i < sizeof qf_formats / sizeof qf_formats[0]; i++)
    {
        if (qf_formats[i].type == type)
        {
            return qf_formats[i].qk;
        }
    }
    return 0;
}

static CUresult load_parts(tf_gpu *g)
{
    static const char *const fmt[3] = {"f32", "bf16", "fp8"};
    const struct
    {
        CUfunction *f;
        const char *name;
    } one[] = {
        {&g->ga_softmax, "tf_ga_softmax"}, {&g->ga_merge, "tf_ga_merge"},       {&g->dsa_reduce, "tf_dsa_reduce"},
        {&g->regroup, "tf_regroup"},       {&g->ssm_conv, "tf_ssm_conv"},       {&g->ssm_shift, "tf_ssm_shift"},
        {&g->ssm_norm, "tf_ssm_norm"},     {&g->kda_prepare, "tf_kda_prepare"}, {&g->swiglu_oai, "tf_swiglu_oai"},
        {&g->expert_bias, "tf_expert_bias"}, {&g->mv_f32, "tf_mv_f32"},
    };
    CUresult r;
    char name[64];
    for (size_t i = 0; i < sizeof one / sizeof one[0]; i++)
    {
        if ((r = cuModuleGetFunction(one[i].f, g->mod, one[i].name)) != CUDA_SUCCESS)
        {
            return r;
        }
    }
    for (int i = 0; i < 3; i++)
    {
        snprintf(name, sizeof name, "tf_ga_scores_%s", fmt[i]);
        if ((r = cuModuleGetFunction(&g->ga_scores[i], g->mod, name)) != CUDA_SUCCESS)
        {
            return r;
        }
        snprintf(name, sizeof name, "tf_ga_values_%s", fmt[i]);
        if ((r = cuModuleGetFunction(&g->ga_values[i], g->mod, name)) != CUDA_SUCCESS)
        {
            return r;
        }
    }
    for (int i = 0; i < SSM_SIZES; i++)
    {
        snprintf(name, sizeof name, "tf_kda_rule_%d", ssm_sizes[i]);
        if ((r = cuModuleGetFunction(&g->kda_rule[i], g->mod, name)) != CUDA_SUCCESS)
        {
            return r;
        }
        snprintf(name, sizeof name, "tf_mamba_scan_%d", ssm_sizes[i]);
        if ((r = cuModuleGetFunction(&g->mamba_scan[i], g->mod, name)) != CUDA_SUCCESS)
        {
            return r;
        }
    }
    return CUDA_SUCCESS;
}

static CUresult load_formats(tf_gpu *g)
{
    for (size_t i = 0; i < sizeof qf_formats / sizeof qf_formats[0]; i++)
    {
        char name[64];
        const int t = qf_formats[i].type;
        CUresult r;
        snprintf(name, sizeof name, "tf_qmv_%s", qf_formats[i].name);
        if ((r = cuModuleGetFunction(&g->qmv[t], g->mod, name)) != CUDA_SUCCESS)
        {
            return r;
        }
        if (t != QF_BF16)
        {
            snprintf(name, sizeof name, "tf_qtm_%s", qf_formats[i].name);
            if ((r = cuModuleGetFunction(&g->qtm[t], g->mod, name)) != CUDA_SUCCESS)
            {
                return r;
            }
        }
    }
    return CUDA_SUCCESS;
}

int tf_gpu_open(tf_gpu **out, const void *fatbin, char *err, size_t err_len)
{
    *out = NULL;
    tf_gpu *g = calloc(1, sizeof *g);
    if (!g)
        return -1;
    CUresult r;
    if ((r = cuInit(0)) != CUDA_SUCCESS || (r = cuDeviceGet(&g->dev, 0)) != CUDA_SUCCESS) {
        free(g);
        return fail(r, "cuInit/cuDeviceGet", err, err_len);
    }
    if ((r = cuDevicePrimaryCtxRetain(&g->ctx, g->dev)) != CUDA_SUCCESS || (r = cuCtxSetCurrent(g->ctx)) != CUDA_SUCCESS) {
        free(g);
        return fail(r, "primary context", err, err_len);
    }
    cuDeviceGetName(g->info.name, sizeof g->info.name, g->dev);
    cuDeviceGetAttribute(&g->info.major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g->dev);
    cuDeviceGetAttribute(&g->info.minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g->dev);
    cuDeviceGetAttribute(&g->info.integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, g->dev);
    if ((r = cuModuleLoadData(&g->mod, fatbin)) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->q8_0_matmul, g->mod, "tf_q8_0_matmul")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->attention_merge, g->mod, "tf_attention_merge")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->silu_mul, g->mod, "tf_silu_mul")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->mm_q8, g->mod, "tf_mm_q8")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->mm_f32, g->mod, "tf_mm_f32")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->mv_q8, g->mod, "tf_mv_q8")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->mv_gateup, g->mod, "tf_mv_q8_gateup")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->gather, g->mod, "tf_gather")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->combine, g->mod, "tf_combine")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->tm_q8, g->mod, "tf_tm_q8")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->rowscale, g->mod, "tf_rowscale")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->silu_rows, g->mod, "tf_silu_rows")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->q4k_grouped, g->mod, "tf_q4k_grouped")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->q4k_grouped_wide, g->mod, "tf_q4k_grouped_wide")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->silu_mul_clamp, g->mod, "tf_silu_mul_clamp")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->gelu_mul, g->mod, "tf_gelu_mul")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->relu2, g->mod, "tf_relu2")) != CUDA_SUCCESS) {
        tf_gpu_close(g);
        return fail(r, "loading kernels", err, err_len);
    }
    static const char *const suffix[4] = {"", "_bf16", "_fp8", "_bf16_fp8"};
    static const char *const base[6] = {"tf_attention", "tf_attention_wide", "tf_attention_tc", "tf_attention_tc128",
                                        "tf_attention_decode8", "tf_attention_decode16"};
    for (int f = 0; f < 4; f++)
    {
        CUfunction *dst[6] = {&g->attention[f], &g->attention_wide[f], &g->attention_tc[f], &g->attention_tc128[f],
                              &g->attention_dec8[f], &g->attention_dec16[f]};
        for (int i = 0; i < 6; i++)
        {
            char name[64];
            snprintf(name, sizeof name, "%s%s", base[i], suffix[f]);
            if ((r = cuModuleGetFunction(dst[i], g->mod, name)) != CUDA_SUCCESS)
            {
                tf_gpu_close(g);
                return fail(r, "loading attention kernels", err, err_len);
            }
        }
    }
    for (int f = 0; f < 4; f++)
    {
        char name[64];
        char tc_name[64];
        snprintf(name, sizeof name, "tf_attention256%s", suffix[f]);
        snprintf(tc_name, sizeof tc_name, "tf_attention_tc256%s", suffix[f]);
        if ((r = cuModuleGetFunction(&g->attention256[f], g->mod, name)) != CUDA_SUCCESS ||
            (r = cuModuleGetFunction(&g->attention_tc256[f], g->mod, tc_name)) != CUDA_SUCCESS)
        {
            tf_gpu_close(g);
            return fail(r, "loading attention kernels", err, err_len);
        }
    }
    if ((r = cuModuleGetFunction(&g->attention_merge256, g->mod, "tf_attention_merge256")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->delta_rule, g->mod, "tf_delta_rule")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->qsa_scores, g->mod, "tf_qsa_scores")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->qsa_topk, g->mod, "tf_qsa_topk")) != CUDA_SUCCESS ||
        (r = cuModuleGetFunction(&g->qsa_attention, g->mod, "tf_qsa_attention")) != CUDA_SUCCESS)
    {
        tf_gpu_close(g);
        return fail(r, "loading kernels", err, err_len);
    }
    if ((r = load_parts(g)) != CUDA_SUCCESS)
    {
        tf_gpu_close(g);
        return fail(r, "loading kernels", err, err_len);
    }
    if ((r = load_formats(g)) != CUDA_SUCCESS)
    {
        tf_gpu_close(g);
        return fail(r, "loading block format kernels", err, err_len);
    }
    /* The wide and 256-dim kernels need more shared memory than the default 48 KB. */
    int optin = 0;
    cuDeviceGetAttribute(&optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, g->dev);
    g->a256_ok = optin >= A2_SMEM;
    for (int f = 0; f < 4; f++)
    {
        g->a256_ok = g->a256_ok && cuFuncSetAttribute(g->attention256[f], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                      A2_SMEM) == CUDA_SUCCESS;
    }
    g->t256_ok = optin >= T2_SMEM && g->info.major >= 8;
    for (int f = 0; f < 4; f++)
    {
        g->t256_ok = g->t256_ok && cuFuncSetAttribute(g->attention_tc256[f], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                      T2_SMEM) == CUDA_SUCCESS;
    }
    g->wide_ok = optin >= ATT_W_SMEM;
    for (int f = 0; f < 4; f++)
    {
        g->wide_ok = g->wide_ok && cuFuncSetAttribute(g->attention_wide[f], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                      ATT_W_SMEM) == CUDA_SUCCESS;
    }
    const char *k = getenv("TF_ATT_KERNEL");
    g->att_kernel = k ? atoi(k) : 0;
    const char *mk = getenv("TF_MM_KERNEL");
    g->mm_kernel = mk ? atoi(mk) : 0;
    /* f16 mma needs compute capability 8.0. */
    g->tc_ok = g->info.major >= 8;
    *out = g;
    return 0;
}

void tf_gpu_get_info(const tf_gpu *g, tf_gpu_info *info)
{
    *info = g->info;
}

static size_t device_bytes;

size_t tf_gpu_device_bytes(void)
{
    return device_bytes;
}

int tf_gpu_map(tf_gpu *g, void *host, size_t len, uint64_t *dev)
{
    CUresult r;
    if (g->info.integrated) {
        if (g->n_registered == MAX_MAPS)
            return -1;
        if ((r = cuMemHostRegister(host, len, CU_MEMHOSTREGISTER_DEVICEMAP)) != CUDA_SUCCESS)
            return -(int)r;
        CUdeviceptr p;
        if ((r = cuMemHostGetDevicePointer(&p, host, 0)) != CUDA_SUCCESS)
            return -(int)r;
        g->registered[g->n_registered++] = host;
        *dev = (uint64_t)p;
        return 0;
    }
    if (g->n_copied == MAX_MAPS)
        return -1;
    CUdeviceptr p;
    if ((r = cuMemAlloc(&p, len)) != CUDA_SUCCESS)
        return -(int)r;
    if ((r = cuMemcpyHtoD(p, host, len)) != CUDA_SUCCESS) {
        cuMemFree(p);
        return -(int)r;
    }
    device_bytes += len;
    g->copied[g->n_copied++] = p;
    *dev = (uint64_t)p;
    return 0;
}

static CUresult grow(CUdeviceptr *p, size_t *have, size_t want)
{
    if (*have >= want)
        return CUDA_SUCCESS;
    if (*p)
        cuMemFree(*p);
    device_bytes -= *have;
    *p = 0;
    *have = 0;
    CUresult r = cuMemAlloc(p, want);
    if (r == CUDA_SUCCESS)
    {
        *have = want;
        device_bytes += want;
    }
    return r;
}

static size_t align16(size_t n)
{
    return (n + 15) & ~(size_t)15;
}

/* Starts a call that moves `bytes` in all: small calls stage through pinned
 * memory with asynchronous copies, so the call waits only in xfer_end. */
static void xfer_begin(tf_gpu *g, size_t bytes)
{
    g->xfer_used = 0;
    g->xfer_outs = 0;
    g->xfer_on = 0;
    if (bytes > XFER_SMALL)
    {
        return;
    }
    if (!g->pin && cuMemAllocHost((void **)&g->pin, XFER_SMALL) != CUDA_SUCCESS)
    {
        g->pin = NULL;
        return;
    }
    g->xfer_on = 1;
}

static CUresult xfer_in(tf_gpu *g, CUdeviceptr dev, const void *src, size_t len)
{
    if (!g->xfer_on)
    {
        return cuMemcpyHtoD(dev, src, len);
    }
    unsigned char *at = g->pin + g->xfer_used;
    memcpy(at, src, len);
    g->xfer_used += align16(len);
    return cuMemcpyHtoDAsync(dev, at, len, 0);
}

static CUresult xfer_out(tf_gpu *g, void *dst, CUdeviceptr dev, size_t len)
{
    if (!g->xfer_on || g->xfer_outs == XFER_OUTS)
    {
        return cuMemcpyDtoH(dst, dev, len);
    }
    const int i = g->xfer_outs++;
    g->xfer_dst[i] = dst;
    g->xfer_off[i] = g->xfer_used;
    g->xfer_len[i] = len;
    g->xfer_used += align16(len);
    return cuMemcpyDtoHAsync(g->pin + g->xfer_off[i], dev, len, 0);
}

/* Waits for the call's copies and kernels, then hands back its outputs. */
static CUresult xfer_end(tf_gpu *g)
{
    if (!g->xfer_on)
    {
        return CUDA_SUCCESS;
    }
    CUresult r = cuStreamSynchronize(0);
    if (r != CUDA_SUCCESS)
    {
        return r;
    }
    for (int i = 0; i < g->xfer_outs; i++)
    {
        memcpy(g->xfer_dst[i], g->pin + g->xfer_off[i], g->xfer_len[i]);
    }
    g->xfer_on = 0;
    return CUDA_SUCCESS;
}

static CUresult launch_q8(tf_gpu *g, CUdeviceptr w, CUdeviceptr x, CUdeviceptr y, int rows, int cols, int n)
{
    void *args[] = {&w, &x, &y, &rows, &cols, &n};
    const unsigned threads = 256; /* 8 rows per block */
    const unsigned grid_x = (unsigned)((rows * 32 + threads - 1) / threads);
    const unsigned grid_y = (unsigned)((n + TOKENS_PER_PASS - 1) / TOKENS_PER_PASS);
    return cuLaunchKernel(g->q8_0_matmul, grid_x, grid_y, 1, threads, 1, 1, 0, 0, args, NULL);
}

/* Whether launch_mm uses the tensor-core kernel, which needs each input row's scale. */
static int use_tm(const tf_gpu *g, int format, int most)
{
    if (format >= TF_GPU_GGML)
    {
        return most > MV_TOK && g->tc_ok && g->qtm[format - TF_GPU_GGML];
    }
    return format == TF_GPU_Q8_0 && most > MV_TOK && g->mm_kernel == 0 && g->tc_ok;
}

/* y = W x for one matrix, or for a group where matrix z takes rows first[z] to first[z + 1] - 1
 * of x, with row scales `up` when use_tm. The kernel depends only on the format and the shape. */
static CUresult launch_mm(tf_gpu *g, int format, CUdeviceptr w0, CUdeviceptr wt, CUdeviceptr first, int groups,
                          int most, CUdeviceptr up, CUdeviceptr x, CUdeviceptr y, int rows, int cols)
{
    if (most <= 0)
    {
        return CUDA_SUCCESS;
    }
    if (format == TF_GPU_Q8_0 && g->mm_kernel == 1 && !wt)
    {
        return launch_q8(g, w0, x, y, rows, cols, most);
    }
    void *args[] = {&w0, &wt, &first, &x, &y, &rows, &cols, &most};
    if (format >= TF_GPU_GGML)
    {
        if (use_tm(g, format, most))
        {
            void *targs[] = {&w0, &wt, &first, &x, &y, &rows, &cols, &most, &up};
            return cuLaunchKernel(g->qtm[format - TF_GPU_GGML], (unsigned)((rows + TM_BM - 1) / TM_BM),
                                  (unsigned)((most + TM_BN - 1) / TM_BN), (unsigned)groups, 128, 1, 1, 0, 0, targs, NULL);
        }
        return cuLaunchKernel(g->qmv[format - TF_GPU_GGML], (unsigned)((rows + 7) / 8), 1, (unsigned)groups, 256, 1, 1, 0,
                              0, args, NULL);
    }
    if (format == TF_GPU_Q8_0 && most <= MV_TOK)
    {
        return cuLaunchKernel(g->mv_q8, (unsigned)((rows + 7) / 8), 1, (unsigned)groups, 256, 1, 1, 0, 0, args, NULL);
    }
    if (format == TF_GPU_F32 && most <= MV_TOK)
    {
        return cuLaunchKernel(g->mv_f32, (unsigned)((rows + 7) / 8), 1, (unsigned)groups, 256, 1, 1, 0, 0, args, NULL);
    }
    if (use_tm(g, format, most))
    {
        void *targs[] = {&w0, &wt, &first, &x, &y, &rows, &cols, &most, &up};
        return cuLaunchKernel(g->tm_q8, (unsigned)((rows + TM_BM - 1) / TM_BM), (unsigned)((most + TM_BN - 1) / TM_BN),
                              (unsigned)groups, 128, 1, 1, 0, 0, targs, NULL);
    }
    return cuLaunchKernel(format == TF_GPU_Q8_0 ? g->mm_q8 : g->mm_f32, (unsigned)((rows + MM_BM - 1) / MM_BM),
                          (unsigned)((most + MM_BN - 1) / MM_BN), (unsigned)groups, 256, 1, 1, 0, 0, args, NULL);
}

static int format_ok(int format, int cols)
{
    if (format >= TF_GPU_GGML && format < TF_GPU_GGML + QF_TYPES)
    {
        const int qk = qf_qk(format - TF_GPU_GGML);
        return qk > 0 && cols > 0 && cols % 32 == 0 && cols % qk == 0;
    }
    return (format == TF_GPU_Q8_0 || format == TF_GPU_F32) && cols > 0 && cols % 32 == 0;
}

int tf_gpu_matmul(tf_gpu *g, uint64_t w, int format, const float *x, int n, int rows, int cols, float *y)
{
    float *ys[1] = {y};
    return tf_gpu_matmuls(g, 1, &w, format, &rows, x, n, cols, ys);
}

int tf_gpu_q8_0_matmul(tf_gpu *g, uint64_t w, const float *x, int n, int rows, int cols, float *y)
{
    return tf_gpu_matmul(g, w, TF_GPU_Q8_0, x, n, rows, cols, y);
}

int tf_gpu_matmuls(tf_gpu *g, int count, const uint64_t *w, int format, const int *rows, const float *x, int n, int cols,
                   float *const *y)
{
    if (count <= 0 || n <= 0 || !format_ok(format, cols))
    {
        return -1;
    }
    size_t total = 0;
    for (int i = 0; i < count; i++)
    {
        if (rows[i] <= 0)
        {
            return -1;
        }
        total += (size_t)rows[i];
    }
    const size_t xb = (size_t)n * cols * sizeof(float);
    CUresult r;
    if ((r = grow(&g->x, &g->x_bytes, xb)) != CUDA_SUCCESS ||
        (r = grow(&g->y, &g->y_bytes, (size_t)n * total * sizeof(float))) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    xfer_begin(g, align16(xb) + count * 16 + (size_t)n * total * sizeof(float));
    if ((r = xfer_in(g, g->x, x, xb)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    if (use_tm(g, format, n))
    {
        void *sargs[] = {&g->x, &g->up, &n, &cols};
        if ((r = grow(&g->up, &g->up_bytes, (size_t)n * sizeof(float))) != CUDA_SUCCESS ||
            (r = cuLaunchKernel(g->rowscale, (unsigned)((n + 7) / 8), 1, 1, 256, 1, 1, 0, 0, sargs, NULL)) != CUDA_SUCCESS)
        {
            return -(int)r;
        }
    }
    CUdeviceptr out = g->y;
    for (int i = 0; i < count; i++)
    {
        if ((r = launch_mm(g, format, (CUdeviceptr)w[i], 0, 0, 1, n, g->up, g->x, out, rows[i], cols)) != CUDA_SUCCESS)
        {
            return -(int)r;
        }
        out += (size_t)n * rows[i] * sizeof(float);
    }
    out = g->y;
    for (int i = 0; i < count; i++)
    {
        const size_t yb = (size_t)n * rows[i] * sizeof(float);
        if ((r = xfer_out(g, y[i], out, yb)) != CUDA_SUCCESS)
        {
            return -(int)r;
        }
        out += yb;
    }
    if ((r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

static int run_experts(tf_gpu *g, int groups, const uint64_t *gate, const uint64_t *up, const uint64_t *down,
                       const uint64_t *bias, const int *first, const int *src, const int *inv, const float *w, const float *x,
                       int n, int k, int d, int f, float *y, int fmt, int fmt_down, float limit, int gelu)
{
    if (groups <= 0 || n <= 0 || k <= 0 || d <= 0 || f <= 0 || d % 32 || f % 32)
    {
        return -1;
    }
    // The tuned paths: Q8_0 without a SwiGLU clamp, and Q4_K (TASK-32). Anything else, mixed formats
    // included, takes the per-format kernels (TASK-36).
    // `gelu` (TASK-60) is 0 for none, 1 for the exact one and 2 for its tanh approximation.
    // Without a gate (TASK-50) the experts take the per-format kernels and a squared ReLU.
    const int gated = gate != NULL;
    const int q8 = gated && !bias && !gelu && fmt == TF_GPU_Q8_0 && fmt_down == TF_GPU_Q8_0 && limit <= 0;
    const int q4k = gated && !bias && !gelu && fmt == TF_GPU_Q4_K && fmt_down == TF_GPU_Q4_K;
    const int fg = fmt == TF_GPU_Q4_K ? TF_GPU_GGML + 12 : fmt, fd = fmt_down == TF_GPU_Q4_K ? TF_GPU_GGML + 12 : fmt_down;
    if ((q4k && (d % 256 || f % 256)) || (!q8 && !q4k && (fg == TF_GPU_F32 || fd == TF_GPU_F32 || !format_ok(fg, d) ||
                                                          !format_ok(fd, f))))
    {
        return -1;
    }
    const int rows = first[groups];
    if (rows <= 0)
    {
        return -1;
    }
    // Each expert's kernels follow its own row count, so how calls are grouped never changes the rounding.
    // Callers put the experts with at most SMALL_ROWS rows first; `small` counts them.
    int small = 0;
    while (small < groups && first[small + 1] - first[small] <= SMALL_ROWS)
    {
        small++;
    }
    int most_small = 0, most = 0, ordered = 1;
    for (int e = 0; e < groups; e++)
    {
        const int cnt = first[e + 1] - first[e];
        ordered = ordered && (e < small || cnt > SMALL_ROWS);
        if (e < small && cnt > most_small)
        {
            most_small = cnt;
        }
        if (e >= small && cnt > most)
        {
            most = cnt;
        }
    }
    if (!ordered)
    {
        // Unordered: the whole call takes the large experts' kernels, as before.
        small = 0;
        most = most > most_small ? most : most_small;
        most_small = 0;
    }
    const int large = groups - small, row0 = first[small];
    const size_t calls = (size_t)n * k;
    const size_t tables = (bias ? 6 : 3) * (size_t)groups * sizeof(uint64_t);
    const size_t meta = tables + ((size_t)groups + 1 + (size_t)rows * (bias ? 2 : 1) + calls) * sizeof(int) + calls * sizeof(float);
    const size_t xb = (size_t)n * d * sizeof(float), rb = (size_t)rows * d * sizeof(float);
    const size_t fb = (size_t)rows * f * sizeof(float);
    if (g->host_meta_bytes < meta)
    {
        free(g->host_meta);
        g->host_meta = malloc(meta);
        g->host_meta_bytes = g->host_meta ? meta : 0;
        if (!g->host_meta)
        {
            return -1;
        }
    }
    unsigned char *hm = g->host_meta;
    memcpy(hm, gated ? gate : up, groups * sizeof(uint64_t));
    memcpy(hm + groups * sizeof(uint64_t), up, groups * sizeof(uint64_t));
    memcpy(hm + 2 * groups * sizeof(uint64_t), down, groups * sizeof(uint64_t));
    if (bias)
    {
        memcpy(hm + 3 * groups * sizeof(uint64_t), bias, 3 * groups * sizeof(uint64_t));
    }
    size_t at = tables;
    memcpy(hm + at, first, (groups + 1) * sizeof(int));
    const size_t first_at = at;
    at += (groups + 1) * sizeof(int);
    memcpy(hm + at, src, rows * sizeof(int));
    const size_t src_at = at;
    at += rows * sizeof(int);
    memcpy(hm + at, inv, calls * sizeof(int));
    const size_t inv_at = at;
    at += calls * sizeof(int);
    memcpy(hm + at, w, calls * sizeof(float));
    const size_t w_at = at, owner_at = at + calls * sizeof(float);
    for (int e = 0; bias && e < groups; e++)
    {
        for (int i = first[e]; i < first[e + 1]; i++)
        {
            memcpy(hm + owner_at + (size_t)i * sizeof(int), &e, sizeof(int));
        }
    }
    CUresult r;
    if ((r = grow(&g->ex, &g->ex_bytes, xb)) != CUDA_SUCCESS || (r = grow(&g->exg, &g->exg_bytes, rb)) != CUDA_SUCCESS ||
        (r = grow(&g->eg, &g->eg_bytes, fb)) != CUDA_SUCCESS || (r = grow(&g->eu, &g->eu_bytes, fb)) != CUDA_SUCCESS ||
        (r = grow(&g->ey, &g->ey_bytes, rb)) != CUDA_SUCCESS || (r = grow(&g->eo, &g->eo_bytes, xb)) != CUDA_SUCCESS ||
        (r = grow(&g->meta, &g->meta_bytes, meta)) != CUDA_SUCCESS ||
        (r = grow(&g->up, &g->up_bytes, (size_t)rows * sizeof(float))) != CUDA_SUCCESS ||
        (r = grow(&g->up2, &g->up2_bytes, (size_t)rows * sizeof(float))) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    xfer_begin(g, 2 * align16(xb) + align16(meta));
    if ((r = xfer_in(g, g->ex, x, xb)) != CUDA_SUCCESS || (r = xfer_in(g, g->meta, hm, meta)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr gt = g->meta, ut = g->meta + groups * sizeof(uint64_t), dt = g->meta + 2 * groups * sizeof(uint64_t);
    CUdeviceptr dfirst = g->meta + first_at, dsrc = g->meta + src_at, dinv = g->meta + inv_at, dw = g->meta + w_at;
    void *gargs[] = {&g->ex, &dsrc, &g->exg, &d, &g->up};
    if ((r = cuLaunchKernel(g->gather, (unsigned)rows, 1, 1, 128, 1, 1, 0, 0, gargs, NULL)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    // The large experts' tables and rows start after the small ones'.
    CUdeviceptr gt2 = gt + small * sizeof(uint64_t), ut2 = ut + small * sizeof(uint64_t);
    CUdeviceptr dt2 = dt + small * sizeof(uint64_t), dfirst2 = dfirst + small * sizeof(int);
    CUdeviceptr eg2 = g->eg + (size_t)row0 * f * sizeof(float), eu2 = g->eu + (size_t)row0 * f * sizeof(float);
    CUdeviceptr up2 = g->up2 + (size_t)row0 * sizeof(float);
    if (q4k)
    {
        int count = rows * f;
        void *sa[] = {&g->eg, &g->eu, &count, &limit};
        CUfunction act = limit > 0 ? g->silu_mul_clamp : g->silu_mul;
        // Small experts take the 8-row kernel; the rest the wide one, whose blocks cover 32 rows.
        for (int pass = 0; pass < 2; pass++)
        {
            const int sets = pass == 0 ? small : large;
            if (sets == 0)
            {
                continue;
            }
            CUdeviceptr *tg = pass == 0 ? &gt : &gt2, *tu = pass == 0 ? &ut : &ut2, *tf = pass == 0 ? &dfirst : &dfirst2;
            const CUfunction mm = pass == 0 ? g->q4k_grouped : g->q4k_grouped_wide;
            const int span = pass == 0 ? 8 : 32;
            void *ga[] = {tg, tf, &g->exg, &g->eg, &f, &d};
            void *ua[] = {tu, tf, &g->exg, &g->eu, &f, &d};
            if ((r = cuLaunchKernel(mm, (unsigned)((f + span - 1) / span), 1, (unsigned)sets, 256, 1, 1, 0, 0, ga, NULL)) !=
                    CUDA_SUCCESS ||
                (r = cuLaunchKernel(mm, (unsigned)((f + span - 1) / span), 1, (unsigned)sets, 256, 1, 1, 0, 0, ua, NULL)) !=
                    CUDA_SUCCESS)
            {
                return -(int)r;
            }
        }
        if ((r = cuLaunchKernel(act, (unsigned)((count + 255) / 256), 1, 1, 256, 1, 1, 0, 0, sa, NULL)) != CUDA_SUCCESS)
        {
            return -(int)r;
        }
        for (int pass = 0; pass < 2; pass++)
        {
            const int sets = pass == 0 ? small : large;
            if (sets == 0)
            {
                continue;
            }
            CUdeviceptr *td = pass == 0 ? &dt : &dt2, *tf = pass == 0 ? &dfirst : &dfirst2;
            const CUfunction mm = pass == 0 ? g->q4k_grouped : g->q4k_grouped_wide;
            const int span = pass == 0 ? 8 : 32;
            void *da[] = {td, tf, &g->eg, &g->ey, &d, &f};
            if ((r = cuLaunchKernel(mm, (unsigned)((d + span - 1) / span), 1, (unsigned)sets, 256, 1, 1, 0, 0, da, NULL)) !=
                CUDA_SUCCESS)
            {
                return -(int)r;
            }
        }
    }
    else if (q8 && g->mm_kernel == 1)
    {
        for (int e = 0; e < groups; e++)
        {
            const int cnt = first[e + 1] - first[e];
            if (cnt <= 0)
            {
                continue;
            }
            const CUdeviceptr xe = g->exg + (size_t)first[e] * d * sizeof(float);
            const CUdeviceptr ge = g->eg + (size_t)first[e] * f * sizeof(float);
            const CUdeviceptr ue = g->eu + (size_t)first[e] * f * sizeof(float);
            const CUdeviceptr ye = g->ey + (size_t)first[e] * d * sizeof(float);
            int count = cnt * f;
            void *sargs[] = {(void *)&ge, (void *)&ue, &count};
            if ((r = launch_q8(g, (CUdeviceptr)gate[e], xe, ge, f, d, cnt)) != CUDA_SUCCESS ||
                (r = launch_q8(g, (CUdeviceptr)up[e], xe, ue, f, d, cnt)) != CUDA_SUCCESS ||
                (r = cuLaunchKernel(g->silu_mul, (unsigned)((count + 255) / 256), 1, 1, 256, 1, 1, 0, 0, sargs, NULL)) !=
                    CUDA_SUCCESS ||
                (r = launch_q8(g, (CUdeviceptr)down[e], ge, ye, d, f, cnt)) != CUDA_SUCCESS)
            {
                return -(int)r;
            }
        }
    }
    else if (q8)
    {
        // Small experts: the matrix-vector kernels, gate, up and SwiGLU fused.
        void *args[] = {&gt, &ut, &dfirst, &g->exg, &g->eg, &f, &d};
        if (small > 0 &&
            ((r = cuLaunchKernel(g->mv_gateup, (unsigned)((f + 7) / 8), 1, (unsigned)small, 256, 1, 1, 0, 0, args, NULL)) !=
                 CUDA_SUCCESS ||
             (r = launch_mm(g, TF_GPU_Q8_0, 0, dt, dfirst, small, most_small, 0, g->eg, g->ey, d, f)) != CUDA_SUCCESS))
        {
            return -(int)r;
        }
        // The rest: tiled kernels, with SwiGLU per row in between.
        void *sargs[] = {&eg2, &eu2, &f, &up2};
        if (large > 0 &&
            ((r = launch_mm(g, TF_GPU_Q8_0, 0, gt2, dfirst2, large, most, g->up, g->exg, g->eg, f, d)) != CUDA_SUCCESS ||
             (r = launch_mm(g, TF_GPU_Q8_0, 0, ut2, dfirst2, large, most, g->up, g->exg, g->eu, f, d)) != CUDA_SUCCESS ||
             (r = cuLaunchKernel(g->silu_rows, (unsigned)(rows - row0), 1, 1, 256, 1, 1, 0, 0, sargs, NULL)) !=
                 CUDA_SUCCESS ||
             (r = launch_mm(g, TF_GPU_Q8_0, 0, dt2, dfirst2, large, most, g->up2, g->eg, g->ey, d, f)) != CUDA_SUCCESS))
        {
            return -(int)r;
        }
    }
    else
    {
        // Gate and up, the SwiGLU over every row, the large experts' row scales, then down.
        int count = rows * f, large_rows = rows - row0;
        void *sa[] = {&g->eg, &g->eu, &count, &limit};
        void *ra[] = {&eg2, &up2, &large_rows, &f};
        int approx = gelu == 2;
        void *la[] = {&g->eg, &g->eu, &count, &approx};
        const CUfunction act = !gated ? g->relu2 : gelu ? g->gelu_mul : limit > 0 ? g->silu_mul_clamp : g->silu_mul;
        CUdeviceptr gb = gt + 3 * groups * sizeof(uint64_t), ub = gb + groups * sizeof(uint64_t), db = ub + groups * sizeof(uint64_t);
        CUdeviceptr owner = g->meta + owner_at;
        void *oa[] = {&g->eg, &g->eu, &gb, &ub, &owner, &f, &limit};
        void *ba[] = {&g->ey, &db, &owner, &d};
        if ((gated && small > 0 &&
             (r = launch_mm(g, fg, 0, gt, dfirst, small, most_small, 0, g->exg, g->eg, f, d)) != CUDA_SUCCESS) ||
            (small > 0 &&
             (r = launch_mm(g, fg, 0, ut, dfirst, small, most_small, 0, g->exg, g->eu, f, d)) != CUDA_SUCCESS) ||
            (gated && large > 0 &&
             (r = launch_mm(g, fg, 0, gt2, dfirst2, large, most, g->up, g->exg, g->eg, f, d)) != CUDA_SUCCESS) ||
            (large > 0 &&
             (r = launch_mm(g, fg, 0, ut2, dfirst2, large, most, g->up, g->exg, g->eu, f, d)) != CUDA_SUCCESS) ||
            (r = bias ? cuLaunchKernel(g->swiglu_oai, (unsigned)rows, 1, 1, 256, 1, 1, 0, 0, oa, NULL)
                      : cuLaunchKernel(act, (unsigned)((count + 255) / 256), 1, 1, 256, 1, 1, 0, 0, gelu ? la : sa, NULL)) != CUDA_SUCCESS ||
            (large > 0 && (r = cuLaunchKernel(g->rowscale, (unsigned)((large_rows + 7) / 8), 1, 1, 256, 1, 1, 0, 0, ra,
                                              NULL)) != CUDA_SUCCESS) ||
            (small > 0 &&
             (r = launch_mm(g, fd, 0, dt, dfirst, small, most_small, 0, g->eg, g->ey, d, f)) != CUDA_SUCCESS) ||
            (large > 0 &&
             (r = launch_mm(g, fd, 0, dt2, dfirst2, large, most, g->up2, g->eg, g->ey, d, f)) != CUDA_SUCCESS) ||
            (bias && (r = cuLaunchKernel(g->expert_bias, (unsigned)rows, 1, 1, 256, 1, 1, 0, 0, ba, NULL)) != CUDA_SUCCESS))
        {
            return -(int)r;
        }
    }
    void *cargs[] = {&g->ey, &dinv, &dw, &g->eo, &k, &d};
    if ((r = cuLaunchKernel(g->combine, (unsigned)n, 1, 1, 256, 1, 1, 0, 0, cargs, NULL)) != CUDA_SUCCESS ||
        (r = xfer_out(g, y, g->eo, xb)) != CUDA_SUCCESS || (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

int tf_gpu_experts(tf_gpu *g, int groups, const uint64_t *gate, const uint64_t *up, const uint64_t *down,
                   const int *first, const int *src, const int *inv, const float *w, const float *x, int n, int k,
                   int d, int f, float *y, int fmt, int fmt_down, float limit)
{
    return run_experts(g, groups, gate, up, down, NULL, first, src, inv, w, x, n, k, d, f, y, fmt, fmt_down, limit, 0);
}

int tf_gpu_experts_gelu(tf_gpu *g, int groups, const uint64_t *gate, const uint64_t *up, const uint64_t *down,
                        const int *first, const int *src, const int *inv, const float *w, const float *x, int n, int k,
                        int d, int f, float *y, int fmt, int fmt_down, int approx)
{
    if (!gate)
    {
        return -1;
    }
    return run_experts(g, groups, gate, up, down, NULL, first, src, inv, w, x, n, k, d, f, y, fmt, fmt_down, 0.0f, approx ? 2 : 1);
}

int tf_gpu_experts_oai(tf_gpu *g, int groups, const uint64_t *gate, const uint64_t *up, const uint64_t *down,
                       const uint64_t *bias, const int *first, const int *src, const int *inv, const float *w, const float *x,
                       int n, int k, int d, int f, float *y, int fmt, int fmt_down, float limit)
{
    if (!gate || !bias)
    {
        return -1;
    }
    return run_experts(g, groups, gate, up, down, bias, first, src, inv, w, x, n, k, d, f, y, fmt, fmt_down, limit, 0);
}

int tf_gpu_alloc_host(tf_gpu *g, size_t len, void **host, uint64_t *dev)
{
    (void)g;
    CUresult r;
    if ((r = cuMemAllocHost(host, len)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr p;
    if ((r = cuMemHostGetDevicePointer(&p, *host, 0)) != CUDA_SUCCESS)
    {
        cuMemFreeHost(*host);
        return -(int)r;
    }
    *dev = (uint64_t)p;
    return 0;
}

void tf_gpu_free_host(tf_gpu *g, void *host)
{
    (void)g;
    cuMemFreeHost(host);
}

int tf_gpu_register(tf_gpu *g, void *host, size_t len, uint64_t *dev)
{
    CUresult r;
    if ((r = cuMemHostRegister(host, len, CU_MEMHOSTREGISTER_DEVICEMAP)) != CUDA_SUCCESS)
        return -(int)r;
    CUdeviceptr p;
    if ((r = cuMemHostGetDevicePointer(&p, host, 0)) != CUDA_SUCCESS) {
        cuMemHostUnregister(host);
        return -(int)r;
    }
    (void)g;
    *dev = (uint64_t)p;
    return 0;
}

void tf_gpu_unregister(tf_gpu *g, void *host)
{
    (void)g;
    cuMemHostUnregister(host);
}

int tf_gpu_attention(tf_gpu *g, const float *q, int n, int pos0, int heads, int kv_heads, int kvd, float scale,
                     const uint64_t *tiles_k, const uint64_t *tiles_v, int tiles, int splits, float *out, int fmt, int hd)
{
    if (n <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || tiles <= 0 || splits <= 0 || fmt < 0 || fmt > 3 ||
        (hd != ATT_HD && !(hd == A2_HD && g->a256_ok)))
        return -1;
    const int rows = n * (heads / kv_heads);
    const size_t qb = (size_t)n * heads * hd * sizeof(float);
    const size_t tb = (size_t)tiles * sizeof(uint64_t);
    const size_t parts = (size_t)splits * kv_heads * rows;
    CUresult r;
    if ((r = grow(&g->aq, &g->aq_bytes, qb)) != CUDA_SUCCESS || (r = grow(&g->aout, &g->aout_bytes, qb)) != CUDA_SUCCESS ||
        (r = grow(&g->tiles, &g->tiles_bytes, 2 * tb)) != CUDA_SUCCESS ||
        (r = grow(&g->pm, &g->pm_bytes, parts * sizeof(float))) != CUDA_SUCCESS ||
        (r = grow(&g->pl, &g->pl_bytes, parts * sizeof(float))) != CUDA_SUCCESS ||
        (r = grow(&g->pacc, &g->pacc_bytes, parts * hd * sizeof(float))) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    xfer_begin(g, 2 * align16(qb) + 2 * align16(tb));
    if ((r = xfer_in(g, g->aq, q, qb)) != CUDA_SUCCESS || (r = xfer_in(g, g->tiles, tiles_k, tb)) != CUDA_SUCCESS ||
        (r = xfer_in(g, g->tiles + tb, tiles_v, tb)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr tk = g->tiles, tv = g->tiles + tb;
    int per_split = (tiles + splits - 1) / splits;
    /* Tensor cores for prefill, the decode kernel for a few rows, else the wide
     * kernel. The choice depends only on the shape. */
    int which = g->att_kernel;
    if (!which)
    {
        which = rows <= ATT_DEC_ROWS ? 5 : !g->tc_ok ? 2 : rows >= 2 * ATT_TC_Q ? 4 : rows >= ATT_TC_Q ? 3 : 2;
    }
    const int dec = which == 5 && rows <= ATT_DEC_ROWS;
    const int tc = (which == 3 || which == 4) && g->tc_ok;
    const int tc_rows = which == 4 ? 2 * ATT_TC_Q : ATT_TC_Q;
    const int wide = !tc && !dec && which != 1 && g->wide_ok;
    if (wide)
    {
        per_split += per_split & 1;
    }
    void *args[] = {&g->aq, &tk, &tv, &g->pm, &g->pl, &g->pacc, &n, &pos0, &heads, &kv_heads, &kvd, &per_split, &scale};
    /* 256-dim heads: tensor cores (also faster for decode) unless TF_ATT_KERNEL picks 1, 2 or 5. */
    const int tc256 = g->t256_ok && (!g->att_kernel || which == 3 || which == 4);
    if (hd == A2_HD && tc256)
    {
        r = cuLaunchKernel(g->attention_tc256[fmt], (unsigned)((rows + T2_Q - 1) / T2_Q), (unsigned)kv_heads, (unsigned)splits,
                           256, 1, 1, T2_SMEM, 0, args, NULL);
    }
    else if (hd == A2_HD)
    {
        r = cuLaunchKernel(g->attention256[fmt], (unsigned)((rows + A2_QT - 1) / A2_QT), (unsigned)kv_heads, (unsigned)splits,
                           256, 1, 1, A2_SMEM, 0, args, NULL);
    }
    else if (dec)
    {
        r = cuLaunchKernel(rows <= 8 ? g->attention_dec8[fmt] : g->attention_dec16[fmt], 1, (unsigned)kv_heads, (unsigned)splits, 128,
                           1, 1, 0, 0, args, NULL);
    }
    else if (tc)
    {
        r = cuLaunchKernel(which == 4 ? g->attention_tc128[fmt] : g->attention_tc[fmt], (unsigned)((rows + tc_rows - 1) / tc_rows),
                           (unsigned)kv_heads, (unsigned)splits, 2 * tc_rows, 1, 1, 0, 0, args, NULL);
    }
    else
    {
        const int qt = wide ? ATT_W_Q : ATT_QT;
        r = cuLaunchKernel(wide ? g->attention_wide[fmt] : g->attention[fmt], (unsigned)((rows + qt - 1) / qt), (unsigned)kv_heads,
                           (unsigned)splits, 256, 1, 1, wide ? ATT_W_SMEM : 0, 0, args, NULL);
    }
    if (r != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    void *margs[] = {&g->pm, &g->pl, &g->pacc, &g->aout, &n, &heads, &kv_heads, &splits};
    if ((r = cuLaunchKernel(hd == A2_HD ? g->attention_merge256 : g->attention_merge, (unsigned)rows, (unsigned)kv_heads, 1,
                            (unsigned)hd, 1, 1, 0, 0, margs, NULL)) != CUDA_SUCCESS ||
        (r = xfer_out(g, out, g->aout, qb)) != CUDA_SUCCESS || (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

int tf_gpu_delta_rule(tf_gpu *g, const float *mixed, const float *beta, const float *decay, int n, int cd, int kh, int dk,
                      int vh, int dv, int grouped, uint64_t state, float *core)
{
    if (n <= 0 || dk != DR_DK || kh <= 0 || vh % kh || dv <= 0 || dv > 256 || !state)
        return -1;
    const size_t mb = (size_t)n * cd * sizeof(float), hb = (size_t)n * vh * sizeof(float);
    const size_t ob = (size_t)n * vh * dv * sizeof(float);
    CUresult r;
    if ((r = grow(&g->dr_in, &g->dr_in_bytes, align16(mb) + 2 * align16(hb))) != CUDA_SUCCESS ||
        (r = grow(&g->dr_out, &g->dr_out_bytes, ob)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr dm = g->dr_in, db = g->dr_in + align16(mb), dd = db + align16(hb);
    xfer_begin(g, align16(mb) + 2 * align16(hb) + align16(ob));
    if ((r = xfer_in(g, dm, mixed, mb)) != CUDA_SUCCESS || (r = xfer_in(g, db, beta, hb)) != CUDA_SUCCESS ||
        (r = xfer_in(g, dd, decay, hb)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr st = (CUdeviceptr)state;
    void *args[] = {&dm, &db, &dd, &st, &g->dr_out, &n, &cd, &kh, &vh, &dv, &grouped};
    if ((r = cuLaunchKernel(g->delta_rule, (unsigned)vh, 1, 1, (unsigned)dv, 1, 1, 0, 0, args, NULL)) != CUDA_SUCCESS ||
        (r = xfer_out(g, core, g->dr_out, ob)) != CUDA_SUCCESS || (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

/* Queries scored and their blocks chosen per pass, which bounds the score scratch. */
#define QSA_BATCH 256

int tf_gpu_qsa(tf_gpu *g, const float *q, const float *iq, int n, int pos0, int heads, int kv_heads, int kvd, int ih, int dim,
               int bsize, int top, float scale, uint64_t blocks, const uint64_t *tiles_k, const uint64_t *tiles_v, int tiles,
               float *out, int *kept)
{
    if (n <= 0 || kv_heads <= 0 || heads % kv_heads || heads / kv_heads > 16 || kvd != kv_heads * 256 || ih * dim > 512 ||
        dim > 128 || bsize <= 0 || top <= 0 || !blocks || tiles <= 0)
        return -1;
    const int nb = (pos0 + n) / bsize;
    const size_t qb = (size_t)n * heads * 256 * sizeof(float), iqb = (size_t)n * ih * dim * sizeof(float);
    const size_t tb = (size_t)tiles * sizeof(uint64_t), sb = (size_t)n * top * sizeof(int);
    const size_t scb = (size_t)QSA_BATCH * (nb > 0 ? nb : 1) * sizeof(float);
    CUresult r;
    if ((r = grow(&g->qsa_in, &g->qsa_in_bytes, align16(qb) + align16(iqb) + 2 * align16(tb) + align16(sb))) != CUDA_SUCCESS ||
        (r = grow(&g->qsa_out, &g->qsa_out_bytes, qb)) != CUDA_SUCCESS || (r = grow(&g->qsa_sc, &g->qsa_sc_bytes, scb)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr dq = g->qsa_in, diq = dq + align16(qb), dtk = diq + align16(iqb), dtv = dtk + align16(tb), dsel = dtv + align16(tb);
    if ((r = cuMemcpyHtoD(dq, q, qb)) != CUDA_SUCCESS || (r = cuMemcpyHtoD(diq, iq, iqb)) != CUDA_SUCCESS ||
        (r = cuMemcpyHtoD(dtk, tiles_k, tb)) != CUDA_SUCCESS || (r = cuMemcpyHtoD(dtv, tiles_v, tb)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr bl = (CUdeviceptr)blocks;
    const float iscale = 1.0f / sqrtf((float)dim);
    for (int q0 = 0; q0 < n; q0 += QSA_BATCH)
    {
        int nq = n - q0 < QSA_BATCH ? n - q0 : QSA_BATCH;
        /* A batch whose last query keeps every block needs no scores. */
        if ((pos0 + q0 + nq) / bsize <= top)
            continue;
        void *sargs[] = {&diq, &bl, &g->qsa_sc, &nq, &q0, &pos0, &ih, &dim, &bsize, (void *)&nb, (void *)&iscale};
        if ((r = cuLaunchKernel(g->qsa_scores, (unsigned)((nb + 31) / 32), (unsigned)((nq + 7) / 8), 1, 256, 1, 1, 0, 0, sargs,
                                NULL)) != CUDA_SUCCESS)
            return -(int)r;
        CUdeviceptr ds = dsel + (size_t)q0 * top * sizeof(int);
        void *targs[] = {&g->qsa_sc, &ds, &q0, &pos0, &bsize, &top, (void *)&nb};
        if ((r = cuLaunchKernel(g->qsa_topk, (unsigned)nq, 1, 1, 256, 1, 1, 0, 0, targs, NULL)) != CUDA_SUCCESS)
            return -(int)r;
    }
    void *aargs[] = {&dq, &dtk, &dtv, &dsel, &g->qsa_out, &pos0, &heads, &kv_heads, &kvd, &bsize, &top, &scale};
    if ((r = cuLaunchKernel(g->qsa_attention, (unsigned)n, (unsigned)kv_heads, 1, 256, 1, 1, 0, 0, aargs, NULL)) != CUDA_SUCCESS ||
        (r = cuMemcpyDtoH(out, g->qsa_out, qb)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    if (kept && (r = cuMemcpyDtoH(kept, dsel, sb)) != CUDA_SUCCESS)
        return -(int)r;
    return 0;
}

/* Scratch buffer i of a TASK-54 call, at least `bytes` long. */
static CUresult scratch(tf_gpu *g, int i, size_t bytes, CUdeviceptr *out)
{
    CUresult r = grow(&g->scratch[i].p, &g->scratch[i].bytes, bytes);
    *out = g->scratch[i].p;
    return r;
}

/* A device copy of weights that stay as they are, made the first time `host` is seen. */
static CUresult constant(tf_gpu *g, const float *host, size_t count, CUdeviceptr *out)
{
    const size_t len = count * sizeof(float);
    for (int i = 0; i < g->n_consts; i++)
    {
        if (g->consts[i].host == host && g->consts[i].len == len)
        {
            *out = g->consts[i].dev;
            return CUDA_SUCCESS;
        }
    }
    if (g->n_consts == g->cap_consts)
    {
        const int cap = g->cap_consts ? 2 * g->cap_consts : 256;
        struct tf_const *more = realloc(g->consts, cap * sizeof *more);
        if (!more)
        {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        g->consts = more;
        g->cap_consts = cap;
    }
    CUresult r;
    CUdeviceptr p;
    if ((r = cuMemAlloc(&p, len)) != CUDA_SUCCESS)
    {
        return r;
    }
    if ((r = cuMemcpyHtoD(p, host, len)) != CUDA_SUCCESS)
    {
        cuMemFree(p);
        return r;
    }
    device_bytes += len;
    g->consts[g->n_consts].host = host;
    g->consts[g->n_consts].len = len;
    g->consts[g->n_consts].dev = p;
    g->n_consts++;
    *out = p;
    return CUDA_SUCCESS;
}

static CUresult launch(CUfunction f, int x, int y, int z, int threads, void **args)
{
    return cuLaunchKernel(f, (unsigned)x, (unsigned)y, (unsigned)z, (unsigned)threads, 1, 1, 0, 0, args, NULL);
}

static CUresult row_scales(tf_gpu *g, CUdeviceptr x, int n, int cols, CUdeviceptr up)
{
    void *a[] = {&x, &up, &n, &cols};
    return launch(g->rowscale, (n + 7) / 8, 1, 1, 256, a);
}

/* y = W x for n rows, whose scales go into `up` first if the kernel needs them and they are not there. */
static CUresult mm(tf_gpu *g, const tf_gpu_mat *m, CUdeviceptr x, CUdeviceptr y, int n, CUdeviceptr up, int scaled)
{
    CUresult r;
    if (use_tm(g, m->format, n) && !scaled && (r = row_scales(g, x, n, m->cols, up)) != CUDA_SUCCESS)
    {
        return r;
    }
    return launch_mm(g, m->format, (CUdeviceptr)m->dev, 0, 0, 1, n, up, x, y, m->rows, m->cols);
}

static int mat_ok(const tf_gpu_mat *m)
{
    return m->dev && m->rows > 0 && format_ok(m->format, m->cols);
}

/* One softmax attention of queries on the device over a cache read through tile tables. */
struct attend
{
    CUdeviceptr q, tiles_k, tiles_v, sinks, sel, out;
    int n, pos0, heads, kv_heads, kvd, kd, vd, fk, fv, window, top, pool, temp_after;
    float scale, cap;
};

static int round_up(int v, int to)
{
    return (v + to - 1) / to * to;
}

/* Uses scratch 0 (scores) and 1 (parts). Batches and splits depend only on the shape. */
static CUresult run_attend(tf_gpu *g, const struct attend *a)
{
    CUresult r;
    for (int t0 = 0; t0 < a->n;)
    {
        /* Positions before every window of this batch are left out, by whole tiles. */
        const int seen = a->pos0 + t0 + 1;
        const int skip = a->window > 0 && seen > a->window ? (seen - a->window) / 32 : 0;
        int pos0 = a->pos0 + t0 - skip * 32;
        const int most = a->top > 0 ? (a->top + 1) * a->pool : 0;
        int m = a->n - t0, stride;
        for (;;)
        {
            stride = pos0 + m;
            if (a->sel && stride > most)
            {
                stride = most;
            }
            stride = round_up(stride, GA_B);
            if (m == 1 || (size_t)m * a->heads * stride * sizeof(float) <= GA_SCORE_BYTES)
            {
                break;
            }
            m = (m + 1) / 2;
        }
        int heads = a->heads, kv_heads = a->kv_heads, kvd = a->kvd, kd = a->kd, vd = a->vd, window = a->window;
        int top = a->top, pool = a->pool, fixed = 0, temp_after = a->temp_after;
        const int group = heads / kv_heads, rows = m * group;
        const int grid = a->sel ? m * ((group + GA_B - 1) / GA_B) : (rows + GA_B - 1) / GA_B;
        const int dblocks = (vd + GA_B - 1) / GA_B, blocks = grid * kv_heads * dblocks;
        int splits = (128 + blocks - 1) / blocks;
        splits = splits > stride / 512 ? stride / 512 : splits;
        splits = splits < 1 ? 1 : splits > 64 ? 64 : splits;
        int per = round_up((stride + splits - 1) / splits, GA_B);
        CUdeviceptr s, part;
        if ((r = scratch(g, 0, (size_t)m * heads * stride * sizeof(float), &s)) != CUDA_SUCCESS ||
            (r = scratch(g, 1, splits > 1 ? (size_t)splits * m * heads * vd * sizeof(float) : 16, &part)) != CUDA_SUCCESS)
        {
            return r;
        }
        CUdeviceptr q = a->q + (size_t)t0 * heads * kd * sizeof(float), out = a->out + (size_t)t0 * heads * vd * sizeof(float);
        CUdeviceptr tk = a->tiles_k + skip * sizeof(uint64_t), tv = a->tiles_v + skip * sizeof(uint64_t);
        CUdeviceptr sel = a->sel ? a->sel + (size_t)t0 * top * sizeof(int) : 0, sinks = a->sinks;
        CUdeviceptr to = splits > 1 ? part : out;
        float scale = a->scale, cap = a->cap;
        void *sa[] = {&q, &tk, &s, &m, &pos0, &heads, &kv_heads, &kvd, &kd, &stride, &sel, &top, &pool, &fixed};
        void *pa[] = {&s, &sinks, &m, &pos0, &heads, &kv_heads, &stride, &scale, &cap, &window, &sel, &top, &pool, &temp_after};
        void *va[] = {&s, &tv, &to, &m, &pos0, &heads, &kv_heads, &kvd, &kd, &vd, &stride, &sel, &top, &pool, &splits, &per};
        void *ma[] = {&part, &out, &m, &heads, &kv_heads, &vd, &splits};
        if ((r = launch(g->ga_scores[a->fk], grid, kv_heads, stride / GA_B, 128, sa)) != CUDA_SUCCESS ||
            (r = launch(g->ga_softmax, rows, kv_heads, 1, 256, pa)) != CUDA_SUCCESS ||
            (r = launch(g->ga_values[a->fv], grid, kv_heads, splits * dblocks, 128, va)) != CUDA_SUCCESS ||
            (splits > 1 && (r = launch(g->ga_merge, rows, kv_heads, 1, 128, ma)) != CUDA_SUCCESS))
        {
            return r;
        }
        t0 += m;
    }
    return CUDA_SUCCESS;
}

int tf_gpu_attention_any(tf_gpu *g, const float *q, int n, int pos0, int heads, int kv_heads, int kvd, float scale,
                         const uint64_t *tiles_k, const uint64_t *tiles_v, int tiles, float *out, int fmt, int hd,
                         const float *sinks, int window, float cap, int temp_after)
{
    if (n <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || tiles <= 0 || fmt < 0 || fmt > 3 || hd <= 0 || hd % 4 ||
        !g->tc_ok || (temp_after > 0 && window > 0))
    {
        return -1;
    }
    const size_t qb = (size_t)n * heads * hd * sizeof(float), tb = (size_t)tiles * sizeof(uint64_t);
    struct attend a = {.n = n, .pos0 = pos0, .heads = heads, .kv_heads = kv_heads, .kvd = kvd, .kd = hd, .vd = hd,
                       .fk = fmt == 3 ? 1 : fmt, .fv = fmt == 3 ? 2 : fmt, .window = window, .scale = scale, .cap = cap, .pool = 1,
                       .temp_after = temp_after};
    CUresult r;
    if ((r = scratch(g, 2, qb, &a.q)) != CUDA_SUCCESS || (r = scratch(g, 3, 2 * tb, &a.tiles_k)) != CUDA_SUCCESS ||
        (r = scratch(g, 4, qb, &a.out)) != CUDA_SUCCESS ||
        (sinks && (r = constant(g, sinks, (size_t)heads, &a.sinks)) != CUDA_SUCCESS))
    {
        return -(int)r;
    }
    a.tiles_v = a.tiles_k + tb;
    xfer_begin(g, 2 * align16(qb) + 2 * align16(tb));
    if ((r = xfer_in(g, a.q, q, qb)) != CUDA_SUCCESS || (r = xfer_in(g, a.tiles_k, tiles_k, tb)) != CUDA_SUCCESS ||
        (r = xfer_in(g, a.tiles_v, tiles_v, tb)) != CUDA_SUCCESS || (r = run_attend(g, &a)) != CUDA_SUCCESS ||
        (r = xfer_out(g, out, a.out, qb)) != CUDA_SUCCESS || (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

/* DSA's choice of pools for every token of a job into `sel`, through scratch 0 and 1. */
static CUresult run_choose(tf_gpu *g, const tf_gpu_mla_job *j, CUdeviceptr iq, CUdeviceptr iw, CUdeviceptr tiles, CUdeviceptr sel)
{
    CUresult r;
    for (int t0 = 0; t0 < j->n;)
    {
        int m = j->n - t0, nb, stride;
        for (;;)
        {
            nb = (j->pos0 + t0 + m) / j->pool;
            stride = round_up(nb, GA_B);
            if (m == 1 || (size_t)m * j->ih * stride * sizeof(float) <= GA_SCORE_BYTES)
            {
                break;
            }
            m = (m + 1) / 2;
        }
        if (nb > j->top)
        {
            CUdeviceptr s, key;
            if ((r = scratch(g, 0, (size_t)m * j->ih * stride * sizeof(float), &s)) != CUDA_SUCCESS ||
                (r = scratch(g, 1, (size_t)m * nb * sizeof(unsigned), &key)) != CUDA_SUCCESS)
            {
                return r;
            }
            CUdeviceptr q = iq + (size_t)t0 * j->ih * j->idim * sizeof(float), w = iw + (size_t)t0 * j->ih * sizeof(float), none = 0;
            CUdeviceptr to = sel + (size_t)t0 * j->top * sizeof(int);
            int ih = j->ih, dim = j->idim, one = 1, zero = 0, pos0 = j->pos0, top = j->top, pool = j->pool;
            float iscale = 1.0f / sqrtf((float)dim), wscale = 1.0f / sqrtf((float)ih);
            void *sa[] = {&q, &tiles, &s, &m, &zero, &ih, &one, &dim, &dim, &stride, &none, &zero, &one, &nb};
            void *ra[] = {&s, &w, &key, &ih, &nb, &stride, &iscale, &wscale};
            void *ka[] = {&key, &to, &t0, &pos0, &pool, &top, &nb};
            if ((r = launch(g->ga_scores[0], (m * ih + GA_B - 1) / GA_B, 1, stride / GA_B, 128, sa)) != CUDA_SUCCESS ||
                (r = launch(g->dsa_reduce, m, (nb + 1023) / 1024, 1, 256, ra)) != CUDA_SUCCESS ||
                (r = launch(g->qsa_topk, m, 1, 1, 256, ka)) != CUDA_SUCCESS)
            {
                return r;
            }
        }
        t0 += m;
    }
    return CUDA_SUCCESS;
}

int tf_gpu_mla(tf_gpu *g, const tf_gpu_mla_job *j)
{
    const int n = j->n, heads = j->heads, nope = j->k_b.cols, rank = j->rank, vdim = heads > 0 ? j->v_b.rows / heads : 0;
    if (n <= 0 || heads <= 0 || !mat_ok(&j->k_b) || !mat_ok(&j->v_b) || !mat_ok(&j->out) || !j->cache || !g->tc_ok ||
        j->k_b.rows != heads * rank || j->v_b.cols != rank || j->out.cols != heads * vdim || j->row != rank + j->k - nope ||
        j->row % 4 || rank % 4 || (j->ih > 0 && (j->idim % 4 || !j->pools || j->top <= 0 || j->pool <= 0)))
    {
        return -1;
    }
    /* Only tokens with more complete pools than the budget choose. */
    const int choose = j->ih > 0 && (j->pos0 + n) / j->pool > j->top;
    const size_t hb = (size_t)n * heads * sizeof(float);
    const size_t qb = hb * j->k, yb = (size_t)n * j->out.rows * sizeof(float);
    const int tiles = (j->pos0 + n + 31) / 32, ptiles = choose ? ((j->pos0 + n) / j->pool + 31) / 32 : 0;
    const size_t iqb = choose ? (size_t)n * j->ih * j->idim * sizeof(float) : 0, iwb = choose ? (size_t)n * j->ih * sizeof(float) : 0;
    const size_t sb = choose ? (size_t)n * j->top * sizeof(int) : 0;
    const size_t tables = (size_t)(2 * heads + tiles + ptiles) * sizeof(uint64_t), meta = tables + (size_t)(heads + 1) * sizeof(int);
    if (g->host_meta_bytes < meta)
    {
        free(g->host_meta);
        g->host_meta = malloc(meta);
        g->host_meta_bytes = g->host_meta ? meta : 0;
        if (!g->host_meta)
        {
            return -1;
        }
    }
    uint64_t *t = (uint64_t *)g->host_meta;
    for (int h = 0; h < heads; h++)
    {
        t[h] = j->k_b.dev + h * j->k_step;
        t[heads + h] = j->v_b.dev + h * j->v_step;
    }
    t += 2 * heads;
    for (int i = 0; i < tiles; i++)
    {
        *t++ = j->cache + (uint64_t)i * 32 * j->row * sizeof(float);
    }
    for (int i = 0; i < ptiles; i++)
    {
        *t++ = j->pools + (uint64_t)i * 32 * j->idim * sizeof(float);
    }
    int *first = (int *)t;
    for (int h = 0; h <= heads; h++)
    {
        first[h] = h * n;
    }
    CUdeviceptr dq, dm, dl, dq2, da, db, dy, up, dz, diq = 0, dsel = 0;
    const size_t widest = (size_t)(nope > rank ? nope : rank), tallest = (size_t)(rank > vdim ? rank : vdim);
    CUresult r;
    if ((r = scratch(g, 2, qb, &dq)) != CUDA_SUCCESS || (r = scratch(g, 3, meta, &dm)) != CUDA_SUCCESS ||
        (r = scratch(g, 4, hb * rank, &dl)) != CUDA_SUCCESS || (r = scratch(g, 5, hb * j->row, &dq2)) != CUDA_SUCCESS ||
        (r = scratch(g, 6, hb * widest, &da)) != CUDA_SUCCESS || (r = scratch(g, 7, hb * tallest, &db)) != CUDA_SUCCESS ||
        (r = scratch(g, 8, yb, &dy)) != CUDA_SUCCESS || (r = scratch(g, 9, hb, &up)) != CUDA_SUCCESS ||
        (r = scratch(g, 12, hb * vdim, &dz)) != CUDA_SUCCESS ||
        (choose && ((r = scratch(g, 10, align16(iqb) + iwb, &diq)) != CUDA_SUCCESS || (r = scratch(g, 11, sb, &dsel)) != CUDA_SUCCESS)))
    {
        return -(int)r;
    }
    xfer_begin(g, align16(qb) + align16(meta) + align16(iqb) + align16(iwb) + align16(yb) + align16(sb));
    if ((r = xfer_in(g, dq, j->q, qb)) != CUDA_SUCCESS || (r = xfer_in(g, dm, g->host_meta, meta)) != CUDA_SUCCESS ||
        (choose && ((r = xfer_in(g, diq, j->iq, iqb)) != CUDA_SUCCESS || (r = xfer_in(g, diq + align16(iqb), j->iw, iwb)) != CUDA_SUCCESS)))
    {
        return -(int)r;
    }
    CUdeviceptr kt = dm, vt = dm + (size_t)heads * sizeof(uint64_t), tt = vt + (size_t)heads * sizeof(uint64_t);
    CUdeviceptr pt = tt + (size_t)tiles * sizeof(uint64_t), df = dm + tables;
    if (choose && (r = run_choose(g, j, diq, diq + align16(iqb), pt, dsel)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    int zero = 0, one = 1, nn = n, hh = heads, k = j->k, kn = nope, rk = rank, rw = j->row, rest = k - nope, v = vdim;
    const int total = n * heads;
    CUdeviceptr qr = dq + (size_t)nope * sizeof(float), q2r = dq2 + (size_t)rank * sizeof(float);
    void *g1[] = {&dq, &da, &nn, &hh, &k, &kn, &kn, &zero, &one};
    void *g2[] = {&db, &dq2, &nn, &hh, &rk, &rw, &rk, &one, &zero};
    void *g3[] = {&qr, &q2r, &nn, &hh, &k, &rw, &rest, &zero, &zero};
    void *g4[] = {&dl, &da, &nn, &hh, &rk, &rk, &rk, &zero, &one};
    void *g5[] = {&db, &dz, &nn, &hh, &v, &v, &v, &one, &zero};
    struct attend a = {.q = dq2, .tiles_k = tt, .tiles_v = tt, .sel = choose ? dsel : 0, .out = dl, .n = n, .pos0 = j->pos0,
                       .heads = heads, .kv_heads = 1, .kvd = j->row, .kd = j->row, .vd = rank, .top = choose ? j->top : 0,
                       .pool = choose ? j->pool : 1, .scale = j->scale};
    /* Each head's query times its key projection, attention over the latents, its value projection, then out. */
    if ((r = launch(g->regroup, n, heads, 1, 64, g1)) != CUDA_SUCCESS ||
        (use_tm(g, j->k_b.format, n) && (r = row_scales(g, da, total, nope, up)) != CUDA_SUCCESS) ||
        (r = launch_mm(g, j->k_b.format, 0, kt, df, heads, n, up, da, db, rank, nope)) != CUDA_SUCCESS ||
        (r = launch(g->regroup, n, heads, 1, 128, g2)) != CUDA_SUCCESS ||
        (rest > 0 && (r = launch(g->regroup, n, heads, 1, 64, g3)) != CUDA_SUCCESS) || (r = run_attend(g, &a)) != CUDA_SUCCESS ||
        (r = launch(g->regroup, n, heads, 1, 128, g4)) != CUDA_SUCCESS ||
        (use_tm(g, j->v_b.format, n) && (r = row_scales(g, da, total, rank, up)) != CUDA_SUCCESS) ||
        (r = launch_mm(g, j->v_b.format, 0, vt, df, heads, n, up, da, db, vdim, rank)) != CUDA_SUCCESS ||
        (r = launch(g->regroup, n, heads, 1, 64, g5)) != CUDA_SUCCESS || (r = mm(g, &j->out, dz, dy, n, up, 0)) != CUDA_SUCCESS ||
        (r = xfer_out(g, j->y, dy, yb)) != CUDA_SUCCESS || (choose && j->kept && (r = xfer_out(g, j->kept, dsel, sb)) != CUDA_SUCCESS) ||
        (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

static int ssm_size(int size)
{
    for (int i = 0; i < SSM_SIZES; i++)
    {
        if (ssm_sizes[i] == size)
        {
            return i;
        }
    }
    return -1;
}

int tf_gpu_kda(tf_gpu *g, const tf_gpu_kda_job *j)
{
    const tf_gpu_mat *mats[] = {&j->q, &j->k, &j->v, &j->f_a, &j->f_b, &j->g_a, &j->g_b, &j->beta, &j->out};
    const int size = ssm_size(j->dk);
    if (j->n <= 0 || j->heads <= 0 || j->taps < 1 || size < 0 || !j->state)
    {
        return -1;
    }
    for (int i = 0; i < 9; i++)
    {
        if (!mat_ok(mats[i]))
        {
            return -1;
        }
    }
    int n = j->n, heads = j->heads, dk = j->dk, taps = j->taps, inner = heads * dk, cd = 3 * inner;
    const size_t fl = sizeof(float), ib = (size_t)n * inner * fl;
    const size_t xb = (size_t)n * j->q.cols * fl, yb = (size_t)n * j->out.rows * fl;
    CUdeviceptr x, qkv, mixed, low, decay, gate, beta, core, y, up, up2, conv, da, ddt, dnorm;
    CUresult r;
    if ((r = scratch(g, 0, xb, &x)) != CUDA_SUCCESS || (r = scratch(g, 1, 3 * ib, &qkv)) != CUDA_SUCCESS ||
        (r = scratch(g, 2, 3 * ib, &mixed)) != CUDA_SUCCESS ||
        (r = scratch(g, 3, (size_t)n * (j->f_a.rows + j->g_a.rows) * fl, &low)) != CUDA_SUCCESS ||
        (r = scratch(g, 4, ib, &decay)) != CUDA_SUCCESS || (r = scratch(g, 5, ib, &gate)) != CUDA_SUCCESS ||
        (r = scratch(g, 6, (size_t)n * heads * fl, &beta)) != CUDA_SUCCESS || (r = scratch(g, 7, ib, &core)) != CUDA_SUCCESS ||
        (r = scratch(g, 8, yb, &y)) != CUDA_SUCCESS || (r = scratch(g, 9, (size_t)n * fl, &up)) != CUDA_SUCCESS ||
        (r = scratch(g, 10, (size_t)n * fl, &up2)) != CUDA_SUCCESS ||
        (r = constant(g, j->conv, (size_t)cd * taps, &conv)) != CUDA_SUCCESS ||
        (r = constant(g, j->a, (size_t)heads, &da)) != CUDA_SUCCESS || (r = constant(g, j->dt_bias, (size_t)inner, &ddt)) != CUDA_SUCCESS ||
        (r = constant(g, j->norm, (size_t)dk, &dnorm)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    xfer_begin(g, align16(xb) + align16(yb));
    if ((r = xfer_in(g, x, j->x, xb)) != CUDA_SUCCESS || (r = row_scales(g, x, n, j->q.cols, up)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    CUdeviceptr low2 = low + (size_t)n * j->f_a.rows * fl, state = (CUdeviceptr)j->state;
    CUdeviceptr mats_dev = state + (size_t)(taps - 1) * cd * fl, none = 0;
    for (int i = 0; i < 3; i++)
    {
        if ((r = mm(g, mats[i], x, qkv + i * ib, n, up, 1)) != CUDA_SUCCESS)
        {
            return -(int)r;
        }
    }
    if ((r = mm(g, &j->f_a, x, low, n, up, 1)) != CUDA_SUCCESS || (r = mm(g, &j->g_a, x, low2, n, up, 1)) != CUDA_SUCCESS ||
        (r = mm(g, &j->beta, x, beta, n, up, 1)) != CUDA_SUCCESS || (r = mm(g, &j->f_b, low, decay, n, up2, 0)) != CUDA_SUCCESS ||
        (r = mm(g, &j->g_b, low2, gate, n, up2, 0)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    float one = 1.0f;
    for (int i = 0; i < 3; i++)
    {
        CUdeviceptr in = qkv + i * ib, st = state + (size_t)i * inner * fl, w = conv + (size_t)i * inner * taps * fl;
        CUdeviceptr out = mixed + (size_t)i * inner * fl;
        void *ca[] = {&in, &st, &w, &none, &out, &inner, &cd, &cd, &inner, &taps, &one};
        void *sa[] = {&in, &st, &n, &inner, &cd, &inner, &taps, &one};
        if ((r = launch(g->ssm_conv, n, 1, 1, 256, ca)) != CUDA_SUCCESS ||
            (r = launch(g->ssm_shift, (inner + 255) / 256, 1, 1, 256, sa)) != CUDA_SUCCESS)
        {
            return -(int)r;
        }
    }
    float lower = j->lower, eps = j->eps;
    int shared = 1, gate_first = 0;
    void *pa[] = {&mixed, &decay, &beta, &da, &ddt, &heads, &dk, &lower};
    void *ra[] = {&mixed, &decay, &beta, &mats_dev, &core, &n, &heads, &dk};
    void *na[] = {&core, &gate, &dnorm, &inner, &dk, &inner, &shared, &gate_first, &eps, &one};
    if ((r = launch(g->kda_prepare, n, heads, 1, 64, pa)) != CUDA_SUCCESS ||
        (r = launch(g->kda_rule[size], heads, 1, 1, dk, ra)) != CUDA_SUCCESS ||
        (r = launch(g->ssm_norm, n, heads, 1, 64, na)) != CUDA_SUCCESS || (r = mm(g, &j->out, core, y, n, up2, 0)) != CUDA_SUCCESS ||
        (r = xfer_out(g, j->y, y, yb)) != CUDA_SUCCESS || (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

int tf_gpu_mamba(tf_gpu *g, const tf_gpu_mamba_job *j)
{
    const int size = ssm_size(j->ns);
    if (j->n <= 0 || j->heads <= 0 || j->groups <= 0 || j->heads % j->groups || j->dim <= 0 || j->dim > 256 || j->taps < 1 ||
        size < 0 || !j->state || !mat_ok(&j->in) || !mat_ok(&j->out))
    {
        return -1;
    }
    int n = j->n, heads = j->heads, dim = j->dim, groups = j->groups, taps = j->taps, inner = heads * dim;
    int cd = inner + 2 * groups * j->ns, rows = inner + cd + heads, gsize = inner / groups;
    const size_t fl = sizeof(float), xb = (size_t)n * j->in.cols * fl, yb = (size_t)n * j->out.rows * fl;
    CUdeviceptr x, proj, xbc, v, y, up, conv, conv_b, ddt, da, dd, dnorm;
    CUresult r;
    if ((r = scratch(g, 0, xb, &x)) != CUDA_SUCCESS || (r = scratch(g, 1, (size_t)n * rows * fl, &proj)) != CUDA_SUCCESS ||
        (r = scratch(g, 2, (size_t)n * cd * fl, &xbc)) != CUDA_SUCCESS || (r = scratch(g, 3, (size_t)n * inner * fl, &v)) != CUDA_SUCCESS ||
        (r = scratch(g, 4, yb, &y)) != CUDA_SUCCESS || (r = scratch(g, 9, (size_t)n * fl, &up)) != CUDA_SUCCESS ||
        (r = constant(g, j->conv, (size_t)cd * taps, &conv)) != CUDA_SUCCESS ||
        (r = constant(g, j->conv_b, (size_t)cd, &conv_b)) != CUDA_SUCCESS || (r = constant(g, j->dt_bias, (size_t)heads, &ddt)) != CUDA_SUCCESS ||
        (r = constant(g, j->a, (size_t)heads, &da)) != CUDA_SUCCESS || (r = constant(g, j->d, (size_t)heads, &dd)) != CUDA_SUCCESS ||
        (r = constant(g, j->norm, (size_t)inner, &dnorm)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    xfer_begin(g, align16(xb) + align16(yb));
    CUdeviceptr state = (CUdeviceptr)j->state, mats = state + (size_t)(taps - 1) * cd * fl, in = proj + (size_t)inner * fl;
    float scale = j->in_scale, dt_min = j->dt_min, eps = j->eps;
    int shared = 0, gate_first = 1;
    void *ca[] = {&in, &state, &conv, &conv_b, &xbc, &rows, &cd, &cd, &cd, &taps, &scale};
    void *ha[] = {&in, &state, &n, &rows, &cd, &cd, &taps, &scale};
    void *sa[] = {&proj, &xbc, &ddt, &da, &dd, &mats, &v, &n, &heads, &dim, &groups, &scale, &dt_min};
    void *na[] = {&v, &proj, &dnorm, &inner, &gsize, &rows, &shared, &gate_first, &eps, &scale};
    if ((r = xfer_in(g, x, j->x, xb)) != CUDA_SUCCESS || (r = mm(g, &j->in, x, proj, n, up, 0)) != CUDA_SUCCESS ||
        (r = launch(g->ssm_conv, n, 1, 1, 256, ca)) != CUDA_SUCCESS ||
        (r = launch(g->ssm_shift, (cd + 255) / 256, 1, 1, 256, ha)) != CUDA_SUCCESS ||
        (r = launch(g->mamba_scan[size], heads, 1, 1, dim, sa)) != CUDA_SUCCESS ||
        (r = launch(g->ssm_norm, n, groups, 1, 256, na)) != CUDA_SUCCESS || (r = mm(g, &j->out, v, y, n, up, 0)) != CUDA_SUCCESS ||
        (r = xfer_out(g, j->y, y, yb)) != CUDA_SUCCESS || (r = xfer_end(g)) != CUDA_SUCCESS)
    {
        return -(int)r;
    }
    return 0;
}

int tf_gpu_set_attention_kernel(tf_gpu *g, int which)
{
    const int old = g->att_kernel;
    g->att_kernel = which;
    return old;
}

int tf_gpu_set_matmul_kernel(tf_gpu *g, int which)
{
    const int old = g->mm_kernel;
    g->mm_kernel = which;
    return old;
}

void tf_gpu_close(tf_gpu *g)
{
    if (!g)
        return;
    cuCtxSetCurrent(g->ctx);
    for (int i = 0; i < g->n_registered; i++)
        cuMemHostUnregister(g->registered[i]);
    for (int i = 0; i < g->n_copied; i++)
        cuMemFree(g->copied[i]);
    if (g->x)
        cuMemFree(g->x);
    if (g->y)
        cuMemFree(g->y);
    CUdeviceptr att[] = {g->aq, g->aout, g->tiles, g->pm, g->pl, g->pacc, g->ex, g->eg, g->eu, g->ey, g->exg, g->eo, g->meta, g->up, g->up2,
                         g->qsa_in, g->qsa_out, g->qsa_sc};
    for (size_t i = 0; i < sizeof att / sizeof att[0]; i++)
        if (att[i])
            cuMemFree(att[i]);
    for (int i = 0; i < SCRATCH; i++)
    {
        if (g->scratch[i].p)
        {
            cuMemFree(g->scratch[i].p);
        }
    }
    for (int i = 0; i < g->n_consts; i++)
    {
        cuMemFree(g->consts[i].dev);
    }
    free(g->consts);
    free(g->host_meta);
    if (g->pin)
    {
        cuMemFreeHost(g->pin);
    }
    if (g->mod)
        cuModuleUnload(g->mod);
    cuDevicePrimaryCtxRelease(g->dev);
    free(g);
}
