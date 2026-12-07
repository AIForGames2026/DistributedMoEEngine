// TASK-54: attention for any head size (with sinks, windows and capped scores), MLA over latents,
// DSA's scores, KDA and Mamba-2. Names and constants must match tf_gpu.c.

#define GA_B 64 // query rows, and positions or output values, per block
#define GA_K 64 // values summed per step
#define GA_LD (GA_K + 8)
#define GA_UP 1024.0f // probabilities are stored times this, to keep small ones exact as f16

// The sum of every thread's `v` in a block of up to 1024 threads, always in the same order.
__device__ __forceinline__ float block_sum(float v)
{
    __shared__ float part[32];
    for (int off = 16; off > 0; off >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
    {
        part[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    v = 0.0f;
    for (int w = 0; w < (int)blockDim.x / 32; w++)
    {
        v += part[w];
    }
    __syncthreads();
    return v;
}

// The largest of every thread's `v`, negative ones included.
__device__ __forceinline__ float block_top(float v)
{
    __shared__ float part[32];
    for (int off = 16; off > 0; off >>= 1)
    {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
    {
        part[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    v = -INFINITY;
    for (int w = 0; w < (int)blockDim.x / 32; w++)
    {
        v = fmaxf(v, part[w]);
    }
    __syncthreads();
    return v;
}

// Which query rows a block takes, and which cached positions their token sees.
struct GaRows
{
    const int *sel;
    int top, pool, pos0, group, j0, end;

    // Positions token t sees, counted along its choices with DSA.
    __device__ __forceinline__ int count(int t) const
    {
        const int p = pos0 + t;
        if (!sel || (p + 1) / pool <= top)
        {
            return p + 1;
        }
        return top * pool + (p + 1) % pool;
    }

    // The position of token t's i-th choice.
    __device__ __forceinline__ int at(int t, int i) const
    {
        const int full = (pos0 + t + 1) / (sel ? pool : 1);
        if (!sel || full <= top)
        {
            return i;
        }
        return i < top * pool ? sel[(size_t)t * top + i / pool] * pool + i % pool : full * pool + (i - top * pool);
    }
};

// With DSA a block's rows all belong to one token; otherwise rows run on across tokens.
__device__ __forceinline__ GaRows ga_rows(const int *sel, int top, int pool, int n, int pos0, int group)
{
    GaRows r;
    r.sel = sel;
    r.top = top;
    r.pool = pool;
    r.pos0 = pos0;
    r.group = group;
    if (sel)
    {
        const int per = (group + GA_B - 1) / GA_B;
        const int t = blockIdx.x / per;
        r.j0 = t * group + (blockIdx.x % per) * GA_B;
        r.end = min(r.j0 + GA_B, (t + 1) * group);
    }
    else
    {
        r.j0 = blockIdx.x * GA_B;
        r.end = min(r.j0 + GA_B, n * group);
    }
    return r;
}

// c += A B for the block's 64 x 64 products over GA_K values, from high and low f16 parts.
__device__ __forceinline__ void ga_mma(float c[8][4], const __half ah[GA_B][GA_LD], const __half al[GA_B][GA_LD],
                                       const __half bh[GA_B][GA_LD], const __half bl[GA_B][GA_LD])
{
    const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, e = (threadIdx.x & 3) * 2;
    const int r = warp * 16 + g;
#pragma unroll
    for (int kk = 0; kk < GA_K; kk += 16)
    {
        const unsigned xh[4] = {*(const unsigned *)&ah[r][kk + e], *(const unsigned *)&ah[r + 8][kk + e],
                                *(const unsigned *)&ah[r][kk + e + 8], *(const unsigned *)&ah[r + 8][kk + e + 8]};
        const unsigned xl[4] = {*(const unsigned *)&al[r][kk + e], *(const unsigned *)&al[r + 8][kk + e],
                                *(const unsigned *)&al[r][kk + e + 8], *(const unsigned *)&al[r + 8][kk + e + 8]};
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
        {
            const unsigned yh[2] = {*(const unsigned *)&bh[nt * 8 + g][kk + e], *(const unsigned *)&bh[nt * 8 + g][kk + e + 8]};
            const unsigned yl[2] = {*(const unsigned *)&bl[nt * 8 + g][kk + e], *(const unsigned *)&bl[nt * 8 + g][kk + e + 8]};
            tc_mma(c[nt], xl, yh);
            tc_mma(c[nt], xh, yl);
            tc_mma(c[nt], xh, yh);
        }
    }
}

__device__ __forceinline__ void ga_put4(__half *hi, __half *lo, float4 v)
{
    unsigned a0, a1, b0, b1;
    tc_split(v.x, v.y, a0, b0);
    tc_split(v.z, v.w, a1, b1);
    *(uint2 *)hi = make_uint2(a0, a1);
    *(uint2 *)lo = make_uint2(b0, b1);
}

// s[(h rows + j) stride + i] = query j of KV head h times the key at its i-th position, unscaled.
// `fixed` above 0 reads that many keys for every query instead. Grid: row blocks, KV heads, position blocks.
template <int fmt>
__device__ __forceinline__ void ga_scores(const float *__restrict__ q, const unsigned long long *__restrict__ tiles,
                                          float *__restrict__ s, int n, int pos0, int heads, int kv_heads, int kvd, int kd,
                                          int stride, const int *__restrict__ sel, int top, int pool, int fixed)
{
    __shared__ __align__(16) __half qh[GA_B][GA_LD], ql[GA_B][GA_LD], kh[GA_B][GA_LD], kl[GA_B][GA_LD];
    const int tid = threadIdx.x, h = blockIdx.y, group = heads / kv_heads, i0 = blockIdx.z * GA_B;
    const GaRows rows = ga_rows(sel, top, pool, n, pos0, group);
    if (rows.j0 >= rows.end)
    {
        return;
    }
    const int tlast = (rows.end - 1) / group;
    const int see = fixed > 0 ? fixed : rows.count(tlast);
    if (i0 >= see)
    {
        return;
    }
    float c[8][4] = {};
    for (int k0 = 0; k0 < kd; k0 += GA_K)
    {
        for (int i = tid; i < GA_B * (GA_K / 4); i += 128)
        {
            const int r = i / (GA_K / 4), d = k0 + i % (GA_K / 4) * 4, j = rows.j0 + r;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), kv = qv;
            if (d < kd && j < rows.end)
            {
                qv = *(const float4 *)(q + ((size_t)(j / group) * heads + h * group + j % group) * kd + d);
            }
            if (d < kd && i0 + r < see)
            {
                const int p = rows.at(tlast, i0 + r);
                kv = kv_get4(kv_head(tiles[p / ATT_PT], p % ATT_PT, h, fmt, kvd, kd), d / 4, fmt);
            }
            ga_put4(&qh[r][d - k0], &ql[r][d - k0], qv);
            ga_put4(&kh[r][d - k0], &kl[r][d - k0], kv);
        }
        __syncthreads();
        ga_mma(c, qh, ql, kh, kl);
        __syncthreads();
    }
    const int r = rows.j0 + (tid >> 5) * 16 + ((tid & 31) >> 2), e = (tid & 3) * 2;
    const size_t nr = (size_t)n * group;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
    {
        const int i = i0 + nt * 8 + e;
        if (r < rows.end)
        {
            *(float2 *)&s[(h * nr + r) * stride + i] = make_float2(c[nt][0], c[nt][1]);
        }
        if (r + 8 < rows.end)
        {
            *(float2 *)&s[(h * nr + r + 8) * stride + i] = make_float2(c[nt][2], c[nt][3]);
        }
    }
}

// One query row's scores to probabilities times GA_UP, in place. A head's sink joins its softmax with no
// value, a window hides all but the last positions, and scores grow past position `temp_after` (Grok-2).
extern "C" __global__ void __launch_bounds__(256) tf_ga_softmax(float *__restrict__ s, const float *__restrict__ sinks, int n,
                                                                int pos0, int heads, int kv_heads, int stride, float scale,
                                                                float cap, int window, const int *__restrict__ sel, int top,
                                                                int pool, int temp_after)
{
    const int j = blockIdx.x, h = blockIdx.y, group = heads / kv_heads, t = j / group;
    const float temp = temp_after > 0 && pos0 + t > temp_after ? log2f((float)(pos0 + t)) / log2f((float)temp_after) : 1.0f;
    GaRows rows;
    rows.sel = sel;
    rows.top = top;
    rows.pool = pool;
    rows.pos0 = pos0;
    rows.group = group;
    const int see = rows.count(t);
    const int from = window > 0 && see > window ? see - window : 0;
    float *row = s + ((size_t)h * n * group + j) * stride;
    const float sink = sinks ? sinks[h * group + j % group] : -INFINITY;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < see; i += 256)
    {
        if (i < from)
        {
            continue;
        }
        float v = row[i] * scale;
        v = cap != 0.0f ? cap * tanhf(v / cap) * temp : v;
        row[i] = v;
        mx = fmaxf(mx, v);
    }
    mx = fmaxf(block_top(mx), sink);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < see; i += 256)
    {
        if (i >= from)
        {
            const float v = expf(row[i] - mx);
            row[i] = v;
            sum += v;
        }
    }
    sum = block_sum(sum);
    sum += sinks ? expf(sink - mx) : 0.0f;
    const float over = GA_UP / sum;
    for (int i = threadIdx.x; i < stride; i += 256)
    {
        row[i] = i >= from && i < see ? row[i] * over : 0.0f;
    }
}

// Each query row's values weighed by its probabilities: into `out` (token, head, value) when there
// is one split, else one part per split for tf_ga_merge. Grid z: splits times blocks of 64 values.
template <int fmt>
__device__ __forceinline__ void ga_values(const float *__restrict__ s, const unsigned long long *__restrict__ tiles,
                                          float *__restrict__ out, int n, int pos0, int heads, int kv_heads, int kvd, int kd,
                                          int vd, int stride, const int *__restrict__ sel, int top, int pool, int splits,
                                          int per)
{
    __shared__ __align__(16) __half ph[GA_B][GA_LD], pl[GA_B][GA_LD], vh[GA_B][GA_LD], vl[GA_B][GA_LD];
    const int tid = threadIdx.x, h = blockIdx.y, group = heads / kv_heads;
    const int dblocks = (vd + GA_B - 1) / GA_B;
    const int d0 = blockIdx.z % dblocks * GA_B, split = blockIdx.z / dblocks;
    const GaRows rows = ga_rows(sel, top, pool, n, pos0, group);
    if (rows.j0 >= rows.end)
    {
        return;
    }
    const int tlast = (rows.end - 1) / group;
    const int see = rows.count(tlast), last = min((split + 1) * per, see);
    const size_t nr = (size_t)n * group;
    float c[8][4] = {};
    for (int i0 = split * per; i0 < last; i0 += GA_K)
    {
        for (int i = tid; i < GA_B * (GA_K / 4); i += 128)
        {
            const int r = i / (GA_K / 4), c4 = i % (GA_K / 4) * 4, j = rows.j0 + r;
            float4 pv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = pv;
            if (j < rows.end)
            {
                pv = *(const float4 *)(s + (h * nr + j) * stride + i0 + c4);
            }
            if (i0 + r < see && d0 + c4 < vd)
            {
                const int p = rows.at(tlast, i0 + r);
                vv = kv_get4(kv_head(tiles[p / ATT_PT], p % ATT_PT, h, fmt, kvd, kd), (d0 + c4) / 4, fmt);
            }
            ga_put4(&ph[r][c4], &pl[r][c4], pv);
            unsigned hi[2], lo[2];
            tc_split(vv.x, vv.y, hi[0], lo[0]);
            tc_split(vv.z, vv.w, hi[1], lo[1]);
#pragma unroll
            for (int e = 0; e < 4; e++)
            {
                *(unsigned short *)&vh[c4 + e][r] = (unsigned short)(hi[e >> 1] >> (16 * (e & 1)));
                *(unsigned short *)&vl[c4 + e][r] = (unsigned short)(lo[e >> 1] >> (16 * (e & 1)));
            }
        }
        __syncthreads();
        ga_mma(c, ph, pl, vh, vl);
        __syncthreads();
    }
    const int r = rows.j0 + (tid >> 5) * 16 + ((tid & 31) >> 2), e = (tid & 3) * 2;
#pragma unroll
    for (int k = 0; k < 2; k++)
    {
        const int j = r + 8 * k;
        if (j >= rows.end)
        {
            continue;
        }
        const size_t row = splits == 1 ? (size_t)(j / group) * heads + h * group + j % group : ((size_t)split * kv_heads + h) * nr + j;
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
        {
            const int d = d0 + nt * 8 + e;
            if (d < vd)
            {
                *(float2 *)&out[row * vd + d] = make_float2(c[nt][2 * k] / GA_UP, c[nt][2 * k + 1] / GA_UP);
            }
        }
    }
}

// Adds up the splits' parts, one block per query row.
extern "C" __global__ void tf_ga_merge(const float *__restrict__ part, float *__restrict__ out, int n, int heads, int kv_heads,
                                       int vd, int splits)
{
    const int j = blockIdx.x, h = blockIdx.y, group = heads / kv_heads;
    const size_t nr = (size_t)n * group;
    for (int d = threadIdx.x; d < vd; d += blockDim.x)
    {
        float v = 0.0f;
        for (int s = 0; s < splits; s++)
        {
            v += part[(((size_t)s * kv_heads + h) * nr + j) * vd + d];
        }
        out[((size_t)(j / group) * heads + h * group + j % group) * vd + d] = v;
    }
}

#define GA_KERNELS(F, SUFFIX)                                                                                           \
    extern "C" __global__ void __launch_bounds__(128) tf_ga_scores##SUFFIX(                                             \
        const float *q, const unsigned long long *tiles, float *s, int n, int pos0, int heads, int kv_heads, int kvd,   \
        int kd, int stride, const int *sel, int top, int pool, int fixed)                                               \
    {                                                                                                                   \
        ga_scores<F>(q, tiles, s, n, pos0, heads, kv_heads, kvd, kd, stride, sel, top, pool, fixed);                     \
    }                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) tf_ga_values##SUFFIX(                                             \
        const float *s, const unsigned long long *tiles, float *out, int n, int pos0, int heads, int kv_heads, int kvd, \
        int kd, int vd, int stride, const int *sel, int top, int pool, int splits, int per)                             \
    {                                                                                                                   \
        ga_values<F>(s, tiles, out, n, pos0, heads, kv_heads, kvd, kd, vd, stride, sel, top, pool, splits, per);         \
    }

GA_KERNELS(KV_F32, _f32)
GA_KERNELS(KV_BF16, _bf16)
GA_KERNELS(KV_FP8, _fp8)

// DSA's score of each complete pool: the indexer heads' dot products, each kept when positive and
// weighed by the token's head weight, as integers that sort like the scores (for tf_qsa_topk).
extern "C" __global__ void tf_dsa_reduce(const float *__restrict__ s, const float *__restrict__ iw, unsigned *__restrict__ key,
                                         int ih, int nb, int stride, float iscale, float wscale)
{
    const int t = blockIdx.x;
    for (int b = blockIdx.y * blockDim.x * 4 + threadIdx.x; b < min(nb, (int)(blockIdx.y + 1) * (int)blockDim.x * 4); b += blockDim.x)
    {
        float v = 0.0f;
        for (int h = 0; h < ih; h++)
        {
            v += iw[(size_t)t * ih + h] * wscale * fmaxf(s[((size_t)t * ih + h) * stride + b] * iscale, 0.0f);
        }
        const unsigned u = __float_as_uint(v + 0.0f);
        key[(size_t)t * nb + b] = (u & 0x80000000u) ? ~u : u | 0x80000000u;
    }
}

// Copies `count` values per token and head between rows ordered by token and rows ordered by head.
extern "C" __global__ void tf_regroup(const float *__restrict__ src, float *__restrict__ dst, int n, int heads, int src_step,
                                      int dst_step, int count, int src_by_head, int dst_by_head)
{
    const int t = blockIdx.x, h = blockIdx.y;
    const size_t by_token = (size_t)t * heads + h, by_head = (size_t)h * n + t;
    const float *a = src + (src_by_head ? by_head : by_token) * src_step;
    float *b = dst + (dst_by_head ? by_head : by_token) * dst_step;
    for (int c = threadIdx.x; c < count; c += blockDim.x)
    {
        b[c] = a[c];
    }
}

__device__ __forceinline__ float ssm_silu(float v)
{
    return v / (1.0f + expf(-v));
}

__device__ __forceinline__ float ssm_sigmoid(float v)
{
    return 1.0f / (1.0f + expf(-v));
}

// The causal convolution of KDA and Mamba-2 and its SiLU, one block per token. The state holds the
// inputs before these, oldest first.
extern "C" __global__ void tf_ssm_conv(const float *__restrict__ in, const float *__restrict__ state, const float *__restrict__ w,
                                       const float *__restrict__ bias, float *__restrict__ out, int in_step, int state_step,
                                       int out_step, int count, int taps, float scale)
{
    const int t = blockIdx.x, held = taps - 1;
    for (int c = threadIdx.x; c < count; c += blockDim.x)
    {
        float acc = bias ? bias[c] : 0.0f;
        for (int j = 0; j < taps; j++)
        {
            const int i = t + j;
            const float v = i < held ? state[(size_t)i * state_step + c] : in[(size_t)(i - held) * in_step + c] * scale;
            acc += w[(size_t)c * taps + j] * v;
        }
        out[(size_t)t * out_step + c] = ssm_silu(acc);
    }
}

// Moves the convolution's state on past n tokens, oldest first, so a short step can shift in place.
extern "C" __global__ void tf_ssm_shift(const float *__restrict__ in, float *__restrict__ state, int n, int in_step,
                                        int state_step, int count, int taps, float scale)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x, held = taps - 1;
    if (c >= count)
    {
        return;
    }
    for (int r = 0; r < held; r++)
    {
        const int i = n + r;
        state[(size_t)r * state_step + c] = i < held ? state[(size_t)i * state_step + c] : in[(size_t)(i - held) * in_step + c] * scale;
    }
}

// KDA, one block per token and head: unit queries (scaled) and keys, beta, and each channel's decay.
extern "C" __global__ void tf_kda_prepare(float *__restrict__ mixed, float *__restrict__ decay, float *__restrict__ beta,
                                          const float *__restrict__ a, const float *__restrict__ dt_bias, int heads, int dk,
                                          float lower)
{
    const int t = blockIdx.x, h = blockIdx.y, inner = heads * dk;
    float *row = mixed + (size_t)t * 3 * inner;
    for (int part = 0; part < 2; part++)
    {
        float *v = row + part * inner + h * dk;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < dk; i += blockDim.x)
        {
            ss += v[i] * v[i];
        }
        const float over = (part == 0 ? 1.0f / sqrtf((float)dk) : 1.0f) / sqrtf(block_sum(ss) + 1e-6f);
        for (int i = threadIdx.x; i < dk; i += blockDim.x)
        {
            v[i] *= over;
        }
    }
    if (threadIdx.x == 0)
    {
        float *b = beta + (size_t)t * heads + h;
        *b = ssm_sigmoid(*b);
    }
    float *g = decay + (size_t)t * inner + h * dk;
    for (int i = threadIdx.x; i < dk; i += blockDim.x)
    {
        g[i] = expf(lower * ssm_sigmoid(-a[h] * (g[i] + dt_bias[h * dk + i])));
    }
}

// KDA's rule, as tf_delta_rule but with a decay per key row: one block per head, each thread
// holding one column of the head's state.
template <int DK>
__device__ __forceinline__ void kda_rule(const float *__restrict__ mixed, const float *__restrict__ decay,
                                         const float *__restrict__ beta, float *__restrict__ state, float *__restrict__ core,
                                         int n, int heads, int dv)
{
    __shared__ float qs[DK], ks[DK], gs[DK];
    const int h = blockIdx.x, j = threadIdx.x, inner = heads * DK;
    float *m = state + (size_t)h * DK * dv;
    float st[DK];
#pragma unroll
    for (int i = 0; i < DK; i++)
    {
        st[i] = m[(size_t)i * dv + j];
    }
    for (int t = 0; t < n; t++)
    {
        const float *row = mixed + (size_t)t * 3 * inner;
        __syncthreads();
        for (int i = j; i < DK; i += blockDim.x)
        {
            qs[i] = row[h * DK + i];
            ks[i] = row[inner + h * DK + i];
            gs[i] = decay[(size_t)t * inner + h * DK + i];
        }
        __syncthreads();
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; i++)
        {
            st[i] *= gs[i];
            kv += st[i] * ks[i];
        }
        const float delta = (row[2 * inner + h * dv + j] - kv) * beta[(size_t)t * heads + h];
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; i++)
        {
            st[i] += ks[i] * delta;
            o += st[i] * qs[i];
        }
        core[(size_t)t * heads * dv + h * dv + j] = o;
    }
#pragma unroll
    for (int i = 0; i < DK; i++)
    {
        m[(size_t)i * dv + j] = st[i];
    }
}

// Mamba-2's scan: one block per head, each thread holding one channel's state.
template <int NS>
__device__ __forceinline__ void mamba_scan(const float *__restrict__ proj, const float *__restrict__ xbc,
                                           const float *__restrict__ dt_bias, const float *__restrict__ a,
                                           const float *__restrict__ d, float *__restrict__ state, float *__restrict__ y, int n,
                                           int heads, int dim, int groups, float scale, float dt_min)
{
    __shared__ float bs[NS], cs[NS];
    const int h = blockIdx.x, p = threadIdx.x, inner = heads * dim, cd = inner + 2 * groups * NS;
    const int g = h / (heads / groups);
    float *m = state + ((size_t)h * dim + p) * NS;
    float st[NS];
#pragma unroll
    for (int i = 0; i < NS; i++)
    {
        st[i] = m[i];
    }
    for (int t = 0; t < n; t++)
    {
        const float *row = xbc + (size_t)t * cd;
        __syncthreads();
        for (int i = p; i < NS; i += blockDim.x)
        {
            bs[i] = row[inner + g * NS + i];
            cs[i] = row[inner + (groups + g) * NS + i];
        }
        __syncthreads();
        const float raw = proj[(size_t)t * (inner + cd + heads) + inner + cd + h] * scale + dt_bias[h];
        const float dt = fmaxf(raw > 0.0f ? raw + log1pf(expf(-raw)) : log1pf(expf(raw)), dt_min);
        const float keep = expf(dt * a[h]);
        const float x = row[h * dim + p], dx = dt * x;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NS; i++)
        {
            st[i] = st[i] * keep + dx * bs[i];
            acc += st[i] * cs[i];
        }
        y[(size_t)t * inner + h * dim + p] = acc + d[h] * x;
    }
#pragma unroll
    for (int i = 0; i < NS; i++)
    {
        m[i] = st[i];
    }
}

#define SSM_KERNELS(N)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) tf_kda_rule_##N(const float *mixed, const float *decay,           \
                                                                      const float *beta, float *state, float *core,     \
                                                                      int n, int heads, int dv)                         \
    {                                                                                                                   \
        kda_rule<N>(mixed, decay, beta, state, core, n, heads, dv);                                                     \
    }                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(256) tf_mamba_scan_##N(                                                \
        const float *proj, const float *xbc, const float *dt_bias, const float *a, const float *d, float *state,        \
        float *y, int n, int heads, int dim, int groups, float scale, float dt_min)                                     \
    {                                                                                                                   \
        mamba_scan<N>(proj, xbc, dt_bias, a, d, state, y, n, heads, dim, groups, scale, dt_min);                        \
    }

SSM_KERNELS(16)
SSM_KERNELS(32)
SSM_KERNELS(64)
SSM_KERNELS(128)

// RMS norm of each block of `size` values with its weight, one block of threads each. KDA multiplies
// by a sigmoid of its gate after the norm, Mamba-2 by SiLU of its gate before it.
extern "C" __global__ void tf_ssm_norm(float *__restrict__ y, const float *__restrict__ gate, const float *__restrict__ w,
                                       int inner, int size, int gate_step, int shared_weight, int gate_first, float eps,
                                       float scale)
{
    const int t = blockIdx.x, g = blockIdx.y;
    float *v = y + (size_t)t * inner + g * size;
    const float *z = gate + (size_t)t * gate_step + g * size;
    const float *wt = w + (shared_weight ? 0 : g * size);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x)
    {
        const float e = gate_first ? v[i] * ssm_silu(z[i] * scale) : v[i];
        ss += e * e;
    }
    const float over = 1.0f / sqrtf(block_sum(ss) / (float)size + eps);
    for (int i = threadIdx.x; i < size; i += blockDim.x)
    {
        const float k = gate_first ? ssm_silu(z[i] * scale) : ssm_sigmoid(z[i]);
        v[i] = v[i] * k * over * wt[i];
    }
}

// y = W x for up to 8 inputs per matrix, W in f32, one warp per row. Grids as tf_mv_q8.
extern "C" __global__ void __launch_bounds__(256) tf_mv_f32(unsigned long long w0, const unsigned long long *wt, const int *first,
                                                            const float *x, float *y, int rows, int cols, int n0)
{
    const mm_pick p = mm_select(w0, wt, first, n0);
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows || p.n <= 0)
    {
        return;
    }
    const float *w = (const float *)p.w + (size_t)row * cols;
    const float *in = x + (size_t)p.f0 * cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane * 4; c < cols; c += 128)
    {
        const float4 a = *(const float4 *)(w + c);
#pragma unroll
        for (int t = 0; t < 8; t++)
        {
            if (t >= p.n)
            {
                break;
            }
            const float4 b = *(const float4 *)(in + (size_t)t * cols + c);
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 8; t++)
    {
        if (t >= p.n)
        {
            break;
        }
        float s = acc[t];
        for (int off = 16; off > 0; off >>= 1)
        {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0)
        {
            y[(size_t)(p.f0 + t) * rows + row] = s;
        }
    }
}

// gpt-oss's experts: each batch row's gate and up biases, then its clamped SwiGLU into g.
extern "C" __global__ void tf_swiglu_oai(float *__restrict__ g, float *__restrict__ u, const unsigned long long *__restrict__ gb,
                                         const unsigned long long *__restrict__ ub, const int *__restrict__ owner, int f,
                                         float limit)
{
    const int r = blockIdx.x, e = owner[r];
    const float *b0 = (const float *)gb[e], *b1 = (const float *)ub[e];
    for (int c = threadIdx.x; c < f; c += blockDim.x)
    {
        const size_t at = (size_t)r * f + c;
        const float gc = fminf(g[at] + b0[c], limit);
        const float uc = fmaxf(-limit, fminf(u[at] + b1[c], limit));
        g[at] = (uc + 1.0f) * (gc * (1.0f / (1.0f + expf(-gc * 1.702f))));
    }
}

// Adds each batch row's expert bias.
extern "C" __global__ void tf_expert_bias(float *__restrict__ y, const unsigned long long *__restrict__ db,
                                          const int *__restrict__ owner, int d)
{
    const int r = blockIdx.x;
    const float *b = (const float *)db[owner[r]];
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        y[(size_t)r * d + c] += b[c];
    }
}
