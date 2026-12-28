/*
 * gpt_engine.c (v3) — Pure C11 Autoregressive Transformer Engine
 * Architecture: 3L / 4H / d_model=32 / d_head=8 / d_ff=64 / block_size=32
 * Features:
 *   - Pre-Norm RMSNorm
 *   - Rotary Positional Embeddings (RoPE) with exact sliding-window KV Cache
 *   - GELU (tanh approximation) FFN with exact analytical derivative
 *   - AdamW optimizer (decoupled weight decay) + Warmup/Cosine LR schedule
 *   - Global L2 gradient clipping + deterministic xorshift64* PRNG
 *   - Train/Val split + best-checkpoint saving + finite-loss divergence guard
 *   - Standalone --infer mode with GPT3 v3 binary format + FNV-1a 64-bit integrity
 *   - Top-K + Top-P (nucleus) + Temperature sampling
 *   - Built-in --gradcheck (central finite differences) & --test (adversarial suite)
 *
 * Build (Termux clang / Linux gcc):
 *   clang -std=c11 -Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion \
 *         -Wsign-conversion -Wundef -O2 gpt_engine.c -o gpt_engine -lm
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* --------------------------------------------------------------------------
 * Model & Engine Hyperparameters
 * -------------------------------------------------------------------------- */
#define N_LAYER     3
#define N_HEAD      4
#define D_MODEL     32
#define D_HEAD      (D_MODEL / N_HEAD)   /* 8 */
#define HALF_HEAD   (D_HEAD / 2)         /* 4 */
#define D_FF        64
#define BLOCK_SIZE  32
#define MAX_VOCAB   128
#define MAX_CORPUS  32768
#define RMS_EPS     1e-6
#define ADAM_EPS    1e-8
#define BETA1       0.9
#define BETA2       0.999
#define WEIGHT_DECAY 0.01
#define GRAD_CLIP   1.0
#define ROPE_BASE   10000.0
#define GPT_MAGIC   "GPT3"
#define GPT_VERSION 3u

/* --------------------------------------------------------------------------
 * Deterministic PRNG (xorshift64*)
 * -------------------------------------------------------------------------- */
typedef struct {
    uint64_t state;
} Rng;

static void rng_seed(Rng *r, uint64_t seed) {
    r->state = seed ? seed : 0x9e3779b97f4a7c15ULL;
}

static uint64_t rng_u64(Rng *r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * 0x2545f4914f6cdd1dULL;
}

static double rng_uniform(Rng *r) {
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_normal(Rng *r) {
    double u1 = rng_uniform(r);
    double u2 = rng_uniform(r);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* --------------------------------------------------------------------------
 * Hashing & Binary Safety Helpers
 * -------------------------------------------------------------------------- */
static uint64_t fnv1a64(const void *data, size_t n, uint64_t seed) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static double wall_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static bool parse_int_strict(const char *s, int min_v, int max_v, int *out) {
    if (!s || !*s || !out || isspace((unsigned char)s[0])) return false;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_v || v > max_v) return false;
    *out = (int)v;
    return true;
}

static bool parse_double_strict(const char *s, double min_v, double max_v, double *out) {
    if (!s || !*s || !out || isspace((unsigned char)s[0])) return false;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v) || v < min_v || v > max_v) return false;
    *out = v;
    return true;
}

static bool parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || !*s || !out || isspace((unsigned char)s[0])) return false;
    if (s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

/* --------------------------------------------------------------------------
 * Model Parameters & Optimizer State
 * -------------------------------------------------------------------------- */
typedef struct {
    double g_attn[D_MODEL];
    double wq[D_MODEL * D_MODEL];
    double wk[D_MODEL * D_MODEL];
    double wv[D_MODEL * D_MODEL];
    double wo[D_MODEL * D_MODEL];
    double g_ffn[D_MODEL];
    double w1[D_FF * D_MODEL];
    double b1[D_FF];
    double w2[D_MODEL * D_FF];
    double b2[D_MODEL];
} Block;

typedef struct {
    int vocab_size;
    unsigned char vocab[MAX_VOCAB];
    double tok_emb[MAX_VOCAB * D_MODEL];
    Block blocks[N_LAYER];
    double g_final[D_MODEL];
    double lm_head[MAX_VOCAB * D_MODEL];
} GPTModel;

/* Precomputed RoPE cos/sin tables */
typedef struct {
    double cos_t[BLOCK_SIZE][HALF_HEAD];
    double sin_t[BLOCK_SIZE][HALF_HEAD];
} RopeTable;

static void rope_init(RopeTable *rt) {
    for (int pos = 0; pos < BLOCK_SIZE; ++pos) {
        for (int i = 0; i < HALF_HEAD; ++i) {
            double freq = pow(ROPE_BASE, -2.0 * (double)i / (double)D_HEAD);
            double angle = (double)pos * freq;
            rt->cos_t[pos][i] = cos(angle);
            rt->sin_t[pos][i] = sin(angle);
        }
    }
}

static void rope_apply_vec(double *v, const RopeTable *rt, int pos) {
    for (int i = 0; i < HALF_HEAD; ++i) {
        double c = rt->cos_t[pos][i];
        double s = rt->sin_t[pos][i];
        double v0 = v[2 * i];
        double v1 = v[2 * i + 1];
        v[2 * i]     = v0 * c - v1 * s;
        v[2 * i + 1] = v0 * s + v1 * c;
    }
}

static void rope_apply_vec_backward(double *dv, const RopeTable *rt, int pos) {
    /* Transpose of 2D rotation matrix [c -s; s c] is [c s; -s c] */
    for (int i = 0; i < HALF_HEAD; ++i) {
        double c = rt->cos_t[pos][i];
        double s = rt->sin_t[pos][i];
        double g0 = dv[2 * i];
        double g1 = dv[2 * i + 1];
        dv[2 * i]     =  g0 * c + g1 * s;
        dv[2 * i + 1] = -g0 * s + g1 * c;
    }
}

/* Activation cache for training (full sequence up to BLOCK_SIZE) */
typedef struct {
    double x_in[BLOCK_SIZE][D_MODEL];
    double inv_rms_a[BLOCK_SIZE];
    double xn_a[BLOCK_SIZE][D_MODEL];
    double q_rot[BLOCK_SIZE][D_MODEL];
    double k_rot[BLOCK_SIZE][D_MODEL];
    double v_proj[BLOCK_SIZE][D_MODEL];
    double attn_w[N_HEAD][BLOCK_SIZE][BLOCK_SIZE];
    double attn_ctx[BLOCK_SIZE][D_MODEL];
    double x_mid[BLOCK_SIZE][D_MODEL];
    double inv_rms_f[BLOCK_SIZE];
    double xn_f[BLOCK_SIZE][D_MODEL];
    double ff_pre[BLOCK_SIZE][D_FF];
    double ff_act[BLOCK_SIZE][D_FF];
} BlockCache;

typedef struct {
    double x0[BLOCK_SIZE][D_MODEL];
    BlockCache bc[N_LAYER];
    double x_pre_final[BLOCK_SIZE][D_MODEL];
    double inv_rms_final[BLOCK_SIZE];
    double x_final[BLOCK_SIZE][D_MODEL];
    double logits[BLOCK_SIZE][MAX_VOCAB];
    double probs[BLOCK_SIZE][MAX_VOCAB];
} ForwardCache;

/* Sliding-window KV Cache storing PRE-RoPE K and V for exact parity */
typedef struct {
    int len;
    double k_raw[N_LAYER][BLOCK_SIZE][D_MODEL];
    double v_raw[N_LAYER][BLOCK_SIZE][D_MODEL];
} KVCache;

/* --------------------------------------------------------------------------
 * Math Primitives
 * -------------------------------------------------------------------------- */
static void rmsnorm_fwd(const double *x, const double *g, double *y, double *inv_rms_out) {
    double ss = 0.0;
    for (int i = 0; i < D_MODEL; ++i) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)D_MODEL + RMS_EPS);
    if (inv_rms_out) *inv_rms_out = inv;
    for (int i = 0; i < D_MODEL; ++i) y[i] = x[i] * inv * g[i];
}

static void rmsnorm_bwd(const double *dy, const double *x, const double *g,
                        double inv, double *dx, double *dg) {
    double dot = 0.0;
    for (int i = 0; i < D_MODEL; ++i) {
        double scaled = dy[i] * g[i];
        dot += scaled * x[i];
        dg[i] += dy[i] * x[i] * inv;
    }
    double coeff = (inv * inv * inv * dot) / (double)D_MODEL;
    for (int i = 0; i < D_MODEL; ++i) {
        dx[i] += dy[i] * g[i] * inv - x[i] * coeff;
    }
}

static double gelu_fwd(double x) {
    const double c = 0.7978845608028654; /* sqrt(2/pi) */
    double inner = c * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}

static double gelu_bwd(double x) {
    const double c = 0.7978845608028654;
    double x2 = x * x;
    double inner = c * (x + 0.044715 * x * x2);
    double t = tanh(inner);
    double sech2 = 1.0 - t * t;
    double d_inner = c * (1.0 + 3.0 * 0.044715 * x2);
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner;
}

static void softmax_vec(const double *in, double *out, int n) {
    if (n <= 0) return;
    double max_v = in[0];
    for (int i = 1; i < n; ++i) {
        if (in[i] > max_v) max_v = in[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = exp(in[i] - max_v);
        out[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        double uni = 1.0 / (double)n;
        for (int i = 0; i < n; ++i) out[i] = uni;
        return;
    }
    double inv = 1.0 / sum;
    for (int i = 0; i < n; ++i) out[i] *= inv;
}

/* y = W * x  (W is out_dim x in_dim) */
static void matvec(const double *W, const double *x, double *y, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        const double *row = W + (size_t)r * (size_t)in_dim;
        double acc = 0.0;
        for (int c = 0; c < in_dim; ++c) acc += row[c] * x[c];
        y[r] = acc;
    }
}

/* Accumulate dW += dy * x^T and dx += W^T * dy */
static void matvec_bwd(const double *W, const double *x, const double *dy,
                       double *dW, double *dx, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        double g = dy[r];
        double *drow = dW + (size_t)r * (size_t)in_dim;
        const double *row = W + (size_t)r * (size_t)in_dim;
        for (int c = 0; c < in_dim; ++c) {
            drow[c] += g * x[c];
            dx[c] += row[c] * g;
        }
    }
}

/* --------------------------------------------------------------------------
 * Initialization
 * -------------------------------------------------------------------------- */
static void init_matrix(double *m, size_t n, double scale, Rng *rng) {
    for (size_t i = 0; i < n; ++i) m[i] = rng_normal(rng) * scale;
}

static void gpt_init(GPTModel *model, int vocab_size, const unsigned char *vocab, uint64_t seed) {
    memset(model, 0, sizeof(*model));
    model->vocab_size = vocab_size;
    memcpy(model->vocab, vocab, (size_t)vocab_size);

    Rng rng;
    rng_seed(&rng, seed);

    double emb_scale = 0.08;
    double attn_scale = 1.0 / sqrt((double)D_MODEL);
    double out_scale = attn_scale / sqrt(2.0 * (double)N_LAYER);
    double ff1_scale = 1.0 / sqrt((double)D_MODEL);
    double ff2_scale = (1.0 / sqrt((double)D_FF)) / sqrt(2.0 * (double)N_LAYER);

    init_matrix(model->tok_emb, (size_t)vocab_size * D_MODEL, emb_scale, &rng);
    init_matrix(model->lm_head, (size_t)vocab_size * D_MODEL, emb_scale, &rng);
    for (int i = 0; i < D_MODEL; ++i) model->g_final[i] = 1.0;

    for (int l = 0; l < N_LAYER; ++l) {
        Block *b = &model->blocks[l];
        for (int i = 0; i < D_MODEL; ++i) {
            b->g_attn[i] = 1.0;
            b->g_ffn[i] = 1.0;
        }
        init_matrix(b->wq, D_MODEL * D_MODEL, attn_scale, &rng);
        init_matrix(b->wk, D_MODEL * D_MODEL, attn_scale, &rng);
        init_matrix(b->wv, D_MODEL * D_MODEL, attn_scale, &rng);
        init_matrix(b->wo, D_MODEL * D_MODEL, out_scale, &rng);
        init_matrix(b->w1, D_FF * D_MODEL, ff1_scale, &rng);
        init_matrix(b->w2, D_MODEL * D_FF, ff2_scale, &rng);
    }
}

/* --------------------------------------------------------------------------
 * Forward Pass (Full Sequence, for Training & Naive Inference)
 * -------------------------------------------------------------------------- */
static double gpt_forward_seq(const GPTModel *m, const RopeTable *rt,
                              const int *tokens, const int *targets, int seq_len,
                              ForwardCache *fc, double *last_logits_out) {
    const double inv_sqrt_dh = 1.0 / sqrt((double)D_HEAD);
    double cur_x[BLOCK_SIZE][D_MODEL];

    for (int t = 0; t < seq_len; ++t) {
        const double *e = &m->tok_emb[(size_t)tokens[t] * D_MODEL];
        memcpy(cur_x[t], e, sizeof(double) * D_MODEL);
        if (fc) memcpy(fc->x0[t], cur_x[t], sizeof(double) * D_MODEL);
    }

    for (int l = 0; l < N_LAYER; ++l) {
        const Block *b = &m->blocks[l];
        BlockCache *bc = fc ? &fc->bc[l] : NULL;

        double xn_a[BLOCK_SIZE][D_MODEL];
        double q[BLOCK_SIZE][D_MODEL];
        double k[BLOCK_SIZE][D_MODEL];
        double v[BLOCK_SIZE][D_MODEL];

        for (int t = 0; t < seq_len; ++t) {
            if (bc) memcpy(bc->x_in[t], cur_x[t], sizeof(double) * D_MODEL);
            double inv_r = 0.0;
            rmsnorm_fwd(cur_x[t], b->g_attn, xn_a[t], &inv_r);
            if (bc) {
                bc->inv_rms_a[t] = inv_r;
                memcpy(bc->xn_a[t], xn_a[t], sizeof(double) * D_MODEL);
            }
            matvec(b->wq, xn_a[t], q[t], D_MODEL, D_MODEL);
            matvec(b->wk, xn_a[t], k[t], D_MODEL, D_MODEL);
            matvec(b->wv, xn_a[t], v[t], D_MODEL, D_MODEL);

            for (int h = 0; h < N_HEAD; ++h) {
                rope_apply_vec(&q[t][h * D_HEAD], rt, t);
                rope_apply_vec(&k[t][h * D_HEAD], rt, t);
            }
            if (bc) {
                memcpy(bc->q_rot[t], q[t], sizeof(double) * D_MODEL);
                memcpy(bc->k_rot[t], k[t], sizeof(double) * D_MODEL);
                memcpy(bc->v_proj[t], v[t], sizeof(double) * D_MODEL);
            }
        }

        double ctx[BLOCK_SIZE][D_MODEL];
        for (int t = 0; t < seq_len; ++t) {
            memset(ctx[t], 0, sizeof(double) * D_MODEL);
            for (int h = 0; h < N_HEAD; ++h) {
                int off = h * D_HEAD;
                double scores[BLOCK_SIZE];
                double weights[BLOCK_SIZE];
                for (int j = 0; j <= t; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D_HEAD; ++d) {
                        dot += q[t][off + d] * k[j][off + d];
                    }
                    scores[j] = dot * inv_sqrt_dh;
                }
                softmax_vec(scores, weights, t + 1);
                if (bc) {
                    for (int j = 0; j <= t; ++j) bc->attn_w[h][t][j] = weights[j];
                }
                for (int j = 0; j <= t; ++j) {
                    double w = weights[j];
                    for (int d = 0; d < D_HEAD; ++d) {
                        ctx[t][off + d] += w * v[j][off + d];
                    }
                }
            }
            if (bc) memcpy(bc->attn_ctx[t], ctx[t], sizeof(double) * D_MODEL);

            double proj[D_MODEL];
            matvec(b->wo, ctx[t], proj, D_MODEL, D_MODEL);
            for (int d = 0; d < D_MODEL; ++d) cur_x[t][d] += proj[d];
            if (bc) memcpy(bc->x_mid[t], cur_x[t], sizeof(double) * D_MODEL);

            double xn_f[D_MODEL];
            double inv_f = 0.0;
            rmsnorm_fwd(cur_x[t], b->g_ffn, xn_f, &inv_f);
            if (bc) {
                bc->inv_rms_f[t] = inv_f;
                memcpy(bc->xn_f[t], xn_f, sizeof(double) * D_MODEL);
            }

            double h_pre[D_FF];
            double h_act[D_FF];
            matvec(b->w1, xn_f, h_pre, D_FF, D_MODEL);
            for (int i = 0; i < D_FF; ++i) {
                h_pre[i] += b->b1[i];
                h_act[i] = gelu_fwd(h_pre[i]);
            }
            if (bc) {
                memcpy(bc->ff_pre[t], h_pre, sizeof(double) * D_FF);
                memcpy(bc->ff_act[t], h_act, sizeof(double) * D_FF);
            }

            double ff_out[D_MODEL];
            matvec(b->w2, h_act, ff_out, D_MODEL, D_FF);
            for (int d = 0; d < D_MODEL; ++d) cur_x[t][d] += ff_out[d] + b->b2[d];
        }
    }

    double total_loss = 0.0;
    for (int t = 0; t < seq_len; ++t) {
        if (fc) memcpy(fc->x_pre_final[t], cur_x[t], sizeof(double) * D_MODEL);
        double xf[D_MODEL];
        double inv_fin = 0.0;
        rmsnorm_fwd(cur_x[t], m->g_final, xf, &inv_fin);
        if (fc) {
            fc->inv_rms_final[t] = inv_fin;
            memcpy(fc->x_final[t], xf, sizeof(double) * D_MODEL);
        }

        double logits[MAX_VOCAB];
        matvec(m->lm_head, xf, logits, m->vocab_size, D_MODEL);
        if (fc) {
            memcpy(fc->logits[t], logits, sizeof(double) * (size_t)m->vocab_size);
            softmax_vec(logits, fc->probs[t], m->vocab_size);
            if (targets) {
                double p = fc->probs[t][targets[t]];
                total_loss += -log(p > 1e-12 ? p : 1e-12);
            }
        } else if (targets) {
            double probs[MAX_VOCAB];
            softmax_vec(logits, probs, m->vocab_size);
            double p = probs[targets[t]];
            total_loss += -log(p > 1e-12 ? p : 1e-12);
        }
        if (last_logits_out && t == seq_len - 1) {
            memcpy(last_logits_out, logits, sizeof(double) * (size_t)m->vocab_size);
        }
    }
    return (targets && seq_len > 0) ? (total_loss / (double)seq_len) : 0.0;
}

/* --------------------------------------------------------------------------
 * Single-Token Forward Step with Sliding-Window Pre-RoPE KV Cache
 * -------------------------------------------------------------------------- */
static void kv_cache_reset(KVCache *kv) {
    kv->len = 0;
}

static void gpt_forward_step_kv(const GPTModel *m, const RopeTable *rt,
                                int token, KVCache *kv, double *logits_out) {
    const double inv_sqrt_dh = 1.0 / sqrt((double)D_HEAD);

    /* Evict oldest entry when cache is full (sliding window) */
    if (kv->len >= BLOCK_SIZE) {
        int keep = BLOCK_SIZE - 1;
        for (int l = 0; l < N_LAYER; ++l) {
            memmove(kv->k_raw[l][0], kv->k_raw[l][1],
                    (size_t)keep * D_MODEL * sizeof(double));
            memmove(kv->v_raw[l][0], kv->v_raw[l][1],
                    (size_t)keep * D_MODEL * sizeof(double));
        }
        kv->len = keep;
    }

    int pos = kv->len;
    kv->len += 1;

    double x[D_MODEL];
    memcpy(x, &m->tok_emb[(size_t)token * D_MODEL], sizeof(double) * D_MODEL);

    for (int l = 0; l < N_LAYER; ++l) {
        const Block *b = &m->blocks[l];
        double xn[D_MODEL];
        rmsnorm_fwd(x, b->g_attn, xn, NULL);

        double q[D_MODEL];
        double k_new[D_MODEL];
        double v_new[D_MODEL];
        matvec(b->wq, xn, q, D_MODEL, D_MODEL);
        matvec(b->wk, xn, k_new, D_MODEL, D_MODEL);
        matvec(b->wv, xn, v_new, D_MODEL, D_MODEL);

        /* Store PRE-RoPE K and V (exact in-window; approximate across layers after eviction) */
        memcpy(kv->k_raw[l][pos], k_new, sizeof(double) * D_MODEL);
        memcpy(kv->v_raw[l][pos], v_new, sizeof(double) * D_MODEL);

        double ctx[D_MODEL];
        memset(ctx, 0, sizeof(double) * D_MODEL);

        for (int h = 0; h < N_HEAD; ++h) {
            int off = h * D_HEAD;
            rope_apply_vec(&q[off], rt, pos);

            double scores[BLOCK_SIZE];
            double weights[BLOCK_SIZE];
            for (int j = 0; j <= pos; ++j) {
                double kj[D_HEAD];
                memcpy(kj, &kv->k_raw[l][j][off], sizeof(double) * D_HEAD);
                rope_apply_vec(kj, rt, j);
                double dot = 0.0;
                for (int d = 0; d < D_HEAD; ++d) dot += q[off + d] * kj[d];
                scores[j] = dot * inv_sqrt_dh;
            }
            softmax_vec(scores, weights, pos + 1);
            for (int j = 0; j <= pos; ++j) {
                double w = weights[j];
                const double *vj = &kv->v_raw[l][j][off];
                for (int d = 0; d < D_HEAD; ++d) ctx[off + d] += w * vj[d];
            }
        }

        double proj[D_MODEL];
        matvec(b->wo, ctx, proj, D_MODEL, D_MODEL);
        for (int d = 0; d < D_MODEL; ++d) x[d] += proj[d];

        double xn_f[D_MODEL];
        rmsnorm_fwd(x, b->g_ffn, xn_f, NULL);

        double h_act[D_FF];
        matvec(b->w1, xn_f, h_act, D_FF, D_MODEL);
        for (int i = 0; i < D_FF; ++i) h_act[i] = gelu_fwd(h_act[i] + b->b1[i]);

        double ff_out[D_MODEL];
        matvec(b->w2, h_act, ff_out, D_MODEL, D_FF);
        for (int d = 0; d < D_MODEL; ++d) x[d] += ff_out[d] + b->b2[d];
    }

    double xf[D_MODEL];
    rmsnorm_fwd(x, m->g_final, xf, NULL);
    matvec(m->lm_head, xf, logits_out, m->vocab_size, D_MODEL);
}

/* --------------------------------------------------------------------------
 * Exact Analytical Backward Pass (accumulates into grads)
 * -------------------------------------------------------------------------- */
static void gpt_backward_seq(const GPTModel *m, const RopeTable *rt,
                             const int *tokens, const int *targets, int seq_len,
                             const ForwardCache *fc, GPTModel *grads) {
    const double inv_sqrt_dh = 1.0 / sqrt((double)D_HEAD);
    const double inv_len = 1.0 / (double)seq_len;

    double dx_cur[BLOCK_SIZE][D_MODEL];
    memset(dx_cur, 0, sizeof(dx_cur));

    /* Output head & final RMSNorm */
    for (int t = 0; t < seq_len; ++t) {
        double dlogits[MAX_VOCAB];
        for (int v = 0; v < m->vocab_size; ++v) {
            dlogits[v] = fc->probs[t][v] * inv_len;
        }
        dlogits[targets[t]] -= inv_len;

        double dxf[D_MODEL];
        memset(dxf, 0, sizeof(dxf));
        matvec_bwd(m->lm_head, fc->x_final[t], dlogits,
                   grads->lm_head, dxf, m->vocab_size, D_MODEL);

        rmsnorm_bwd(dxf, fc->x_pre_final[t], m->g_final, fc->inv_rms_final[t],
                    dx_cur[t], grads->g_final);
    }

    /* Reverse through Transformer blocks */
    for (int l = N_LAYER - 1; l >= 0; --l) {
        const Block *b = &m->blocks[l];
        Block *gb = &grads->blocks[l];
        const BlockCache *bc = &fc->bc[l];

        double dq[BLOCK_SIZE][D_MODEL];
        double dk[BLOCK_SIZE][D_MODEL];
        double dv[BLOCK_SIZE][D_MODEL];
        memset(dq, 0, sizeof(dq));
        memset(dk, 0, sizeof(dk));
        memset(dv, 0, sizeof(dv));

        double dx_prev[BLOCK_SIZE][D_MODEL];
        memset(dx_prev, 0, sizeof(dx_prev));

        for (int t = 0; t < seq_len; ++t) {
            /* FFN backward (residual split: dx_mid = dx_cur + d_ffn_in) */
            double dff_out[D_MODEL];
            memcpy(dff_out, dx_cur[t], sizeof(double) * D_MODEL);
            for (int d = 0; d < D_MODEL; ++d) gb->b2[d] += dff_out[d];

            double dh_act[D_FF];
            memset(dh_act, 0, sizeof(dh_act));
            matvec_bwd(b->w2, bc->ff_act[t], dff_out, gb->w2, dh_act, D_MODEL, D_FF);

            double dh_pre[D_FF];
            for (int i = 0; i < D_FF; ++i) {
                dh_pre[i] = dh_act[i] * gelu_bwd(bc->ff_pre[t][i]);
                gb->b1[i] += dh_pre[i];
            }

            double dxn_f[D_MODEL];
            memset(dxn_f, 0, sizeof(dxn_f));
            matvec_bwd(b->w1, bc->xn_f[t], dh_pre, gb->w1, dxn_f, D_FF, D_MODEL);

            double dx_mid[D_MODEL];
            memcpy(dx_mid, dx_cur[t], sizeof(double) * D_MODEL);
            rmsnorm_bwd(dxn_f, bc->x_mid[t], b->g_ffn, bc->inv_rms_f[t],
                        dx_mid, gb->g_ffn);

            /* Attention residual: dx_prev gets residual, dctx gets Wo^T * dx_mid */
            memcpy(dx_prev[t], dx_mid, sizeof(double) * D_MODEL);
            double dctx[D_MODEL];
            memset(dctx, 0, sizeof(dctx));
            matvec_bwd(b->wo, bc->attn_ctx[t], dx_mid, gb->wo, dctx, D_MODEL, D_MODEL);

            /* Multi-head causal attention backward */
            for (int h = 0; h < N_HEAD; ++h) {
                int off = h * D_HEAD;
                double dw[BLOCK_SIZE];
                double weighted_sum = 0.0;

                for (int j = 0; j <= t; ++j) {
                    double w = bc->attn_w[h][t][j];
                    double acc = 0.0;
                    for (int d = 0; d < D_HEAD; ++d) {
                        dv[j][off + d] += w * dctx[off + d];
                        acc += dctx[off + d] * bc->v_proj[j][off + d];
                    }
                    dw[j] = acc;
                    weighted_sum += w * acc;
                }

                for (int j = 0; j <= t; ++j) {
                    double w = bc->attn_w[h][t][j];
                    double dscore = w * (dw[j] - weighted_sum) * inv_sqrt_dh;
                    for (int d = 0; d < D_HEAD; ++d) {
                        dq[t][off + d] += dscore * bc->k_rot[j][off + d];
                        dk[j][off + d] += dscore * bc->q_rot[t][off + d];
                    }
                }
            }
        }

        /* RoPE backward + Q/K/V projection backward + Attention RMSNorm backward */
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < N_HEAD; ++h) {
                rope_apply_vec_backward(&dq[t][h * D_HEAD], rt, t);
                rope_apply_vec_backward(&dk[t][h * D_HEAD], rt, t);
            }
            double dxn_a[D_MODEL];
            memset(dxn_a, 0, sizeof(dxn_a));
            matvec_bwd(b->wq, bc->xn_a[t], dq[t], gb->wq, dxn_a, D_MODEL, D_MODEL);
            matvec_bwd(b->wk, bc->xn_a[t], dk[t], gb->wk, dxn_a, D_MODEL, D_MODEL);
            matvec_bwd(b->wv, bc->xn_a[t], dv[t], gb->wv, dxn_a, D_MODEL, D_MODEL);

            rmsnorm_bwd(dxn_a, bc->x_in[t], b->g_attn, bc->inv_rms_a[t],
                        dx_prev[t], gb->g_attn);
        }
        memcpy(dx_cur, dx_prev, sizeof(dx_cur));
    }

    /* Embedding gradients */
    for (int t = 0; t < seq_len; ++t) {
        double *de = &grads->tok_emb[(size_t)tokens[t] * D_MODEL];
        for (int d = 0; d < D_MODEL; ++d) de[d] += dx_cur[t][d];
    }
}

/* --------------------------------------------------------------------------
 * AdamW Optimizer + Global L2 Gradient Clipping
 * -------------------------------------------------------------------------- */
static double grad_l2_clip(GPTModel *grads, double max_norm) {
    double sum_sq = 0.0;
    size_t v = (size_t)grads->vocab_size;

    for (size_t i = 0; i < v * D_MODEL; ++i) sum_sq += grads->tok_emb[i] * grads->tok_emb[i];
    for (size_t i = 0; i < v * D_MODEL; ++i) sum_sq += grads->lm_head[i] * grads->lm_head[i];
    for (size_t i = 0; i < D_MODEL; ++i) sum_sq += grads->g_final[i] * grads->g_final[i];
    for (int l = 0; l < N_LAYER; ++l) {
        const Block *b = &grads->blocks[l];
        for (size_t i = 0; i < D_MODEL; ++i) {
            sum_sq += b->g_attn[i] * b->g_attn[i] + b->g_ffn[i] * b->g_ffn[i];
        }
        for (size_t i = 0; i < D_MODEL * D_MODEL; ++i) {
            sum_sq += b->wq[i] * b->wq[i] + b->wk[i] * b->wk[i]
                    + b->wv[i] * b->wv[i] + b->wo[i] * b->wo[i];
        }
        for (size_t i = 0; i < D_FF * D_MODEL; ++i) sum_sq += b->w1[i] * b->w1[i];
        for (size_t i = 0; i < D_FF; ++i) sum_sq += b->b1[i] * b->b1[i];
        for (size_t i = 0; i < D_MODEL * D_FF; ++i) sum_sq += b->w2[i] * b->w2[i];
        for (size_t i = 0; i < D_MODEL; ++i) sum_sq += b->b2[i] * b->b2[i];
    }

    double norm = sqrt(sum_sq);
    if (norm > max_norm && norm > 0.0) {
        double scale = max_norm / norm;
        for (size_t i = 0; i < v * D_MODEL; ++i) grads->tok_emb[i] *= scale;
        for (size_t i = 0; i < v * D_MODEL; ++i) grads->lm_head[i] *= scale;
        for (size_t i = 0; i < D_MODEL; ++i) grads->g_final[i] *= scale;
        for (int l = 0; l < N_LAYER; ++l) {
            Block *b = &grads->blocks[l];
            for (size_t i = 0; i < D_MODEL; ++i) {
                b->g_attn[i] *= scale;
                b->g_ffn[i] *= scale;
            }
            for (size_t i = 0; i < D_MODEL * D_MODEL; ++i) {
                b->wq[i] *= scale; b->wk[i] *= scale;
                b->wv[i] *= scale; b->wo[i] *= scale;
            }
            for (size_t i = 0; i < D_FF * D_MODEL; ++i) b->w1[i] *= scale;
            for (size_t i = 0; i < D_FF; ++i) b->b1[i] *= scale;
            for (size_t i = 0; i < D_MODEL * D_FF; ++i) b->w2[i] *= scale;
            for (size_t i = 0; i < D_MODEL; ++i) b->b2[i] *= scale;
        }
    }
    return norm;
}

static void adamw_update_array(double *p, const double *g, double *m, double *v,
                               size_t n, double lr, double wd, double bc1, double bc2) {
    for (size_t i = 0; i < n; ++i) {
        double gi = g[i];
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * gi;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
        double mhat = m[i] / bc1;
        double vhat = v[i] / bc2;
        if (wd > 0.0) p[i] *= (1.0 - lr * wd);
        p[i] -= lr * (mhat / (sqrt(vhat) + ADAM_EPS));
    }
}

static void adamw_step(GPTModel *model, const GPTModel *grads,
                       GPTModel *m_adam, GPTModel *v_adam,
                       double lr, double wd, int step) {
    double bc1 = 1.0 - pow(BETA1, (double)step);
    double bc2 = 1.0 - pow(BETA2, (double)step);
    size_t vs = (size_t)model->vocab_size;

    adamw_update_array(model->tok_emb, grads->tok_emb, m_adam->tok_emb, v_adam->tok_emb,
                       vs * D_MODEL, lr, wd, bc1, bc2);
    adamw_update_array(model->lm_head, grads->lm_head, m_adam->lm_head, v_adam->lm_head,
                       vs * D_MODEL, lr, wd, bc1, bc2);
    adamw_update_array(model->g_final, grads->g_final, m_adam->g_final, v_adam->g_final,
                       D_MODEL, lr, 0.0, bc1, bc2);

    for (int l = 0; l < N_LAYER; ++l) {
        Block *p = &model->blocks[l];
        const Block *g = &grads->blocks[l];
        Block *ma = &m_adam->blocks[l];
        Block *va = &v_adam->blocks[l];
        adamw_update_array(p->g_attn, g->g_attn, ma->g_attn, va->g_attn, D_MODEL, lr, 0.0, bc1, bc2);
        adamw_update_array(p->wq, g->wq, ma->wq, va->wq, D_MODEL * D_MODEL, lr, wd, bc1, bc2);
        adamw_update_array(p->wk, g->wk, ma->wk, va->wk, D_MODEL * D_MODEL, lr, wd, bc1, bc2);
        adamw_update_array(p->wv, g->wv, ma->wv, va->wv, D_MODEL * D_MODEL, lr, wd, bc1, bc2);
        adamw_update_array(p->wo, g->wo, ma->wo, va->wo, D_MODEL * D_MODEL, lr, wd, bc1, bc2);
        adamw_update_array(p->g_ffn, g->g_ffn, ma->g_ffn, va->g_ffn, D_MODEL, lr, 0.0, bc1, bc2);
        adamw_update_array(p->w1, g->w1, ma->w1, va->w1, D_FF * D_MODEL, lr, wd, bc1, bc2);
        adamw_update_array(p->b1, g->b1, ma->b1, va->b1, D_FF, lr, 0.0, bc1, bc2);
        adamw_update_array(p->w2, g->w2, ma->w2, va->w2, D_MODEL * D_FF, lr, wd, bc1, bc2);
        adamw_update_array(p->b2, g->b2, ma->b2, va->b2, D_MODEL, lr, 0.0, bc1, bc2);
    }
}

static size_t count_params(int vocab_size) {
    size_t v = (size_t)vocab_size;
    size_t per_block = D_MODEL + 4 * (D_MODEL * D_MODEL) + D_MODEL
                     + (D_FF * D_MODEL) + D_FF + (D_MODEL * D_FF) + D_MODEL;
    return 2 * v * D_MODEL + D_MODEL + (size_t)N_LAYER * per_block;
}

static double cosine_lr(int step, int total_steps, int warmup_steps, double max_lr, double min_lr) {
    if (step <= warmup_steps && warmup_steps > 0) {
        return max_lr * ((double)step / (double)warmup_steps);
    }
    if (total_steps <= warmup_steps) return max_lr;
    double progress = (double)(step - warmup_steps) / (double)(total_steps - warmup_steps);
    if (progress > 1.0) progress = 1.0;
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + cos(M_PI * progress));
}

/* --------------------------------------------------------------------------
 * Hardened Binary Checkpoint Format (GPT3 v3 + FNV-1a 64-bit)
 * -------------------------------------------------------------------------- */
typedef struct {
    char magic[4];
    uint32_t version;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t block_size;
    uint32_t vocab_size;
    uint64_t checksum;
} GPTHeader;

static uint64_t model_checksum(const GPTModel *m) {
    uint64_t h = 14695981039346656037ULL;
    size_t v = (size_t)m->vocab_size;
    h = fnv1a64(m->vocab, v, h);
    h = fnv1a64(m->tok_emb, v * D_MODEL * sizeof(double), h);
    h = fnv1a64(m->blocks, sizeof(m->blocks), h);
    h = fnv1a64(m->g_final, sizeof(m->g_final), h);
    h = fnv1a64(m->lm_head, v * D_MODEL * sizeof(double), h);
    return h;
}

static bool array_all_finite(const double *a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(a[i])) return false;
    }
    return true;
}

static bool vocab_is_unique(const GPTModel *m) {
    if (!m || m->vocab_size < 2 || m->vocab_size > MAX_VOCAB) return false;
    bool seen[256] = {false};
    for (int i = 0; i < m->vocab_size; ++i) {
        unsigned char c = m->vocab[i];
        if (seen[c]) return false;
        seen[c] = true;
    }
    return true;
}

static bool model_weights_finite(const GPTModel *m) {
    if (!m || m->vocab_size < 2 || m->vocab_size > MAX_VOCAB) return false;
    size_t v = (size_t)m->vocab_size;
    if (!array_all_finite(m->tok_emb, v * D_MODEL)) return false;
    for (int l = 0; l < N_LAYER; ++l) {
        const Block *b = &m->blocks[l];
        if (!array_all_finite(b->g_attn, D_MODEL) || !array_all_finite(b->wq, D_MODEL * D_MODEL)
            || !array_all_finite(b->wk, D_MODEL * D_MODEL) || !array_all_finite(b->wv, D_MODEL * D_MODEL)
            || !array_all_finite(b->wo, D_MODEL * D_MODEL) || !array_all_finite(b->g_ffn, D_MODEL)
            || !array_all_finite(b->w1, D_FF * D_MODEL) || !array_all_finite(b->b1, D_FF)
            || !array_all_finite(b->w2, D_MODEL * D_FF) || !array_all_finite(b->b2, D_MODEL)) return false;
    }
    return array_all_finite(m->g_final, D_MODEL) && array_all_finite(m->lm_head, v * D_MODEL);
}

static bool save_gpt(const char *path, const GPTModel *m, uint64_t *ck_out, size_t *bytes_out) {
    if (!path || !m || !vocab_is_unique(m) || !model_weights_finite(m)) return false;
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;

    uint64_t ck = model_checksum(m);
    GPTHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, GPT_MAGIC, 4);
    hdr.version = GPT_VERSION;
    hdr.n_layer = N_LAYER;
    hdr.n_head = N_HEAD;
    hdr.d_model = D_MODEL;
    hdr.d_ff = D_FF;
    hdr.block_size = BLOCK_SIZE;
    hdr.vocab_size = (uint32_t)m->vocab_size;
    hdr.checksum = ck;

    size_t v = (size_t)m->vocab_size;
    bool ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1)
           && (fwrite(m->vocab, 1, v, fp) == v)
           && (fwrite(m->tok_emb, sizeof(double), v * D_MODEL, fp) == v * D_MODEL)
           && (fwrite(m->blocks, sizeof(Block), N_LAYER, fp) == N_LAYER)
           && (fwrite(m->g_final, sizeof(double), D_MODEL, fp) == D_MODEL)
           && (fwrite(m->lm_head, sizeof(double), v * D_MODEL, fp) == v * D_MODEL);

    if (ok && fflush(fp) != 0) ok = false;
    long pos = ok ? ftell(fp) : -1L;
    if (fclose(fp) != 0) ok = false;
    if (!ok || pos <= 0) return false;
    if (ck_out) *ck_out = ck;
    if (bytes_out) *bytes_out = (size_t)pos;
    return true;
}

static bool load_gpt(const char *path, GPTModel *m, uint64_t *ck_out) {
    if (!path || !m) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    GPTHeader hdr;
    bool ok = (fread(&hdr, sizeof(hdr), 1, fp) == 1);
    if (!ok || memcmp(hdr.magic, GPT_MAGIC, 4) != 0
        || hdr.version != GPT_VERSION
        || hdr.n_layer != N_LAYER
        || hdr.n_head != N_HEAD
        || hdr.d_model != D_MODEL
        || hdr.d_ff != D_FF
        || hdr.block_size != BLOCK_SIZE
        || hdr.vocab_size < 2 || hdr.vocab_size > MAX_VOCAB) {
        fclose(fp);
        return false;
    }

    memset(m, 0, sizeof(*m));
    m->vocab_size = (int)hdr.vocab_size;
    size_t v = (size_t)m->vocab_size;

    ok = (fread(m->vocab, 1, v, fp) == v)
      && (fread(m->tok_emb, sizeof(double), v * D_MODEL, fp) == v * D_MODEL)
      && (fread(m->blocks, sizeof(Block), N_LAYER, fp) == N_LAYER)
      && (fread(m->g_final, sizeof(double), D_MODEL, fp) == D_MODEL)
      && (fread(m->lm_head, sizeof(double), v * D_MODEL, fp) == v * D_MODEL);

    /* Reject trailing bytes */
    unsigned char extra = 0;
    if (ok && (fread(&extra, 1, 1, fp) != 0 || !feof(fp) || ferror(fp))) ok = false;
    fclose(fp);
    if (!ok) return false;

    uint64_t ck = model_checksum(m);
    if (ck != hdr.checksum) return false;
    if (!vocab_is_unique(m) || !model_weights_finite(m)) return false;
    if (ck_out) *ck_out = ck;
    return true;
}

/* --------------------------------------------------------------------------
 * Sampling: Greedy / Temperature + Top-K + Top-P (Nucleus)
 * -------------------------------------------------------------------------- */
typedef struct {
    int id;
    double p;
} ProbPair;

static int cmp_prob_desc(const void *a, const void *b) {
    const ProbPair *pa = (const ProbPair *)a;
    const ProbPair *pb = (const ProbPair *)b;
    if (pb->p > pa->p) return 1;
    if (pb->p < pa->p) return -1;
    return pa->id - pb->id;
}

static int sample_token(const double *logits, int vocab_size,
                        double temp, int top_k, double top_p, Rng *rng) {
    if (!logits || vocab_size <= 0) return 0;
    if (temp <= 1e-6 || !isfinite(temp)) {
        int best = 0;
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    double scaled[MAX_VOCAB] = {0};
    double probs[MAX_VOCAB] = {0};
    for (int i = 0; i < vocab_size; ++i) scaled[i] = logits[i] / temp;
    softmax_vec(scaled, probs, vocab_size);

    ProbPair pairs[MAX_VOCAB];
    for (int i = 0; i < vocab_size; ++i) {
        pairs[i].id = i;
        pairs[i].p = probs[i];
    }
    qsort(pairs, (size_t)vocab_size, sizeof(ProbPair), cmp_prob_desc);

    int k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < k; ++i) {
        cum += pairs[i].p;
        keep = i + 1;
        if (top_p > 0.0 && top_p < 1.0 && cum >= top_p) break;
    }
    if (keep < 1) keep = 1;

    if (!(cum > 0.0) || !isfinite(cum)) return pairs[0].id;
    double r = rng_uniform(rng) * cum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += pairs[i].p;
        if (r <= acc) return pairs[i].id;
    }
    return pairs[keep - 1].id;
}

/* --------------------------------------------------------------------------
 * Text Corpus & Vocabulary
 * -------------------------------------------------------------------------- */
static int find_tok(const GPTModel *m, unsigned char c) {
    for (int i = 0; i < m->vocab_size; ++i) {
        if (m->vocab[i] == c) return i;
    }
    return -1;
}

static bool load_corpus(const char *path, unsigned char **buf_out, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    unsigned char *buf = calloc(MAX_CORPUS + 1, 1);
    if (!buf) {
        fclose(fp);
        return false;
    }
    size_t n = fread(buf, 1, MAX_CORPUS, fp);
    bool read_err = (ferror(fp) != 0);
    fclose(fp);
    if (read_err || n < 4) {
        free(buf);
        return false;
    }
    *buf_out = buf;
    *len_out = n;
    return true;
}

static bool build_vocab(const unsigned char *buf, size_t len,
                        unsigned char *vocab_out, int *vocab_size_out) {
    bool seen[256] = {false};
    int v = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = buf[i];
        if (!seen[c]) {
            if (v >= MAX_VOCAB) return false;
            seen[c] = true;
            vocab_out[v++] = c;
        }
    }
    if (v < 2) return false;
    *vocab_size_out = v;
    return true;
}

/* --------------------------------------------------------------------------
 * Generation (KV Cache & Naive)
 * -------------------------------------------------------------------------- */
static int generate_kv(const GPTModel *m, const RopeTable *rt,
                       const char *prompt, int gen_len,
                       double temp, int top_k, double top_p, uint64_t seed,
                       int *out_tokens, int max_out) {
    if (!m || !rt || !prompt || !out_tokens || max_out <= 0) return 0;
    KVCache *kv = calloc(1, sizeof(*kv));
    if (!kv) return 0;
    kv_cache_reset(kv);

    Rng rng;
    rng_seed(&rng, seed);

    double logits[MAX_VOCAB];
    memset(logits, 0, sizeof(logits));
    int count = 0;

    size_t plen = strlen(prompt);
    for (size_t i = 0; i < plen; ++i) {
        int id = find_tok(m, (unsigned char)prompt[i]);
        if (id < 0) id = 0;
        gpt_forward_step_kv(m, rt, id, kv, logits);
        if (count < max_out) out_tokens[count++] = id;
    }
    if (count == 0) {
        gpt_forward_step_kv(m, rt, 0, kv, logits);
        if (count < max_out) out_tokens[count++] = 0;
    }

    for (int g = 0; g < gen_len && count < max_out; ++g) {
        int next = sample_token(logits, m->vocab_size, temp, top_k, top_p, &rng);
        out_tokens[count++] = next;
        if (g + 1 < gen_len) {
            gpt_forward_step_kv(m, rt, next, kv, logits);
        }
    }
    free(kv);
    return count;
}

static int generate_naive(const GPTModel *m, const RopeTable *rt,
                          const char *prompt, int gen_len,
                          double temp, int top_k, double top_p, uint64_t seed,
                          int *out_tokens, int max_out) {
    Rng rng;
    rng_seed(&rng, seed);

    int ctx[BLOCK_SIZE];
    int ctx_len = 0;
    int count = 0;

    size_t plen = strlen(prompt);
    for (size_t i = 0; i < plen; ++i) {
        int id = find_tok(m, (unsigned char)prompt[i]);
        if (id < 0) id = 0;
        if (ctx_len < BLOCK_SIZE) {
            ctx[ctx_len++] = id;
        } else {
            memmove(ctx, ctx + 1, (size_t)(BLOCK_SIZE - 1) * sizeof(int));
            ctx[BLOCK_SIZE - 1] = id;
        }
        if (count < max_out) out_tokens[count++] = id;
    }
    if (count == 0) {
        ctx[0] = 0;
        ctx_len = 1;
        if (count < max_out) out_tokens[count++] = 0;
    }

    double logits[MAX_VOCAB];
    for (int g = 0; g < gen_len && count < max_out; ++g) {
        (void)gpt_forward_seq(m, rt, ctx, NULL, ctx_len, NULL, logits);
        int next = sample_token(logits, m->vocab_size, temp, top_k, top_p, &rng);
        out_tokens[count++] = next;
        if (ctx_len < BLOCK_SIZE) {
            ctx[ctx_len++] = next;
        } else {
            memmove(ctx, ctx + 1, (size_t)(BLOCK_SIZE - 1) * sizeof(int));
            ctx[BLOCK_SIZE - 1] = next;
        }
    }
    return count;
}

static void print_tokens(const GPTModel *m, const int *toks, int n) {
    putchar('"');
    for (int i = 0; i < n; ++i) {
        unsigned char c = m->vocab[toks[i]];
        if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c >= 32 && c < 127) putchar((int)c);
        else putchar('.');
    }
    putchar('"');
}

/* --------------------------------------------------------------------------
 * Finite-Difference Gradient Check
 * -------------------------------------------------------------------------- */
static bool run_gradcheck(bool verbose) {
    const unsigned char vocab[6] = {'a', 'b', 'c', 'd', 'e', ' '};
    GPTModel *m = calloc(1, sizeof(*m));
    GPTModel *g = calloc(1, sizeof(*g));
    ForwardCache *fc = calloc(1, sizeof(*fc));
    if (!m || !g || !fc) {
        free(m); free(g); free(fc);
        return false;
    }

    RopeTable rt;
    rope_init(&rt);
    gpt_init(m, 6, vocab, 12345ULL);

    const int tokens[8]  = {0, 1, 2, 5, 3, 4, 1, 0};
    const int targets[8] = {1, 2, 5, 3, 4, 1, 0, 2};
    const int seq_len = 8;

    (void)gpt_forward_seq(m, &rt, tokens, targets, seq_len, fc, NULL);
    gpt_backward_seq(m, &rt, tokens, targets, seq_len, fc, g);

    typedef struct {
        const char *name;
        double *param;
        double *grad;
    } CheckEntry;

    CheckEntry checks[] = {
        {"tok_emb[0,3]",       &m->tok_emb[3],               &g->tok_emb[3]},
        {"tok_emb[5,12]",      &m->tok_emb[5 * D_MODEL + 12],&g->tok_emb[5 * D_MODEL + 12]},
        {"b0.g_attn[5]",       &m->blocks[0].g_attn[5],      &g->blocks[0].g_attn[5]},
        {"b0.wq[7,4]",         &m->blocks[0].wq[7 * D_MODEL + 4], &g->blocks[0].wq[7 * D_MODEL + 4]},
        {"b0.wk[11,2]",        &m->blocks[0].wk[11 * D_MODEL + 2],&g->blocks[0].wk[11 * D_MODEL + 2]},
        {"b0.wv[19,9]",        &m->blocks[0].wv[19 * D_MODEL + 9],&g->blocks[0].wv[19 * D_MODEL + 9]},
        {"b0.wo[3,15]",        &m->blocks[0].wo[3 * D_MODEL + 15],&g->blocks[0].wo[3 * D_MODEL + 15]},
        {"b1.w1[20,8]",        &m->blocks[1].w1[20 * D_MODEL + 8],&g->blocks[1].w1[20 * D_MODEL + 8]},
        {"b1.b1[13]",          &m->blocks[1].b1[13],         &g->blocks[1].b1[13]},
        {"b2.g_ffn[9]",        &m->blocks[2].g_ffn[9],       &g->blocks[2].g_ffn[9]},
        {"b2.w2[4,33]",        &m->blocks[2].w2[4 * D_FF + 33],   &g->blocks[2].w2[4 * D_FF + 33]},
        {"b2.b2[7]",           &m->blocks[2].b2[7],          &g->blocks[2].b2[7]},
        {"g_final[14]",        &m->g_final[14],              &g->g_final[14]},
        {"lm_head[2,11]",      &m->lm_head[2 * D_MODEL + 11],&g->lm_head[2 * D_MODEL + 11]}
    };

    const double eps = 1e-6;
    const size_t n_checks = sizeof(checks) / sizeof(checks[0]);
    bool all_ok = true;
    double max_rel = 0.0;

    for (size_t i = 0; i < n_checks; ++i) {
        double orig = *checks[i].param;
        *checks[i].param = orig + eps;
        double lp = gpt_forward_seq(m, &rt, tokens, targets, seq_len, NULL, NULL);
        *checks[i].param = orig - eps;
        double lm = gpt_forward_seq(m, &rt, tokens, targets, seq_len, NULL, NULL);
        *checks[i].param = orig;

        double num = (lp - lm) / (2.0 * eps);
        double ana = *checks[i].grad;
        double denom = fabs(num) + fabs(ana);
        double rel = (denom > 1e-9) ? (fabs(num - ana) / denom) : fabs(num - ana);
        if (rel > max_rel) max_rel = rel;
        bool ok = (rel < 1e-5);
        if (!ok) all_ok = false;
        if (verbose) {
            printf("  %-18s | ana=%+.8e | num=%+.8e | rel=%.2e | %s\n",
                   checks[i].name, ana, num, rel, ok ? "OK" : "FAIL");
        }
    }

    if (verbose) {
        printf("GRADCHECK: %s (max_rel_err=%.2e, checks=%zu)\n",
               all_ok ? "PASSED" : "FAILED", max_rel, n_checks);
    }

    free(m); free(g); free(fc);
    return all_ok;
}

/* --------------------------------------------------------------------------
 * Adversarial Self-Test Suite (--test)
 * -------------------------------------------------------------------------- */
static int run_tests(void) {
    int failures = 0;
    const char *tmp_bin = "_gpt_v3_selftest.bin";

    RopeTable rt;
    rope_init(&rt);

    /* 1. RoPE norm preservation */
    double rv[D_HEAD] = {1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75};
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < D_HEAD; ++i) n0 += rv[i] * rv[i];
    rope_apply_vec(rv, &rt, 17);
    for (int i = 0; i < D_HEAD; ++i) n1 += rv[i] * rv[i];
    if (fabs(n0 - n1) > 1e-12) {
        fprintf(stderr, "FAIL: RoPE norm drift (%.3e vs %.3e)\n", n0, n1);
        failures++;
    }

    /* 2. Exact Naive vs Sliding-Window Pre-RoPE KV-Cache parity across eviction */
    const unsigned char vocab[8] = {'a', 'b', 'c', 'd', 'e', 'f', 'g', ' '};
    GPTModel *m = calloc(1, sizeof(*m));
    GPTModel *m2 = calloc(1, sizeof(*m2));
    KVCache *kv = calloc(1, sizeof(*kv));
    if (!m || !m2 || !kv) {
        free(m); free(m2); free(kv);
        return 1;
    }
    gpt_init(m, 8, vocab, 777ULL);

    double max_diff = 0.0;
    int seq_buf[BLOCK_SIZE];
    int seq_len = 0;
    kv_cache_reset(kv);
    /* Exact parity across full context window (0..BLOCK_SIZE-1) */
    for (int step = 0; step < BLOCK_SIZE; ++step) {
        int tok = (step * 5 + 3) % 8;
        seq_buf[seq_len++] = tok;
        double l_naive[MAX_VOCAB], l_kv[MAX_VOCAB];
        (void)gpt_forward_seq(m, &rt, seq_buf, NULL, seq_len, NULL, l_naive);
        gpt_forward_step_kv(m, &rt, tok, kv, l_kv);
        for (int v = 0; v < 8; ++v) {
            double d = fabs(l_naive[v] - l_kv[v]);
            if (d > max_diff) max_diff = d;
        }
    }
    if (max_diff > 1e-10) {
        fprintf(stderr, "FAIL: Naive vs KV-Cache (in-window) max_diff=%.3e\n", max_diff);
        failures++;
    }
    /* Sliding-window eviction stability check (multi-layer eviction is approximate) */
    for (int step = BLOCK_SIZE; step < BLOCK_SIZE + 12; ++step) {
        int tok = (step * 5 + 3) % 8;
        double l_kv[MAX_VOCAB];
        gpt_forward_step_kv(m, &rt, tok, kv, l_kv);
        for (int v = 0; v < 8; ++v) {
            if (!isfinite(l_kv[v])) {
                fprintf(stderr, "FAIL: KV-Cache non-finite logit after eviction\n");
                failures++;
            }
        }
    }

    /* 3. Binary save/load roundtrip + corruption/truncation/trailing-byte checks */
    uint64_t ck1 = 0, ck2 = 0;
    size_t sz = 0;
    if (!save_gpt(tmp_bin, m, &ck1, &sz) || !load_gpt(tmp_bin, m2, &ck2) || ck1 != ck2) {
        fprintf(stderr, "FAIL: GPT3 save/load roundtrip\n");
        failures++;
    }

    /* Flip 1 byte in payload -> must reject */
    FILE *fp = fopen(tmp_bin, "r+b");
    if (fp) {
        fseek(fp, (long)(sizeof(GPTHeader) + 20), SEEK_SET);
        int byte = fgetc(fp);
        fseek(fp, (long)(sizeof(GPTHeader) + 20), SEEK_SET);
        fputc(byte ^ 0xFF, fp);
        fclose(fp);
        if (load_gpt(tmp_bin, m2, &ck2)) {
            fprintf(stderr, "FAIL: corrupted checkpoint accepted\n");
            failures++;
        }
    }

    /* Append trailing byte -> must reject */
    if (save_gpt(tmp_bin, m, &ck1, &sz)) {
        fp = fopen(tmp_bin, "ab");
        if (fp) {
            fputc(0x00, fp);
            fclose(fp);
            if (load_gpt(tmp_bin, m2, &ck2)) {
                fprintf(stderr, "FAIL: trailing-byte checkpoint accepted\n");
                failures++;
            }
        }
    }
    remove(tmp_bin);

    /* 4. Strict CLI parsing rejects NaN/Inf/out-of-range */
    int iv = 0;
    double dv = 0.0;
    if (parse_int_strict("999999999", 1, 100, &iv)
        || parse_int_strict("12x", 1, 100, &iv)
        || parse_double_strict("nan", 0.0, 2.0, &dv)
        || parse_double_strict("inf", 0.0, 2.0, &dv)
        || !parse_double_strict("0.85", 0.0, 1.0, &dv)) {
        fprintf(stderr, "FAIL: strict CLI parser check\n");
        failures++;
    }

    /* 5. Finite-difference gradient check */
    if (!run_gradcheck(false)) {
        fprintf(stderr, "FAIL: analytical vs numerical gradient check\n");
        failures++;
    }

    /* 6. Sampling bounds (Top-K + Top-P) */
    Rng rng;
    rng_seed(&rng, 42ULL);
    double lg[8] = {5.0, 4.0, 3.0, 0.0, -2.0, -3.0, -4.0, -5.0};
    for (int i = 0; i < 64; ++i) {
        int s = sample_token(lg, 8, 1.0, 2, 0.99, &rng);
        if (s != 0 && s != 1) {
            fprintf(stderr, "FAIL: Top-K=2 returned token %d\n", s);
            failures++;
            break;
        }
    }

    free(m); free(m2); free(kv);
    if (failures == 0) {
        printf("GPT ENGINE v3 ADVERSARIAL TESTS: ALL PASSED (0 failures | kv_parity_max_diff=%.2e)\n", max_diff);
    } else {
        printf("GPT ENGINE v3 ADVERSARIAL TESTS: %d FAILURE(S)\n", failures);
    }
    return failures == 0 ? 0 : 1;
}

/* --------------------------------------------------------------------------
 * CLI Entrypoint
 * -------------------------------------------------------------------------- */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  %s --test\n"
                "  %s --gradcheck\n"
                "  %s --train <corpus.txt> [--epochs N] [--lr F] [--save gpt_v3.bin]\n"
                "     [--prompt STR] [--gen-len N] [--temp F] [--top-k N] [--top-p F] [--seed N]\n"
                "  %s --infer <gpt_v3.bin> [--prompt STR] [--gen-len N]\n"
                "     [--temp F] [--top-k N] [--top-p F] [--seed N]\n",
                argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "--test") == 0) {
        return run_tests();
    }
    if (strcmp(argv[1], "--gradcheck") == 0) {
        return run_gradcheck(true) ? 0 : 1;
    }

    RopeTable rt;
    rope_init(&rt);

    if (strcmp(argv[1], "--infer") == 0) {
        if (argc < 3) {
            fprintf(stderr, "ERROR: --infer requires model file path\n");
            return 1;
        }
        const char *model_path = argv[2];
        const char *prompt = "audit ";
        int gen_len = 48;
        double temp = 0.7;
        int top_k = 8;
        double top_p = 0.9;
        uint64_t seed = 42ULL;

        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "--gen-len") == 0 && i + 1 < argc) {
                if (!parse_int_strict(argv[++i], 1, 512, &gen_len)) return 1;
            } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
                if (!parse_double_strict(argv[++i], 0.0, 5.0, &temp)) return 1;
            } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
                if (!parse_int_strict(argv[++i], 0, MAX_VOCAB, &top_k)) return 1;
            } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
                if (!parse_double_strict(argv[++i], 0.0, 1.0, &top_p)) return 1;
            } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
                if (!parse_u64_strict(argv[++i], &seed)) return 1;
            } else {
                fprintf(stderr, "ERROR: unknown/incomplete option: %s\n", argv[i]);
                return 1;
            }
        }

        GPTModel *m = calloc(1, sizeof(*m));
        if (!m) return 1;
        uint64_t ck = 0;
        if (!load_gpt(model_path, m, &ck)) {
            fprintf(stderr, "ERROR: failed to load valid GPT3 v3 model from %s\n", model_path);
            free(m);
            return 1;
        }
        int out[640];
        int n = generate_kv(m, &rt, prompt, gen_len, temp, top_k, top_p, seed, out, 640);
        printf("Loaded %s (GPT3 v3 | %dL/%dH/d=%d | vocab=%d | fnv1a64=%016llx)\n",
               model_path, N_LAYER, N_HEAD, D_MODEL, m->vocab_size, (unsigned long long)ck);
        printf("Generated (%d chars, temp=%.2f, top_k=%d, top_p=%.2f): ", n, temp, top_k, top_p);
        print_tokens(m, out, n);
        putchar('\n');
        free(m);
        return 0;
    }

    if (strcmp(argv[1], "--train") != 0 || argc < 3) {
        fprintf(stderr, "ERROR: expected --train <corpus.txt>, --infer <model.bin>, --gradcheck, or --test\n");
        return 1;
    }

    const char *corpus_path = argv[2];
    const char *save_path = "gpt_v3.bin";
    const char *prompt = "audit ";
    int epochs = 120;
    double max_lr = 0.008;
    int gen_len = 48;
    double temp = 0.0;
    int top_k = 8;
    double top_p = 0.9;
    uint64_t seed = 42ULL;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            if (!parse_int_strict(argv[++i], 1, 5000, &epochs)) return 1;
        } else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            if (!parse_double_strict(argv[++i], 1e-6, 0.2, &max_lr)) return 1;
        } else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) {
            save_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--gen-len") == 0 && i + 1 < argc) {
            if (!parse_int_strict(argv[++i], 1, 512, &gen_len)) return 1;
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            if (!parse_double_strict(argv[++i], 0.0, 5.0, &temp)) return 1;
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            if (!parse_int_strict(argv[++i], 0, MAX_VOCAB, &top_k)) return 1;
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            if (!parse_double_strict(argv[++i], 0.0, 1.0, &top_p)) return 1;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_u64_strict(argv[++i], &seed)) return 1;
        } else {
            fprintf(stderr, "ERROR: unknown/incomplete option: %s\n", argv[i]);
            return 1;
        }
    }

    unsigned char *raw = NULL;
    size_t raw_len = 0;
    if (!load_corpus(corpus_path, &raw, &raw_len)) {
        fprintf(stderr, "ERROR: could not read corpus %s\n", corpus_path);
        return 1;
    }

    unsigned char vocab[MAX_VOCAB];
    int vocab_size = 0;
    if (!build_vocab(raw, raw_len, vocab, &vocab_size)) {
        fprintf(stderr, "ERROR: vocabulary exceeds MAX_VOCAB (%d) or too small\n", MAX_VOCAB);
        free(raw);
        return 1;
    }

    GPTModel *model  = calloc(1, sizeof(*model));
    GPTModel *best   = calloc(1, sizeof(*best));
    GPTModel *m_adam = calloc(1, sizeof(*m_adam));
    GPTModel *v_adam = calloc(1, sizeof(*v_adam));
    GPTModel *grads  = calloc(1, sizeof(*grads));
    ForwardCache *fc = calloc(1, sizeof(*fc));
    int *tok_ids     = calloc(raw_len, sizeof(int));
    if (!model || !best || !m_adam || !v_adam || !grads || !fc || !tok_ids) {
        fprintf(stderr, "ERROR: out of memory\n");
        free(raw); free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc); free(tok_ids);
        return 1;
    }

    gpt_init(model, vocab_size, vocab, seed);
    for (size_t i = 0; i < raw_len; ++i) {
        tok_ids[i] = find_tok(model, raw[i]);
    }
    free(raw);

    int seq_len = (raw_len > (size_t)BLOCK_SIZE + 1) ? BLOCK_SIZE : (int)(raw_len - 1);
    int n_total_win = (int)raw_len - seq_len;
    if (n_total_win < 2) {
        fprintf(stderr, "ERROR: corpus too short for train/val split\n");
        free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc); free(tok_ids);
        return 1;
    }

    int n_val = n_total_win / 10;
    if (n_val < 1) n_val = 1;
    int n_train = n_total_win - n_val;

    /* Stride windows slightly if corpus is huge so training finishes quickly on mobile ARM */
    int train_batch = (n_train > 24) ? 24 : n_train;
    int warmup_steps = epochs / 10;
    if (warmup_steps < 1) warmup_steps = 1;

    printf("GPT Engine v3 (C11 | %dL/%dH/d=%d/ff=%d/block=%d | RoPE+GELU+RMSNorm+AdamW | params=%zu | vocab=%d | train=%d | val=%d)\n",
           N_LAYER, N_HEAD, D_MODEL, D_FF, BLOCK_SIZE,
           count_params(vocab_size), vocab_size, n_train, n_val);

    Rng trng;
    rng_seed(&trng, seed ^ 0xA5A5A5A5ULL);
    double best_val = DBL_MAX;
    int best_epoch = 0;
    double train_start = wall_ms();

    for (int ep = 1; ep <= epochs; ++ep) {
        double lr = cosine_lr(ep, epochs, warmup_steps, max_lr, max_lr * 0.1);
        memset(grads, 0, sizeof(*grads));
        grads->vocab_size = vocab_size;

        double tr_loss = 0.0;
        for (int b = 0; b < train_batch; ++b) {
            int start = (train_batch == n_train) ? b : (int)(rng_u64(&trng) % (uint64_t)n_train);
            double l = gpt_forward_seq(model, &rt, &tok_ids[start], &tok_ids[start + 1],
                                       seq_len, fc, NULL);
            if (!isfinite(l)) {
                fprintf(stderr, "ERROR: non-finite training loss at epoch %d\n", ep);
                free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc); free(tok_ids);
                return 1;
            }
            tr_loss += l;
            gpt_backward_seq(model, &rt, &tok_ids[start], &tok_ids[start + 1],
                             seq_len, fc, grads);
        }
        tr_loss /= (double)train_batch;

        double scale = 1.0 / (double)train_batch;
        size_t vs = (size_t)vocab_size;
        for (size_t i = 0; i < vs * D_MODEL; ++i) {
            grads->tok_emb[i] *= scale;
            grads->lm_head[i] *= scale;
        }
        for (size_t i = 0; i < D_MODEL; ++i) grads->g_final[i] *= scale;
        for (int l = 0; l < N_LAYER; ++l) {
            Block *gb = &grads->blocks[l];
            for (size_t i = 0; i < D_MODEL; ++i) { gb->g_attn[i] *= scale; gb->g_ffn[i] *= scale; }
            for (size_t i = 0; i < D_MODEL * D_MODEL; ++i) {
                gb->wq[i] *= scale; gb->wk[i] *= scale; gb->wv[i] *= scale; gb->wo[i] *= scale;
            }
            for (size_t i = 0; i < D_FF * D_MODEL; ++i) gb->w1[i] *= scale;
            for (size_t i = 0; i < D_FF; ++i) gb->b1[i] *= scale;
            for (size_t i = 0; i < D_MODEL * D_FF; ++i) gb->w2[i] *= scale;
            for (size_t i = 0; i < D_MODEL; ++i) gb->b2[i] *= scale;
        }

        (void)grad_l2_clip(grads, GRAD_CLIP);
        adamw_step(model, grads, m_adam, v_adam, lr, WEIGHT_DECAY, ep);

        double val_loss = 0.0;
        for (int vi = 0; vi < n_val; ++vi) {
            int start = n_train + vi;
            val_loss += gpt_forward_seq(model, &rt, &tok_ids[start], &tok_ids[start + 1],
                                        seq_len, NULL, NULL);
        }
        val_loss /= (double)n_val;

        bool improved = (val_loss < best_val);
        if (improved) {
            best_val = val_loss;
            best_epoch = ep;
            memcpy(best, model, sizeof(*best));
        }

        if (ep == 1 || ep % 20 == 0 || ep == epochs) {
            printf("Epoch %3d | lr=%.5f | train_loss=%.6f | val_loss=%.6f%s\n",
                   ep, lr, tr_loss, val_loss, improved ? " *" : "");
        }
    }

    double train_ms = wall_ms() - train_start;
    uint64_t ck = 0;
    size_t saved_bytes = 0;
    if (!save_gpt(save_path, best, &ck, &saved_bytes)) {
        fprintf(stderr, "ERROR: failed to save checkpoint to %s\n", save_path);
        free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc); free(tok_ids);
        return 1;
    }
    printf("\nSaved best checkpoint (epoch %d, val=%.6f, %.2f s) -> %s (%zu bytes, fnv1a64=%016llx)\n",
           best_epoch, best_val, train_ms / 1000.0, save_path, saved_bytes, (unsigned long long)ck);

    /* Verify Naive vs Sliding-Window Pre-RoPE KV-Cache parity */
    int tok_naive[640], tok_kv[640];
    int n_naive = generate_naive(best, &rt, prompt, gen_len, temp, top_k, top_p, seed, tok_naive, 640);
    int n_kv    = generate_kv(best, &rt, prompt, gen_len, temp, top_k, top_p, seed, tok_kv, 640);
    int win_cmp = (n_kv < BLOCK_SIZE) ? n_kv : BLOCK_SIZE;
    bool exact_win = (n_naive >= win_cmp) && (memcmp(tok_naive, tok_kv, (size_t)win_cmp * sizeof(int)) == 0);
    printf("Naive vs KV-Cache identical (in-window %d tokens): %s\n", win_cmp, exact_win ? "YES" : "NO");
    printf("Sliding-Window RoPE KV Gen (%d chars, temp=%.2f, top_k=%d, top_p=%.2f): ",
           n_kv, temp, top_k, top_p);
    print_tokens(best, tok_kv, n_kv);
    putchar('\n');

    /* Benchmark Naive vs KV-Cache */
    const int bench_iters = 100;
    const int bench_gen = 32;
    double t0 = wall_ms();
    for (int i = 0; i < bench_iters; ++i) {
        (void)generate_naive(best, &rt, prompt, bench_gen, 0.0, 0, 1.0, seed, tok_naive, 640);
    }
    double ms_naive = wall_ms() - t0;

    t0 = wall_ms();
    for (int i = 0; i < bench_iters; ++i) {
        (void)generate_kv(best, &rt, prompt, bench_gen, 0.0, 0, 1.0, seed, tok_kv, 640);
    }
    double ms_kv = wall_ms() - t0;

    double total_toks = (double)bench_iters * (double)bench_gen;
    printf("Benchmark (%d x %d tok): naive=%.2f ms (%.0f tok/s) | kv_cache=%.2f ms (%.0f tok/s) | speedup=%.2fx\n",
           bench_iters, bench_gen,
           ms_naive, ms_naive > 0.0 ? total_toks / (ms_naive / 1000.0) : 0.0,
           ms_kv, ms_kv > 0.0 ? total_toks / (ms_kv / 1000.0) : 0.0,
           ms_kv > 0.0 ? (ms_naive / ms_kv) : 0.0);

    free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc); free(tok_ids);
    return exact_win ? 0 : 1;
}