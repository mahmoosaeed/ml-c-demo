#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_VOCAB  64
#define MAX_CORPUS 4096
#define BLOCK_SIZE 16
#define N_LAYERS   2
#define N_HEADS    2
#define D_MODEL    16
#define HEAD_DIM   (D_MODEL / N_HEADS)
#define D_FF       32
#define NORM_EPS   1e-6

#define GPT_MAGIC   0x47505432u /* "GPT2" */
#define GPT_VERSION 1u

static uint32_t rng_state = 20261228u;

static double rng_u01(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (double)(rng_state >> 8) / (double)(1u << 24);
}

static double rng_range(double lo, double hi) {
    return lo + rng_u01() * (hi - lo);
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const uint8_t *b = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    double norm1_g[D_MODEL];
    double wq[D_MODEL][D_MODEL];
    double wk[D_MODEL][D_MODEL];
    double wv[D_MODEL][D_MODEL];
    double wo[D_MODEL][D_MODEL];

    double norm2_g[D_MODEL];
    double w1[D_FF][D_MODEL];
    double b1[D_FF];
    double w2[D_MODEL][D_FF];
    double b2[D_MODEL];
} Block;

typedef struct {
    int vocab_size;
    unsigned char vocab[MAX_VOCAB];
    double tok_emb[MAX_VOCAB][D_MODEL];
    double pos_emb[BLOCK_SIZE][D_MODEL];
    Block blocks[N_LAYERS];
    double final_norm_g[D_MODEL];
    double w_lm[MAX_VOCAB][D_MODEL];
    double b_lm[MAX_VOCAB];
} GPTModel;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_model;
    uint32_t block_size;
    uint32_t vocab_size;
    uint32_t reserved;
    uint64_t payload_fnv1a64;
} GPTHeader;

typedef struct {
    double x_in[BLOCK_SIZE][D_MODEL];
    double n1[BLOCK_SIZE][D_MODEL];
    double n1_inv_rms[BLOCK_SIZE];

    double q[BLOCK_SIZE][D_MODEL];
    double k[BLOCK_SIZE][D_MODEL];
    double v[BLOCK_SIZE][D_MODEL];
    double attn[N_HEADS][BLOCK_SIZE][BLOCK_SIZE];
    double attn_cat[BLOCK_SIZE][D_MODEL];
    double attn_out[BLOCK_SIZE][D_MODEL];

    double x_mid[BLOCK_SIZE][D_MODEL];
    double n2[BLOCK_SIZE][D_MODEL];
    double n2_inv_rms[BLOCK_SIZE];

    double ff_pre[BLOCK_SIZE][D_FF];
    double ff_act[BLOCK_SIZE][D_FF];
    double ff_out[BLOCK_SIZE][D_MODEL];
    double x_out[BLOCK_SIZE][D_MODEL];
} BlockCache;

typedef struct {
    BlockCache bc[N_LAYERS];
    double final_n[BLOCK_SIZE][D_MODEL];
    double final_inv_rms[BLOCK_SIZE];
    double logits[BLOCK_SIZE][MAX_VOCAB];
    double probs[BLOCK_SIZE][MAX_VOCAB];
} ForwardCache;

typedef struct {
    double k[N_LAYERS][BLOCK_SIZE][D_MODEL];
    double v[N_LAYERS][BLOCK_SIZE][D_MODEL];
} KVCache;

static void rmsnorm_fwd(const double x[D_MODEL], const double g[D_MODEL],
                        double out[D_MODEL], double *out_inv) {
    double sq = 0.0;
    for (int d = 0; d < D_MODEL; ++d) sq += x[d] * x[d];
    double inv = 1.0 / sqrt(sq / (double)D_MODEL + NORM_EPS);
    *out_inv = inv;
    for (int d = 0; d < D_MODEL; ++d) out[d] = (x[d] * inv) * g[d];
}

static void rmsnorm_bwd(const double x[D_MODEL], const double g[D_MODEL],
                        double inv, const double dy[D_MODEL],
                        double dx[D_MODEL], double dg[D_MODEL]) {
    double xhat[D_MODEL];
    double dot = 0.0;
    for (int d = 0; d < D_MODEL; ++d) {
        xhat[d] = x[d] * inv;
        dg[d] += dy[d] * xhat[d];
        dot += (dy[d] * g[d]) * xhat[d];
    }
    double scale = dot / (double)D_MODEL;
    for (int d = 0; d < D_MODEL; ++d) {
        dx[d] += inv * (dy[d] * g[d] - xhat[d] * scale);
    }
}

static int build_vocab(GPTModel *m, const unsigned char *data, size_t len) {
    int seen[256] = {0};
    m->vocab_size = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = data[i];
        if (!seen[c]) {
            if (m->vocab_size >= MAX_VOCAB) return -1;
            seen[c] = 1;
            m->vocab[m->vocab_size++] = c;
        }
    }
    return m->vocab_size;
}

static int char_to_id(const GPTModel *m, unsigned char c) {
    for (int i = 0; i < m->vocab_size; ++i) {
        if (m->vocab[i] == c) return i;
    }
    return -1;
}

static void init_model(GPTModel *m) {
    double s_emb = 0.2;
    for (int v = 0; v < m->vocab_size; ++v) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->tok_emb[v][d] = rng_range(-s_emb, s_emb);
            m->w_lm[v][d] = rng_range(-s_emb, s_emb);
        }
        m->b_lm[v] = 0.0;
    }
    for (int t = 0; t < BLOCK_SIZE; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->pos_emb[t][d] = rng_range(-0.1, 0.1);
        }
    }
    for (int d = 0; d < D_MODEL; ++d) m->final_norm_g[d] = 1.0;

    double w_scale = 1.0 / sqrt((double)D_MODEL) * 0.7;
    double he1 = sqrt(2.0 / (double)D_MODEL) * 0.5;
    double w2s = sqrt(1.0 / (double)D_FF) * 0.5;
    for (int l = 0; l < N_LAYERS; ++l) {
        Block *b = &m->blocks[l];
        for (int d = 0; d < D_MODEL; ++d) {
            b->norm1_g[d] = 1.0;
            b->norm2_g[d] = 1.0;
            b->b2[d] = 0.0;
        }
        for (int i = 0; i < D_MODEL; ++i) {
            for (int j = 0; j < D_MODEL; ++j) {
                b->wq[i][j] = rng_range(-w_scale, w_scale);
                b->wk[i][j] = rng_range(-w_scale, w_scale);
                b->wv[i][j] = rng_range(-w_scale, w_scale);
                b->wo[i][j] = rng_range(-w_scale, w_scale);
            }
        }
        for (int h = 0; h < D_FF; ++h) {
            for (int d = 0; d < D_MODEL; ++d) {
                b->w1[h][d] = rng_range(-he1, he1);
                b->w2[d][h] = rng_range(-w2s, w2s);
            }
            b->b1[h] = 0.02;
        }
    }
}

static void forward_full(const GPTModel *m, const int ids[], int seq_len, ForwardCache *fc) {
    const double inv_sqrt_hd = 1.0 / sqrt((double)HEAD_DIM);

    for (int t = 0; t < seq_len; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            fc->bc[0].x_in[t][d] = m->tok_emb[ids[t]][d] + m->pos_emb[t][d];
        }
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        const Block *b = &m->blocks[l];
        BlockCache *bc = &fc->bc[l];
        if (l > 0) {
            for (int t = 0; t < seq_len; ++t) {
                memcpy(bc->x_in[t], fc->bc[l - 1].x_out[t], sizeof(double) * D_MODEL);
            }
        }

        for (int t = 0; t < seq_len; ++t) {
            rmsnorm_fwd(bc->x_in[t], b->norm1_g, bc->n1[t], &bc->n1_inv_rms[t]);
            for (int i = 0; i < D_MODEL; ++i) {
                double sq = 0.0, sk = 0.0, sv = 0.0;
                for (int j = 0; j < D_MODEL; ++j) {
                    sq += b->wq[i][j] * bc->n1[t][j];
                    sk += b->wk[i][j] * bc->n1[t][j];
                    sv += b->wv[i][j] * bc->n1[t][j];
                }
                bc->q[t][i] = sq;
                bc->k[t][i] = sk;
                bc->v[t][i] = sv;
            }
        }

        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < N_HEADS; ++h) {
                int off = h * HEAD_DIM;
                double scores[BLOCK_SIZE];
                double max_s = -1e30;
                for (int s = 0; s <= t; ++s) {
                    double dot = 0.0;
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dot += bc->q[t][off + d] * bc->k[s][off + d];
                    }
                    scores[s] = dot * inv_sqrt_hd;
                    if (scores[s] > max_s) max_s = scores[s];
                }
                double sum_e = 0.0;
                for (int s = 0; s <= t; ++s) {
                    bc->attn[h][t][s] = exp(scores[s] - max_s);
                    sum_e += bc->attn[h][t][s];
                }
                for (int s = 0; s <= t; ++s) bc->attn[h][t][s] /= sum_e;
                for (int s = t + 1; s < seq_len; ++s) bc->attn[h][t][s] = 0.0;

                for (int d = 0; d < HEAD_DIM; ++d) {
                    double acc = 0.0;
                    for (int s = 0; s <= t; ++s) acc += bc->attn[h][t][s] * bc->v[s][off + d];
                    bc->attn_cat[t][off + d] = acc;
                }
            }

            for (int i = 0; i < D_MODEL; ++i) {
                double acc = 0.0;
                for (int j = 0; j < D_MODEL; ++j) acc += b->wo[i][j] * bc->attn_cat[t][j];
                bc->attn_out[t][i] = acc;
                bc->x_mid[t][i] = bc->x_in[t][i] + acc;
            }

            rmsnorm_fwd(bc->x_mid[t], b->norm2_g, bc->n2[t], &bc->n2_inv_rms[t]);
            for (int h = 0; h < D_FF; ++h) {
                double z = b->b1[h];
                for (int d = 0; d < D_MODEL; ++d) z += b->w1[h][d] * bc->n2[t][d];
                bc->ff_pre[t][h] = z;
                bc->ff_act[t][h] = z > 0.0 ? z : 0.0;
            }
            for (int d = 0; d < D_MODEL; ++d) {
                double z = b->b2[d];
                for (int h = 0; h < D_FF; ++h) z += b->w2[d][h] * bc->ff_act[t][h];
                bc->ff_out[t][d] = z;
                bc->x_out[t][d] = bc->x_mid[t][d] + z;
            }
        }
    }

    const double (*last_x)[D_MODEL] = fc->bc[N_LAYERS - 1].x_out;
    for (int t = 0; t < seq_len; ++t) {
        rmsnorm_fwd(last_x[t], m->final_norm_g, fc->final_n[t], &fc->final_inv_rms[t]);
        double max_l = -1e30;
        for (int v = 0; v < m->vocab_size; ++v) {
            double z = m->b_lm[v];
            for (int d = 0; d < D_MODEL; ++d) z += m->w_lm[v][d] * fc->final_n[t][d];
            fc->logits[t][v] = z;
            if (z > max_l) max_l = z;
        }
        double sum_l = 0.0;
        for (int v = 0; v < m->vocab_size; ++v) {
            fc->probs[t][v] = exp(fc->logits[t][v] - max_l);
            sum_l += fc->probs[t][v];
        }
        for (int v = 0; v < m->vocab_size; ++v) fc->probs[t][v] /= sum_l;
    }
}

/* Single-token incremental forward step using KV Cache (pos < BLOCK_SIZE) */
static void forward_kv_step(const GPTModel *m, int token_id, int pos,
                            KVCache *kv, double out_logits[MAX_VOCAB]) {
    const double inv_sqrt_hd = 1.0 / sqrt((double)HEAD_DIM);
    double x[D_MODEL];
    for (int d = 0; d < D_MODEL; ++d) {
        x[d] = m->tok_emb[token_id][d] + m->pos_emb[pos][d];
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        const Block *b = &m->blocks[l];
        double n1[D_MODEL], inv1;
        rmsnorm_fwd(x, b->norm1_g, n1, &inv1);

        double q[D_MODEL];
        for (int i = 0; i < D_MODEL; ++i) {
            double sq = 0.0, sk = 0.0, sv = 0.0;
            for (int j = 0; j < D_MODEL; ++j) {
                sq += b->wq[i][j] * n1[j];
                sk += b->wk[i][j] * n1[j];
                sv += b->wv[i][j] * n1[j];
            }
            q[i] = sq;
            kv->k[l][pos][i] = sk;
            kv->v[l][pos][i] = sv;
        }

        double cat[D_MODEL];
        for (int h = 0; h < N_HEADS; ++h) {
            int off = h * HEAD_DIM;
            double scores[BLOCK_SIZE];
            double max_s = -1e30;
            for (int s = 0; s <= pos; ++s) {
                double dot = 0.0;
                for (int d = 0; d < HEAD_DIM; ++d) dot += q[off + d] * kv->k[l][s][off + d];
                scores[s] = dot * inv_sqrt_hd;
                if (scores[s] > max_s) max_s = scores[s];
            }
            double sum_e = 0.0;
            double w[BLOCK_SIZE];
            for (int s = 0; s <= pos; ++s) {
                w[s] = exp(scores[s] - max_s);
                sum_e += w[s];
            }
            for (int d = 0; d < HEAD_DIM; ++d) {
                double acc = 0.0;
                for (int s = 0; s <= pos; ++s) acc += (w[s] / sum_e) * kv->v[l][s][off + d];
                cat[off + d] = acc;
            }
        }

        double x_mid[D_MODEL];
        for (int i = 0; i < D_MODEL; ++i) {
            double acc = 0.0;
            for (int j = 0; j < D_MODEL; ++j) acc += b->wo[i][j] * cat[j];
            x_mid[i] = x[i] + acc;
        }

        double n2[D_MODEL], inv2;
        rmsnorm_fwd(x_mid, b->norm2_g, n2, &inv2);
        double ff_act[D_FF];
        for (int h = 0; h < D_FF; ++h) {
            double z = b->b1[h];
            for (int d = 0; d < D_MODEL; ++d) z += b->w1[h][d] * n2[d];
            ff_act[h] = z > 0.0 ? z : 0.0;
        }
        for (int d = 0; d < D_MODEL; ++d) {
            double z = b->b2[d];
            for (int h = 0; h < D_FF; ++h) z += b->w2[d][h] * ff_act[h];
            x[d] = x_mid[d] + z;
        }
    }

    double fn[D_MODEL], inv_f;
    rmsnorm_fwd(x, m->final_norm_g, fn, &inv_f);
    for (int v = 0; v < m->vocab_size; ++v) {
        double z = m->b_lm[v];
        for (int d = 0; d < D_MODEL; ++d) z += m->w_lm[v][d] * fn[d];
        out_logits[v] = z;
    }
}

static void zero_grads(GPTModel *g) {
    memset(g, 0, sizeof(*g));
}

static double accumulate_grads(const GPTModel *m, GPTModel *g,
                               const int ids[], const int targets[], int seq_len) {
    ForwardCache fc;
    forward_full(m, ids, seq_len, &fc);

    const double inv_sqrt_hd = 1.0 / sqrt((double)HEAD_DIM);
    const double inv_t = 1.0 / (double)seq_len;

    double dx_top[BLOCK_SIZE][D_MODEL] = {{0}};
    double loss = 0.0;

    for (int t = 0; t < seq_len; ++t) {
        loss += -log(fmax(fc.probs[t][targets[t]], 1e-12));
        double dfn[D_MODEL] = {0};
        for (int v = 0; v < m->vocab_size; ++v) {
            double dlog = (fc.probs[t][v] - (v == targets[t] ? 1.0 : 0.0)) * inv_t;
            g->b_lm[v] += dlog;
            for (int d = 0; d < D_MODEL; ++d) {
                g->w_lm[v][d] += dlog * fc.final_n[t][d];
                dfn[d] += dlog * m->w_lm[v][d];
            }
        }
        rmsnorm_bwd(fc.bc[N_LAYERS - 1].x_out[t], m->final_norm_g,
                    fc.final_inv_rms[t], dfn, dx_top[t], g->final_norm_g);
    }

    double dx_curr[BLOCK_SIZE][D_MODEL];
    memcpy(dx_curr, dx_top, sizeof(dx_curr));

    for (int l = N_LAYERS - 1; l >= 0; --l) {
        const Block *b = &m->blocks[l];
        Block *gb = &g->blocks[l];
        const BlockCache *bc = &fc.bc[l];

        double dx_mid[BLOCK_SIZE][D_MODEL] = {{0}};
        double dx_prev[BLOCK_SIZE][D_MODEL] = {{0}};
        double dq[BLOCK_SIZE][D_MODEL] = {{0}};
        double dk[BLOCK_SIZE][D_MODEL] = {{0}};
        double dv[BLOCK_SIZE][D_MODEL] = {{0}};

        for (int t = 0; t < seq_len; ++t) {
            /* Residual 2 + FFN backward */
            double dff_act[D_FF] = {0};
            double dn2[D_MODEL] = {0};
            for (int d = 0; d < D_MODEL; ++d) {
                dx_mid[t][d] += dx_curr[t][d];
                gb->b2[d] += dx_curr[t][d];
                for (int h = 0; h < D_FF; ++h) {
                    gb->w2[d][h] += dx_curr[t][d] * bc->ff_act[t][h];
                    dff_act[h] += dx_curr[t][d] * b->w2[d][h];
                }
            }
            for (int h = 0; h < D_FF; ++h) {
                if (bc->ff_pre[t][h] > 0.0) {
                    gb->b1[h] += dff_act[h];
                    for (int d = 0; d < D_MODEL; ++d) {
                        gb->w1[h][d] += dff_act[h] * bc->n2[t][d];
                        dn2[d] += dff_act[h] * b->w1[h][d];
                    }
                }
            }
            rmsnorm_bwd(bc->x_mid[t], b->norm2_g, bc->n2_inv_rms[t], dn2, dx_mid[t], gb->norm2_g);

            /* Residual 1 + Wo backward */
            double dcat[D_MODEL] = {0};
            for (int i = 0; i < D_MODEL; ++i) {
                dx_prev[t][i] += dx_mid[t][i];
                for (int j = 0; j < D_MODEL; ++j) {
                    gb->wo[i][j] += dx_mid[t][i] * bc->attn_cat[t][j];
                    dcat[j] += dx_mid[t][i] * b->wo[i][j];
                }
            }

            /* Multi-Head Causal Attention backward */
            for (int h = 0; h < N_HEADS; ++h) {
                int off = h * HEAD_DIM;
                double d_attn[BLOCK_SIZE] = {0};
                for (int s = 0; s <= t; ++s) {
                    double dot = 0.0;
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dv[s][off + d] += bc->attn[h][t][s] * dcat[off + d];
                        dot += dcat[off + d] * bc->v[s][off + d];
                    }
                    d_attn[s] = dot;
                }
                double alpha_dot = 0.0;
                for (int s = 0; s <= t; ++s) alpha_dot += bc->attn[h][t][s] * d_attn[s];
                for (int s = 0; s <= t; ++s) {
                    double dscore = bc->attn[h][t][s] * (d_attn[s] - alpha_dot) * inv_sqrt_hd;
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dq[t][off + d] += dscore * bc->k[s][off + d];
                        dk[s][off + d] += dscore * bc->q[t][off + d];
                    }
                }
            }
        }

        /* Q/K/V projections + RMSNorm 1 backward */
        for (int t = 0; t < seq_len; ++t) {
            double dn1[D_MODEL] = {0};
            for (int i = 0; i < D_MODEL; ++i) {
                for (int j = 0; j < D_MODEL; ++j) {
                    gb->wq[i][j] += dq[t][i] * bc->n1[t][j];
                    gb->wk[i][j] += dk[t][i] * bc->n1[t][j];
                    gb->wv[i][j] += dv[t][i] * bc->n1[t][j];
                    dn1[j] += dq[t][i] * b->wq[i][j]
                            + dk[t][i] * b->wk[i][j]
                            + dv[t][i] * b->wv[i][j];
                }
            }
            rmsnorm_bwd(bc->x_in[t], b->norm1_g, bc->n1_inv_rms[t], dn1, dx_prev[t], gb->norm1_g);
        }

        memcpy(dx_curr, dx_prev, sizeof(dx_curr));
    }

    for (int t = 0; t < seq_len; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            g->tok_emb[ids[t]][d] += dx_curr[t][d];
            g->pos_emb[t][d] += dx_curr[t][d];
        }
    }

    return loss * inv_t;
}

static void adam_step(GPTModel *w, GPTModel *m, GPTModel *v, const GPTModel *g,
                      double lr, int step, double scale) {
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double b1p = 1.0 - pow(b1, (double)step);
    double b2p = 1.0 - pow(b2, (double)step);

    size_t offset = offsetof(GPTModel, tok_emb);
    size_t count = (sizeof(GPTModel) - offset) / sizeof(double);
    double *wp = (double *)((uint8_t *)w + offset);
    double *mp = (double *)((uint8_t *)m + offset);
    double *vp = (double *)((uint8_t *)v + offset);
    const double *gp = (const double *)((const uint8_t *)g + offset);

    for (size_t i = 0; i < count; ++i) {
        double grad = gp[i] * scale;
        mp[i] = b1 * mp[i] + (1.0 - b1) * grad;
        vp[i] = b2 * vp[i] + (1.0 - b2) * grad * grad;
        double mhat = mp[i] / b1p;
        double vhat = vp[i] / b2p;
        wp[i] -= lr * mhat / (sqrt(vhat) + eps);
    }
}

static int save_gpt(const char *path, const GPTModel *m, uint64_t *out_hash) {
    GPTHeader hdr = {
        GPT_MAGIC, GPT_VERSION, N_LAYERS, N_HEADS, D_MODEL, BLOCK_SIZE,
        (uint32_t)m->vocab_size, 0u, fnv1a_64(m, sizeof(*m))
    };
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1) && (fwrite(m, sizeof(*m), 1, fp) == 1);
    if (fclose(fp) != 0) ok = 0;
    if (out_hash) *out_hash = hdr.payload_fnv1a64;
    return ok ? 0 : -1;
}

static int argmax_v(const double logits[MAX_VOCAB], int vocab_size) {
    int best = 0;
    for (int v = 1; v < vocab_size; ++v) {
        if (logits[v] > logits[best]) best = v;
    }
    return best;
}

static void gen_naive(const GPTModel *m, int start_id, int out_ids[], int len) {
    out_ids[0] = start_id;
    ForwardCache fc;
    for (int t = 0; t < len - 1; ++t) {
        forward_full(m, out_ids, t + 1, &fc);
        out_ids[t + 1] = argmax_v(fc.logits[t], m->vocab_size);
    }
}

static void gen_kv_cache(const GPTModel *m, int start_id, int out_ids[], int len) {
    out_ids[0] = start_id;
    KVCache kv;
    double logits[MAX_VOCAB];
    for (int t = 0; t < len - 1; ++t) {
        forward_kv_step(m, out_ids[t], t, &kv, logits);
        out_ids[t + 1] = argmax_v(logits, m->vocab_size);
    }
}

static unsigned char *read_corpus(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    unsigned char *buf = (unsigned char *)malloc(MAX_CORPUS + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1, MAX_CORPUS, fp);
    fclose(fp);
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

int main(int argc, char **argv) {
    const char *corpus_path = NULL;
    const char *save_path = "gpt.bin";
    int epochs = 250;
    double lr = 0.025;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) corpus_path = argv[++i];
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) save_path = argv[++i];
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = atof(argv[++i]);
    }

    const char *default_text = "audit repos. lock secrets. ship clean code.";
    unsigned char *corpus = NULL;
    size_t corpus_len = 0;
    if (corpus_path) {
        corpus = read_corpus(corpus_path, &corpus_len);
        if (!corpus || corpus_len < 4) {
            fprintf(stderr, "ERROR: cannot read valid corpus from %s\n", corpus_path);
            free(corpus);
            return 1;
        }
    } else {
        corpus_len = strlen(default_text);
        corpus = (unsigned char *)malloc(corpus_len + 1);
        memcpy(corpus, default_text, corpus_len + 1);
    }

    GPTModel model, m_adam, v_adam, grads;
    memset(&model, 0, sizeof(model));
    memset(&m_adam, 0, sizeof(m_adam));
    memset(&v_adam, 0, sizeof(v_adam));

    if (build_vocab(&model, corpus, corpus_len) < 0) {
        fprintf(stderr, "ERROR: corpus exceeds MAX_VOCAB=%d\n", MAX_VOCAB);
        free(corpus);
        return 1;
    }
    init_model(&model);

    int max_windows = (int)(corpus_len > (size_t)BLOCK_SIZE ? (corpus_len - 1) : 1);
    int win_len = (int)(corpus_len - 1 < (size_t)BLOCK_SIZE ? corpus_len - 1 : (size_t)BLOCK_SIZE);
    int n_windows = 1;
    if (corpus_len > (size_t)(win_len + 1)) {
        n_windows = (int)(corpus_len - (size_t)win_len);
        if (n_windows > max_windows) n_windows = max_windows;
    }

    printf("GPT Engine (C11 | %d layers | %d heads | d_model=%d | block=%d | vocab=%d | windows=%d)\n",
           N_LAYERS, N_HEADS, D_MODEL, win_len, model.vocab_size, n_windows);

    int ids[BLOCK_SIZE], targets[BLOCK_SIZE];
    for (int ep = 1; ep <= epochs; ++ep) {
        zero_grads(&grads);
        double loss_sum = 0.0;
        for (int w = 0; w < n_windows; ++w) {
            for (int t = 0; t < win_len; ++t) {
                ids[t] = char_to_id(&model, corpus[w + t]);
                targets[t] = char_to_id(&model, corpus[w + t + 1]);
            }
            loss_sum += accumulate_grads(&model, &grads, ids, targets, win_len);
        }
        adam_step(&model, &m_adam, &v_adam, &grads, lr, ep, 1.0 / (double)n_windows);
        if (ep == 1 || ep % 50 == 0 || ep == epochs) {
            printf("Epoch %3d | avg Cross-Entropy loss = %.6f\n", ep, loss_sum / (double)n_windows);
        }
    }

    uint64_t saved_hash = 0;
    if (save_gpt(save_path, &model, &saved_hash) != 0) {
        fprintf(stderr, "ERROR: failed to save %s\n", save_path);
        free(corpus);
        return 1;
    }
    printf("\nSaved %s (%zu bytes, fnv1a64=%016llx)\n",
           save_path, sizeof(GPTHeader) + sizeof(GPTModel), (unsigned long long)saved_hash);

    /* Verify Naive == KV Cache generation identically */
    int gen_len = win_len + 1;
    int start_id = char_to_id(&model, corpus[0]);
    int out_naive[BLOCK_SIZE + 1] = {0};
    int out_kv[BLOCK_SIZE + 1] = {0};

    gen_naive(&model, start_id, out_naive, gen_len);
    gen_kv_cache(&model, start_id, out_kv, gen_len);

    int exact_match = (memcmp(out_naive, out_kv, sizeof(int) * (size_t)gen_len) == 0);
    printf("\nGenerated (from '%c'): \"", (char)corpus[0]);
    for (int i = 0; i < gen_len; ++i) putchar((char)model.vocab[out_kv[i]]);
    printf("\"\nNaive vs KV-Cache output identical: %s\n", exact_match ? "YES" : "NO");

    /* Benchmark Naive vs KV Cache */
    const int reps = 500;
    double t0 = now_ms();
    for (int r = 0; r < reps; ++r) gen_naive(&model, start_id, out_naive, gen_len);
    double ms_naive = now_ms() - t0;

    double t1 = now_ms();
    for (int r = 0; r < reps; ++r) gen_kv_cache(&model, start_id, out_kv, gen_len);
    double ms_kv = now_ms() - t1;

    printf("Benchmark (%d runs x %d tokens): naive=%.2f ms | kv_cache=%.2f ms | speedup=%.2fx\n",
           reps, gen_len, ms_naive, ms_kv, ms_kv > 0.0 ? (ms_naive / ms_kv) : 0.0);

    free(corpus);
    return exact_match ? 0 : 1;
}
