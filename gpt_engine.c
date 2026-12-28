#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_VOCAB   96
#define MAX_CORPUS  16384
#define BLOCK_SIZE  16
#define N_LAYERS    2
#define N_HEADS     2
#define D_MODEL     16
#define HEAD_DIM    (D_MODEL / N_HEADS)
#define D_FF        32
#define NORM_EPS    1e-6
#define GRAD_CLIP   1.0

#define GPT_MAGIC   0x47505432u /* "GPT2" */
#define GPT_VERSION 2u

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

static bool parse_int_range(const char *s, int lo, int hi, int *out) {
    if (!s || !*s || !out) return false;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) return false;
    *out = (int)v;
    return true;
}

static bool parse_double_range(const char *s, double lo, double hi, double *out) {
    if (!s || !*s || !out) return false;
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v) || v < lo || v > hi) return false;
    *out = v;
    return true;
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
    int len;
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

static bool forward_full(const GPTModel *m, const int ids[], int seq_len, ForwardCache *fc) {
    if (!m || !ids || !fc || seq_len <= 0 || seq_len > BLOCK_SIZE) return false;
    const double inv_sqrt_hd = 1.0 / sqrt((double)HEAD_DIM);

    for (int t = 0; t < seq_len; ++t) {
        if (ids[t] < 0 || ids[t] >= m->vocab_size) return false;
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

    double (*last_x)[D_MODEL] = fc->bc[N_LAYERS - 1].x_out;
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
    return true;
}

static bool forward_kv_step(const GPTModel *m, int token_id, KVCache *kv, double out_logits[MAX_VOCAB]) {
    if (!m || !kv || !out_logits || token_id < 0 || token_id >= m->vocab_size) return false;
    if (kv->len < 0 || kv->len > BLOCK_SIZE) return false;

    int pos = kv->len;
    if (pos == BLOCK_SIZE) {
        for (int l = 0; l < N_LAYERS; ++l) {
            memmove(&kv->k[l][0][0], &kv->k[l][1][0], sizeof(double) * D_MODEL * (BLOCK_SIZE - 1));
            memmove(&kv->v[l][0][0], &kv->v[l][1][0], sizeof(double) * D_MODEL * (BLOCK_SIZE - 1));
        }
        pos = BLOCK_SIZE - 1;
    } else {
        kv->len += 1;
    }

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
    return true;
}

static double eval_loss(const GPTModel *m, const unsigned char *corpus,
                        const int *win_starts, int n_wins, int win_len, ForwardCache *fc) {
    if (n_wins <= 0) return 0.0;
    int ids[BLOCK_SIZE], targets[BLOCK_SIZE];
    double sum = 0.0;
    for (int i = 0; i < n_wins; ++i) {
        int w = win_starts[i];
        for (int t = 0; t < win_len; ++t) {
            ids[t] = char_to_id(m, corpus[w + t]);
            targets[t] = char_to_id(m, corpus[w + t + 1]);
        }
        forward_full(m, ids, win_len, fc);
        double wloss = 0.0;
        for (int t = 0; t < win_len; ++t) {
            wloss += -log(fmax(fc->probs[t][targets[t]], 1e-12));
        }
        sum += wloss / (double)win_len;
    }
    return sum / (double)n_wins;
}

static double accumulate_grads(const GPTModel *m, GPTModel *g,
                               const int ids[], const int targets[], int seq_len,
                               ForwardCache *fc) {
    forward_full(m, ids, seq_len, fc);

    const double inv_sqrt_hd = 1.0 / sqrt((double)HEAD_DIM);
    const double inv_t = 1.0 / (double)seq_len;

    double dx_top[BLOCK_SIZE][D_MODEL] = {{0}};
    double loss = 0.0;

    for (int t = 0; t < seq_len; ++t) {
        loss += -log(fmax(fc->probs[t][targets[t]], 1e-12));
        double dfn[D_MODEL] = {0};
        for (int v = 0; v < m->vocab_size; ++v) {
            double dlog = (fc->probs[t][v] - (v == targets[t] ? 1.0 : 0.0)) * inv_t;
            g->b_lm[v] += dlog;
            for (int d = 0; d < D_MODEL; ++d) {
                g->w_lm[v][d] += dlog * fc->final_n[t][d];
                dfn[d] += dlog * m->w_lm[v][d];
            }
        }
        rmsnorm_bwd(fc->bc[N_LAYERS - 1].x_out[t], m->final_norm_g,
                    fc->final_inv_rms[t], dfn, dx_top[t], g->final_norm_g);
    }

    double dx_curr[BLOCK_SIZE][D_MODEL];
    memcpy(dx_curr, dx_top, sizeof(dx_curr));

    for (int l = N_LAYERS - 1; l >= 0; --l) {
        const Block *b = &m->blocks[l];
        Block *gb = &g->blocks[l];
        const BlockCache *bc = &fc->bc[l];

        double dx_mid[BLOCK_SIZE][D_MODEL] = {{0}};
        double dx_prev[BLOCK_SIZE][D_MODEL] = {{0}};
        double dq[BLOCK_SIZE][D_MODEL] = {{0}};
        double dk[BLOCK_SIZE][D_MODEL] = {{0}};
        double dv[BLOCK_SIZE][D_MODEL] = {{0}};

        for (int t = 0; t < seq_len; ++t) {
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

            double dcat[D_MODEL] = {0};
            for (int i = 0; i < D_MODEL; ++i) {
                dx_prev[t][i] += dx_mid[t][i];
                for (int j = 0; j < D_MODEL; ++j) {
                    gb->wo[i][j] += dx_mid[t][i] * bc->attn_cat[t][j];
                    dcat[j] += dx_mid[t][i] * b->wo[i][j];
                }
            }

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

static bool adam_step_clipped(GPTModel *w, GPTModel *m, GPTModel *v, const GPTModel *g,
                              double lr, int step, double scale, double max_norm) {
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double b1p = 1.0 - pow(b1, (double)step);
    double b2p = 1.0 - pow(b2, (double)step);

    size_t offset = offsetof(GPTModel, tok_emb);
    size_t count = (sizeof(GPTModel) - offset) / sizeof(double);
    double *wp = (double *)((uint8_t *)w + offset);
    double *mp = (double *)((uint8_t *)m + offset);
    double *vp = (double *)((uint8_t *)v + offset);
    const double *gp = (const double *)((const uint8_t *)g + offset);

    double sq_norm = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double grad = gp[i] * scale;
        if (!isfinite(grad)) return false;
        sq_norm += grad * grad;
    }
    double norm = sqrt(sq_norm);
    double clip = (norm > max_norm && norm > 0.0) ? (max_norm / norm) : 1.0;

    for (size_t i = 0; i < count; ++i) {
        double grad = gp[i] * scale * clip;
        mp[i] = b1 * mp[i] + (1.0 - b1) * grad;
        vp[i] = b2 * vp[i] + (1.0 - b2) * grad * grad;
        double mhat = mp[i] / b1p;
        double vhat = vp[i] / b2p;
        wp[i] -= lr * mhat / (sqrt(vhat) + eps);
        if (!isfinite(wp[i])) return false;
    }
    return true;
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

static int load_gpt(const char *path, GPTModel *m, uint64_t *out_hash) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    GPTHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || fread(m, sizeof(*m), 1, fp) != 1) {
        fclose(fp);
        return -1;
    }
    unsigned char extra = 0;
    if (fread(&extra, 1, 1, fp) != 0) {
        fclose(fp);
        return -4;
    }
    fclose(fp);

    if (hdr.magic != GPT_MAGIC || hdr.version != GPT_VERSION ||
        hdr.n_layers != N_LAYERS || hdr.n_heads != N_HEADS ||
        hdr.d_model != D_MODEL || hdr.block_size != BLOCK_SIZE ||
        hdr.vocab_size == 0 || hdr.vocab_size > MAX_VOCAB ||
        m->vocab_size != (int)hdr.vocab_size) {
        return -2;
    }

    uint64_t actual = fnv1a_64(m, sizeof(*m));
    if (actual != hdr.payload_fnv1a64) return -3;
    if (out_hash) *out_hash = actual;
    return 0;
}

static int sample_top_k(const double logits[MAX_VOCAB], int vocab_size, double temp, int top_k) {
    if (temp <= 1e-6 || top_k == 1) {
        int best = 0;
        for (int v = 1; v < vocab_size; ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        return best;
    }

    int k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    int idx[MAX_VOCAB] = {0};
    for (int i = 0; i < vocab_size; ++i) idx[i] = i;
    for (int i = 0; i < k; ++i) {
        int best = i;
        for (int j = i + 1; j < vocab_size; ++j) {
            if (logits[idx[j]] > logits[idx[best]]) best = j;
        }
        int tmp = idx[i];
        idx[i] = idx[best];
        idx[best] = tmp;
    }

    double max_l = logits[idx[0]] / temp;
    double probs[MAX_VOCAB];
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = exp(logits[idx[i]] / temp - max_l);
        sum += probs[i];
    }
    double r = rng_u01() * sum;
    double cdf = 0.0;
    for (int i = 0; i < k; ++i) {
        cdf += probs[i];
        if (r <= cdf) return idx[i];
    }
    return idx[k - 1];
}

static void gen_naive(const GPTModel *m, int start_id, int out_ids[], int len, ForwardCache *fc) {
    out_ids[0] = start_id;
    for (int t = 0; t < len - 1; ++t) {
        forward_full(m, out_ids, t + 1, fc);
        out_ids[t + 1] = sample_top_k(fc->logits[t], m->vocab_size, 0.0, 1);
    }
}

static bool gen_kv_prompted(const GPTModel *m, const char *prompt, int gen_new,
                            double temp, int top_k, char *out_text, size_t out_cap) {
    if (!m || !prompt || !*prompt || gen_new < 0 || !out_text || out_cap < 2) return false;
    KVCache kv;
    memset(&kv, 0, sizeof(kv));
    double logits[MAX_VOCAB];
    size_t out_len = 0;

    size_t plen = strlen(prompt);
    for (size_t i = 0; i < plen; ++i) {
        int id = char_to_id(m, (unsigned char)prompt[i]);
        if (id < 0) return false;
        if (!forward_kv_step(m, id, &kv, logits)) return false;
        if (out_len + 1 < out_cap) out_text[out_len++] = prompt[i];
    }

    for (int t = 0; t < gen_new; ++t) {
        int next_id = sample_top_k(logits, m->vocab_size, temp, top_k);
        if (out_len + 1 < out_cap) out_text[out_len++] = (char)m->vocab[next_id];
        if (!forward_kv_step(m, next_id, &kv, logits)) return false;
    }
    out_text[out_len] = '\0';
    return true;
}

static unsigned char *read_corpus(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    unsigned char *buf = (unsigned char *)malloc(MAX_CORPUS + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1, MAX_CORPUS, fp);
    int err = ferror(fp);
    fclose(fp);
    if (err || n == 0) { free(buf); return NULL; }
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

static int run_adversarial_tests(void) {
    int fails = 0;
    GPTModel *m = (GPTModel *)calloc(1, sizeof(*m));
    GPTModel *m2 = (GPTModel *)calloc(1, sizeof(*m2));
    ForwardCache *fc = (ForwardCache *)calloc(1, sizeof(*fc));
    if (!m || !m2 || !fc) {
        free(m); free(m2); free(fc);
        return 1;
    }

    const unsigned char txt[] = "audit repos. lock secrets. ship clean code.";
    build_vocab(m, txt, sizeof(txt) - 1);
    init_model(m);

    const char *tmp_path = "gpt_engine_selftest.bin";
    uint64_t h1 = 0, h2 = 0;
    if (save_gpt(tmp_path, m, &h1) != 0) ++fails;
    if (load_gpt(tmp_path, m2, &h2) != 0 || h1 != h2) ++fails;

    FILE *fp = fopen(tmp_path, "r+b");
    if (fp) {
        fseek(fp, (long)sizeof(GPTHeader) + 16L, SEEK_SET);
        int ch = fgetc(fp);
        fseek(fp, (long)sizeof(GPTHeader) + 16L, SEEK_SET);
        fputc(ch ^ 0x55, fp);
        fclose(fp);
        if (load_gpt(tmp_path, m2, &h2) != -3) ++fails;
    } else {
        ++fails;
    }
    remove(tmp_path);

    int out_naive[BLOCK_SIZE] = {0};
    int start_id = char_to_id(m, (unsigned char)'a');
    gen_naive(m, start_id, out_naive, BLOCK_SIZE, fc);
    char kv_buf[128] = {0};
    if (!gen_kv_prompted(m, "a", BLOCK_SIZE - 1, 0.0, 1, kv_buf, sizeof(kv_buf))) {
        ++fails;
    } else {
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            if ((unsigned char)kv_buf[i] != m->vocab[out_naive[i]]) { ++fails; break; }
        }
    }

    char long_buf[128] = {0};
    if (!gen_kv_prompted(m, "audit ", 34, 0.7, 4, long_buf, sizeof(long_buf))) ++fails;
    if (strlen(long_buf) != 40) ++fails;

    if (forward_full(m, out_naive, BLOCK_SIZE + 1, fc)) ++fails;
    if (forward_full(m, out_naive, 0, fc)) ++fails;

    int bad_int = 0;
    double bad_dbl = 0.0;
    if (parse_int_range("-5", 1, 1000, &bad_int)) ++fails;
    if (parse_double_range("nan", 0.0, 5.0, &bad_dbl)) ++fails;

    free(m); free(m2); free(fc);
    if (fails == 0) {
        printf("GPT ENGINE ADVERSARIAL TESTS: ALL PASSED (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "GPT ENGINE ADVERSARIAL TESTS: %d FAILED\n", fails);
    return 1;
}

int main(int argc, char **argv) {
    const char *corpus_path = NULL;
    const char *save_path = "gpt.bin";
    const char *infer_path = NULL;
    const char *prompt = NULL;
    int epochs = 250;
    int gen_len = 32;
    int top_k = 4;
    double lr = 0.025;
    double temp = 0.0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--test") == 0) return run_adversarial_tests();
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) corpus_path = argv[++i];
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) save_path = argv[++i];
        else if (strcmp(argv[i], "--infer") == 0 && i + 1 < argc) infer_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 1, 20000, &epochs)) {
                fprintf(stderr, "ERROR: invalid --epochs (1..20000)\n"); return 2;
            }
        } else if (strcmp(argv[i], "--gen-len") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 1, 512, &gen_len)) {
                fprintf(stderr, "ERROR: invalid --gen-len (1..512)\n"); return 2;
            }
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            if (!parse_int_range(argv[++i], 0, MAX_VOCAB, &top_k)) {
                fprintf(stderr, "ERROR: invalid --top-k\n"); return 2;
            }
        } else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            if (!parse_double_range(argv[++i], 1e-6, 1.0, &lr)) {
                fprintf(stderr, "ERROR: invalid --lr\n"); return 2;
            }
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            if (!parse_double_range(argv[++i], 0.0, 5.0, &temp)) {
                fprintf(stderr, "ERROR: invalid --temp (0..5)\n"); return 2;
            }
        } else {
            fprintf(stderr, "ERROR: unknown or incomplete arg: %s\n", argv[i]);
            return 2;
        }
    }

    GPTModel *model = (GPTModel *)calloc(1, sizeof(*model));
    GPTModel *best = (GPTModel *)calloc(1, sizeof(*best));
    GPTModel *m_adam = (GPTModel *)calloc(1, sizeof(*m_adam));
    GPTModel *v_adam = (GPTModel *)calloc(1, sizeof(*v_adam));
    GPTModel *grads = (GPTModel *)calloc(1, sizeof(*grads));
    ForwardCache *fc = (ForwardCache *)calloc(1, sizeof(*fc));
    if (!model || !best || !m_adam || !v_adam || !grads || !fc) {
        fprintf(stderr, "ERROR: out of memory\n");
        free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
        return 1;
    }

    if (infer_path) {
        uint64_t hash = 0;
        int rc = load_gpt(infer_path, model, &hash);
        if (rc != 0) {
            fprintf(stderr, "ERROR: failed to load %s (code=%d)\n", infer_path, rc);
            free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
            return 1;
        }
        const char *use_prompt = prompt ? prompt : "a";
        char out[1024] = {0};
        if (!gen_kv_prompted(model, use_prompt, gen_len, temp, top_k, out, sizeof(out))) {
            fprintf(stderr, "ERROR: prompt contains character outside model vocab\n");
            free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
            return 1;
        }
        printf("Loaded %s (fnv1a64=%016llx | vocab=%d)\n", infer_path, (unsigned long long)hash, model->vocab_size);
        printf("Generated (temp=%.2f, top_k=%d): \"%s\"\n", temp, top_k, out);
        free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
        return 0;
    }

    const char *default_text = "audit repos. lock secrets. ship clean code. scan commits. ";
    unsigned char *corpus = NULL;
    size_t corpus_len = 0;
    if (corpus_path) {
        corpus = read_corpus(corpus_path, &corpus_len);
        if (!corpus || corpus_len < 4) {
            fprintf(stderr, "ERROR: cannot read valid corpus from %s\n", corpus_path);
            free(corpus); free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
            return 1;
        }
    } else {
        corpus_len = strlen(default_text);
        corpus = (unsigned char *)malloc(corpus_len + 1);
        if (!corpus) {
            free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
            return 1;
        }
        memcpy(corpus, default_text, corpus_len + 1);
    }

    if (build_vocab(model, corpus, corpus_len) < 0) {
        fprintf(stderr, "ERROR: corpus exceeds MAX_VOCAB=%d\n", MAX_VOCAB);
        free(corpus); free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
        return 1;
    }
    init_model(model);

    int win_len = (int)(corpus_len - 1 < (size_t)BLOCK_SIZE ? corpus_len - 1 : (size_t)BLOCK_SIZE);
    int total_wins = (corpus_len > (size_t)(win_len + 1)) ? (int)(corpus_len - (size_t)win_len) : 1;
    int *train_wins = (int *)malloc(sizeof(int) * (size_t)total_wins);
    int *val_wins = (int *)malloc(sizeof(int) * (size_t)total_wins);
    if (!train_wins || !val_wins) {
        free(train_wins); free(val_wins); free(corpus);
        free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
        return 1;
    }
    int n_train = 0, n_val = 0;
    for (int w = 0; w < total_wins; ++w) {
        if (total_wins >= 10 && (w % 10 == 9)) val_wins[n_val++] = w;
        else train_wins[n_train++] = w;
    }

    printf("GPT Engine v2 (C11 | %dL/%dH/d=%d | block=%d | vocab=%d | train=%d | val=%d | grad_clip=%.1f)\n",
           N_LAYERS, N_HEADS, D_MODEL, win_len, model->vocab_size, n_train, n_val, GRAD_CLIP);

    int ids[BLOCK_SIZE], targets[BLOCK_SIZE];
    double best_score = 1e30;
    int best_epoch = 0;

    for (int ep = 1; ep <= epochs; ++ep) {
        memset(grads, 0, sizeof(*grads));
        double tr_loss = 0.0;
        for (int i = 0; i < n_train; ++i) {
            int w = train_wins[i];
            for (int t = 0; t < win_len; ++t) {
                ids[t] = char_to_id(model, corpus[w + t]);
                targets[t] = char_to_id(model, corpus[w + t + 1]);
            }
            tr_loss += accumulate_grads(model, grads, ids, targets, win_len, fc);
        }
        tr_loss /= (double)n_train;

        if (!adam_step_clipped(model, m_adam, v_adam, grads, lr, ep, 1.0 / (double)n_train, GRAD_CLIP)) {
            fprintf(stderr, "ERROR: non-finite gradient or weight at epoch %d\n", ep);
            free(train_wins); free(val_wins); free(corpus);
            free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
            return 1;
        }

        double vl_loss = (n_val > 0) ? eval_loss(model, corpus, val_wins, n_val, win_len, fc) : tr_loss;
        double metric = (n_val > 0) ? vl_loss : tr_loss;
        if (metric < best_score) {
            best_score = metric;
            best_epoch = ep;
            memcpy(best, model, sizeof(*best));
        }

        if (ep == 1 || ep % 50 == 0 || ep == epochs) {
            printf("Epoch %3d | train_loss=%.6f | val_loss=%.6f%s\n",
                   ep, tr_loss, vl_loss, (best_epoch == ep) ? " *" : "");
        }
    }

    memcpy(model, best, sizeof(*model));
    uint64_t saved_hash = 0;
    if (save_gpt(save_path, model, &saved_hash) != 0) {
        fprintf(stderr, "ERROR: failed to save %s\n", save_path);
        free(train_wins); free(val_wins); free(corpus);
        free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
        return 1;
    }
    printf("\nSaved best checkpoint (epoch %d) -> %s (%zu bytes, fnv1a64=%016llx)\n",
           best_epoch, save_path, sizeof(GPTHeader) + sizeof(GPTModel), (unsigned long long)saved_hash);

    int eq_len = win_len + 1;
    int start_id = char_to_id(model, corpus[0]);
    int out_naive[BLOCK_SIZE + 1] = {0};
    gen_naive(model, start_id, out_naive, eq_len, fc);
    char start_str[2] = {(char)corpus[0], '\0'};
    char eq_kv[64] = {0};
    gen_kv_prompted(model, start_str, eq_len - 1, 0.0, 1, eq_kv, sizeof(eq_kv));
    int exact = 1;
    for (int i = 0; i < eq_len; ++i) {
        if ((unsigned char)eq_kv[i] != model->vocab[out_naive[i]]) { exact = 0; break; }
    }
    printf("Naive vs KV-Cache identical (%d tokens): %s\n", eq_len, exact ? "YES" : "NO");

    const char *use_prompt = prompt ? prompt : "audit ";
    char long_out[1024] = {0};
    if (gen_kv_prompted(model, use_prompt, gen_len, temp, top_k, long_out, sizeof(long_out))) {
        printf("Sliding-Window KV Gen (%zu chars, temp=%.2f, top_k=%d): \"%s\"\n",
               strlen(long_out), temp, top_k, long_out);
    }

    const int reps = 500;
    double t0 = now_ms();
    for (int r = 0; r < reps; ++r) gen_naive(model, start_id, out_naive, eq_len, fc);
    double ms_naive = now_ms() - t0;

    double t1 = now_ms();
    for (int r = 0; r < reps; ++r) gen_kv_prompted(model, start_str, eq_len - 1, 0.0, 1, eq_kv, sizeof(eq_kv));
    double ms_kv = now_ms() - t1;

    double total_toks = (double)(reps * eq_len);
    printf("Benchmark (%d x %d tok): naive=%.2f ms (%.0f tok/s) | kv_cache=%.2f ms (%.0f tok/s) | speedup=%.2fx\n",
           reps, eq_len, ms_naive, total_toks / (ms_naive / 1000.0),
           ms_kv, total_toks / (ms_kv / 1000.0),
           ms_kv > 0.0 ? (ms_naive / ms_kv) : 0.0);

    free(train_wins); free(val_wins); free(corpus);
    free(model); free(best); free(m_adam); free(v_adam); free(grads); free(fc);
    return exact ? 0 : 1;
}
