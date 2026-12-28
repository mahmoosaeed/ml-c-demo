#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_VOCAB 32
#define MAX_SEQ   32
#define D_MODEL   12
#define D_FF      24
#define NORM_EPS  1e-6

/* Deterministic LCG PRNG for identical results across Linux and Termux */
static uint32_t rng_state = 2026u;

static double rng_uniform01(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (double)(rng_state >> 8) / (double)(1u << 24);
}

static double rng_range(double low, double high) {
    return low + rng_uniform01() * (high - low);
}

typedef struct {
    int vocab_size;
    char vocab[MAX_VOCAB];

    /* Embeddings */
    double tok_emb[MAX_VOCAB][D_MODEL];
    double pos_emb[MAX_SEQ][D_MODEL];

    /* RMSNorm 1 + Causal Self-Attention */
    double norm1_g[D_MODEL];
    double wq[D_MODEL][D_MODEL];
    double wk[D_MODEL][D_MODEL];
    double wv[D_MODEL][D_MODEL];

    /* RMSNorm 2 + FFN (ReLU) */
    double norm2_g[D_MODEL];
    double w1[D_FF][D_MODEL];
    double b1[D_FF];
    double w2[D_MODEL][D_FF];
    double b2[D_MODEL];

    /* Final LM head */
    double w_lm[MAX_VOCAB][D_MODEL];
    double b_lm[MAX_VOCAB];
} MiniGPT;

typedef struct {
    double x0[MAX_SEQ][D_MODEL];
    double n1[MAX_SEQ][D_MODEL];
    double n1_inv_rms[MAX_SEQ];

    double q[MAX_SEQ][D_MODEL];
    double k[MAX_SEQ][D_MODEL];
    double v[MAX_SEQ][D_MODEL];
    double attn[MAX_SEQ][MAX_SEQ];
    double ctx[MAX_SEQ][D_MODEL];

    double x1[MAX_SEQ][D_MODEL];
    double n2[MAX_SEQ][D_MODEL];
    double n2_inv_rms[MAX_SEQ];

    double ff_pre[MAX_SEQ][D_FF];
    double ff_act[MAX_SEQ][D_FF];
    double ff_out[MAX_SEQ][D_MODEL];

    double x2[MAX_SEQ][D_MODEL];
    double logits[MAX_SEQ][MAX_VOCAB];
    double probs[MAX_SEQ][MAX_VOCAB];
} Cache;

static int build_vocab(MiniGPT *m, const char *text) {
    m->vocab_size = 0;
    for (const char *p = text; *p; ++p) {
        int found = 0;
        for (int i = 0; i < m->vocab_size; ++i) {
            if (m->vocab[i] == *p) { found = 1; break; }
        }
        if (!found) {
            if (m->vocab_size >= MAX_VOCAB) return -1;
            m->vocab[m->vocab_size++] = *p;
        }
    }
    return m->vocab_size;
}

static int char_to_id(const MiniGPT *m, char ch) {
    for (int i = 0; i < m->vocab_size; ++i) {
        if (m->vocab[i] == ch) return i;
    }
    return -1;
}

static void init_model(MiniGPT *m) {
    for (int v = 0; v < m->vocab_size; ++v) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->tok_emb[v][d] = rng_range(-0.20, 0.20);
            m->w_lm[v][d] = rng_range(-0.20, 0.20);
        }
        m->b_lm[v] = 0.0;
    }
    for (int t = 0; t < MAX_SEQ; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->pos_emb[t][d] = rng_range(-0.15, 0.15);
        }
    }
    for (int d = 0; d < D_MODEL; ++d) {
        m->norm1_g[d] = 1.0;
        m->norm2_g[d] = 1.0;
    }
    double ws = 1.0 / sqrt((double)D_MODEL);
    for (int i = 0; i < D_MODEL; ++i) {
        for (int j = 0; j < D_MODEL; ++j) {
            m->wq[i][j] = rng_range(-ws, ws);
            m->wk[i][j] = rng_range(-ws, ws);
            m->wv[i][j] = rng_range(-ws, ws);
        }
    }
    double he = sqrt(2.0 / (double)D_MODEL) * 0.5;
    for (int h = 0; h < D_FF; ++h) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->w1[h][d] = rng_range(-he, he);
        }
        m->b1[h] = 0.02;
    }
    double ws2 = sqrt(1.0 / (double)D_FF) * 0.5;
    for (int d = 0; d < D_MODEL; ++d) {
        for (int h = 0; h < D_FF; ++h) {
            m->w2[d][h] = rng_range(-ws2, ws2);
        }
        m->b2[d] = 0.0;
    }
}

static void rmsnorm_forward(const double x[D_MODEL],
                            const double gamma[D_MODEL],
                            double out[D_MODEL],
                            double *out_inv_rms) {
    double sq = 0.0;
    for (int d = 0; d < D_MODEL; ++d) sq += x[d] * x[d];
    double inv_rms = 1.0 / sqrt(sq / (double)D_MODEL + NORM_EPS);
    *out_inv_rms = inv_rms;
    for (int d = 0; d < D_MODEL; ++d) {
        out[d] = (x[d] * inv_rms) * gamma[d];
    }
}

static void rmsnorm_backward(const double x[D_MODEL],
                             const double gamma[D_MODEL],
                             double inv_rms,
                             const double dy[D_MODEL],
                             double dx[D_MODEL],
                             double dgamma[D_MODEL]) {
    double xhat[D_MODEL];
    double dot = 0.0;
    for (int d = 0; d < D_MODEL; ++d) {
        xhat[d] = x[d] * inv_rms;
        dgamma[d] += dy[d] * xhat[d];
        dot += (dy[d] * gamma[d]) * xhat[d];
    }
    double scale = dot / (double)D_MODEL;
    for (int d = 0; d < D_MODEL; ++d) {
        dx[d] += inv_rms * (dy[d] * gamma[d] - xhat[d] * scale);
    }
}

static void forward_gpt(const MiniGPT *m, const int ids[], int seq_len, Cache *c) {
    const double inv_sqrt_d = 1.0 / sqrt((double)D_MODEL);

    for (int t = 0; t < seq_len; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            c->x0[t][d] = m->tok_emb[ids[t]][d] + m->pos_emb[t][d];
        }
        rmsnorm_forward(c->x0[t], m->norm1_g, c->n1[t], &c->n1_inv_rms[t]);

        for (int i = 0; i < D_MODEL; ++i) {
            double sq = 0.0, sk = 0.0, sv = 0.0;
            for (int j = 0; j < D_MODEL; ++j) {
                sq += m->wq[i][j] * c->n1[t][j];
                sk += m->wk[i][j] * c->n1[t][j];
                sv += m->wv[i][j] * c->n1[t][j];
            }
            c->q[t][i] = sq;
            c->k[t][i] = sk;
            c->v[t][i] = sv;
        }
    }

    for (int t = 0; t < seq_len; ++t) {
        /* Causal Self-Attention */
        double scores[MAX_SEQ];
        double max_s = -1e30;
        for (int s = 0; s <= t; ++s) {
            double dot = 0.0;
            for (int d = 0; d < D_MODEL; ++d) dot += c->q[t][d] * c->k[s][d];
            scores[s] = dot * inv_sqrt_d;
            if (scores[s] > max_s) max_s = scores[s];
        }
        double sum_e = 0.0;
        for (int s = 0; s <= t; ++s) {
            c->attn[t][s] = exp(scores[s] - max_s);
            sum_e += c->attn[t][s];
        }
        for (int s = 0; s <= t; ++s) c->attn[t][s] /= sum_e;
        for (int s = t + 1; s < seq_len; ++s) c->attn[t][s] = 0.0;

        for (int d = 0; d < D_MODEL; ++d) {
            double acc = 0.0;
            for (int s = 0; s <= t; ++s) acc += c->attn[t][s] * c->v[s][d];
            c->ctx[t][d] = acc;
            c->x1[t][d] = c->x0[t][d] + acc; /* Residual 1 */
        }

        /* RMSNorm 2 + FFN (ReLU) + Residual 2 */
        rmsnorm_forward(c->x1[t], m->norm2_g, c->n2[t], &c->n2_inv_rms[t]);
        for (int h = 0; h < D_FF; ++h) {
            double z = m->b1[h];
            for (int d = 0; d < D_MODEL; ++d) z += m->w1[h][d] * c->n2[t][d];
            c->ff_pre[t][h] = z;
            c->ff_act[t][h] = z > 0.0 ? z : 0.0;
        }
        for (int d = 0; d < D_MODEL; ++d) {
            double z = m->b2[d];
            for (int h = 0; h < D_FF; ++h) z += m->w2[d][h] * c->ff_act[t][h];
            c->ff_out[t][d] = z;
            c->x2[t][d] = c->x1[t][d] + z; /* Residual 2 */
        }

        /* LM Head + Softmax */
        double max_l = -1e30;
        for (int v = 0; v < m->vocab_size; ++v) {
            double z = m->b_lm[v];
            for (int d = 0; d < D_MODEL; ++d) z += m->w_lm[v][d] * c->x2[t][d];
            c->logits[t][v] = z;
            if (z > max_l) max_l = z;
        }
        double sum_l = 0.0;
        for (int v = 0; v < m->vocab_size; ++v) {
            c->probs[t][v] = exp(c->logits[t][v] - max_l);
            sum_l += c->probs[t][v];
        }
        for (int v = 0; v < m->vocab_size; ++v) c->probs[t][v] /= sum_l;
    }
}

static double train_step(MiniGPT *m,
                         const int ids[],
                         const int targets[],
                         int seq_len,
                         double lr) {
    Cache c;
    forward_gpt(m, ids, seq_len, &c);

    const double inv_sqrt_d = 1.0 / sqrt((double)D_MODEL);
    const double inv_t = 1.0 / (double)seq_len;

    double dx2[MAX_SEQ][D_MODEL] = {{0}};
    double dx1[MAX_SEQ][D_MODEL] = {{0}};
    double dn2[MAX_SEQ][D_MODEL] = {{0}};
    double dx0[MAX_SEQ][D_MODEL] = {{0}};
    double dn1[MAX_SEQ][D_MODEL] = {{0}};
    double dq[MAX_SEQ][D_MODEL] = {{0}};
    double dk[MAX_SEQ][D_MODEL] = {{0}};
    double dv[MAX_SEQ][D_MODEL] = {{0}};

    double dw_lm[MAX_VOCAB][D_MODEL] = {{0}}, db_lm[MAX_VOCAB] = {0};
    double dnorm2_g[D_MODEL] = {0}, dnorm1_g[D_MODEL] = {0};
    double dw2[D_MODEL][D_FF] = {{0}}, db2[D_MODEL] = {0};
    double dw1[D_FF][D_MODEL] = {{0}}, db1[D_FF] = {0};
    double dwq[D_MODEL][D_MODEL] = {{0}}, dwk[D_MODEL][D_MODEL] = {{0}}, dwv[D_MODEL][D_MODEL] = {{0}};

    double loss = 0.0;
    for (int t = 0; t < seq_len; ++t) {
        loss += -log(fmax(c.probs[t][targets[t]], 1e-12));

        /* LM Head backward */
        for (int v = 0; v < m->vocab_size; ++v) {
            double dlog = (c.probs[t][v] - (v == targets[t] ? 1.0 : 0.0)) * inv_t;
            db_lm[v] += dlog;
            for (int d = 0; d < D_MODEL; ++d) {
                dw_lm[v][d] += dlog * c.x2[t][d];
                dx2[t][d] += dlog * m->w_lm[v][d];
            }
        }

        /* Residual 2 + FFN backward */
        double dff_act[D_FF] = {0};
        for (int d = 0; d < D_MODEL; ++d) {
            dx1[t][d] += dx2[t][d];
            db2[d] += dx2[t][d];
            for (int h = 0; h < D_FF; ++h) {
                dw2[d][h] += dx2[t][d] * c.ff_act[t][h];
                dff_act[h] += dx2[t][d] * m->w2[d][h];
            }
        }
        for (int h = 0; h < D_FF; ++h) {
            if (c.ff_pre[t][h] > 0.0) {
                db1[h] += dff_act[h];
                for (int d = 0; d < D_MODEL; ++d) {
                    dw1[h][d] += dff_act[h] * c.n2[t][d];
                    dn2[t][d] += dff_act[h] * m->w1[h][d];
                }
            }
        }

        /* RMSNorm 2 backward */
        rmsnorm_backward(c.x1[t], m->norm2_g, c.n2_inv_rms[t], dn2[t], dx1[t], dnorm2_g);

        /* Residual 1 + Causal Self-Attention backward */
        for (int d = 0; d < D_MODEL; ++d) dx0[t][d] += dx1[t][d];

        double d_attn[MAX_SEQ] = {0};
        for (int s = 0; s <= t; ++s) {
            double dot = 0.0;
            for (int d = 0; d < D_MODEL; ++d) {
                dv[s][d] += c.attn[t][s] * dx1[t][d];
                dot += dx1[t][d] * c.v[s][d];
            }
            d_attn[s] = dot;
        }
        double alpha_dot = 0.0;
        for (int s = 0; s <= t; ++s) alpha_dot += c.attn[t][s] * d_attn[s];
        for (int s = 0; s <= t; ++s) {
            double dscore = c.attn[t][s] * (d_attn[s] - alpha_dot) * inv_sqrt_d;
            for (int d = 0; d < D_MODEL; ++d) {
                dq[t][d] += dscore * c.k[s][d];
                dk[s][d] += dscore * c.q[t][d];
            }
        }
    }

    /* Q/K/V projections + RMSNorm 1 backward */
    for (int t = 0; t < seq_len; ++t) {
        for (int i = 0; i < D_MODEL; ++i) {
            for (int j = 0; j < D_MODEL; ++j) {
                dwq[i][j] += dq[t][i] * c.n1[t][j];
                dwk[i][j] += dk[t][i] * c.n1[t][j];
                dwv[i][j] += dv[t][i] * c.n1[t][j];
                dn1[t][j] += dq[t][i] * m->wq[i][j]
                           + dk[t][i] * m->wk[i][j]
                           + dv[t][i] * m->wv[i][j];
            }
        }
        rmsnorm_backward(c.x0[t], m->norm1_g, c.n1_inv_rms[t], dn1[t], dx0[t], dnorm1_g);
    }

    /* SGD updates */
    for (int v = 0; v < m->vocab_size; ++v) {
        m->b_lm[v] -= lr * db_lm[v];
        for (int d = 0; d < D_MODEL; ++d) m->w_lm[v][d] -= lr * dw_lm[v][d];
    }
    for (int d = 0; d < D_MODEL; ++d) {
        m->norm1_g[d] -= lr * dnorm1_g[d];
        m->norm2_g[d] -= lr * dnorm2_g[d];
        m->b2[d] -= lr * db2[d];
        for (int h = 0; h < D_FF; ++h) m->w2[d][h] -= lr * dw2[d][h];
    }
    for (int h = 0; h < D_FF; ++h) {
        m->b1[h] -= lr * db1[h];
        for (int d = 0; d < D_MODEL; ++d) m->w1[h][d] -= lr * dw1[h][d];
    }
    for (int i = 0; i < D_MODEL; ++i) {
        for (int j = 0; j < D_MODEL; ++j) {
            m->wq[i][j] -= lr * dwq[i][j];
            m->wk[i][j] -= lr * dwk[i][j];
            m->wv[i][j] -= lr * dwv[i][j];
        }
    }
    for (int t = 0; t < seq_len; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->tok_emb[ids[t]][d] -= lr * dx0[t][d];
            m->pos_emb[t][d] -= lr * dx0[t][d];
        }
    }

    return loss * inv_t;
}

static int sample_with_temperature(const double logits[MAX_VOCAB],
                                   int vocab_size,
                                   double temperature) {
    if (temperature <= 1e-6) {
        int best = 0;
        for (int v = 1; v < vocab_size; ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        return best;
    }

    double probs[MAX_VOCAB];
    double max_l = -1e30;
    for (int v = 0; v < vocab_size; ++v) {
        double z = logits[v] / temperature;
        if (z > max_l) max_l = z;
    }
    double sum = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
        probs[v] = exp(logits[v] / temperature - max_l);
        sum += probs[v];
    }
    double r = rng_uniform01() * sum;
    double cdf = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
        cdf += probs[v];
        if (r <= cdf) return v;
    }
    return vocab_size - 1;
}

static void generate_text(const MiniGPT *m, char start_char, int total_len, double temperature) {
    int gen[MAX_SEQ];
    gen[0] = char_to_id(m, start_char);
    Cache c;
    for (int t = 0; t < total_len - 1; ++t) {
        forward_gpt(m, gen, t + 1, &c);
        gen[t + 1] = sample_with_temperature(c.logits[t], m->vocab_size, temperature);
    }
    printf("  temp=%.2f -> \"", temperature);
    for (int i = 0; i < total_len; ++i) putchar(m->vocab[gen[i]]);
    printf("\"\n");
}

int main(void) {
    const char *text = "hello world!";
    const int full_len = (int)strlen(text);
    const int seq_len = full_len - 1;

    MiniGPT model;
    memset(&model, 0, sizeof(model));
    build_vocab(&model, text);
    init_model(&model);

    int ids[MAX_SEQ], targets[MAX_SEQ];
    for (int t = 0; t < seq_len; ++t) {
        ids[t] = char_to_id(&model, text[t]);
        targets[t] = char_to_id(&model, text[t + 1]);
    }

    printf("Mini-GPT Block (RMSNorm + Causal Self-Attention + FFN/ReLU)\n");
    printf("Text: \"%s\" | vocab=%d | seq_len=%d | d_model=%d | d_ff=%d\n",
           text, model.vocab_size, seq_len, D_MODEL, D_FF);

    const double lr = 0.5;
    const int epochs = 400;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double loss = train_step(&model, ids, targets, seq_len, lr);
        if (epoch == 1 || epoch % 100 == 0) {
            printf("Epoch %3d | avg Cross-Entropy loss = %.6f\n", epoch, loss);
        }
    }

    printf("\nAutoregressive Generation from '%c':\n", text[0]);
    generate_text(&model, text[0], full_len, 0.00); /* greedy */
    generate_text(&model, text[0], full_len, 0.80); /* sampled */
    generate_text(&model, text[0], full_len, 1.50); /* higher diversity */

    return 0;
}
