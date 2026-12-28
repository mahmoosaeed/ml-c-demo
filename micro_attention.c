#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_VOCAB 32
#define MAX_SEQ   32
#define D_MODEL   12

/* Deterministic LCG PRNG for identical results across Linux and Termux */
static uint32_t rng_state = 1337u;

static double rng_uniform(double low, double high) {
    rng_state = rng_state * 1664525u + 1013904223u;
    double u = (double)(rng_state >> 8) / (double)(1u << 24);
    return low + u * (high - low);
}

typedef struct {
    int vocab_size;
    char vocab[MAX_VOCAB];
    double tok_emb[MAX_VOCAB][D_MODEL];
    double pos_emb[MAX_SEQ][D_MODEL];
    double wq[D_MODEL][D_MODEL];
    double wk[D_MODEL][D_MODEL];
    double wv[D_MODEL][D_MODEL];
    double w_lm[MAX_VOCAB][D_MODEL];
    double b_lm[MAX_VOCAB];
} AttentionModel;

static int build_vocab(AttentionModel *m, const char *text) {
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

static int char_to_id(const AttentionModel *m, char ch) {
    for (int i = 0; i < m->vocab_size; ++i) {
        if (m->vocab[i] == ch) return i;
    }
    return -1;
}

static void init_model(AttentionModel *m) {
    double s = 0.25;
    for (int v = 0; v < m->vocab_size; ++v) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->tok_emb[v][d] = rng_uniform(-s, s);
            m->w_lm[v][d] = rng_uniform(-s, s);
        }
        m->b_lm[v] = 0.0;
    }
    for (int t = 0; t < MAX_SEQ; ++t) {
        for (int d = 0; d < D_MODEL; ++d) {
            m->pos_emb[t][d] = rng_uniform(-0.15, 0.15);
        }
    }
    double ws = 1.0 / sqrt((double)D_MODEL);
    for (int i = 0; i < D_MODEL; ++i) {
        for (int j = 0; j < D_MODEL; ++j) {
            m->wq[i][j] = rng_uniform(-ws, ws);
            m->wk[i][j] = rng_uniform(-ws, ws);
            m->wv[i][j] = rng_uniform(-ws, ws);
        }
    }
}

typedef struct {
    double x[MAX_SEQ][D_MODEL];
    double q[MAX_SEQ][D_MODEL];
    double k[MAX_SEQ][D_MODEL];
    double v[MAX_SEQ][D_MODEL];
    double attn[MAX_SEQ][MAX_SEQ]; /* causal weights alpha[t][s] */
    double ctx[MAX_SEQ][D_MODEL];
    double h[MAX_SEQ][D_MODEL];
    double probs[MAX_SEQ][MAX_VOCAB];
} Cache;

static void forward_causal(const AttentionModel *m,
                           const int ids[],
                           int seq_len,
                           Cache *c) {
    const double inv_sqrt_d = 1.0 / sqrt((double)D_MODEL);

    for (int t = 0; t < seq_len; ++t) {
        /* 1) Token + Position embedding */
        for (int d = 0; d < D_MODEL; ++d) {
            c->x[t][d] = m->tok_emb[ids[t]][d] + m->pos_emb[t][d];
        }
        /* 2) Project to Q, K, V */
        for (int i = 0; i < D_MODEL; ++i) {
            double sq = 0.0, sk = 0.0, sv = 0.0;
            for (int j = 0; j < D_MODEL; ++j) {
                sq += m->wq[i][j] * c->x[t][j];
                sk += m->wk[i][j] * c->x[t][j];
                sv += m->wv[i][j] * c->x[t][j];
            }
            c->q[t][i] = sq;
            c->k[t][i] = sk;
            c->v[t][i] = sv;
        }
    }

    /* 3) Scaled Dot-Product Self-Attention with Causal Mask (s <= t) */
    for (int t = 0; t < seq_len; ++t) {
        double scores[MAX_SEQ];
        double max_score = -1e30;
        for (int s = 0; s <= t; ++s) {
            double dot = 0.0;
            for (int d = 0; d < D_MODEL; ++d) {
                dot += c->q[t][d] * c->k[s][d];
            }
            scores[s] = dot * inv_sqrt_d;
            if (scores[s] > max_score) max_score = scores[s];
        }

        double sum_exp = 0.0;
        for (int s = 0; s <= t; ++s) {
            c->attn[t][s] = exp(scores[s] - max_score);
            sum_exp += c->attn[t][s];
        }
        for (int s = 0; s <= t; ++s) {
            c->attn[t][s] /= sum_exp;
        }
        for (int s = t + 1; s < seq_len; ++s) {
            c->attn[t][s] = 0.0; /* strictly masked future */
        }

        /* 4) Weighted sum of V + residual connection */
        for (int d = 0; d < D_MODEL; ++d) {
            double acc = 0.0;
            for (int s = 0; s <= t; ++s) {
                acc += c->attn[t][s] * c->v[s][d];
            }
            c->ctx[t][d] = acc;
            c->h[t][d] = c->x[t][d] + acc;
        }

        /* 5) LM Head + Softmax */
        double logits[MAX_VOCAB];
        double max_l = -1e30;
        for (int v = 0; v < m->vocab_size; ++v) {
            double z = m->b_lm[v];
            for (int d = 0; d < D_MODEL; ++d) {
                z += m->w_lm[v][d] * c->h[t][d];
            }
            logits[v] = z;
            if (z > max_l) max_l = z;
        }
        double sum_l = 0.0;
        for (int v = 0; v < m->vocab_size; ++v) {
            c->probs[t][v] = exp(logits[v] - max_l);
            sum_l += c->probs[t][v];
        }
        for (int v = 0; v < m->vocab_size; ++v) {
            c->probs[t][v] /= sum_l;
        }
    }
}

static double train_step(AttentionModel *m,
                         const int ids[],
                         const int targets[],
                         int seq_len,
                         double lr) {
    Cache c;
    forward_causal(m, ids, seq_len, &c);

    const double inv_sqrt_d = 1.0 / sqrt((double)D_MODEL);
    const double inv_t = 1.0 / (double)seq_len;

    double dx[MAX_SEQ][D_MODEL] = {{0}};
    double dq[MAX_SEQ][D_MODEL] = {{0}};
    double dk[MAX_SEQ][D_MODEL] = {{0}};
    double dv[MAX_SEQ][D_MODEL] = {{0}};

    double dw_lm[MAX_VOCAB][D_MODEL] = {{0}};
    double db_lm[MAX_VOCAB] = {0};

    double loss = 0.0;
    for (int t = 0; t < seq_len; ++t) {
        double p_t = fmax(c.probs[t][targets[t]], 1e-12);
        loss += -log(p_t);

        double dh[D_MODEL] = {0};
        for (int v = 0; v < m->vocab_size; ++v) {
            double dlogit = (c.probs[t][v] - (v == targets[t] ? 1.0 : 0.0)) * inv_t;
            db_lm[v] += dlogit;
            for (int d = 0; d < D_MODEL; ++d) {
                dw_lm[v][d] += dlogit * c.h[t][d];
                dh[d] += dlogit * m->w_lm[v][d];
            }
        }

        /* Residual branch: h = x + ctx */
        for (int d = 0; d < D_MODEL; ++d) {
            dx[t][d] += dh[d];
        }

        /* Context -> V & attention weights */
        double d_attn[MAX_SEQ] = {0};
        for (int s = 0; s <= t; ++s) {
            double dot = 0.0;
            for (int d = 0; d < D_MODEL; ++d) {
                dv[s][d] += c.attn[t][s] * dh[d];
                dot += dh[d] * c.v[s][d];
            }
            d_attn[s] = dot;
        }

        /* Softmax backward over causal prefix [0..t] */
        double alpha_dot = 0.0;
        for (int s = 0; s <= t; ++s) {
            alpha_dot += c.attn[t][s] * d_attn[s];
        }
        for (int s = 0; s <= t; ++s) {
            double dscore = c.attn[t][s] * (d_attn[s] - alpha_dot) * inv_sqrt_d;
            for (int d = 0; d < D_MODEL; ++d) {
                dq[t][d] += dscore * c.k[s][d];
                dk[s][d] += dscore * c.q[t][d];
            }
        }
    }

    /* Project gradients back through Wq, Wk, Wv */
    double dwq[D_MODEL][D_MODEL] = {{0}};
    double dwk[D_MODEL][D_MODEL] = {{0}};
    double dwv[D_MODEL][D_MODEL] = {{0}};
    for (int t = 0; t < seq_len; ++t) {
        for (int i = 0; i < D_MODEL; ++i) {
            for (int j = 0; j < D_MODEL; ++j) {
                dwq[i][j] += dq[t][i] * c.x[t][j];
                dwk[i][j] += dk[t][i] * c.x[t][j];
                dwv[i][j] += dv[t][i] * c.x[t][j];
                dx[t][j] += dq[t][i] * m->wq[i][j]
                          + dk[t][i] * m->wk[i][j]
                          + dv[t][i] * m->wv[i][j];
            }
        }
    }

    /* SGD updates */
    for (int v = 0; v < m->vocab_size; ++v) {
        m->b_lm[v] -= lr * db_lm[v];
        for (int d = 0; d < D_MODEL; ++d) {
            m->w_lm[v][d] -= lr * dw_lm[v][d];
        }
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
            m->tok_emb[ids[t]][d] -= lr * dx[t][d];
            m->pos_emb[t][d] -= lr * dx[t][d];
        }
    }

    return loss * inv_t;
}

static int argmax_vocab(const double probs[MAX_VOCAB], int vocab_size) {
    int best = 0;
    for (int v = 1; v < vocab_size; ++v) {
        if (probs[v] > probs[best]) best = v;
    }
    return best;
}

int main(void) {
    const char *text = "hello world!";
    const int full_len = (int)strlen(text);
    const int seq_len = full_len - 1;

    AttentionModel model;
    memset(&model, 0, sizeof(model));
    build_vocab(&model, text);
    init_model(&model);

    int ids[MAX_SEQ], targets[MAX_SEQ];
    for (int t = 0; t < seq_len; ++t) {
        ids[t] = char_to_id(&model, text[t]);
        targets[t] = char_to_id(&model, text[t + 1]);
    }

    printf("Training text: \"%s\" (vocab=%d, seq_len=%d, d_model=%d)\n",
           text, model.vocab_size, seq_len, D_MODEL);

    const double lr = 0.8;
    const int epochs = 600;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double loss = train_step(&model, ids, targets, seq_len, lr);
        if (epoch == 1 || epoch % 150 == 0) {
            printf("Epoch %3d | avg Cross-Entropy loss = %.6f\n", epoch, loss);
        }
    }

    /* Autoregressive generation starting from only 'h' */
    int gen[MAX_SEQ];
    gen[0] = char_to_id(&model, text[0]);
    Cache c;
    for (int t = 0; t < seq_len; ++t) {
        forward_causal(&model, gen, t + 1, &c);
        gen[t + 1] = argmax_vocab(c.probs[t], model.vocab_size);
    }

    printf("\nAutoregressive Generation from '%c': \"", text[0]);
    for (int i = 0; i < full_len; ++i) {
        putchar(model.vocab[gen[i]]);
    }
    printf("\"\n");

    /* Show final causal attention row for position t = seq_len - 1 */
    forward_causal(&model, ids, seq_len, &c);
    int last = seq_len - 1;
    printf("\nCausal Attention Weights predicting '%c' (after '%c'):\n",
           text[full_len - 1], text[last]);
    for (int s = 0; s <= last; ++s) {
        printf("  pos %2d ('%c'): %.3f\n", s, text[s], c.attn[last][s]);
    }

    return 0;
}
