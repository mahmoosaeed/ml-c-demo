#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INPUT_SIZE   2
#define HIDDEN_SIZE  6
#define NUM_CLASSES  3
#define TRAIN_COUNT 12
#define VAL_COUNT    6

#define MODEL_MAGIC   0x4D4C5031u /* "MLP1" */
#define MODEL_VERSION 1u
#define MODEL_FILE    "model.bin"

typedef struct {
    double w_hidden[HIDDEN_SIZE][INPUT_SIZE];
    double b_hidden[HIDDEN_SIZE];
    double w_out[NUM_CLASSES][HIDDEN_SIZE];
    double b_out[NUM_CLASSES];
} MLP;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t input_size;
    uint32_t hidden_size;
    uint32_t num_classes;
    uint32_t reserved;
    uint64_t payload_fnv1a64;
} ModelHeader;

typedef struct {
    MLP m; /* first moment */
    MLP v; /* second moment */
    int t; /* timestep */
} AdamState;

static const char *LABELS[NUM_CLASSES] = {"LOW", "MEDIUM", "CRITICAL"};

/* Deterministic LCG PRNG for identical results across Linux and Termux */
static uint32_t rng_state = 42u;

static double rng_uniform(double low, double high) {
    rng_state = rng_state * 1664525u + 1013904223u;
    double u = (double)(rng_state >> 8) / (double)(1u << 24);
    return low + u * (high - low);
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const uint8_t *bytes = (const uint8_t *)data;
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static double relu(double z) {
    return z > 0.0 ? z : 0.0;
}

static void softmax(const double logits[NUM_CLASSES], double probs[NUM_CLASSES]) {
    double max_z = logits[0];
    for (int c = 1; c < NUM_CLASSES; ++c) {
        if (logits[c] > max_z) max_z = logits[c];
    }
    double sum_exp = 0.0;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        probs[c] = exp(logits[c] - max_z);
        sum_exp += probs[c];
    }
    for (int c = 0; c < NUM_CLASSES; ++c) {
        probs[c] /= sum_exp;
    }
}

static void mlp_init(MLP *net) {
    double he_scale = sqrt(2.0 / (double)INPUT_SIZE);
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        for (int i = 0; i < INPUT_SIZE; ++i) {
            net->w_hidden[j][i] = rng_uniform(-he_scale, he_scale);
        }
        net->b_hidden[j] = 0.05;
    }
    double out_scale = sqrt(1.0 / (double)HIDDEN_SIZE);
    for (int c = 0; c < NUM_CLASSES; ++c) {
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            net->w_out[c][j] = rng_uniform(-out_scale, out_scale);
        }
        net->b_out[c] = 0.0;
    }
}

static void mlp_forward(const MLP *net,
                        const double x[INPUT_SIZE],
                        double z_hidden[HIDDEN_SIZE],
                        double h_out[HIDDEN_SIZE],
                        double probs[NUM_CLASSES]) {
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        double z = net->b_hidden[j];
        for (int i = 0; i < INPUT_SIZE; ++i) {
            z += net->w_hidden[j][i] * x[i];
        }
        z_hidden[j] = z;
        h_out[j] = relu(z);
    }

    double logits[NUM_CLASSES];
    for (int c = 0; c < NUM_CLASSES; ++c) {
        double z = net->b_out[c];
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            z += net->w_out[c][j] * h_out[j];
        }
        logits[c] = z;
    }
    softmax(logits, probs);
}

static int argmax(const double probs[NUM_CLASSES]) {
    int best = 0;
    for (int c = 1; c < NUM_CLASSES; ++c) {
        if (probs[c] > probs[best]) best = c;
    }
    return best;
}

static void adam_update_param(double *w, double *m, double *v, double g,
                              double lr, double b1, double b2, double eps,
                              double b1_pow, double b2_pow) {
    *m = b1 * (*m) + (1.0 - b1) * g;
    *v = b2 * (*v) + (1.0 - b2) * g * g;
    double m_hat = (*m) / (1.0 - b1_pow);
    double v_hat = (*v) / (1.0 - b2_pow);
    *w -= lr * m_hat / (sqrt(v_hat) + eps);
}

static double train_epoch_adam(MLP *net, AdamState *adam,
                               const double X[TRAIN_COUNT][INPUT_SIZE],
                               const int Y[TRAIN_COUNT],
                               double lr) {
    MLP grads;
    memset(&grads, 0, sizeof(grads));

    double total_loss = 0.0;
    for (int k = 0; k < TRAIN_COUNT; ++k) {
        double z_h[HIDDEN_SIZE], h[HIDDEN_SIZE], probs[NUM_CLASSES];
        mlp_forward(net, X[k], z_h, h, probs);

        double p_t = fmax(probs[Y[k]], 1e-12);
        total_loss += -log(p_t);

        double delta_out[NUM_CLASSES];
        for (int c = 0; c < NUM_CLASSES; ++c) {
            delta_out[c] = probs[c] - (c == Y[k] ? 1.0 : 0.0);
        }

        double delta_h[HIDDEN_SIZE];
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            double s = 0.0;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                s += delta_out[c] * net->w_out[c][j];
            }
            delta_h[j] = (z_h[j] > 0.0) ? s : 0.0;
        }

        for (int c = 0; c < NUM_CLASSES; ++c) {
            for (int j = 0; j < HIDDEN_SIZE; ++j) {
                grads.w_out[c][j] += delta_out[c] * h[j];
            }
            grads.b_out[c] += delta_out[c];
        }
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            for (int i = 0; i < INPUT_SIZE; ++i) {
                grads.w_hidden[j][i] += delta_h[j] * X[k][i];
            }
            grads.b_hidden[j] += delta_h[j];
        }
    }

    const double inv_n = 1.0 / (double)TRAIN_COUNT;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    adam->t += 1;
    double b1_pow = pow(b1, (double)adam->t);
    double b2_pow = pow(b2, (double)adam->t);

    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        for (int i = 0; i < INPUT_SIZE; ++i) {
            adam_update_param(&net->w_hidden[j][i], &adam->m.w_hidden[j][i],
                              &adam->v.w_hidden[j][i], grads.w_hidden[j][i] * inv_n,
                              lr, b1, b2, eps, b1_pow, b2_pow);
        }
        adam_update_param(&net->b_hidden[j], &adam->m.b_hidden[j],
                          &adam->v.b_hidden[j], grads.b_hidden[j] * inv_n,
                          lr, b1, b2, eps, b1_pow, b2_pow);
    }
    for (int c = 0; c < NUM_CLASSES; ++c) {
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            adam_update_param(&net->w_out[c][j], &adam->m.w_out[c][j],
                              &adam->v.w_out[c][j], grads.w_out[c][j] * inv_n,
                              lr, b1, b2, eps, b1_pow, b2_pow);
        }
        adam_update_param(&net->b_out[c], &adam->m.b_out[c],
                          &adam->v.b_out[c], grads.b_out[c] * inv_n,
                          lr, b1, b2, eps, b1_pow, b2_pow);
    }

    return total_loss * inv_n;
}

static void evaluate_split(const MLP *net,
                           const double X[][INPUT_SIZE],
                           const int Y[],
                           int count,
                           double *out_loss,
                           int *out_correct) {
    double loss_sum = 0.0;
    int correct = 0;
    for (int k = 0; k < count; ++k) {
        double z_h[HIDDEN_SIZE], h[HIDDEN_SIZE], p[NUM_CLASSES];
        mlp_forward(net, X[k], z_h, h, p);
        loss_sum += -log(fmax(p[Y[k]], 1e-12));
        if (argmax(p) == Y[k]) ++correct;
    }
    *out_loss = loss_sum / (double)count;
    *out_correct = correct;
}

static int save_model(const char *path, const MLP *net, uint64_t *out_checksum) {
    ModelHeader hdr;
    hdr.magic = MODEL_MAGIC;
    hdr.version = MODEL_VERSION;
    hdr.input_size = INPUT_SIZE;
    hdr.hidden_size = HIDDEN_SIZE;
    hdr.num_classes = NUM_CLASSES;
    hdr.reserved = 0u;
    hdr.payload_fnv1a64 = fnv1a_64(net, sizeof(*net));

    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
             (fwrite(net, sizeof(*net), 1, fp) == 1);
    if (fclose(fp) != 0) ok = 0;
    if (out_checksum) *out_checksum = hdr.payload_fnv1a64;
    return ok ? 0 : -1;
}

static int load_model(const char *path, MLP *net, uint64_t *out_checksum) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    ModelHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        fread(net, sizeof(*net), 1, fp) != 1) {
        fclose(fp);
        return -1;
    }
    fclose(fp);

    if (hdr.magic != MODEL_MAGIC ||
        hdr.version != MODEL_VERSION ||
        hdr.input_size != INPUT_SIZE ||
        hdr.hidden_size != HIDDEN_SIZE ||
        hdr.num_classes != NUM_CLASSES) {
        return -2;
    }

    uint64_t actual = fnv1a_64(net, sizeof(*net));
    if (actual != hdr.payload_fnv1a64) {
        return -3; /* checksum mismatch */
    }
    if (out_checksum) *out_checksum = actual;
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--infer") == 0) {
        if (argc != 4) {
            fprintf(stderr, "Usage: %s --infer <entropy_0_to_1> <exposure_0_to_1>\n", argv[0]);
            return 2;
        }
        MLP loaded;
        uint64_t checksum = 0;
        int rc = load_model(MODEL_FILE, &loaded, &checksum);
        if (rc != 0) {
            fprintf(stderr, "ERROR: failed to load %s (code=%d). Run without --infer first.\n", MODEL_FILE, rc);
            return 1;
        }
        double x[INPUT_SIZE] = {atof(argv[2]), atof(argv[3])};
        double z_h[HIDDEN_SIZE], h[HIDDEN_SIZE], p[NUM_CLASSES];
        mlp_forward(&loaded, x, z_h, h, p);
        int pred = argmax(p);
        printf("Loaded %s (fnv1a64=%016llx)\n", MODEL_FILE, (unsigned long long)checksum);
        printf("Prediction: x=[%.2f, %.2f] -> %s | probs=[LOW=%.3f, MED=%.3f, CRIT=%.3f]\n",
               x[0], x[1], LABELS[pred], p[0], p[1], p[2]);
        return 0;
    }

    static const double X_TRAIN[TRAIN_COUNT][INPUT_SIZE] = {
        {0.10, 0.15}, {0.20, 0.10}, {0.15, 0.25}, {0.25, 0.20},
        {0.50, 0.45}, {0.45, 0.55}, {0.60, 0.40}, {0.55, 0.50},
        {0.85, 0.80}, {0.90, 0.75}, {0.80, 0.90}, {0.95, 0.92}
    };
    static const int Y_TRAIN[TRAIN_COUNT] = {
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2
    };

    static const double X_VAL[VAL_COUNT][INPUT_SIZE] = {
        {0.12, 0.22}, {0.28, 0.14},
        {0.42, 0.48}, {0.62, 0.54},
        {0.78, 0.85}, {0.92, 0.88}
    };
    static const int Y_VAL[VAL_COUNT] = {
        0, 0,
        1, 1,
        2, 2
    };

    MLP net;
    AdamState adam;
    memset(&adam, 0, sizeof(adam));
    mlp_init(&net);

    const double learning_rate = 0.03;
    const int epochs = 600;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double train_loss = train_epoch_adam(&net, &adam, X_TRAIN, Y_TRAIN, learning_rate);
        if (epoch == 1 || epoch % 150 == 0) {
            double val_loss = 0.0;
            int val_correct = 0;
            evaluate_split(&net, X_VAL, Y_VAL, VAL_COUNT, &val_loss, &val_correct);
            printf("Epoch %3d | train_loss=%.6f | val_loss=%.6f | val_acc=%d/%d\n",
                   epoch, train_loss, val_loss, val_correct, VAL_COUNT);
        }
    }

    double train_loss = 0.0, val_loss = 0.0;
    int train_ok = 0, val_ok = 0;
    evaluate_split(&net, X_TRAIN, Y_TRAIN, TRAIN_COUNT, &train_loss, &train_ok);
    evaluate_split(&net, X_VAL, Y_VAL, VAL_COUNT, &val_loss, &val_ok);
    printf("\nFinal Split Evaluation:\n");
    printf("  Train: %d/%d (%.1f%%) | loss=%.6f\n", train_ok, TRAIN_COUNT, 100.0 * train_ok / TRAIN_COUNT, train_loss);
    printf("  Val  : %d/%d (%.1f%%) | loss=%.6f\n", val_ok, VAL_COUNT, 100.0 * val_ok / VAL_COUNT, val_loss);

    uint64_t saved_hash = 0;
    if (save_model(MODEL_FILE, &net, &saved_hash) != 0) {
        fprintf(stderr, "ERROR: failed to save %s\n", MODEL_FILE);
        return 1;
    }

    MLP reloaded;
    uint64_t loaded_hash = 0;
    if (load_model(MODEL_FILE, &reloaded, &loaded_hash) != 0 || loaded_hash != saved_hash) {
        fprintf(stderr, "ERROR: model.bin round-trip verification failed!\n");
        return 1;
    }
    printf("\nSaved & verified %s (%zu bytes, fnv1a64=%016llx)\n",
           MODEL_FILE, sizeof(ModelHeader) + sizeof(MLP), (unsigned long long)loaded_hash);

    return 0;
}
