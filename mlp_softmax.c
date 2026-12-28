#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define INPUT_SIZE   2
#define HIDDEN_SIZE  6
#define NUM_CLASSES  3
#define NUM_SAMPLES 12

typedef struct {
    double w_hidden[HIDDEN_SIZE][INPUT_SIZE];
    double b_hidden[HIDDEN_SIZE];
    double w_out[NUM_CLASSES][HIDDEN_SIZE];
    double b_out[NUM_CLASSES];
} MLP;

/* Deterministic LCG PRNG for identical results across Linux and Termux */
static uint32_t rng_state = 42u;

static double rng_uniform(double low, double high) {
    rng_state = rng_state * 1664525u + 1013904223u;
    double u = (double)(rng_state >> 8) / (double)(1u << 24);
    return low + u * (high - low);
}

static double relu(double z) {
    return z > 0.0 ? z : 0.0;
}

static void softmax(const double logits[NUM_CLASSES], double probs[NUM_CLASSES]) {
    /* Shift by max logit for numerical stability */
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

static double mlp_train_step(MLP *net,
                             const double x[INPUT_SIZE],
                             int target_class,
                             double lr) {
    double z_hidden[HIDDEN_SIZE];
    double h_out[HIDDEN_SIZE];
    double probs[NUM_CLASSES];
    mlp_forward(net, x, z_hidden, h_out, probs);

    /* Output gradient for Softmax + Cross-Entropy */
    double delta_out[NUM_CLASSES];
    for (int c = 0; c < NUM_CLASSES; ++c) {
        delta_out[c] = probs[c] - (c == target_class ? 1.0 : 0.0);
    }

    /* Hidden layer gradient through ReLU derivative */
    double delta_hidden[HIDDEN_SIZE];
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        double grad = 0.0;
        for (int c = 0; c < NUM_CLASSES; ++c) {
            grad += delta_out[c] * net->w_out[c][j];
        }
        delta_hidden[j] = (z_hidden[j] > 0.0) ? grad : 0.0;
    }

    /* Update output layer */
    for (int c = 0; c < NUM_CLASSES; ++c) {
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            net->w_out[c][j] -= lr * delta_out[c] * h_out[j];
        }
        net->b_out[c] -= lr * delta_out[c];
    }

    /* Update hidden layer */
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        for (int i = 0; i < INPUT_SIZE; ++i) {
            net->w_hidden[j][i] -= lr * delta_hidden[j] * x[i];
        }
        net->b_hidden[j] -= lr * delta_hidden[j];
    }

    double p_target = fmax(probs[target_class], 1e-12);
    return -log(p_target);
}

static int argmax(const double probs[NUM_CLASSES]) {
    int best = 0;
    for (int c = 1; c < NUM_CLASSES; ++c) {
        if (probs[c] > probs[best]) best = c;
    }
    return best;
}

int main(void) {
    static const char *LABELS[NUM_CLASSES] = {"LOW", "MEDIUM", "CRITICAL"};

    /* Features: {entropy_score, exposure_score} in [0, 1] */
    static const double X[NUM_SAMPLES][INPUT_SIZE] = {
        /* LOW (0) */
        {0.10, 0.15}, {0.20, 0.10}, {0.15, 0.25}, {0.25, 0.20},
        /* MEDIUM (1) */
        {0.50, 0.45}, {0.45, 0.55}, {0.60, 0.40}, {0.55, 0.50},
        /* CRITICAL (2) */
        {0.85, 0.80}, {0.90, 0.75}, {0.80, 0.90}, {0.95, 0.92}
    };
    static const int Y[NUM_SAMPLES] = {
        0, 0, 0, 0,
        1, 1, 1, 1,
        2, 2, 2, 2
    };

    MLP net;
    mlp_init(&net);

    const double learning_rate = 0.08;
    const int epochs = 2000;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double loss_sum = 0.0;
        for (int k = 0; k < NUM_SAMPLES; ++k) {
            loss_sum += mlp_train_step(&net, X[k], Y[k], learning_rate);
        }
        if (epoch == 1 || epoch % 500 == 0) {
            printf("Epoch %4d | avg Cross-Entropy loss = %.6f\n",
                   epoch, loss_sum / (double)NUM_SAMPLES);
        }
    }

    int correct = 0;
    printf("\nTraining Accuracy Check:\n");
    for (int k = 0; k < NUM_SAMPLES; ++k) {
        double z_h[HIDDEN_SIZE], h[HIDDEN_SIZE], p[NUM_CLASSES];
        mlp_forward(&net, X[k], z_h, h, p);
        int pred = argmax(p);
        if (pred == Y[k]) ++correct;
    }
    printf("  %d/%d correct (%.1f%%)\n", correct, NUM_SAMPLES,
           100.0 * (double)correct / (double)NUM_SAMPLES);

    static const double TESTS[3][INPUT_SIZE] = {
        {0.18, 0.12},
        {0.52, 0.48},
        {0.88, 0.86}
    };
    printf("\nUnseen Alert Predictions (2-6-3 ReLU+Softmax MLP):\n");
    for (int t = 0; t < 3; ++t) {
        double z_h[HIDDEN_SIZE], h[HIDDEN_SIZE], p[NUM_CLASSES];
        mlp_forward(&net, TESTS[t], z_h, h, p);
        int pred = argmax(p);
        printf("  x=[%.2f, %.2f] -> %-8s | probs=[LOW=%.3f, MED=%.3f, CRIT=%.3f]\n",
               TESTS[t][0], TESTS[t][1], LABELS[pred], p[0], p[1], p[2]);
    }

    return 0;
}
