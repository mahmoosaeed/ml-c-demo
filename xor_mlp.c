#include <math.h>
#include <stdio.h>

#define INPUT_SIZE  2
#define HIDDEN_SIZE 2

typedef struct {
    double w_hidden[HIDDEN_SIZE][INPUT_SIZE];
    double b_hidden[HIDDEN_SIZE];
    double w_out[HIDDEN_SIZE];
    double b_out;
} MLP;

static double sigmoid(double z) {
    if (z < -45.0) return 0.0;
    if (z >  45.0) return 1.0;
    return 1.0 / (1.0 + exp(-z));
}

static void mlp_init(MLP *net) {
    /* Deterministic, asymmetric weights to avoid symmetry & saturation */
    net->w_hidden[0][0] =  0.50;
    net->w_hidden[0][1] =  0.70;
    net->b_hidden[0]    = -0.20;

    net->w_hidden[1][0] = -0.70;
    net->w_hidden[1][1] = -0.50;
    net->b_hidden[1]    =  0.30;

    net->w_out[0] =  0.60;
    net->w_out[1] =  0.60;
    net->b_out    = -0.30;
}

static double mlp_forward(const MLP *net,
                          const double x[INPUT_SIZE],
                          double h_out[HIDDEN_SIZE]) {
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        double z = net->b_hidden[j];
        for (int i = 0; i < INPUT_SIZE; ++i) {
            z += net->w_hidden[j][i] * x[i];
        }
        h_out[j] = sigmoid(z);
    }

    double z_out = net->b_out;
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        z_out += net->w_out[j] * h_out[j];
    }
    return sigmoid(z_out);
}

static double mlp_train_step(MLP *net,
                             const double x[INPUT_SIZE],
                             double target,
                             double lr) {
    double h[HIDDEN_SIZE];
    double y_hat = mlp_forward(net, x, h);

    /* Output gradient for sigmoid + binary cross-entropy */
    double delta_out = y_hat - target;

    /* Hidden layer gradients via chain rule (backpropagation) */
    double delta_hidden[HIDDEN_SIZE];
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        delta_hidden[j] = delta_out * net->w_out[j] * h[j] * (1.0 - h[j]);
    }

    /* Update output layer weights and bias */
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        net->w_out[j] -= lr * delta_out * h[j];
    }
    net->b_out -= lr * delta_out;

    /* Update hidden layer weights and biases */
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        for (int i = 0; i < INPUT_SIZE; ++i) {
            net->w_hidden[j][i] -= lr * delta_hidden[j] * x[i];
        }
        net->b_hidden[j] -= lr * delta_hidden[j];
    }

    /* Binary cross-entropy loss (clamped for numerical safety) */
    double eps = 1e-12;
    double p = fmin(fmax(y_hat, eps), 1.0 - eps);
    return -(target * log(p) + (1.0 - target) * log(1.0 - p));
}

int main(void) {
    static const double X[4][INPUT_SIZE] = {
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    };
    static const double Y[4] = {0.0, 1.0, 1.0, 0.0};

    MLP net;
    mlp_init(&net);

    const double learning_rate = 0.5;
    const int epochs = 5000;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        double total_loss = 0.0;
        for (int k = 0; k < 4; ++k) {
            total_loss += mlp_train_step(&net, X[k], Y[k], learning_rate);
        }
        if (epoch == 1 || epoch % 1000 == 0) {
            printf("Epoch %4d | avg BCE loss = %.6f\n", epoch, total_loss / 4.0);
        }
    }

    printf("\nXOR Predictions (2-2-1 MLP):\n");
    for (int k = 0; k < 4; ++k) {
        double h[HIDDEN_SIZE];
        double pred = mlp_forward(&net, X[k], h);
        printf("  XOR(%.0f, %.0f) = %.4f  (class=%d, expected=%.0f) | h=[%.3f, %.3f]\n",
               X[k][0], X[k][1], pred, pred >= 0.5 ? 1 : 0, Y[k], h[0], h[1]);
    }

    return 0;
}
