#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_TREE_DEPTH 64

static bool is_prob(double p) {
    return isfinite(p) && p >= 0.0 && p <= 1.0;
}

static bool bayes_posterior(double p_a, double p_b_given_a, double p_b_given_not_a, double *out) {
    if (!out || !is_prob(p_a) || !is_prob(p_b_given_a) || !is_prob(p_b_given_not_a)) {
        return false;
    }
    double p_b = p_b_given_a * p_a + p_b_given_not_a * (1.0 - p_a);
    if (!isfinite(p_b) || p_b <= 0.0) {
        return false;
    }
    double post = (p_b_given_a * p_a) / p_b;
    if (!is_prob(post)) {
        return false;
    }
    *out = post;
    return true;
}

typedef struct TreeNode {
    const char *label;
    int feature_index;
    double threshold;
    struct TreeNode *left;
    struct TreeNode *right;
} TreeNode;

static void free_tree(TreeNode *n) {
    if (!n) return;
    free_tree(n->left);
    free_tree(n->right);
    free(n);
}

static TreeNode *create_split_node(int fi, double th, TreeNode *l, TreeNode *r) {
    if (fi < 0 || !isfinite(th) || !l || !r) {
        free_tree(l);
        free_tree(r);
        return NULL;
    }
    TreeNode *n = (TreeNode *)malloc(sizeof(*n));
    if (!n) {
        free_tree(l);
        free_tree(r);
        return NULL;
    }
    n->label = NULL;
    n->feature_index = fi;
    n->threshold = th;
    n->left = l;
    n->right = r;
    return n;
}

static TreeNode *create_leaf_node(const char *label) {
    if (!label) return NULL;
    TreeNode *n = (TreeNode *)malloc(sizeof(*n));
    if (!n) return NULL;
    n->label = label;
    n->feature_index = -1;
    n->threshold = 0.0;
    n->left = NULL;
    n->right = NULL;
    return n;
}

static const char *tree_predict(const TreeNode *root, const double *f, size_t nf) {
    const TreeNode *c = root;
    int depth = 0;
    while (c && !c->label) {
        if (++depth > MAX_TREE_DEPTH) return "INVALID_TREE_DEPTH";
        if (!f || c->feature_index < 0 || (size_t)c->feature_index >= nf) {
            return "INVALID_FEATURE";
        }
        double val = f[c->feature_index];
        if (!isfinite(val)) {
            return "INVALID_VALUE";
        }
        c = (val < c->threshold) ? c->left : c->right;
    }
    return (c && c->label) ? c->label : "UNDEF";
}

typedef struct {
    double p_rain;
    double p_sprinkler_given_rain[2];
    double p_wet_given_rain_sprinkler[2][2];
} RainBayesNet;

static bool bayes_net_rain_given_wet(const RainBayesNet *net, double *out) {
    if (!net || !out || !is_prob(net->p_rain)) return false;
    for (int r = 0; r <= 1; ++r) {
        if (!is_prob(net->p_sprinkler_given_rain[r])) return false;
        for (int s = 0; s <= 1; ++s) {
            if (!is_prob(net->p_wet_given_rain_sprinkler[r][s])) return false;
        }
    }

    double pw = 0.0;
    double prw = 0.0;
    for (int r = 0; r <= 1; ++r) {
        double pr = r ? net->p_rain : (1.0 - net->p_rain);
        for (int s = 0; s <= 1; ++s) {
            double ps = s ? net->p_sprinkler_given_rain[r] : (1.0 - net->p_sprinkler_given_rain[r]);
            double j = pr * ps * net->p_wet_given_rain_sprinkler[r][s];
            pw += j;
            if (r == 1) prw += j;
        }
    }
    if (!isfinite(pw) || pw <= 0.0) return false;
    double res = prw / pw;
    if (!is_prob(res)) return false;
    *out = res;
    return true;
}

typedef struct {
    double w;
    double b;
} LinearModel;

static bool train_linear_regression(LinearModel *m,
                                    const double *x,
                                    const double *y,
                                    size_t n,
                                    double lr,
                                    int epochs,
                                    double *out_mse) {
    if (!m || !x || !y || n == 0 || !isfinite(lr) || lr <= 0.0 || epochs < 0) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(y[i])) return false;
    }

    m->w = 0.0;
    m->b = 0.0;
    const double inv_n = 1.0 / (double)n;
    double mse = 0.0;

    for (int e = 0; e < epochs; ++e) {
        double dw = 0.0;
        double db = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double err = (m->w * x[i] + m->b) - y[i];
            dw += err * x[i];
            db += err;
        }
        m->w -= lr * (2.0 * dw * inv_n);
        m->b -= lr * (2.0 * db * inv_n);
        if (!isfinite(m->w) || !isfinite(m->b)) {
            return false;
        }
    }

    double sq_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double err = (m->w * x[i] + m->b) - y[i];
        sq_err += err * err;
    }
    mse = sq_err * inv_n;
    if (!isfinite(mse)) return false;
    if (out_mse) *out_mse = mse;
    return true;
}

static double sigmoid(double z) {
    if (isnan(z)) return NAN;
    if (z >= 0.0) {
        double e = exp(-z);
        return 1.0 / (1.0 + e);
    }
    double e = exp(z);
    return e / (1.0 + e);
}

typedef struct {
    double w1;
    double w2;
    double b;
} Neuron;

static double neuron_forward(const Neuron *nn, double x1, double x2) {
    if (!nn || !isfinite(x1) || !isfinite(x2)) return NAN;
    return sigmoid(nn->w1 * x1 + nn->w2 * x2 + nn->b);
}

static bool train_and_neuron(Neuron *nn, double lr, int epochs) {
    if (!nn || !isfinite(lr) || lr <= 0.0 || epochs < 0) return false;
    static const double X[4][2] = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
    static const double Y[4] = {0.0, 0.0, 0.0, 1.0};

    nn->w1 = 0.0;
    nn->w2 = 0.0;
    nn->b = 0.0;
    for (int e = 0; e < epochs; ++e) {
        double dw1 = 0.0, dw2 = 0.0, db = 0.0;
        for (size_t i = 0; i < 4; ++i) {
            double p = neuron_forward(nn, X[i][0], X[i][1]);
            if (!isfinite(p)) return false;
            double dz = p - Y[i];
            dw1 += dz * X[i][0];
            dw2 += dz * X[i][1];
            db += dz;
        }
        nn->w1 -= lr * (dw1 * 0.25);
        nn->w2 -= lr * (dw2 * 0.25);
        nn->b  -= lr * (db  * 0.25);
        if (!isfinite(nn->w1) || !isfinite(nn->w2) || !isfinite(nn->b)) return false;
    }
    return true;
}

static int run_adversarial_tests(void) {
    int failures = 0;
    double out = 0.0;

    if (bayes_posterior(NAN, 0.5, 0.5, &out)) ++failures;
    if (bayes_posterior(1.1, 0.5, 0.5, &out)) ++failures;
    if (bayes_posterior(0.5, 0.0, 0.0, &out)) ++failures;
    if (bayes_posterior(0.5, 0.5, 0.5, NULL)) ++failures;

    TreeNode *l = create_leaf_node("REJECT");
    TreeNode *r = create_leaf_node("APPROVE");
    TreeNode *root = create_split_node(0, 0.5, l, r);
    const double nan_sample[1] = {NAN};
    if (!root) {
        ++failures;
    } else {
        const char *p_nan = tree_predict(root, nan_sample, 1);
        const char *p_null = tree_predict(root, NULL, 1);
        const char *p_oob = tree_predict(root, nan_sample, 0);
        if (p_nan[0] != 'I' || p_null[0] != 'I' || p_oob[0] != 'I') ++failures;
    }
    free_tree(root);
    if (create_leaf_node(NULL) != NULL) ++failures;

    TreeNode n1 = {NULL, 0, 0.5, NULL, NULL};
    n1.left = &n1;
    n1.right = &n1;
    const double ok_sample[1] = {0.2};
    if (tree_predict(&n1, ok_sample, 1)[0] != 'I') ++failures;

    if (sigmoid(-1000.0) != 0.0) ++failures;
    if (sigmoid(1000.0) != 1.0) ++failures;
    if (!isnan(sigmoid(NAN))) ++failures;

    const double x[3] = {1.0, 2.0, 3.0};
    const double y[3] = {3.0, 5.0, 7.0};
    LinearModel lm;
    if (train_linear_regression(&lm, x, y, 3, 100.0, 5000, NULL)) ++failures;
    if (train_linear_regression(&lm, NULL, y, 3, 0.05, 10, NULL)) ++failures;
    if (train_linear_regression(&lm, x, y, 0, 0.05, 10, NULL)) ++failures;
    if (train_linear_regression(&lm, x, y, 3, -0.1, 10, NULL)) ++failures;

    if (failures == 0) {
        printf("ADVERSARIAL TESTS: ALL PASSED (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "ADVERSARIAL TESTS: %d FAILED\n", failures);
    return 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 't' && argv[1][3] == '\0') {
        return run_adversarial_tests();
    }

    double posterior = 0.0;
    if (!bayes_posterior(0.01, 0.99, 0.05, &posterior)) {
        fprintf(stderr, "ERROR: bayes_posterior failed\n");
        return 1;
    }
    printf("1. Bayes P(A|B)                  = %.4f\n", posterior);

    TreeNode *root = create_split_node(
        0, 0.50,
        create_leaf_node("REJECT"),
        create_split_node(
            1, 0.70,
            create_leaf_node("REVIEW"),
            create_leaf_node("APPROVE")
        )
    );
    if (!root) {
        fprintf(stderr, "ERROR: decision tree allocation failed\n");
        return 1;
    }
    const double sample[2] = {0.82, 0.75};
    printf("2. Decision Tree prediction      = %s\n", tree_predict(root, sample, 2));
    free_tree(root);

    const RainBayesNet rain_net = {
        .p_rain = 0.2,
        .p_sprinkler_given_rain = {0.4, 0.01},
        .p_wet_given_rain_sprinkler = {{0.0, 0.8}, {0.9, 0.99}}
    };
    double prw = 0.0;
    if (!bayes_net_rain_given_wet(&rain_net, &prw)) {
        fprintf(stderr, "ERROR: bayes_net_rain_given_wet failed\n");
        return 1;
    }
    printf("3. Bayes Net P(Rain|WetGrass)    = %.4f\n", prw);

    const double x[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    const double y[] = {3.0, 5.0, 7.0, 9.0, 11.0};
    LinearModel lm;
    double mse = 0.0;
    if (!train_linear_regression(&lm, x, y, 5, 0.05, 1000, &mse)) {
        fprintf(stderr, "ERROR: train_linear_regression failed or diverged\n");
        return 1;
    }
    printf("4. Linear Regression (x=6)       = %.4f (w=%.4f, b=%.4f, mse=%.6f)\n",
           lm.w * 6.0 + lm.b, lm.w, lm.b, mse);

    Neuron nn;
    if (!train_and_neuron(&nn, 0.5, 2000)) {
        fprintf(stderr, "ERROR: train_and_neuron failed\n");
        return 1;
    }
    printf("5. Neural Net AND(1,1)           = %.4f, AND(1,0) = %.4f\n",
           neuron_forward(&nn, 1.0, 1.0), neuron_forward(&nn, 1.0, 0.0));

    return 0;
}
