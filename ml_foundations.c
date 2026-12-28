#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

static bool is_prob(double p) { return isfinite(p) && p >= 0.0 && p <= 1.0; }

static bool bayes_posterior(double p_a, double p_b_given_a, double p_b_given_not_a, double *out) {
    if (!out || !is_prob(p_a) || !is_prob(p_b_given_a) || !is_prob(p_b_given_not_a)) return false;
    double p_b = p_b_given_a * p_a + p_b_given_not_a * (1.0 - p_a);
    if (p_b <= 0.0) return false;
    *out = (p_b_given_a * p_a) / p_b;
    return true;
}

typedef struct TreeNode {
    const char *label;
    int feature_index;
    double threshold;
    struct TreeNode *left;
    struct TreeNode *right;
} TreeNode;

static TreeNode *create_split_node(int fi, double th, TreeNode *l, TreeNode *r) {
    TreeNode *n = malloc(sizeof(*n));
    if (!n) return NULL;
    n->label = NULL; n->feature_index = fi; n->threshold = th; n->left = l; n->right = r;
    return n;
}

static TreeNode *create_leaf_node(const char *label) {
    TreeNode *n = malloc(sizeof(*n));
    if (!n) return NULL;
    n->label = label; n->feature_index = -1; n->threshold = 0.0; n->left = NULL; n->right = NULL;
    return n;
}

static const char *tree_predict(const TreeNode *root, const double *f, size_t nf) {
    const TreeNode *c = root;
    while (c && !c->label) {
        if (c->feature_index < 0 || (size_t)c->feature_index >= nf) return "INVALID_FEATURE";
        c = (f[c->feature_index] < c->threshold) ? c->left : c->right;
    }
    return c ? c->label : "UNDEF";
}

static void free_tree(TreeNode *n) {
    if (!n) return;
    free_tree(n->left);
    free_tree(n->right);
    free(n);
}

static bool bayes_net_rain_given_wet(double *out) {
    if (!out) return false;
    const double p_rain = 0.2;
    const double p_sp[2] = {0.4, 0.01};
    const double p_wet[2][2] = {{0.0, 0.8}, {0.9, 0.99}};
    double pw = 0.0, prw = 0.0;
    for (int r = 0; r <= 1; ++r) {
        double pr = r ? p_rain : (1.0 - p_rain);
        for (int s = 0; s <= 1; ++s) {
            double ps = s ? p_sp[r] : (1.0 - p_sp[r]);
            double j = pr * ps * p_wet[r][s];
            pw += j;
            if (r == 1) prw += j;
        }
    }
    if (pw <= 0.0) return false;
    *out = prw / pw;
    return true;
}

typedef struct { double w; double b; } LinearModel;

static void train_linear_regression(LinearModel *m, const double *x, const double *y, size_t n, double lr, int epochs) {
    m->w = 0.0; m->b = 0.0;
    if (n == 0) return;
    for (int e = 0; e < epochs; ++e) {
        double dw = 0.0, db = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double err = (m->w * x[i] + m->b) - y[i];
            dw += err * x[i]; db += err;
        }
        m->w -= lr * (2.0 * dw / (double)n);
        m->b -= lr * (2.0 * db / (double)n);
    }
}

static double sigmoid(double z) { return 1.0 / (1.0 + exp(-z)); }
typedef struct { double w1; double w2; double b; } Neuron;
static double neuron_forward(const Neuron *nn, double x1, double x2) { return sigmoid(nn->w1 * x1 + nn->w2 * x2 + nn->b); }

static void train_and_neuron(Neuron *nn, double lr, int epochs) {
    const double X[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    const double Y[4] = {0,0,0,1};
    nn->w1 = 0.0; nn->w2 = 0.0; nn->b = 0.0;
    for (int e = 0; e < epochs; ++e) {
        double dw1 = 0.0, dw2 = 0.0, db = 0.0;
        for (size_t i = 0; i < 4; ++i) {
            double dz = neuron_forward(nn, X[i][0], X[i][1]) - Y[i];
            dw1 += dz * X[i][0]; dw2 += dz * X[i][1]; db += dz;
        }
        nn->w1 -= lr * (dw1 / 4.0);
        nn->w2 -= lr * (dw2 / 4.0);
        nn->b  -= lr * (db  / 4.0);
    }
}

int main(void) {
    double posterior = 0.0;
    if (bayes_posterior(0.01, 0.99, 0.05, &posterior))
        printf("1. Bayes P(A|B)                  = %.4f\n", posterior);

    TreeNode *low = create_leaf_node("REJECT");
    TreeNode *mid = create_leaf_node("REVIEW");
    TreeNode *high = create_leaf_node("APPROVE");
    TreeNode *right = create_split_node(1, 0.70, mid, high);
    TreeNode *root = create_split_node(0, 0.50, low, right);
    if (low && mid && high && right && root) {
        const double sample[2] = {0.82, 0.75};
        printf("2. Decision Tree prediction      = %s\n", tree_predict(root, sample, 2));
    }
    free_tree(root);

    double prw = 0.0;
    if (bayes_net_rain_given_wet(&prw))
        printf("3. Bayes Net P(Rain|WetGrass)    = %.4f\n", prw);

    const double x[] = {1,2,3,4,5}, y[] = {3,5,7,9,11};
    LinearModel lm;
    train_linear_regression(&lm, x, y, 5, 0.05, 1000);
    printf("4. Linear Regression (x=6)       = %.4f (w=%.4f, b=%.4f)\n", lm.w * 6.0 + lm.b, lm.w, lm.b);

    Neuron nn;
    train_and_neuron(&nn, 0.5, 2000);
    printf("5. Neural Net AND(1,1)           = %.4f, AND(1,0) = %.4f\n",
           neuron_forward(&nn, 1.0, 1.0), neuron_forward(&nn, 1.0, 0.0));
    return 0;
}
