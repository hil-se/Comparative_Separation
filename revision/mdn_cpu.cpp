// Optional CPU accelerator for the bootstrap only. See mdn.py for the
// PyTorch definition. Compile against a single-threaded CBLAS implementation.
// One row of the design matrix per distinct conditioning value. Each score
// contributes its own weighted log density, including all scores in a cell.
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Array = std::vector<double>;

void transform(Array &values, char op) {
#ifdef __APPLE__
    int n = static_cast<int>(values.size());
    auto *x = values.data();
    switch (op) {
        case 't': vvtanh(x, x, &n); break;
        case 'e': vvexp(x, x, &n); break;
        case 'l': vvlog(x, x, &n); break;
        case 'p': vvlog1p(x, x, &n); break;
    }
#else
    for (double &x : values) {
        switch (op) {
            case 't': x = std::tanh(x); break;
            case 'e': x = std::exp(x); break;
            case 'l': x = std::log(x); break;
            case 'p': x = std::log1p(x); break;
        }
    }
#endif
}

// Parameters are stored as a row-major matrix followed by its bias vector.
template<int in, int out> struct Layer {
    static constexpr int size = (in + 1) * out;
    const int rows;
    Array params, grad, m, v, activation, upstream;

    Layer(int n, const double *start)
        : rows(n), params(start, start + size), grad(size), m(size), v(size),
          activation(rows * out), upstream(rows * out) {}

    void forward(const double *input, bool hidden = true) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, out, in,
                    1., input, in, params.data(), out, 0., activation.data(), out);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < out; ++j)
                activation[i*out + j] += params[in*out + j];
        if (hidden) transform(activation, 't');
    }

    void reverse(const double *input, double *previous = nullptr) {
        if (previous) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, in, out,
                        1., upstream.data(), out, params.data(), out, 0., previous, in);
            for (int i = 0; i < rows*in; ++i)
                previous[i] *= 1. - input[i]*input[i];  // previous tanh
        }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, in, out, rows,
                    1., input, in, upstream.data(), out, 0., grad.data(), out);
        auto *bias = grad.data() + in*out;
        std::fill_n(bias, out, 0.);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < out; ++j)
                bias[j] += upstream[i*out + j];
    }

    void update(double rate, double epsilon) {
        for (int i = 0; i < size; ++i) {
            const double g = grad[i] + 0.001*params[i];
            m[i] = 0.9*m[i] + 0.1*g;
            v[i] = 0.999*v[i] + 0.001*g*g;
            params[i] -= rate*m[i] / (std::sqrt(v[i]) + epsilon);
        }
    }
};

using Input = Layer<2,32>;
using Hidden = Layer<32,32>;
using Output = Layer<32,9>;
constexpr int width = Input::size + Hidden::size + Output::size;

struct Likelihood {
    const int cells, cases;
    Array pi, scale, slope, intercept, exp_terms, shift;

    Likelihood(int g, int n)
        : cells(g), cases(n), pi(3*g), scale(3*g), slope(3*g), intercept(3*g),
          exp_terms(3*n), shift(n) {}

    // Cell-specific mixing probabilities and Gaussian scales.
    void prepare(const double *head) {
        for (int i = 0; i < cells; ++i) {
            const auto *z = head + 9*i;
            const double top = std::max({z[0], z[1], z[2]});
            for (int k = 0; k < 3; ++k) {
                pi[3*i+k] = z[k] - top;
                slope[3*i+k] = z[k+6];
            }
        }
        transform(pi, 'e');
        transform(slope, 'e');
        scale = slope;
        transform(scale, 'p');
        for (int i = 0; i < 3*cells; i += 3) {
            const double norm = pi[i] + pi[i+1] + pi[i+2];
            for (int j = i; j < i+3; ++j) {
                pi[j] /= norm;
                scale[j] = 1. / (scale[j] + 0.05);
                slope[j] = slope[j] / (1. + slope[j]) * scale[j];
                intercept[j] = pi[j]*scale[j];
            }
        }
        transform(intercept, 'l');
    }

    // Return log score at evaluation. Otherwise fill the gradient of the
    // negative log score using posterior component probabilities.
    double evaluate(Output &last, const int *cell, const double *scores,
                    const double *weight, bool scoring) {
        prepare(last.activation.data());
        for (int i = 0; i < cases; ++i) {
            const int c = cell[i];
            auto *e = exp_terms.data() + 3*i;
            for (int k = 0; k < 3; ++k) {
                double z = (scores[i] - last.activation[9*c+3+k])*scale[3*c+k];
                e[k] = intercept[3*c+k] - 0.5*z*z;
            }
            shift[i] = std::max({e[0], e[1], e[2]});
            for (int k = 0; k < 3; ++k) e[k] -= shift[i];
        }
        transform(exp_terms, 'e');
        double sum = 0.;
        std::fill(last.upstream.begin(), last.upstream.end(), 0.);
        for (int i = 0; i < cases; ++i) {
            const auto *e = exp_terms.data() + 3*i;
            const double denom = e[0] + e[1] + e[2];
            if (scoring) {
                // The Gaussian normalizing constant cancels between fits.
                sum += weight[i]*(std::log(denom) + shift[i]);
                continue;
            }
            const int c = cell[i];
            auto *g = last.upstream.data() + 9*c;
            for (int k = 0; k < 3; ++k) {
                const int j = 3*c + k;
                const double mass = (weight[i]/denom)*e[k];
                const double z = (scores[i] - last.activation[9*c+3+k])*scale[j];
                g[k] += weight[i]*pi[j] - mass;
                g[k+3] -= mass*z*scale[j];
                g[k+6] += mass*(1. - z*z)*slope[j];
            }
        }
        return sum;
    }
};

double fit(int cells, int n, int epochs, const double *x, const int *cell,
           const double *s, const double *w, const double *start) {
    Input first(cells, start);
    Hidden second(cells, start + Input::size);
    Output head(cells, start + Input::size + Hidden::size);
    Likelihood likelihood(cells, n);
    double beta1 = 1., beta2 = 1.;
    for (int t = 0; ; ++t) {
        first.forward(x);
        second.forward(first.activation.data());
        head.forward(second.activation.data(), false);
        double ll = likelihood.evaluate(head, cell, s, w, t == epochs);
        if (t == epochs) return ll;
        head.reverse(second.activation.data(), second.upstream.data());
        second.reverse(first.activation.data(), first.upstream.data());
        first.reverse(x);
        beta1 *= 0.9;
        beta2 *= 0.999;
        const double rate = 0.003*std::sqrt(1. - beta2)/(1. - beta1);
        const double epsilon = 1e-8*std::sqrt(1. - beta2);
        first.update(rate, epsilon);
        second.update(rate, epsilon);
        head.update(rate, epsilon);
    }
}
}  // namespace

extern "C" int mdn_scores(int cells, int n, int models, int starts, int nparam, int epochs,
                          const double *x, const int *cell, const double *s, const double *w,
                          const double *initial, double *result) {
    if (nparam != width || epochs <= 0 || n <= 0 || cells <= 0) return 1;
    for (int i = 0; i < n; ++i)
        if (cell[i] < 0 || cell[i] >= cells || !(w[i] > 0)) return 2;
    for (int j = 0; j < starts; ++j) {
        for (int m = 0; m < models; ++m) {
            double ll = fit(cells, n, epochs, x, cell, s + m*n, w, initial + width*j);
            if (!std::isfinite(ll)) return 3;
            result[j*models+m] = ll;
        }
    }
    return 0;
}
