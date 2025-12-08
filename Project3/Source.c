#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define IN_DIM  1024
#define OUT_DIM 1024
#define K       128

#define NUM_ROW_BLOCKS (OUT_DIM / K)
#define NUM_COL_BLOCKS (IN_DIM  / K)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Convenient macro for row-major 2D indexing on a flat array */
#define IDX2(i, j, ncols) ((i) * (ncols) + (j))

/* --------- Complex number type and basic operations --------- */

typedef struct {
    double re;
    double im;
} Complex;

static Complex c_make(double r, double i) {
    Complex z;
    z.re = r;
    z.im = i;
    return z;
}

static Complex c_add(Complex a, Complex b) {
    Complex z;
    z.re = a.re + b.re;
    z.im = a.im + b.im;
    return z;
}

static Complex c_sub(Complex a, Complex b) {
    Complex z;
    z.re = a.re - b.re;
    z.im = a.im - b.im;
    return z;
}

static Complex c_mul(Complex a, Complex b) {
    Complex z;
    z.re = a.re * b.re - a.im * b.im;
    z.im = a.re * b.im + a.im * b.re;
    return z;
}

static Complex c_conj(Complex a) {
    Complex z;
    z.re = a.re;
    z.im = -a.im;
    return z;
}

/* --------- randn: Gaussian random variable N(0,1) (Box–Muller) --------- */
double randn(void) {
    double u1, u2;
    u1 = (rand() + 1.0) / (RAND_MAX + 2.0);
    u2 = (rand() + 1.0) / (RAND_MAX + 2.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* --------- In-place radix-2 FFT / IFFT on Complex arrays --------- */
/* The implementation assumes n is a power of 2. */

void fft(Complex* a, int n) {
    int i, j, k, len;

    /* ---- Bit-reversal permutation ----
     * Reorder the elements of a[] so that indices are in bit-reversed order.
     * This prepares the array for the in-place Cooley–Tukey butterfly stages.
     */
    j = 0;
    for (i = 1; i < n; ++i) {
        int bit = n >> 1;
        /* Move j backwards until we find a 0 bit to flip to 1 */
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        /* Swap elements if indices are out of order */
        if (i < j) {
            Complex tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    /* ---- Cooley–Tukey iterative FFT stages ----
     * len is the size of the current butterfly block (2, 4, 8, ..., n).
     */
    for (len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * M_PI / (double)len;   /* Negative sign → forward FFT */
        Complex wlen = c_make(cos(ang), sin(ang));/* Twiddle factor base: e^{-j 2π/len} */

        /* Process blocks of size len */
        for (i = 0; i < n; i += len) {
            Complex w = c_make(1.0, 0.0);         /* Start twiddle factor at 1 */

            /* Butterfly operations inside the block */
            for (k = 0; k < len / 2; ++k) {
                Complex u = a[i + k];             /* Top element of butterfly */
                Complex v = c_mul(a[i + k + len / 2], w); /* Bottom element * twiddle */

                /* Butterfly outputs */
                a[i + k] = c_add(u, v);
                a[i + k + len / 2] = c_sub(u, v);

                /* Update twiddle factor: w *= wlen */
                w = c_mul(w, wlen);
            }
        }
    }
}

/* IFFT implemented via:
 * 1. Conjugate input
 * 2. Run forward FFT
 * 3. Conjugate again and divide by n
 */
void ifft(Complex* a, int n) {
    int i;

    /* Conjugate all elements */
    for (i = 0; i < n; ++i) {
        a[i] = c_conj(a[i]);
    }

    /* Forward FFT */
    fft(a, n);

    /* Conjugate again and normalize by n */
    for (i = 0; i < n; ++i) {
        a[i] = c_conj(a[i]);
        a[i].re /= (double)n;
        a[i].im /= (double)n;
    }
}

/* --------- Build block-circulant matrix from dense W --------- */
/*
 * W:          Original dense weight matrix [OUT_DIM x IN_DIM]
 * W_bc:       Block-circulant version [OUT_DIM x IN_DIM]
 * first_cols: First columns of each KxK block, stored as
 *             [NUM_ROW_BLOCKS x NUM_COL_BLOCKS x K] flattened.
 *
 * For each block (i,j):
 *   1. Extract the first column from W into first_cols.
 *   2. Construct the full KxK circulant block inside W_bc.
 */
void make_block_circulant_weights(
    const double* W,
    double* W_bc,
    double* first_cols
) {
    int i, j, r, col;

    for (i = 0; i < NUM_ROW_BLOCKS; ++i) {
        for (j = 0; j < NUM_COL_BLOCKS; ++j) {

            /* Base index for the (i,j)-th block's first column in first_cols */
            int base_fc = (i * NUM_COL_BLOCKS + j) * K;

            /* 1) Store the first column of the KxK block from W into first_cols */
            for (r = 0; r < K; ++r) {
                /* Row index in the global matrix: i*K + r
                 * Column index in the global matrix: j*K + 0 (first column of block)
                 */
                double val = W[IDX2(i * K + r, j * K + 0, IN_DIM)];
                first_cols[base_fc + r] = val;
            }

            /* 2) Construct the full circulant KxK block inside W_bc
             * Each column col is a cyclic shift of the first column.
             */
            for (col = 0; col < K; ++col) {
                for (r = 0; r < K; ++r) {
                    int idx_c = (r - col) % K;
                    if (idx_c < 0) {
                        idx_c += K;
                    }
                    /* Global indices in W_bc: row = i*K + r, col = j*K + col */
                    W_bc[IDX2(i * K + r, j * K + col, IN_DIM)]
                        = first_cols[base_fc + idx_c];
                }
            }
        }
    }
}

/* --------- Naive dense matrix-vector multiplication: W_bc @ x + bias --------- */

void forward_naive(
    const double* x,
    const double* W_bc,
    const double* bias,
    double* y
) {
    int i, j;

    for (i = 0; i < OUT_DIM; ++i) {
        double sum = 0.0;
        for (j = 0; j < IN_DIM; ++j) {
            sum += W_bc[IDX2(i, j, IN_DIM)] * x[j];
        }
        if (bias != NULL) {
            sum += bias[i];
        }
        y[i] = sum;
    }
}

/* --------- Block-circulant matrix-vector multiplication with FFT --------- */
/*
 * x:          Input vector of length IN_DIM, partitioned into NUM_COL_BLOCKS blocks of size K.
 * first_cols: First columns of each KxK circulant block (as in make_block_circulant_weights).
 * bias:       Optional bias of length OUT_DIM (can be NULL).
 * y:          Output vector of length OUT_DIM.
 *
 * Algorithm:
 *   1. Split x into blocks x_j of length K and compute FFT(x_j) for all j.
 *   2. For each row-block i:
 *        - Initialize Y_fft (length K) to zero in frequency domain.
 *        - For each column-block j:
 *            * Take c_ij (first column of block W_ij) from first_cols.
 *            * Compute FFT(c_ij).
 *            * Accumulate Y_fft[t] += FFT(c_ij)[t] * FFT(x_j)[t] for all t.
 *        - Apply IFFT to Y_fft to get y_i (block of length K) in time domain.
 *        - Add bias (if not NULL) and store in y.
 *
 * This is equivalent to W_bc @ x + bias, but exploits the circulant
 * structure to replace KxK matrix multiplications by K-point FFTs
 * and element-wise complex multiplications.
 */
void forward_block_circulant_fft(
    const double* x,
    const double* first_cols,
    const double* bias,
    double* y
) {
    int i, j, t;

    /* ---- Step 1: FFT of input blocks x_j (each of length K) ---- */
    Complex x_fft[NUM_COL_BLOCKS][K];

    for (j = 0; j < NUM_COL_BLOCKS; ++j) {
        /* Copy block j from x into complex array with zero imaginary part */
        for (t = 0; t < K; ++t) {
            x_fft[j][t].re = x[j * K + t];
            x_fft[j][t].im = 0.0;
        }
        /* FFT over the K-length block */
        fft(x_fft[j], K);
    }

    /* ---- Step 2: For each row-block i, compute the corresponding output block y_i ---- */
    for (i = 0; i < NUM_ROW_BLOCKS; ++i) {
        Complex Y_fft[K];

        /* Initialize frequency-domain accumulator for this row-block:
         * Y_fft will hold the sum over all column-blocks j.
         */
        for (t = 0; t < K; ++t) {
            Y_fft[t].re = 0.0;
            Y_fft[t].im = 0.0;
        }

        /* ---- Accumulate contributions from all blocks in row i in frequency domain ---- */
        for (j = 0; j < NUM_COL_BLOCKS; ++j) {
            /* Base index of first column c_ij in first_cols for block (i,j) */
            int base_fc = (i * NUM_COL_BLOCKS + j) * K;
            Complex C_fft[K];

            /* Load c_ij (length K) into a complex array and compute its FFT */
            for (t = 0; t < K; ++t) {
                C_fft[t].re = first_cols[base_fc + t];
                C_fft[t].im = 0.0;
            }
            fft(C_fft, K);

            /* Element-wise complex multiplication in frequency domain:
             * Y_fft[t] += FFT(c_ij)[t] * FFT(x_j)[t]
             */
            for (t = 0; t < K; ++t) {
                Complex prod = c_mul(C_fft[t], x_fft[j][t]);
                Y_fft[t] = c_add(Y_fft[t], prod);
            }
        }

        /* ---- Step 3: IFFT to get y_i in time domain (K-length block) ---- */
        ifft(Y_fft, K);

        /* Store the real part into the correct segment of y, adding bias if provided */
        for (t = 0; t < K; ++t) {
            double val = Y_fft[t].re;
            if (bias != NULL) {
                val += bias[i * K + t];
            }
            y[i * K + t] = val;
        }
    }
}

/* --------- main: Compare FFT-based vs naive block-circulant multiplication --------- */

int main(void) {
    int i;
    double fft_error = 0.0;

    /* Seed RNG (similar to np.random.seed(0)) */
    srand(0);

    /* Dynamic allocations for large arrays */
    double* x = (double*)malloc(IN_DIM * sizeof(double));
    double* W = (double*)malloc(OUT_DIM * IN_DIM * sizeof(double));
    double* bias = (double*)malloc(OUT_DIM * sizeof(double));
    double* W_bc = (double*)malloc(OUT_DIM * IN_DIM * sizeof(double));
    double* first_c = (double*)malloc(NUM_ROW_BLOCKS * NUM_COL_BLOCKS * K * sizeof(double));
    double* y_naive = (double*)malloc(OUT_DIM * sizeof(double));
    double* y_fft = (double*)malloc(OUT_DIM * sizeof(double));

    if (!x || !W || !bias || !W_bc || !first_c || !y_naive || !y_fft) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }

    /* Fill x, W, bias with Gaussian noise ~ N(0,1) */
    for (i = 0; i < IN_DIM; ++i) {
        x[i] = randn();
    }
    for (i = 0; i < OUT_DIM * IN_DIM; ++i) {
        W[i] = randn();
    }
    for (i = 0; i < OUT_DIM; ++i) {
        bias[i] = randn();
    }

    /* Build block-circulant matrix W_bc and store first columns of each block in first_c */
    make_block_circulant_weights(W, W_bc, first_c);

    /* Naive dense multiplication: y_naive = W_bc @ x + bias */
    forward_naive(x, W_bc, bias, y_naive);

    /* FFT-based block-circulant multiplication: y_fft = W_bc @ x + bias */
    forward_block_circulant_fft(x, first_c, bias, y_fft);

    /* Compare the two outputs and compute maximum absolute error */
    for (i = 0; i < OUT_DIM; ++i) {
        double diff = fabs(y_naive[i] - y_fft[i]);
        if (diff > fft_error) {
            fft_error = diff;
        }
    }

    printf("FFT accuracy error (max |y_naive - y_fft|): %e\n", fft_error);

    free(x);
    free(W);
    free(bias);
    free(W_bc);
    free(first_c);
    free(y_naive);
    free(y_fft);

    return 0;
}
