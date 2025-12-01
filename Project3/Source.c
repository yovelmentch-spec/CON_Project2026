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

/* מאקרו נוח לאינדוקס מטריצה שטוחה בשורה-ראשונה */
#define IDX2(i, j, ncols) ((i) * (ncols) + (j))

/* --------- טיפוס למספר מרוכב ב-C --------- */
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

/* --------- randn: משתנה גאוסי N(0,1) --------- */
double randn(void) {
    double u1, u2;
    u1 = (rand() + 1.0) / (RAND_MAX + 2.0);
    u2 = (rand() + 1.0) / (RAND_MAX + 2.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* --------- FFT / IFFT (radix-2, in-place, על מערך Complex) --------- */

void fft(Complex* a, int n) {
    int i, j, k, len;

    /* bit reversal */
    j = 0;
    for (i = 1; i < n; ++i) {
        int bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            Complex tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    /* שלבי Cooley–Tukey */
    for (len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * M_PI / (double)len;
        Complex wlen = c_make(cos(ang), sin(ang));
        for (i = 0; i < n; i += len) {
            Complex w = c_make(1.0, 0.0);
            for (k = 0; k < len / 2; ++k) {
                Complex u = a[i + k];
                Complex v = c_mul(a[i + k + len / 2], w);
                a[i + k] = c_add(u, v);
                a[i + k + len / 2] = c_sub(u, v);
                w = c_mul(w, wlen);
            }
        }
    }
}

void ifft(Complex* a, int n) {
    int i;

    /* צמוד מרוכב */
    for (i = 0; i < n; ++i) {
        a[i] = c_conj(a[i]);
    }

    /* FFT רגיל */
    fft(a, n);

    /* שוב צמוד + חלוקה ב-n */
    for (i = 0; i < n; ++i) {
        a[i] = c_conj(a[i]);
        a[i].re /= (double)n;
        a[i].im /= (double)n;
    }
}

/* --------- בניית מטריצה בלוק-סירקולנטית --------- */
/*
 * W:    מטריצה מקורית [OUT_DIM x IN_DIM]
 * W_bc: מטריצה בלוק-סירקולנטית [OUT_DIM x IN_DIM]
 * first_cols: טנזור העמודות הראשונות [NUM_ROW_BLOCKS x NUM_COL_BLOCKS x K]
 */
void make_block_circulant_weights(
    const double* W,
    double* W_bc,
    double* first_cols
) {
    int i, j, r, col;

    for (i = 0; i < NUM_ROW_BLOCKS; ++i) {
        for (j = 0; j < NUM_COL_BLOCKS; ++j) {
            int base_fc = (i * NUM_COL_BLOCKS + j) * K;

            /* העמודה הראשונה של בלוק KxK */
            for (r = 0; r < K; ++r) {
                double val = W[IDX2(i * K + r, j * K + 0, IN_DIM)];
                first_cols[base_fc + r] = val;
            }

            /* בניית בלוק סירקולנטי ב-W_bc */
            for (col = 0; col < K; ++col) {
                for (r = 0; r < K; ++r) {
                    int idx_c = (r - col) % K;
                    if (idx_c < 0) {
                        idx_c += K;
                    }
                    W_bc[IDX2(i * K + r, j * K + col, IN_DIM)]
                        = first_cols[base_fc + idx_c];
                }
            }
        }
    }
}

/* --------- כפל נאיבי: W_bc @ x + bias --------- */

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

/* --------- כפל בלוק-סירקולנטי עם FFT --------- */

void forward_block_circulant_fft(
    const double* x,
    const double* first_cols,
    const double* bias,
    double* y
) {
    int i, j, t;

    /* FFT של בלוקים של x (אורך K לכל בלוק) */
    Complex x_fft[NUM_COL_BLOCKS][K];

    for (j = 0; j < NUM_COL_BLOCKS; ++j) {
        for (t = 0; t < K; ++t) {
            x_fft[j][t].re = x[j * K + t];
            x_fft[j][t].im = 0.0;
        }
        fft(x_fft[j], K);
    }

    /* לכל שורת בלוקים (כל בלוק פלט y_i בגודל K) */
    for (i = 0; i < NUM_ROW_BLOCKS; ++i) {
        Complex Y_fft[K];
        for (t = 0; t < K; ++t) {
            Y_fft[t].re = 0.0;
            Y_fft[t].im = 0.0;
        }

        /* סכימה של כל הבלוקים בשורה i במרחב התדר */
        for (j = 0; j < NUM_COL_BLOCKS; ++j) {
            int base_fc = (i * NUM_COL_BLOCKS + j) * K;
            Complex C_fft[K];

            /* FFT של c_ij (העמודה הראשונה של הבלוק) */
            for (t = 0; t < K; ++t) {
                C_fft[t].re = first_cols[base_fc + t];
                C_fft[t].im = 0.0;
            }
            fft(C_fft, K);

            for (t = 0; t < K; ++t) {
                Complex prod = c_mul(C_fft[t], x_fft[j][t]);
                Y_fft[t] = c_add(Y_fft[t], prod);
            }
        }

        /* IFFT על הסכום הסופי → y_i בגודל K */
        ifft(Y_fft, K);

        for (t = 0; t < K; ++t) {
            double val = Y_fft[t].re;
            if (bias != NULL) {
                val += bias[i * K + t];
            }
            y[i * K + t] = val;
        }
    }
}

/* --------- main: בדיקת FFT מול כפל נאיבי --------- */

int main(void) {
    int i;
    double fft_error = 0.0;

    /* כמו np.random.seed(0) */
    srand(0);

    /* הקצאות דינמיות למטריצות הגדולות */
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

    /* מילוי רנדומי ~ np.random.randn */
    for (i = 0; i < IN_DIM; ++i) {
        x[i] = randn();
    }
    for (i = 0; i < OUT_DIM * IN_DIM; ++i) {
        W[i] = randn();
    }
    for (i = 0; i < OUT_DIM; ++i) {
        bias[i] = randn();
    }

    /* בניית מטריצה בלוק-סירקולנטית + טנזור העמודות הראשונות */
    make_block_circulant_weights(W, W_bc, first_c);

    /* כפל נאיבי: W_bc @ x + bias */
    forward_naive(x, W_bc, bias, y_naive);

    /* כפל בלוק-סירקולנטי עם FFT */
    forward_block_circulant_fft(x, first_c, bias, y_fft);

    /* חישוב הטעות המקסימלית בין y_naive ל-y_fft */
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
