#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <stdarg.h>

/* ================================
   "Platform" (PC simulation)
   ================================ */
static inline uint64_t platform_cycles(void) { return (uint64_t)clock(); }

static inline void platform_log(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

/* ================================
   Configuration
   ================================ */
#define N 1024               /* must be power of 2 */
#define SHIFT_IN 0           /* int8 -> internal: (int32)x << SHIFT_IN */
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

   /* ================================
      Complex float
      ================================ */
typedef struct { float re; float im; } Complex;

static inline Complex c_make(float r, float i) { Complex z = { r, i }; return z; }
static inline Complex c_add(Complex a, Complex b) { return c_make(a.re + b.re, a.im + b.im); }
static inline Complex c_sub(Complex a, Complex b) { return c_make(a.re - b.re, a.im - b.im); }
static inline Complex c_mul(Complex a, Complex b) {
    return c_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
static inline Complex c_conj(Complex a) { return c_make(a.re, -a.im); }

/* ================================
   FFT / IFFT (radix-2, in-place)
   ================================ */
static void fft(Complex* a, int n) {
    int i, j, k, len;
    j = 0;

    for (i = 1; i < n; ++i) {
        int bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            Complex tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    for (len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * (float)M_PI / (float)len;
        Complex wlen = c_make(cosf(ang), sinf(ang));

        for (i = 0; i < n; i += len) {
            Complex w = c_make(1.0f, 0.0f);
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

static void ifft(Complex* a, int n) {
    for (int i = 0; i < n; ++i) a[i] = c_conj(a[i]);
    fft(a, n);
    for (int i = 0; i < n; ++i) {
        a[i] = c_conj(a[i]);
        a[i].re /= (float)n;
        a[i].im /= (float)n;
    }
}

/* ================================
   Helpers
   ================================ */
static inline int8_t sat_int8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

static inline int32_t round_to_i32(float x) {
    return (int32_t)lrintf(x);
}

/* ================================
   Requantization "like quantized CNN"
   Using Q31 multiplier + shift (power-of-two)
   ================================ */

typedef struct {
    int32_t multiplier_q31; /* Q31, ~[0.5, 1) */
    int     shift;          /* >=0, additional right shift */
} RequantParams;

/* Given max_abs of accumulator (float), choose scale so that
   output fits int8. Then convert scale to (multiplier_q31, shift)
   using frexp: scale = mantissa * 2^exp, mantissa in [0.5,1)
   We represent mantissa as Q31 multiplier.
   Effective: y_int8 ≈ round( acc * multiplier_q31 / 2^(31+shift) )
   where shift = -exp.
*/
static RequantParams choose_requant_params_from_maxabs(float max_abs) {
    RequantParams p;
    if (max_abs < 1e-12f) {
        p.multiplier_q31 = 0; /* everything becomes 0 */
        p.shift = 0;
        return p;
    }

    /* target: map max_abs -> 127 */
    float scale = 127.0f / max_abs; /* 0 < scale <= 1 typically */

    int exp2;
    float mant = frexpf(scale, &exp2); /* scale = mant * 2^exp2, mant in [0.5,1) */

    /* Q31 multiplier */
    int64_t m = (int64_t)llround((double)mant * (double)(1ULL << 31));
    if (m == (1LL << 31)) {
        /* clamp: mant was extremely close to 1.0 */
        m = (1LL << 31) - 1;
    }

    p.multiplier_q31 = (int32_t)m;
    p.shift = (exp2 < 0) ? (-exp2) : 0; /* usually exp2 is negative */
    return p;
}

/* Apply requantization to accumulator value (int32) -> int8
   acc_scaled = acc * multiplier_q31  (Q31)
   then right shift by (31 + shift) with rounding.
*/
static inline int8_t requantize_i32_to_int8(int32_t acc, RequantParams p) {
    if (p.multiplier_q31 == 0) return 0;

    int64_t prod = (int64_t)acc * (int64_t)p.multiplier_q31; /* up to ~ 63 bits */

    /* total right shift */
    int total_shift = 31 + p.shift;

    /* rounding: add 0.5 LSB before shifting (for positive and negative) */
    int64_t round = (total_shift > 0) ? (1LL << (total_shift - 1)) : 0;

    int64_t shifted;
    if (total_shift > 0) {
        if (prod >= 0) shifted = (prod + round) >> total_shift;
        else           shifted = -(((-prod) + round) >> total_shift);
    }
    else {
        shifted = prod; /* shouldn't happen in our usage */
    }

    return sat_int8((int32_t)shifted);
}

/* Requantize float vector using the params, counting clipping */
static void requantize_float_vec_to_int8(
    const float* y_float,
    int8_t* y8,
    RequantParams p,
    int* clip_count_out
) {
    int clip = 0;
    for (int i = 0; i < N; ++i) {
        int32_t acc = round_to_i32(y_float[i]);
        int8_t q = requantize_i32_to_int8(acc, p);
        y8[i] = q;
        if (q == 127 || q == -128) clip++;
    }
    if (clip_count_out) *clip_count_out = clip;
}

/* ================================
   Circulant multiply: C[r,u] = c[(r-u) mod N]
   Input is int8, internal computation in float
   ================================ */
static void circulant_mv_naive_float_from_int8(const int8_t* c8, const int8_t* x8, float* y_out) {
    for (int r = 0; r < N; ++r) {
        double sum = 0.0;
        for (int u = 0; u < N; ++u) {
            int idx = (r - u) & (N - 1);
            int32_t c = ((int32_t)c8[idx]) << SHIFT_IN;
            int32_t x = ((int32_t)x8[u]) << SHIFT_IN;
            sum += (double)c * (double)x;
        }
        y_out[r] = (float)sum;
    }
}

static void circulant_mv_fft_float_from_int8(const int8_t* c8, const int8_t* x8, float* y_out) {
    static Complex C[N];
    static Complex X[N];

    for (int i = 0; i < N; ++i) {
        int32_t c = ((int32_t)c8[i]) << SHIFT_IN;
        int32_t x = ((int32_t)x8[i]) << SHIFT_IN;
        C[i].re = (float)c; C[i].im = 0.0f;
        X[i].re = (float)x; X[i].im = 0.0f;
    }

    fft(C, N);
    fft(X, N);

    for (int i = 0; i < N; ++i) C[i] = c_mul(C[i], X[i]);

    ifft(C, N);

    for (int i = 0; i < N; ++i) y_out[i] = C[i].re;
}

/* ================================
   Buffers
   ================================ */
static int8_t c8[N];
static int8_t x8[N];
static float  y_naive_f[N];
static float  y_fft_f[N];
static int8_t y_naive_8[N];
static int8_t y_fft_8[N];

/* ================================
   main
   ================================ */
int main(void) {
    /* deterministic int8 inputs */
    for (int i = 0; i < N; ++i) {
        int v1 = (i % 16) - 8; /* [-8..7] */
        int v2 = (i % 8) - 4; /* [-4..3] */
        c8[i] = (int8_t)v1;
        x8[i] = (int8_t)v2;
    }

    uint64_t t0 = platform_cycles();
    circulant_mv_naive_float_from_int8(c8, x8, y_naive_f);
    uint64_t t1 = platform_cycles();

    uint64_t t2 = platform_cycles();
    circulant_mv_fft_float_from_int8(c8, x8, y_fft_f);
    uint64_t t3 = platform_cycles();

    /* float-domain error */
    float max_abs_err_f = 0.0f;
    float max_abs_naive = 0.0f;
    for (int i = 0; i < N; ++i) {
        float a = fabsf(y_naive_f[i]);
        if (a > max_abs_naive) max_abs_naive = a;

        float d = fabsf(y_naive_f[i] - y_fft_f[i]);
        if (d > max_abs_err_f) max_abs_err_f = d;
    }

    /* choose requant params from naive max abs */
    RequantParams rq = choose_requant_params_from_maxabs(max_abs_naive);

    int clip_naive = 0, clip_fft = 0;
    requantize_float_vec_to_int8(y_naive_f, y_naive_8, rq, &clip_naive);
    requantize_float_vec_to_int8(y_fft_f, y_fft_8, rq, &clip_fft);

    /* int8-domain error */
    int max_abs_err_8 = 0;
    for (int i = 0; i < N; ++i) {
        int d = (int)y_naive_8[i] - (int)y_fft_8[i];
        if (d < 0) d = -d;
        if (d > max_abs_err_8) max_abs_err_8 = d;
    }

    platform_log("N=%d  SHIFT_IN=%d\n", N, SHIFT_IN);
    platform_log("max_abs(naive float) = %.3f\n", max_abs_naive);
    platform_log("[REQUANT] multiplier_q31=%d  shift=%d  (total>>=%d)\n",
        rq.multiplier_q31, rq.shift, 31 + rq.shift);
    platform_log("max_abs_err_float = %.9g\n", max_abs_err_f);
    platform_log("max_abs_err_int8  = %d\n", max_abs_err_8);
    platform_log("clip count naive=%d / fft=%d (out of %d)\n", clip_naive, clip_fft, N);
    platform_log("naive ticks = %llu\n", (unsigned long long)(t1 - t0));
    platform_log("fft   ticks = %llu\n", (unsigned long long)(t3 - t2));

    for (int i = 0; i < 8; ++i) {
        platform_log("i=%d  naive8=%4d  fft8=%4d  (naive_f=%.3f fft_f=%.3f)\n",
            i, (int)y_naive_8[i], (int)y_fft_8[i], y_naive_f[i], y_fft_f[i]);
    }

    return 0;
}
