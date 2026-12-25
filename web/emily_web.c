/*
 * GPT-2 for the browser: freestanding wasm32 + SIMD128, no libc, no imports, one thread.
 *
 * Same maths as src/gpt2.c with two changes that make it fast enough to chat on a phone:
 *   - weights are int8 with one scale per row (scripts/export_web.py), inputs int16;
 *   - a key/value cache, so each new token costs one pass, not one pass per token of context.
 *
 * The page copies the exported model file into memory at __heap_base, calls emily_init once,
 * then emily_step for every token (prompt and generated). Build: web/build.sh
 */
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

#define EXPORT(name) __attribute__((export_name(#name))) name
#define MAXL 48

extern uint8_t __heap_base;

typedef struct { const float *scale; const int8_t *w; int rows, cols; } Mat;
typedef struct {
    const float *ln1g, *ln1b, *ln2g, *ln2b, *attn_b, *proj_b, *fc_b, *out_b;
    Mat attn, proj, fc, out;
} Layer;

static int V, T, D, L, H, CTX;
static Mat wte, wpe;
static Layer lay[MAXL];
static const float *lnfg, *lnfb;
static float *kv_k, *kv_v;              /* L x CTX x D */
static float *x_, *n_, *qkv_, *a_, *mid_, *logits_, *att_;
static int16_t *xq_;
static uint8_t *cur;

void *memset(void *d, int c, size_t n) { uint8_t *p = d; while (n--) *p++ = (uint8_t)c; return d; }
void *memcpy(void *d, const void *s, size_t n) { uint8_t *p = d; const uint8_t *q = s; while (n--) *p++ = *q++; return d; }

static void *take(size_t n) { void *p = cur; cur += (n + 15) & ~(size_t)15; return p; }
static const float *vec(int n) { return take((size_t)n * 4); }
static Mat mat(int rows, int cols) {
    Mat m; m.rows = rows; m.cols = cols;
    m.scale = take((size_t)rows * 4); m.w = take((size_t)rows * cols);
    return m;
}

uint8_t *EXPORT(emily_model_ptr)(void) { return &__heap_base + (-(uintptr_t)&__heap_base & 15); }

/* Total bytes of memory needed for a model file of this size and context length. */
uint32_t EXPORT(emily_bytes)(uint32_t file, int ctx, int layers, int d, int vocab) {
    return (uint32_t)(uintptr_t)emily_model_ptr() + file + (uint32_t)layers * ctx * d * 8 + (uint32_t)(vocab + 16 * d + ctx) * 4 + 65536;
}

/* Returns the number of bytes of the model file it walked over, or 0 if the header is wrong. */
uint32_t EXPORT(emily_init)(int ctx) {
    uint8_t *base = emily_model_ptr();
    const int32_t *h = (const int32_t *)base;
    if (h[0] != 0x514D4531) return 0;   /* "1EMQ" */
    V = h[1]; T = h[2]; D = h[3]; L = h[4]; H = h[5];
    if (L > MAXL || ctx > T) return 0;
    CTX = ctx; cur = base + 32;
    wte = mat(V, D); wpe = mat(T, D);
    for (int l = 0; l < L; l++) {
        Layer *y = &lay[l];
        y->ln1g = vec(D); y->ln1b = vec(D);
        y->attn = mat(3 * D, D); y->attn_b = vec(3 * D);
        y->proj = mat(D, D);     y->proj_b = vec(D);
        y->ln2g = vec(D); y->ln2b = vec(D);
        y->fc = mat(4 * D, D);   y->fc_b = vec(4 * D);
        y->out = mat(D, 4 * D);  y->out_b = vec(D);
    }
    lnfg = vec(D); lnfb = vec(D);
    uint32_t used = (uint32_t)(cur - base);
    kv_k = take((size_t)L * CTX * D * 4); kv_v = take((size_t)L * CTX * D * 4);
    x_ = take(D * 4); n_ = take(D * 4); qkv_ = take(3 * D * 4); a_ = take(D * 4);
    mid_ = take(4 * D * 4); logits_ = take((size_t)V * 4); att_ = take((size_t)CTX * 4); xq_ = take(4 * D * 2);
    return used;
}

/* ---- maths ---- */
static inline v128_t vexp(v128_t x) {    /* exp, relative error < 3e-7 for |x| < 87 */
    x = wasm_f32x4_pmax(wasm_f32x4_splat(-87.0f), wasm_f32x4_pmin(wasm_f32x4_splat(87.0f), x));
    v128_t k = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504f)));
    v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(k, wasm_f32x4_splat(0.693359375f)));
    r = wasm_f32x4_add(r, wasm_f32x4_mul(k, wasm_f32x4_splat(2.12194440e-4f)));
    v128_t p = wasm_f32x4_splat(1.9875691500e-4f);
#define P(c) p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(c))
    P(1.3981999507e-3f); P(8.3334519073e-3f); P(4.1665795894e-2f); P(1.6666665459e-1f); P(5.0000001201e-1f); P(1.0f); P(1.0f);
#undef P
    v128_t e = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(k), wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(p, e);
}
static inline float hsum(v128_t s) {
    return wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3);
}
static void norm(const float *x, float *o, const float *g, const float *b, int n) {
    v128_t s = wasm_f32x4_splat(0);
    for (int i = 0; i < n; i += 4) s = wasm_f32x4_add(s, wasm_v128_load(x + i));
    v128_t m = wasm_f32x4_splat(hsum(s) / n), v = wasm_f32x4_splat(0);
    for (int i = 0; i < n; i += 4) { v128_t d = wasm_f32x4_sub(wasm_v128_load(x + i), m); v = wasm_f32x4_add(v, wasm_f32x4_mul(d, d)); }
    v128_t q = wasm_f32x4_splat(1.0f / __builtin_sqrtf(hsum(v) / n + 1e-5f));
    for (int i = 0; i < n; i += 4) {
        v128_t d = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(x + i), m), q);
        wasm_v128_store(o + i, wasm_f32x4_add(wasm_f32x4_mul(d, wasm_v128_load(g + i)), wasm_v128_load(b + i)));
    }
}
/* y = A x + b. The int16 range is chosen so 127 * range * cols cannot overflow int32. */
static void linear(const Mat *A, const float *b, const float *x, float *y) {
    int n = A->cols;
    v128_t mx = wasm_f32x4_splat(0);
    for (int i = 0; i < n; i += 4) mx = wasm_f32x4_pmax(mx, wasm_f32x4_abs(wasm_v128_load(x + i)));
    float m = 0;
    for (int i = 0; i < 4; i++) { float f = ((float *)&mx)[i]; if (f > m) m = f; }
    float range = 16900000.0f / n; if (range > 32000.0f) range = 32000.0f;
    float sx = m > 0 ? range / m : 0;
    v128_t vs = wasm_f32x4_splat(sx);
    for (int i = 0; i < n; i += 8)
        wasm_v128_store(xq_ + i, wasm_i16x8_narrow_i32x4(
            wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + i), vs))),
            wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + i + 4), vs)))));
    float inv = sx > 0 ? 1.0f / sx : 0;
    for (int r = 0; r < A->rows; r++) {
        const int8_t *w = A->w + (size_t)r * n;
        v128_t s0 = wasm_i32x4_splat(0), s1 = s0;
        for (int i = 0; i < n; i += 16) {
            s0 = wasm_i32x4_add(s0, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(w + i), wasm_v128_load(xq_ + i)));
            s1 = wasm_i32x4_add(s1, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(w + i + 8), wasm_v128_load(xq_ + i + 8)));
        }
        s0 = wasm_i32x4_add(s0, s1);
        int32_t t = wasm_i32x4_extract_lane(s0, 0) + wasm_i32x4_extract_lane(s0, 1) + wasm_i32x4_extract_lane(s0, 2) + wasm_i32x4_extract_lane(s0, 3);
        y[r] = (float)t * A->scale[r] * inv + (b ? b[r] : 0.0f);
    }
}
static void gelu(float *x, int n) {     /* tanh form; tanh(u) = 1 - 2 / (exp(2u) + 1) */
    v128_t one = wasm_f32x4_splat(1), two = wasm_f32x4_splat(2), half = wasm_f32x4_splat(0.5f);
    for (int i = 0; i < n; i += 4) {
        v128_t v = wasm_v128_load(x + i), v3 = wasm_f32x4_mul(wasm_f32x4_mul(v, v), v);
        v128_t u = wasm_f32x4_mul(wasm_f32x4_splat(0.7978845608f), wasm_f32x4_add(v, wasm_f32x4_mul(wasm_f32x4_splat(0.044715f), v3)));
        v128_t th = wasm_f32x4_sub(one, wasm_f32x4_div(two, wasm_f32x4_add(vexp(wasm_f32x4_mul(two, u)), one)));
        wasm_v128_store(x + i, wasm_f32x4_mul(wasm_f32x4_mul(half, v), wasm_f32x4_add(one, th)));
    }
}

/* Runs one token at position pos (0-based). Returns the logits if want_logits, else 0. */
float *EXPORT(emily_step)(int tok, int pos, int want_logits) {
    if (tok < 0 || tok >= V || pos < 0 || pos >= CTX) return 0;
    const int8_t *e = wte.w + (size_t)tok * D, *p = wpe.w + (size_t)pos * D;
    float se = wte.scale[tok], sp = wpe.scale[pos];
    for (int i = 0; i < D; i++) x_[i] = e[i] * se + p[i] * sp;
    int hd = D / H;
    float rs = 1.0f / __builtin_sqrtf((float)hd);
    for (int l = 0; l < L; l++) {
        const Layer *y = &lay[l];
        float *K = kv_k + (size_t)l * CTX * D, *W = kv_v + (size_t)l * CTX * D;
        norm(x_, n_, y->ln1g, y->ln1b, D);
        linear(&y->attn, y->attn_b, n_, qkv_);
        for (int i = 0; i < D; i += 4) {
            wasm_v128_store(K + (size_t)pos * D + i, wasm_v128_load(qkv_ + D + i));
            wasm_v128_store(W + (size_t)pos * D + i, wasm_v128_load(qkv_ + 2 * D + i));
            wasm_v128_store(a_ + i, wasm_f32x4_splat(0));
        }
        for (int h = 0; h < H; h++) {
            const float *q = qkv_ + h * hd; float mx = -1e30f, sum = 0;
            for (int t = 0; t <= pos; t++) {
                const float *k = K + (size_t)t * D + h * hd; v128_t s = wasm_f32x4_splat(0);
                for (int i = 0; i < hd; i += 4) s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(q + i), wasm_v128_load(k + i)));
                att_[t] = hsum(s) * rs; if (att_[t] > mx) mx = att_[t];
            }
            for (int t = 0; t <= pos; t += 4) {
                v128_t s = vexp(wasm_f32x4_sub(wasm_v128_load(att_ + t), wasm_f32x4_splat(mx))); float f[4]; wasm_v128_store(f, s);
                for (int i = 0; i < 4 && t + i <= pos; i++) { att_[t + i] = f[i]; sum += f[i]; }
            }
            float *o = a_ + h * hd;
            for (int t = 0; t <= pos; t++) {
                const float *v = W + (size_t)t * D + h * hd; v128_t w = wasm_f32x4_splat(att_[t] / sum);
                for (int i = 0; i < hd; i += 4) wasm_v128_store(o + i, wasm_f32x4_add(wasm_v128_load(o + i), wasm_f32x4_mul(w, wasm_v128_load(v + i))));
            }
        }
        linear(&y->proj, y->proj_b, a_, n_);
        for (int i = 0; i < D; i++) x_[i] += n_[i];
        norm(x_, n_, y->ln2g, y->ln2b, D);
        linear(&y->fc, y->fc_b, n_, mid_);
        gelu(mid_, 4 * D);
        linear(&y->out, y->out_b, mid_, n_);
        for (int i = 0; i < D; i++) x_[i] += n_[i];
    }
    if (!want_logits) return 0;
    norm(x_, n_, lnfg, lnfb, D);
    linear(&wte, 0, n_, logits_);
    return logits_;
}
