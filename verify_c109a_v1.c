/*
 * verify_c109a_v1.c
 *
 * Independent Verifier V1 (Pure C99, Zero-Float 31-Bit Fixed-Point with Exact
 * 64-Bit Forward Row Accumulation) for the Planar Euclidean Minimum Spanning
 * Tree Constant Upper Bound (C_109a).
 *
 * Zero floating-point types, zero <math.h>, zero external libraries.
 * Every inner-loop multiply is 32x32->64 (uint32_t -> uint64_t) for full SIMD
 * throughput with exact 64-bit row accumulation (1 ULP/row rounding).
 * All rounding is directed upward so every value is a certified upper bound.
 *
 * Build:
 *   gcc -O3 -march=native -fopenmp -std=c99 -Wall -Wextra -Werror verify_c109a_v1.c -o verify_c109a_v1
 */

#include <ctype.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef unsigned __int128 u128;

#define V1_SHIFT 31
#define V1_ONE   (1ULL << V1_SHIFT)       /* 2^31 = 2147483648 */
#define V1_MASK  (V1_ONE - 1ULL)

/* 62-bit scale for high-precision quadrature error bounds Q, tail, and final sum */
#define V1_QSHIFT 62
#define V1_QONE   (1ULL << V1_QSHIFT)
#define V1_QMASK  (V1_QONE - 1ULL)

/* Rational brackets for pi and sqrt(2) (den = 10^17):
 *   314159265358979323 / 10^17 < pi < 314159265358979324 / 10^17
 *   sqrt(2) < 141421356237309505 / 10^17
 */
#define V1_PI_LO_NUM    314159265358979323ULL
#define V1_PI_HI_NUM    314159265358979324ULL
#define V1_SQRT2_HI_NUM 141421356237309505ULL
#define V1_CONST_DEN    100000000000000000ULL

static uint64_t v1_isqrt64(uint64_t n) {
    /* Non-restoring bit-by-bit integer square root: returns floor(sqrt(n)). */
    uint64_t res = 0;
    uint64_t bit = 1ULL << 62;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

static inline uint32_t v1_mul31_hi(uint32_t a, uint32_t b) {
    uint64_t r = (((uint64_t)a * (uint64_t)b) + V1_MASK) >> V1_SHIFT;
    return (r > V1_ONE) ? (uint32_t)V1_ONE : (uint32_t)r;
}

static inline uint32_t v1_add31_cap(uint32_t a, uint32_t b) {
    uint64_t s = (uint64_t)a + (uint64_t)b;
    return (s > V1_ONE) ? (uint32_t)V1_ONE : (uint32_t)s;
}

static inline uint64_t v1_mul62_hi(uint64_t a, uint64_t b) {
    return (uint64_t)((((u128)a * (u128)b) + (u128)V1_QMASK) >> V1_QSHIFT);
}

static uint64_t v1_div_u128_ceil(u128 num, u128 den) {
    return (uint64_t)((num + den - 1) / den);
}

/* Certified [lo62, hi62] in 2^62 fixed-point for exp(-P / Q), P >= 0, Q > 0.
 * Argument halving to y <= 1/4, 22-term alternating Taylor at 2^63 scale, directed squaring.
 */
static void v1_exp_neg62(u128 P, u128 Q, uint64_t *out_lo, uint64_t *out_hi) {
    if (P == 0) { *out_lo = V1_QONE; *out_hi = V1_QONE; return; }
    int s = 0;
    u128 Qs = Q;
    while (P * 4 > Qs) {
        if (s >= 10) { *out_lo = 0; *out_hi = 1; return; }
        Qs <<= 1;
        s++;
    }
    u128 rem = P, y_lo90 = 0;
    for (int b = 0; b < 90; b++) {
        rem <<= 1;
        y_lo90 <<= 1;
        if (rem >= Qs) { rem -= Qs; y_lo90 |= 1; }
    }
    u128 y_hi90 = y_lo90 + (rem != 0 ? 1 : 0);

    const u128 W63 = (u128)1 << 63;
    const u128 M63 = W63 - 1;
    uint64_t y_lo63 = (uint64_t)(y_lo90 >> 27);
    uint64_t y_hi63 = (uint64_t)((y_hi90 + ((1ULL << 27) - 1ULL)) >> 27);

    u128 t_lo = W63, t_hi = W63, sum_lo = W63, sum_hi = W63;
    for (unsigned int k = 1; k <= 21; k++) {
        u128 den_k = W63 * (u128)k;
        t_lo = (t_lo * (u128)y_lo63) / den_k;
        t_hi = (t_hi * (u128)y_hi63 + den_k - 1) / den_k;
        if (k & 1U) {
            sum_lo = (sum_lo > t_hi) ? (sum_lo - t_hi) : 0;
            if (k <= 19) sum_hi = (sum_hi > t_lo) ? (sum_hi - t_lo) : 0;
        } else {
            sum_lo += t_lo;
            sum_hi += t_hi;
        }
    }
    if (sum_hi > W63) sum_hi = W63;
    for (int i = 0; i < s; i++) {
        sum_lo = (sum_lo * sum_lo) >> 63;
        sum_hi = (sum_hi * sum_hi + M63) >> 63;
        if (sum_hi > W63) sum_hi = W63;
    }
    *out_lo = (uint64_t)(sum_lo >> 1);
    *out_hi = (uint64_t)((sum_hi + 1) >> 1);
    if (*out_hi > V1_QONE) *out_hi = V1_QONE;
}

static void v1_fmt62_up(uint64_t val62, char *buf, size_t bsz) {
    u128 scaled = ((u128)val62 * (u128)1000000000000ULL + (u128)V1_QMASK) >> V1_QSHIFT;
    uint64_t ip = (uint64_t)(scaled / 1000000000000ULL);
    uint64_t fp = (uint64_t)(scaled % 1000000000000ULL);
    snprintf(buf, bsz, "%" PRIu64 ".%012" PRIu64, ip, fp);
}

typedef struct {
    int64_t claim_num, claim_den;
    int N, S, H, XN, MOVES, d_proxy;
    int inv_h, n_nodes;
    int enable_m1_backup, enable_m3_circle, enable_mlast_sort;
    int64_t score_scale, wf;
    int NB;
    int *E_buckets;
    int64_t *U1;
    int U1_len;
    int64_t **Um;
    int *Um_len;
} V1Cert;

static void v1_skip_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++;
}

static int v1_parse_int64(const char **p, int64_t *out) {
    v1_skip_ws(p);
    int neg = 0;
    if (**p == '-') { neg = 1; (*p)++; }
    if (!isdigit((unsigned char)**p)) return 0;
    uint64_t v = 0;
    while (isdigit((unsigned char)**p)) { v = v * 10ULL + (uint64_t)(**p - '0'); (*p)++; }
    if (**p == '.' || **p == 'e' || **p == 'E') return 0;
    *out = neg ? -(int64_t)v : (int64_t)v;
    return 1;
}

static int v1_parse_string(const char **p, char *buf, size_t maxsz) {
    v1_skip_ws(p);
    if (**p != '"') return 0;
    (*p)++;
    size_t k = 0;
    while (**p && **p != '"') {
        if (**p == '\\') return 0;
        if (k + 1 < maxsz) buf[k++] = **p;
        (*p)++;
    }
    if (**p != '"') return 0;
    (*p)++;
    buf[k] = '\0';
    return 1;
}

static int v1_parse_int_array(const char **p, int64_t **arr_out, int *len_out) {
    v1_skip_ws(p);
    if (**p != '[') return 0;
    (*p)++;
    int cap = 256, len = 0;
    int64_t *arr = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    if (!arr) return 0;
    v1_skip_ws(p);
    if (**p == ']') { (*p)++; *arr_out = arr; *len_out = 0; return 1; }
    for (;;) {
        int64_t val = 0;
        if (!v1_parse_int64(p, &val)) { free(arr); return 0; }
        if (len == cap) {
            cap *= 2;
            int64_t *na = (int64_t *)realloc(arr, (size_t)cap * sizeof(int64_t));
            if (!na) { free(arr); return 0; }
            arr = na;
        }
        arr[len++] = val;
        v1_skip_ws(p);
        if (**p == ',') { (*p)++; continue; }
        if (**p == ']') { (*p)++; break; }
        free(arr); return 0;
    }
    *arr_out = arr;
    *len_out = len;
    return 1;
}

static int v1_load_cert(const char *path, V1Cert *c) {
    memset(c, 0, sizeof(*c));
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "V1 ERROR: cannot open %s\n", path); return 0; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    if (fsz <= 0) { fclose(fp); return 0; }
    fseek(fp, 0, SEEK_SET);
    char *txt = (char *)malloc((size_t)fsz + 1);
    if (!txt) { fclose(fp); return 0; }
    if (fread(txt, 1, (size_t)fsz, fp) != (size_t)fsz) { free(txt); fclose(fp); return 0; }
    txt[fsz] = '\0';
    fclose(fp);

    int mask = 0;
    int64_t *um_tmp[64];
    int um_len_tmp[64];
    memset(um_tmp, 0, sizeof(um_tmp));
    memset(um_len_tmp, 0, sizeof(um_len_tmp));

    const char *p = txt;
    v1_skip_ws(&p);
    if (*p != '{') { free(txt); return 0; }
    p++;
    char key[128], sval[128];
    for (;;) {
        v1_skip_ws(&p);
        if (*p == '}') { p++; break; }
        if (!v1_parse_string(&p, key, sizeof(key))) { free(txt); return 0; }
        v1_skip_ws(&p);
        if (*p != ':') { free(txt); return 0; }
        p++;
        v1_skip_ws(&p);

        int64_t v = 0;
        if (strcmp(key, "schema") == 0) {
            if (!v1_parse_string(&p, sval, sizeof(sval)) || strcmp(sval, "c109a-upper-bound-v1") != 0) { free(txt); return 0; }
            mask |= (1 << 0);
        } else if (strcmp(key, "constant") == 0) {
            if (!v1_parse_string(&p, sval, sizeof(sval)) || strcmp(sval, "C_109a") != 0) { free(txt); return 0; }
            mask |= (1 << 1);
        } else if (strcmp(key, "claim_num") == 0) {
            if (!v1_parse_int64(&p, &c->claim_num)) { free(txt); return 0; }
            mask |= (1 << 2);
        } else if (strcmp(key, "claim_den") == 0) {
            if (!v1_parse_int64(&p, &c->claim_den)) { free(txt); return 0; }
            mask |= (1 << 3);
        } else if (strcmp(key, "N") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->N = (int)v; mask |= (1 << 4);
        } else if (strcmp(key, "S") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->S = (int)v; mask |= (1 << 5);
        } else if (strcmp(key, "H") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->H = (int)v; mask |= (1 << 6);
        } else if (strcmp(key, "XN") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->XN = (int)v; mask |= (1 << 7);
        } else if (strcmp(key, "MOVES") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->MOVES = (int)v; mask |= (1 << 8);
        } else if (strcmp(key, "d_proxy") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->d_proxy = (int)v; mask |= (1 << 9);
        } else if (strcmp(key, "inv_h") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->inv_h = (int)v; mask |= (1 << 10);
        } else if (strcmp(key, "n_nodes") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->n_nodes = (int)v; mask |= (1 << 11);
        } else if (strcmp(key, "enable_m1_backup") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->enable_m1_backup = (int)v; mask |= (1 << 12);
        } else if (strcmp(key, "enable_m3_circle") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->enable_m3_circle = (int)v; mask |= (1 << 13);
        } else if (strcmp(key, "enable_mlast_sort") == 0) {
            if (!v1_parse_int64(&p, &v)) { free(txt); return 0; }
            c->enable_mlast_sort = (int)v; mask |= (1 << 14);
        } else if (strcmp(key, "score_scale") == 0) {
            if (!v1_parse_int64(&p, &c->score_scale)) { free(txt); return 0; }
            mask |= (1 << 15);
        } else if (strcmp(key, "wf") == 0) {
            if (!v1_parse_int64(&p, &c->wf)) { free(txt); return 0; }
            mask |= (1 << 16);
        } else if (strcmp(key, "E_buckets") == 0) {
            int64_t *eb64 = NULL; int len = 0;
            if (!v1_parse_int_array(&p, &eb64, &len)) { free(txt); return 0; }
            c->NB = len;
            c->E_buckets = (int *)malloc((size_t)(len > 0 ? len : 1) * sizeof(int));
            for (int k = 0; k < len; k++) c->E_buckets[k] = (int)eb64[k];
            free(eb64);
            mask |= (1 << 17);
        } else if (strcmp(key, "U1") == 0) {
            if (!v1_parse_int_array(&p, &c->U1, &c->U1_len)) { free(txt); return 0; }
            mask |= (1 << 18);
        } else if (strcmp(key, "Um") == 0) {
            if (*p != '{') { free(txt); return 0; }
            p++;
            for (;;) {
                v1_skip_ws(&p);
                if (*p == '}') { p++; break; }
                char mkey[32];
                if (!v1_parse_string(&p, mkey, sizeof(mkey))) { free(txt); return 0; }
                int m = atoi(mkey);
                if (m < 2 || m >= 64 || um_tmp[m]) { free(txt); return 0; }
                v1_skip_ws(&p);
                if (*p != ':') { free(txt); return 0; }
                p++;
                if (!v1_parse_int_array(&p, &um_tmp[m], &um_len_tmp[m])) { free(txt); return 0; }
                v1_skip_ws(&p);
                if (*p == ',') { p++; continue; }
                if (*p == '}') { p++; break; }
                free(txt); return 0;
            }
            mask |= (1 << 19);
        } else {
            free(txt); return 0;
        }
        v1_skip_ws(&p);
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        free(txt); return 0;
    }
    v1_skip_ws(&p);
    if (*p != '\0') { free(txt); return 0; }
    free(txt);

    if (mask != ((1 << 20) - 1)) return 0;
    if (c->claim_num <= 0 || c->claim_den <= 0) return 0;
    if (c->N < 2 || c->N > 120 || c->S < 1 || c->H != c->S * c->N) return 0;
    if (c->XN < c->N || c->XN > 4 * c->N) return 0;
    if (c->MOVES < 2 || c->MOVES > 30) return 0;
    if (c->d_proxy < 0 || c->d_proxy >= c->N) return 0;
    if (c->inv_h < 1 || c->inv_h > 256 || c->n_nodes < 1 || c->n_nodes > 512) return 0;
    if ((c->enable_m1_backup & ~1) || (c->enable_m3_circle & ~1) || (c->enable_mlast_sort & ~1)) return 0;
    if (c->score_scale <= 0 || c->wf < 0) return 0;
    if (c->NB < 2 || c->E_buckets[0] != 0 || c->E_buckets[c->NB - 1] != c->N) return 0;
    for (int k = 1; k < c->NB; k++) if (c->E_buckets[k] <= c->E_buckets[k - 1]) return 0;
    if (c->U1_len != c->N * c->N) return 0;

    c->Um = (int64_t **)calloc((size_t)(c->MOVES + 1), sizeof(int64_t *));
    c->Um_len = (int *)calloc((size_t)(c->MOVES + 1), sizeof(int));
    for (int m = 2; m < c->MOVES; m++) {
        if (!um_tmp[m] || um_len_tmp[m] != c->XN * c->N) return 0;
        c->Um[m] = um_tmp[m];
        c->Um_len[m] = um_len_tmp[m];
    }
    return 1;
}

typedef struct { int64_t key; int cell; } V1KeyCell;

static int v1_cmp_keycell(const void *a, const void *b) {
    const V1KeyCell *x = (const V1KeyCell *)a;
    const V1KeyCell *y = (const V1KeyCell *)b;
    if (x->key != y->key) return (x->key < y->key) ? -1 : 1;
    return (x->cell < y->cell) ? -1 : (x->cell > y->cell ? 1 : 0);
}

static int v1_cmp_i64_desc(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;
    return (x > y) ? -1 : (x < y ? 1 : 0);
}

static int64_t v1_strip_area(int i, int j, const int64_t *env, int s, int N, int H, const int64_t *Lh) {
    if (s > 1 && i >= N) return 0;
    int64_t tot = 0;
    for (int l = 0; l < H; l++) {
        int64_t B = Lh[l + 1 + (i + 1) * s];
        if (!B) break;
        int64_t v = 128LL * (int64_t)s * (int64_t)j + B - env[l];
        if (v > 0) tot += (v < 2 * B) ? v : (2 * B);
    }
    return tot / 128;
}

static void v1_diff_probe_table(const int64_t *env, int64_t *F, int N, int S, int H, const int64_t *Lh) {
    int64_t sl[128], cs[128];
    const int64_t st = 128LL * (int64_t)S;
    for (int i = 0; i < N; i++) {
        memset(sl, 0, (size_t)(N + 1) * sizeof(int64_t));
        memset(cs, 0, (size_t)(N + 1) * sizeof(int64_t));
        for (int l = 0; l < H; l++) {
            int64_t B = Lh[l + 1 + (i + 1) * S];
            if (!B) break;
            int64_t e = env[l];
            int64_t j0 = (B - e > 0) ? 0 : ((e - B) / st + 1);
            int64_t j1 = (e + B + st - 1) / st;
            if (j0 > N) j0 = N;
            if (j1 > N) j1 = N;
            sl[j0] += 1;
            sl[j1] -= 1;
            cs[j0] += B - e;
            cs[j1] -= B - e;
            cs[j1] += 2 * B;
        }
        int64_t a = 0, c = 0;
        for (int j = 0; j < N; j++) {
            a += sl[j];
            c += cs[j];
            F[i * N + j] = (st * (int64_t)j * a + c) / 128;
        }
    }
}

typedef struct { int i, j, loc_idx; } V1Surv;

int main(int argc, char **argv) {
    const char *cert_path = "c109a_certificate.json";
    const char *dump_w_path = NULL;
    int num_threads = 0;
    int node_limit = 0;

    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--cert") == 0 && a + 1 < argc) cert_path = argv[++a];
        else if (strcmp(argv[a], "--dump-w") == 0 && a + 1 < argc) dump_w_path = argv[++a];
        else if (strcmp(argv[a], "--threads") == 0 && a + 1 < argc) num_threads = atoi(argv[++a]);
        else if (strcmp(argv[a], "--node-limit") == 0 && a + 1 < argc) node_limit = atoi(argv[++a]);
        else return 2;
    }
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    V1Cert C;
    if (!v1_load_cert(cert_path, &C)) {
        fprintf(stderr, "V1_FAIL: invalid certificate '%s'\n", cert_path);
        return 1;
    }

    const int N = C.N, S = C.S, H = C.H, XN = C.XN, MOVES = C.MOVES, NB = C.NB;
    const int64_t M = (int64_t)H * (int64_t)H;
    const int64_t N2 = (int64_t)N * (int64_t)N;
    const int R2N = 2 * N + 2;

    int *E_to_b = (int *)calloc((size_t)(N + 1), sizeof(int));
    for (int E = 0; E <= N; E++) {
        int bk = 0;
        for (int k = 0; k < NB; k++) if (C.E_buckets[k] <= E) bk = k;
        E_to_b[E] = bk;
    }

    int LEN = H + S * (XN + 2) + H + 8;
    int64_t *Lh = (int64_t *)calloc((size_t)LEN, sizeof(int64_t));
    int64_t *Uh = (int64_t *)calloc((size_t)LEN, sizeof(int64_t));
    for (int l = 0; l <= H; l++) {
        uint64_t v2 = (uint64_t)((int64_t)H * H - (int64_t)l * l) * 16384ULL;
        uint64_t r = v1_isqrt64(v2);
        if (r * r > v2 || (r + 1) * (r + 1) <= v2) { fprintf(stderr, "V1_FAIL: isqrt64\n"); return 1; }
        Lh[l] = (int64_t)r;
        Uh[l] = (int64_t)(r + (r * r < v2 ? 1ULL : 0ULL));
    }

    /* Move-1 fine list F1 */
    V1KeyCell *f1_items = (V1KeyCell *)malloc((size_t)(H * H) * sizeof(V1KeyCell));
    int F1_len = 0;
    for (int i = 0; i < H; i++) {
        for (int j = 0; j < H; j++) {
            if ((int64_t)(i + 1) * (i + 1) + (int64_t)(j + 1) * (j + 1) <= M) {
                int64_t f = v1_strip_area(i, j, Uh, 1, N, H, Lh);
                if (f < 0 || f > 2 * M) { fprintf(stderr, "V1_FAIL: f1 range\n"); return 1; }
                f1_items[F1_len].key = -C.wf * f + C.U1[(i / S) * N + (j / S)];
                f1_items[F1_len].cell = i * H + j;
                F1_len++;
            }
        }
    }
    qsort(f1_items, (size_t)F1_len, sizeof(V1KeyCell), v1_cmp_keycell);
    int *F1 = (int *)malloc((size_t)F1_len * sizeof(int));
    int64_t *f1_area = (int64_t *)malloc((size_t)F1_len * sizeof(int64_t));
    unsigned char *f1_seen = (unsigned char *)calloc((size_t)(H * H), 1);
    for (int k = 0; k < F1_len; k++) {
        int cell = f1_items[k].cell;
        if (f1_seen[cell]) { fprintf(stderr, "V1_FAIL: dup F1\n"); return 1; }
        f1_seen[cell] = 1;
        F1[k] = cell;
        f1_area[k] = v1_strip_area(cell / H, cell % H, Uh, 1, N, H, Lh);
    }
    free(f1_seen);
    free(f1_items);

    /* Coarse lists LST[m][c] and rank tables rk[m] */
    int ***LST = (int ***)calloc((size_t)(MOVES + 1), sizeof(int **));
    int **LST_len = (int **)calloc((size_t)(MOVES + 1), sizeof(int *));
    int16_t **rk = (int16_t **)calloc((size_t)(MOVES + 1), sizeof(int16_t *));
    for (int m = 2; m <= MOVES; m++) {
        int slim = (m == 2) ? N : XN;
        LST[m] = (int **)calloc((size_t)slim, sizeof(int *));
        LST_len[m] = (int *)calloc((size_t)slim, sizeof(int));
        rk[m] = (int16_t *)malloc((size_t)slim * (size_t)XN * (size_t)R2N * sizeof(int16_t));
        for (size_t z = 0; z < (size_t)slim * (size_t)XN * (size_t)R2N; z++) rk[m][z] = 32000;
    }

    int max_row_cells = 0;
    #pragma omp parallel for schedule(dynamic) reduction(max:max_row_cells)
    for (int c = 0; c < XN; c++) {
        int64_t *env = (int64_t *)malloc((size_t)H * sizeof(int64_t));
        int64_t *F0 = (int64_t *)malloc((size_t)(N * N) * sizeof(int64_t));
        for (int l = 0; l < H; l++) {
            int64_t a1 = Uh[l + S * c], a2 = Uh[l] - 128LL * (int64_t)S * (int64_t)C.d_proxy;
            env[l] = (a1 > a2) ? a1 : a2;
        }
        v1_diff_probe_table(env, F0, N, S, H, Lh);
        for (int i = 0; i < N; i += 7) {
            for (int j = 0; j < N; j += 11) {
                if (v1_strip_area(i, j, env, S, N, H, Lh) != F0[i * N + j]) {
                    fprintf(stderr, "V1_FAIL: diff_probe_table check\n");
                    exit(1);
                }
            }
        }
        V1KeyCell *items = (V1KeyCell *)malloc((size_t)(XN * N) * sizeof(V1KeyCell));
        for (int m = 2; m <= MOVES; m++) {
            if (m == 2 && c >= N) continue;
            int cnt = 0;
            for (int i = 0; i < XN; i++) {
                int dx = (c > i) ? (c - i) : (i - c);
                for (int j = 0; j < N; j++) {
                    if ((int64_t)(dx + 1) * (dx + 1) + (int64_t)(j + 1) * (j + 1) > N2) continue;
                    if (m == MOVES && C.enable_mlast_sort && i >= N) continue;
                    int64_t f = (i < N) ? F0[i * N + j] : 0;
                    items[cnt].key = (m < MOVES) ? (-C.wf * f + C.Um[m][i * N + j])
                                                 : (-(f * 1000000LL) + (int64_t)(i * N + j));
                    items[cnt].cell = i * N + j;
                    cnt++;
                }
            }
            qsort(items, (size_t)cnt, sizeof(V1KeyCell), v1_cmp_keycell);
            LST[m][c] = (int *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(int));
            LST_len[m][c] = cnt;
            if (cnt > max_row_cells) max_row_cells = cnt;
            size_t rbase = (size_t)c * (size_t)XN * (size_t)R2N;
            for (int k = 0; k < cnt; k++) {
                int cell = items[k].cell;
                LST[m][c][k] = cell;
                rk[m][rbase + (size_t)(cell / N) * (size_t)R2N + (size_t)(cell % N)] = (int16_t)k;
            }
        }
        free(items); free(F0); free(env);
    }

    if ((u128)F1_len * (u128)N2 > (u128)max_row_cells * (u128)M) {
        fprintf(stderr, "V1_FAIL: |F1|/M > rho\n");
        return 1;
    }

    int *off = (int *)malloc((size_t)XN * (size_t)XN * (size_t)N * sizeof(int));
    for (size_t z = 0; z < (size_t)XN * (size_t)XN * (size_t)N; z++) off[z] = -1;
    size_t NS = 0;
    for (int a = 0; a < XN; a++) {
        for (int c = 0; c < XN; c++) {
            int dx = (a > c) ? (a - c) : (c - a);
            for (int d = 0; d < N; d++) {
                if ((int64_t)(dx + 1) * (dx + 1) + (int64_t)(d + 1) * (d + 1) > N2) continue;
                off[((size_t)a * (size_t)XN + (size_t)c) * (size_t)N + (size_t)d] = (int)NS;
                NS += (size_t)(NB - E_to_b[d]);
            }
        }
    }

    /* High-precision 2^62 quadrature error bounds Q and tail */
    const u128 D_ALL = (u128)2 * (u128)N2 * (u128)V1_CONST_DEN;
    const u128 A_num = (u128)V1_PI_HI_NUM * (u128)N2
                     + (u128)4 * (u128)(MOVES + 1) * (u128)max_row_cells * (u128)V1_CONST_DEN
                     + (u128)8 * (u128)MOVES * (u128)N2 * (u128)V1_CONST_DEN;
    const uint64_t A_hi_1e9 = v1_div_u128_ceil(A_num * (u128)1000000000ULL, D_ALL);
    const u128 pi_lo_sq = (u128)V1_PI_LO_NUM * (u128)V1_PI_LO_NUM;
    const uint64_t pi2_lo_1e9 = (uint64_t)(pi_lo_sq / (u128)10000000000000000000ULL / (u128)1000000ULL);
    const u128 z1_P = (u128)pi2_lo_1e9 * (u128)C.inv_h * (u128)C.inv_h;
    const u128 z1_Q = (u128)A_hi_1e9;
    const int deg2 = 2 * MOVES;

    if (z1_P <= z1_Q * (u128)deg2) { fprintf(stderr, "V1_FAIL: z1_lo <= 2*MOVES\n"); return 1; }
    {
        uint64_t rlo, rhi;
        v1_exp_neg62(z1_P * 3, z1_Q * (u128)deg2, &rlo, &rhi);
        u128 b4 = (u128)rhi * 4;
        if (b4 >= (u128)V1_QONE) { fprintf(stderr, "V1_FAIL: ratio base >= 1\n"); return 1; }
        uint64_t pw = V1_QONE;
        for (int k = 0; k < deg2; k++) pw = v1_mul62_hi(pw, (uint64_t)b4);
        if (pw >= (V1_QONE >> 1)) { fprintf(stderr, "V1_FAIL: ratio >= 1/2\n"); return 1; }
    }
    uint64_t Q_hi62 = 0;
    {
        uint64_t elo, ehi;
        v1_exp_neg62(z1_P, z1_Q * (u128)deg2, &elo, &ehi);
        u128 poly_1e6 = ((z1_Q + 2 * z1_P) * (u128)1000000ULL + z1_Q - 1) / z1_Q;
        u128 base_hi = ((u128)ehi * poly_1e6 + 999999ULL) / 1000000ULL;
        if (base_hi >= (u128)V1_QONE) { fprintf(stderr, "V1_FAIL: Q base >= 1\n"); return 1; }
        uint64_t pw = V1_QONE;
        for (int k = 0; k < deg2; k++) pw = v1_mul62_hi(pw, (uint64_t)base_hi);
        u128 sq2_q = ((u128)pw * (u128)2 * (u128)V1_SQRT2_HI_NUM + (u128)(V1_CONST_DEN - 1)) / (u128)V1_CONST_DEN;
        if (sq2_q >= (u128)V1_QONE) { fprintf(stderr, "V1_FAIL: sqrt2*Q >= 1\n"); return 1; }
        Q_hi62 = (uint64_t)sq2_q;
    }
    uint64_t tail_hi62 = 0;
    {
        uint64_t np1 = (uint64_t)(C.n_nodes + 1);
        u128 ih2 = (u128)C.inv_h * (u128)C.inv_h;
        uint64_t e0_lo, e0_hi, r_lo, r_hi;
        v1_exp_neg62((u128)V1_PI_LO_NUM * (u128)np1 * (u128)np1, (u128)2 * ih2 * (u128)V1_CONST_DEN, &e0_lo, &e0_hi);
        v1_exp_neg62((u128)V1_PI_LO_NUM * (u128)np1, ih2 * (u128)V1_CONST_DEN, &r_lo, &r_hi);
        if (r_hi >= V1_QONE) { fprintf(stderr, "V1_FAIL: tail ratio >= 1\n"); return 1; }
        u128 t_num = (u128)e0_hi * (u128)V1_QONE;
        u128 t_den = (u128)C.inv_h * (u128)(V1_QONE - r_hi);
        u128 t_hi = (t_num + t_den - 1) / t_den;
        if (t_hi >= (u128)V1_QONE) { fprintf(stderr, "V1_FAIL: tail >= 1\n"); return 1; }
        tail_hi62 = (uint64_t)t_hi;
    }

    /* Evaluate W_hi[q] in 2^31 fixed-point with exact 64-bit forward row accumulation!
     * Batch size 16 -> 4-wide AVX2 vpmuludq SIMD with zero __uint128_t in inner loop!
     */
    const int TOTAL_NT = (node_limit > 0 && node_limit < C.n_nodes) ? node_limit : C.n_nodes;
    const int BATCH = 16;
    const size_t NQF = (size_t)(2 * M + 2);
    const size_t NQ1P = (size_t)(max_row_cells + 4);
    uint32_t *W_hi31 = (uint32_t *)calloc((size_t)TOTAL_NT, sizeof(uint32_t));

    int *cd_cnt = (int *)calloc((size_t)(N * N), sizeof(int));
    int *cd_off = (int *)calloc((size_t)(N * N + 1), sizeof(int));
    for (int k = 0; k < F1_len; k++) cd_cnt[(F1[k] / H / S) * N + (F1[k] % H / S)]++;
    for (int cd = 0; cd < N * N; cd++) cd_off[cd + 1] = cd_off[cd] + cd_cnt[cd];
    int *cd_ks = (int *)malloc((size_t)F1_len * sizeof(int));
    int *cd_pos = (int *)calloc((size_t)(N * N), sizeof(int));
    for (int k = 0; k < F1_len; k++) {
        int cd = (F1[k] / H / S) * N + (F1[k] % H / S);
        cd_ks[cd_off[cd] + cd_pos[cd]++] = k;
    }
    free(cd_pos); free(cd_cnt);

    for (int q0 = 0; q0 < TOTAL_NT; q0 += BATCH) {
        int BNT = TOTAL_NT - q0;
        if (BNT > BATCH) BNT = BATCH;

        uint32_t *q1_hi31 = (uint32_t *)malloc((size_t)BNT * sizeof(uint32_t));
        uint32_t *c1_hi31 = (uint32_t *)malloc((size_t)BNT * sizeof(uint32_t));
        uint32_t *qf_hi31 = (uint32_t *)malloc((size_t)BNT * sizeof(uint32_t));
        uint32_t *cf_hi31 = (uint32_t *)malloc((size_t)BNT * sizeof(uint32_t));
        uint64_t *q1_hi62 = (uint64_t *)malloc((size_t)BNT * sizeof(uint64_t));
        uint64_t *c1_hi62 = (uint64_t *)malloc((size_t)BNT * sizeof(uint64_t));
        uint64_t *qf_hi62 = (uint64_t *)malloc((size_t)BNT * sizeof(uint64_t));
        uint64_t *cf_hi62 = (uint64_t *)malloc((size_t)BNT * sizeof(uint64_t));

        for (int q = 0; q < BNT; q++) {
            uint64_t idx = (uint64_t)(q0 + q + 1);
            u128 t_num = (u128)idx * (u128)idx;
            u128 t_den = (u128)C.inv_h * (u128)C.inv_h;
            uint64_t lo, hi;
            v1_exp_neg62(t_num, t_den * (u128)N2, &lo, &hi);
            q1_hi62[q] = hi;
            c1_hi62[q] = V1_QONE - lo;
            q1_hi31[q] = (uint32_t)((hi + V1_MASK) >> V1_SHIFT);
            c1_hi31[q] = (uint32_t)((c1_hi62[q] + V1_MASK) >> V1_SHIFT);
            v1_exp_neg62(t_num, t_den * (u128)M, &lo, &hi);
            qf_hi62[q] = hi;
            cf_hi62[q] = V1_QONE - lo;
            qf_hi31[q] = (uint32_t)((hi + V1_MASK) >> V1_SHIFT);
            cf_hi31[q] = (uint32_t)((cf_hi62[q] + V1_MASK) >> V1_SHIFT);
        }

        /* Build tight 2^31 power tables FROM exact 2^62 powers (avoids 31-bit drift over K=3000!) */
        uint32_t *Q1P   = (uint32_t *)malloc(NQ1P * (size_t)BNT * sizeof(uint32_t));
        uint32_t *Qf_c1 = (uint32_t *)malloc(NQF * (size_t)BNT * sizeof(uint32_t));
        uint64_t *Qf_cf62 = (uint64_t *)malloc(NQF * (size_t)BNT * sizeof(uint64_t));
        uint64_t *QFP62   = (uint64_t *)malloc((size_t)(F1_len + 2) * (size_t)BNT * sizeof(uint64_t));
        #pragma omp parallel for
        for (int q = 0; q < BNT; q++) {
            uint64_t x = V1_QONE;
            for (size_t k = 0; k < NQ1P; k++) {
                Q1P[k * (size_t)BNT + (size_t)q] = (uint32_t)((x + V1_MASK) >> V1_SHIFT);
                x = v1_mul62_hi(x, q1_hi62[q]);
            }
            x = V1_QONE;
            for (size_t f = 0; f < NQF; f++) {
                uint64_t xc1 = v1_mul62_hi(c1_hi62[q], x);
                uint64_t xcf = v1_mul62_hi(cf_hi62[q], x);
                Qf_c1[f * (size_t)BNT + (size_t)q] = (uint32_t)((xc1 + V1_MASK) >> V1_SHIFT);
                Qf_cf62[f * (size_t)BNT + (size_t)q] = xcf;
                x = v1_mul62_hi(x, qf_hi62[q]);
            }
            x = V1_QONE;
            for (size_t k = 0; k <= (size_t)F1_len; k++) {
                QFP62[k * (size_t)BNT + (size_t)q] = x;
                x = v1_mul62_hi(x, qf_hi62[q]);
            }
        }

        uint32_t *Vn = (uint32_t *)malloc(NS * (size_t)BNT * sizeof(uint32_t));
        uint32_t *Vc = (uint32_t *)malloc(NS * (size_t)BNT * sizeof(uint32_t));
        for (size_t z = 0; z < NS * (size_t)BNT; z++) Vn[z] = (uint32_t)V1_ONE;

        for (int m = MOVES; m >= 3; m--) {
            for (size_t z = 0; z < NS * (size_t)BNT; z++) Vc[z] = (uint32_t)V1_ONE;

            /* Thread-local workspace allocated ONCE per OpenMP thread (zero heap lock contention!) */
            #pragma omp parallel
            {
                int maxL = max_row_cells + 4;
                int *Li = (int *)malloc((size_t)maxL * sizeof(int));
                int *Lj = (int *)malloc((size_t)maxL * sizeof(int));
                uint32_t *V_loc = (uint32_t *)malloc((size_t)maxL * (size_t)BNT * sizeof(uint32_t));
                int64_t *env = (int64_t *)malloc((size_t)H * sizeof(int64_t));
                int cache_sz = (N + 1) * (N + 1);
                int *cache_ver = (int *)malloc((size_t)cache_sz * sizeof(int));
                for (int z = 0; z < cache_sz; z++) cache_ver[z] = -1;
                int64_t **cache_F = (int64_t **)calloc((size_t)cache_sz, sizeof(int64_t *));
                V1Surv *surv = (V1Surv *)malloc((size_t)maxL * sizeof(V1Surv));
                int64_t *fs = (int64_t *)malloc((size_t)maxL * sizeof(int64_t));
                int cur_ver = 0;
                uint64_t acc[16];

                #pragma omp for schedule(dynamic, 4)
                for (int cd = 0; cd < XN * N; cd++) {
                    cur_ver++;
                    int c = cd / N, d = cd % N;
                    const int *L = LST[m][c];
                    const int Lsz = LST_len[m][c];
                    for (int idx = 0; idx < Lsz; idx++) { Li[idx] = L[idx] / N; Lj[idx] = L[idx] % N; }

                    if (m < MOVES) {
                        for (int idx = 0; idx < Lsz; idx++) {
                            int i = Li[idx], j = Lj[idx];
                            int esum = (d + j < N) ? (d + j) : N;
                            int bk = E_to_b[esum] - E_to_b[j];
                            int o = off[((size_t)c * (size_t)XN + (size_t)i) * (size_t)N + (size_t)j];
                            const uint32_t *src = &Vn[((size_t)o + (size_t)bk) * (size_t)BNT];
                            uint32_t *dst = &V_loc[(size_t)idx * (size_t)BNT];
                            if (i >= N) {
                                for (int q = 0; q < BNT; q++) dst[q] = v1_mul31_hi(c1_hi31[q], src[q]);
                            } else {
                                memcpy(dst, src, (size_t)BNT * sizeof(uint32_t));
                            }
                        }
                    }

                    int a_lo = (c - N > 0) ? (c - N) : 0;
                    int a_hi = (c + N < XN - 1) ? (c + N) : (XN - 1);
                    if (m == 3 && a_hi > N - 1) a_hi = N - 1;

                    for (int a = a_lo; a <= a_hi; a++) {
                        int dx = (a > c) ? (a - c) : (c - a);
                        if ((int64_t)(dx + 1) * (dx + 1) + (int64_t)(d + 1) * (d + 1) > N2) continue;
                        int a_eff = (a >= c || a >= N || (int64_t)a * a + (int64_t)d * d >= N2) ? N : a;
                        const int16_t *Rp = &rk[m - 1][(size_t)a * (size_t)XN * (size_t)R2N];
                        int16_t rc = Rp[(size_t)c * (size_t)R2N + (size_t)d];
                        if (rc == 32000) continue;

                        int ssz = 0;
                        for (int idx = 0; idx < Lsz; idx++) {
                            int i = Li[idx], j = Lj[idx];
                            if (Rp[(size_t)i * (size_t)R2N + (size_t)(d + j)] <= rc ||
                                Rp[(size_t)i * (size_t)R2N + (size_t)(d + j + 1)] <= rc) continue;
                            surv[ssz].i = i; surv[ssz].j = j; surv[ssz].loc_idx = idx; ssz++;
                        }

                        int base_out = off[((size_t)a * (size_t)XN + (size_t)c) * (size_t)N + (size_t)d];
                        int bk0 = E_to_b[d];
                        for (int bk = bk0; bk < NB; bk++) {
                            int E = C.E_buckets[bk];
                            if ((m >= 4 || !C.enable_m3_circle) && E == 0) continue;
                            int E_eff = (E >= N || c == 0) ? N : E;
                            int ckey = a_eff * (N + 1) + E_eff;
                            if (cache_ver[ckey] != cur_ver) {
                                cache_ver[ckey] = cur_ver;
                                if (!cache_F[ckey]) cache_F[ckey] = (int64_t *)malloc((size_t)(N * N) * sizeof(int64_t));
                                for (int l = 0; l < H; l++) {
                                    int64_t e = Uh[l + S * c];
                                    if (a_eff < N) {
                                        int64_t e2 = Uh[l + S * a_eff] - 128LL * (int64_t)S * (int64_t)d;
                                        if (e2 > e) e = e2;
                                    }
                                    if (E_eff < N) {
                                        int64_t e3 = Uh[l] - 128LL * (int64_t)S * (int64_t)E_eff;
                                        if (e3 > e) e = e3;
                                    }
                                    env[l] = e;
                                }
                                v1_diff_probe_table(env, cache_F[ckey], N, S, H, Lh);
                            }
                            const int64_t *F = cache_F[ckey];

                            for (int q = 0; q < BNT; q++) acc[q] = 0;
                            int k = 0;

                            if (m == MOVES && C.enable_mlast_sort) {
                                int min_j = N - E, fsz = 0;
                                for (int p = 0; p < ssz; p++) {
                                    if (surv[p].j < min_j) continue;
                                    if (surv[p].i < N) fs[fsz++] = F[surv[p].i * N + surv[p].j];
                                }
                                qsort(fs, (size_t)fsz, sizeof(int64_t), v1_cmp_i64_desc);
                                for (int p = 0; p < fsz; p++) {
                                    const uint32_t * restrict pk = &Q1P[(size_t)k * (size_t)BNT];
                                    const uint32_t * restrict pf = &Qf_c1[(size_t)fs[p] * (size_t)BNT];
                                    for (int q = 0; q < BNT; q++) acc[q] += (uint64_t)pk[q] * (uint64_t)pf[q];
                                    k++;
                                }
                            } else if (m == 3 && C.enable_m3_circle) {
                                for (int p = 0; p < ssz; p++) {
                                    int i = surv[p].i, j = surv[p].j;
                                    if ((int64_t)i * i + (int64_t)(E + j) * (E + j) < N2) continue;
                                    const uint32_t * restrict pk = &Q1P[(size_t)k * (size_t)BNT];
                                    const uint32_t * restrict vv = &V_loc[(size_t)surv[p].loc_idx * (size_t)BNT];
                                    if (i >= N) {
                                        for (int q = 0; q < BNT; q++) acc[q] += (uint64_t)pk[q] * (uint64_t)vv[q];
                                    } else {
                                        const uint32_t * restrict pf = &Qf_c1[(size_t)F[i * N + j] * (size_t)BNT];
                                        for (int q = 0; q < BNT; q++) {
                                            uint64_t pv = (((uint64_t)pf[q] * (uint64_t)vv[q]) + V1_MASK) >> V1_SHIFT;
                                            acc[q] += (uint64_t)pk[q] * pv;
                                        }
                                    }
                                    k++;
                                }
                            } else {
                                int min_j = N - E;
                                for (int p = 0; p < ssz; p++) {
                                    int i = surv[p].i, j = surv[p].j;
                                    if (j < min_j) continue;
                                    const uint32_t * restrict pk = &Q1P[(size_t)k * (size_t)BNT];
                                    if (m == MOVES) {
                                        int64_t fv = (i < N) ? F[i * N + j] : 0;
                                        const uint32_t * restrict pf = &Qf_c1[(size_t)fv * (size_t)BNT];
                                        for (int q = 0; q < BNT; q++) acc[q] += (uint64_t)pk[q] * (uint64_t)pf[q];
                                    } else {
                                        const uint32_t * restrict vv = &V_loc[(size_t)surv[p].loc_idx * (size_t)BNT];
                                        if (i >= N) {
                                            for (int q = 0; q < BNT; q++) acc[q] += (uint64_t)pk[q] * (uint64_t)vv[q];
                                        } else {
                                            const uint32_t * restrict pf = &Qf_c1[(size_t)F[i * N + j] * (size_t)BNT];
                                            for (int q = 0; q < BNT; q++) {
                                                uint64_t pv = (((uint64_t)pf[q] * (uint64_t)vv[q]) + V1_MASK) >> V1_SHIFT;
                                                acc[q] += (uint64_t)pk[q] * pv;
                                            }
                                        }
                                    }
                                    k++;
                                }
                            }

                            uint32_t * restrict out = &Vc[((size_t)base_out + (size_t)(bk - bk0)) * (size_t)BNT];
                            const uint32_t * restrict e0 = &Q1P[(size_t)k * (size_t)BNT];
                            for (int q = 0; q < BNT; q++) {
                                uint64_t s_hi = (acc[q] + V1_MASK) >> V1_SHIFT;
                                uint64_t tot = (uint64_t)e0[q] + s_hi;
                                out[q] = (tot > V1_ONE) ? (uint32_t)V1_ONE : (uint32_t)tot;
                            }
                        }
                    }
                }
                for (int z = 0; z < cache_sz; z++) free(cache_F[z]);
                free(cache_F); free(cache_ver); free(env);
                free(Li); free(Lj); free(V_loc); free(surv); free(fs);
            }
            uint32_t *tmp = Vn; Vn = Vc; Vc = tmp;
        }

        /* Move 2 */
        uint32_t *V2_acc  = (uint32_t *)calloc((size_t)(N * N) * (size_t)BNT, sizeof(uint32_t));
        uint32_t *V2_dead = (uint32_t *)malloc((size_t)(N * N) * (size_t)BNT * sizeof(uint32_t));
        for (size_t z = 0; z < (size_t)(N * N) * (size_t)BNT; z++) V2_dead[z] = (uint32_t)V1_ONE;

        #pragma omp parallel for schedule(dynamic)
        for (int cd = 0; cd < N * N; cd++) {
            int c = cd / N, d = cd % N;
            if ((int64_t)c * c + (int64_t)d * d >= N2) continue;
            int64_t *env = (int64_t *)malloc((size_t)H * sizeof(int64_t));
            int64_t *F = (int64_t *)malloc((size_t)(N * N) * sizeof(int64_t));
            for (int l = 0; l < H; l++) {
                int64_t a1 = Uh[l + S * c], a2 = Uh[l] - 128LL * (int64_t)S * (int64_t)d;
                env[l] = (a1 > a2) ? a1 : a2;
            }
            v1_diff_probe_table(env, F, N, S, H, Lh);

            uint64_t acc[16];
            for (int q = 0; q < BNT; q++) acc[q] = 0;
            int k = 0;
            const int *L = LST[2][c];
            int Lsz = LST_len[2][c];
            for (int p = 0; p < Lsz; p++) {
                int cell = L[p], i = cell / N, j = cell % N;
                if ((int64_t)i * i + (int64_t)(d + j) * (d + j) < N2) continue;
                int64_t fv = (i < N) ? F[i * N + j] : 0;
                const uint32_t *pk = &Q1P[(size_t)k * (size_t)BNT];
                const uint32_t *pf = &Qf_c1[(size_t)fv * (size_t)BNT];
                int esum = (d + j < N) ? (d + j) : N;
                int bk = E_to_b[esum] - E_to_b[j];
                int o = off[((size_t)c * (size_t)XN + (size_t)i) * (size_t)N + (size_t)j];
                const uint32_t *vv = &Vn[((size_t)o + (size_t)bk) * (size_t)BNT];
                for (int q = 0; q < BNT; q++) {
                    uint64_t pv = (((uint64_t)pf[q] * (uint64_t)vv[q]) + V1_MASK) >> V1_SHIFT;
                    acc[q] += (uint64_t)pk[q] * pv;
                }
                k++;
            }
            for (int q = 0; q < BNT; q++) {
                uint64_t s_hi = (acc[q] + V1_MASK) >> V1_SHIFT;
                V2_acc[(size_t)cd * (size_t)BNT + (size_t)q] = (s_hi > V1_ONE) ? (uint32_t)V1_ONE : (uint32_t)s_hi;
                V2_dead[(size_t)cd * (size_t)BNT + (size_t)q] = Q1P[(size_t)k * (size_t)BNT + (size_t)q];
            }
            free(F); free(env);
        }

        /* Optional Move-1 Dead-End Backup Seed p1' (evaluated in exact 2^62 to keep zero drift!) */
        uint32_t *W_bak = NULL;
        if (C.enable_m1_backup) {
            W_bak = (uint32_t *)malloc((size_t)F1_len * (size_t)BNT * sizeof(uint32_t));
            for (size_t z = 0; z < (size_t)F1_len * (size_t)BNT; z++) W_bak[z] = (uint32_t)V1_ONE;

            #pragma omp parallel for schedule(dynamic)
            for (int cd = 0; cd < N * N; cd++) {
                int lo_p = cd_off[cd], hi_p = cd_off[cd + 1];
                if (lo_p == hi_p) continue;
                int c = cd / N, d = cd % N;
                int64_t *env_bak = (int64_t *)malloc((size_t)H * sizeof(int64_t));
                for (int l = 0; l < H; l++) {
                    int64_t e1 = (Uh[l + S * c] > 0) ? (Uh[l + S * c] + 128LL * (int64_t)S * (int64_t)(d + 1)) : 0;
                    env_bak[l] = (Uh[l] > e1) ? Uh[l] : e1;
                }
                int min_k = cd_ks[lo_p], ptr = hi_p;
                uint64_t B[16];
                for (int q = 0; q < BNT; q++) B[q] = V1_QONE;
                for (int k = F1_len; k-- > min_k;) {
                    if (ptr > lo_p && cd_ks[ptr - 1] == k) {
                        for (int q = 0; q < BNT; q++) {
                            W_bak[(size_t)k * (size_t)BNT + (size_t)q] = (uint32_t)((B[q] + V1_MASK) >> V1_SHIFT);
                        }
                        ptr--;
                    }
                    int64_t fbak = v1_strip_area(F1[k] / H, F1[k] % H, env_bak, 1, N, H, Lh);
                    const uint64_t *pfb = &Qf_cf62[(size_t)fbak * (size_t)BNT];
                    for (int q = 0; q < BNT; q++) {
                        uint64_t s = v1_mul62_hi(qf_hi62[q], B[q]) + pfb[q];
                        B[q] = (s > V1_QONE) ? V1_QONE : s;
                    }
                }
                free(env_bak);
            }
        }

        /* Move 1 forward exact 128-bit sum at 2^62 (eliminates 65k-cell 31-bit drift!) */
        #pragma omp parallel for
        for (int q = 0; q < BNT; q++) {
            u128 acc = 0;
            for (int k = 0; k < F1_len; k++) {
                int cd = (F1[k] / H / S) * N + (F1[k] % H / S);
                uint32_t vd = V2_dead[(size_t)cd * (size_t)BNT + (size_t)q];
                if (C.enable_m1_backup) vd = v1_mul31_hi(vd, W_bak[(size_t)k * (size_t)BNT + (size_t)q]);
                uint32_t v2_tot = v1_add31_cap(vd, V2_acc[(size_t)cd * (size_t)BNT + (size_t)q]);
                uint64_t v2_62 = (uint64_t)v2_tot << V1_SHIFT;
                uint64_t pf = Qf_cf62[(size_t)f1_area[k] * (size_t)BNT + (size_t)q];
                uint64_t pv = v1_mul62_hi(pf, v2_62);
                acc += (u128)QFP62[(size_t)k * (size_t)BNT + (size_t)q] * (u128)pv;
            }
            uint64_t s_hi = (uint64_t)((acc + (u128)V1_QMASK) >> V1_QSHIFT);
            uint64_t tot = QFP62[(size_t)F1_len * (size_t)BNT + (size_t)q] + s_hi;
            if (tot > V1_QONE) tot = V1_QONE;
            W_hi31[q0 + q] = (uint32_t)((tot + V1_MASK) >> V1_SHIFT);
        }

        free(W_bak); free(V2_acc); free(V2_dead);
        free(Vn); free(Vc);
        free(Q1P); free(Qf_c1); free(Qf_cf62); free(QFP62);
        free(q1_hi31); free(c1_hi31); free(qf_hi31); free(cf_hi31);
        free(q1_hi62); free(c1_hi62); free(qf_hi62); free(cf_hi62);
    }

    if (dump_w_path) {
        FILE *dw = fopen(dump_w_path, "wb");
        if (dw) {
            fprintf(dw, "node,W_hi_2p31\n");
            for (int q = 0; q < TOTAL_NT; q++) fprintf(dw, "%d,%" PRIu32 "\n", q + 1, W_hi31[q]);
            fclose(dw);
        }
    }

    if (TOTAL_NT < C.n_nodes) {
        printf("V1_SUBSET_DONE nodes=%d/%d W[1]=%" PRIu32 " W[%d]=%" PRIu32 "\n",
               TOTAL_NT, C.n_nodes, W_hi31[0], TOTAL_NT, W_hi31[TOTAL_NT - 1]);
        return 0;
    }

    /* Final certified quadrature assembly in exact 2^62 arithmetic */
    u128 sum_F = (u128)(V1_QONE >> 1);
    for (int q = 0; q < C.n_nodes; q++) {
        uint64_t idx = (uint64_t)(q + 1);
        uint64_t elo, ehi;
        v1_exp_neg62((u128)V1_PI_LO_NUM * (u128)idx * (u128)idx,
                     (u128)2 * (u128)C.inv_h * (u128)C.inv_h * (u128)V1_CONST_DEN,
                     &elo, &ehi);
        uint64_t w62 = (uint64_t)W_hi31[q] << V1_SHIFT; /* exact lift 2^31 -> 2^62 */
        uint64_t w2  = v1_mul62_hi(w62, w62);
        sum_F += (u128)v1_mul62_hi(ehi, w2);
    }
    uint64_t T_hi62 = v1_div_u128_ceil(sum_F, (u128)C.inv_h);
    uint64_t C_hi62 = T_hi62 + Q_hi62 + tail_hi62;

    char sT[64], sQ[64], sTail[64], sC[64];
    v1_fmt62_up(T_hi62, sT, sizeof(sT));
    v1_fmt62_up(Q_hi62, sQ, sizeof(sQ));
    v1_fmt62_up(tail_hi62, sTail, sizeof(sTail));
    v1_fmt62_up(C_hi62, sC, sizeof(sC));

    printf("V1_SUMMARY N=%d S=%d XN=%d MOVES=%d NB=%d nodes=%d inv_h=%d max_row=%d\n",
           N, S, XN, MOVES, NB, C.n_nodes, C.inv_h, max_row_cells);
    printf("V1_BOUNDS T_hi=%s sqrt2_Q_hi=%s tail_hi=%s C_hi=%s (raw62=%" PRIu64 ")\n",
           sT, sQ, sTail, sC, C_hi62);

    u128 lhs = (u128)C_hi62 * (u128)C.claim_den;
    u128 rhs = (u128)C.claim_num * (u128)V1_QONE;
    if (lhs <= rhs) {
        printf("V1_PASS: C_109a <= %" PRId64 "/%" PRId64 " CERTIFIED (C_hi <= %s)\n",
               C.claim_num, C.claim_den, sC);
        return 0;
    } else {
        fprintf(stderr, "V1_FAIL: C_hi (%s) EXCEEDS claim %" PRId64 "/%" PRId64 "\n",
                sC, C.claim_num, C.claim_den);
        return 1;
    }
}
