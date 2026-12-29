/*
 * verify_c109a_v2.cpp
 *
 * Independent Verifier V2 (Pure C++20, Zero-Float 30-Bit Fixed-Point with
 * Backward 32-Cell Blocked-Horner 64-Bit Accumulation) for the Planar
 * Euclidean Minimum Spanning Tree Constant Upper Bound (C_109a).
 *
 * Algorithmically orthogonal to V1:
 *  - 30-bit binary fixed-point values (2^30) vs V1's 31-bit (2^31)
 *  - Backward 32-cell Blocked-Horner accumulation (q1^L * acc + block_sum_u64)
 *    vs V1's full forward prefix-power accumulation
 *  - Binary-search integer square root (bs_root64) vs V1's bit-by-bit sqrt
 *  - Direct active-strip chord accumulation (NO difference arrays) vs V1's diff table
 *  - Decimal 10^18 internal-scale halving exp(-x) (y <= 1/8) + 18-digit pi/sqrt(2)
 *    vs V1's binary 2^63 exp(-x) (y <= 1/4) + 17-digit pi/sqrt(2)
 *  - c-outer OpenMP loop and batch size 13 vs V1's flat (c,d) loop and batch size 16
 *  - Zero floating-point types, zero <cmath>/<math.h>, zero shared non-main functions with V1.
 *
 * Build:
 *   g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror verify_c109a_v2.cpp -o verify_c109a_v2
 */

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace c109a_v2 {

using u128 = unsigned __int128;

static constexpr int      FIX_BITS = 30;
static constexpr uint64_t FIX_ONE  = 1ULL << FIX_BITS;       /* 2^30 = 1073741824 */
static constexpr uint64_t FIX_MASK = FIX_ONE - 1ULL;

/* High-precision 54-bit scale for exp(-x), power-table generation, Q, tail, final sum */
static constexpr int      HI_BITS  = 54;
static constexpr uint64_t HI_ONE   = 1ULL << HI_BITS;
static constexpr uint64_t HI_MASK  = HI_ONE - 1ULL;
static constexpr int      DOWN_SH  = HI_BITS - FIX_BITS;     /* 24 */
static constexpr uint64_t DOWN_MSK = (1ULL << DOWN_SH) - 1ULL;

static constexpr int BLK_SZ = 32; /* Blocked-Horner reverse chunk size */

/* Independent 18-digit rational constants (den = 10^18):
 *   3141592653589793238 / 10^18 < pi < 3141592653589793239 / 10^18
 *   sqrt(2) < 1414213562373095049 / 10^18
 */
static constexpr uint64_t PI18_LO    = 3141592653589793238ULL;
static constexpr uint64_t PI18_HI    = 3141592653589793239ULL;
static constexpr uint64_t SQRT2_18HI = 1414213562373095049ULL;
static constexpr uint64_t DEC18      = 1000000000000000000ULL;

static uint64_t bs_root64(uint64_t x) {
    if (x == 0) return 0;
    uint64_t lo = 1, hi = 4294967295ULL;
    if (x < hi) hi = x;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo + 1) >> 1);
        if (mid <= x / mid) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

static inline uint32_t fix30_mul_up(uint32_t a, uint32_t b) {
    uint64_t r = ((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) + FIX_MASK) >> FIX_BITS;
    return (r > FIX_ONE) ? static_cast<uint32_t>(FIX_ONE) : static_cast<uint32_t>(r);
}

static inline uint32_t fix30_add_cap(uint32_t a, uint32_t b) {
    uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
    return (s > FIX_ONE) ? static_cast<uint32_t>(FIX_ONE) : static_cast<uint32_t>(s);
}

static inline uint64_t hi54_mul_up(uint64_t a, uint64_t b) {
    return static_cast<uint64_t>(((static_cast<u128>(a) * static_cast<u128>(b)) + HI_MASK) >> HI_BITS);
}

static inline uint32_t hi54_to_fix30_up(uint64_t v54) {
    uint64_t r = (v54 + DOWN_MSK) >> DOWN_SH;
    return (r > FIX_ONE) ? static_cast<uint32_t>(FIX_ONE) : static_cast<uint32_t>(r);
}

static inline uint64_t hi_ceil_div128(u128 num, u128 den) {
    return static_cast<uint64_t>((num + den - 1) / den);
}

/* Certified [lo54, hi54] for exp(-P / Q) using decimal 10^18 internal scale
 * and argument reduction to y <= 1/8 (18-term alternating Taylor).
 */
static void dec_exp_bracket54(u128 P, u128 Q, uint64_t &lo54, uint64_t &hi54) {
    if (P == 0) { lo54 = HI_ONE; hi54 = HI_ONE; return; }
    int shifts = 0;
    u128 Qs = Q;
    while (P * 8 > Qs) {
        if (shifts >= 11) { lo54 = 0; hi54 = 1; return; }
        Qs <<= 1;
        shifts++;
    }
    u128 rem = P, y_lo18 = 0;
    for (int d = 0; d < 18; d++) {
        rem *= 10;
        u128 qd = rem / Qs;
        rem %= Qs;
        y_lo18 = y_lo18 * 10 + qd;
    }
    u128 y_hi18 = y_lo18 + (rem != 0 ? 1 : 0);

    u128 t_lo = DEC18, t_hi = DEC18, s_lo = DEC18, s_hi = DEC18;
    for (uint64_t k = 1; k <= 17; k++) {
        u128 dk = static_cast<u128>(DEC18) * static_cast<u128>(k);
        t_lo = (t_lo * y_lo18) / dk;
        t_hi = (t_hi * y_hi18 + dk - 1) / dk;
        if (k & 1ULL) {
            s_lo = (s_lo > t_hi) ? (s_lo - t_hi) : 0;
            if (k <= 15) s_hi = (s_hi > t_lo) ? (s_hi - t_lo) : 0;
        } else {
            s_lo += t_lo;
            s_hi += t_hi;
        }
    }
    if (s_hi > DEC18) s_hi = DEC18;
    for (int i = 0; i < shifts; i++) {
        s_lo = (s_lo * s_lo) / DEC18;
        s_hi = (s_hi * s_hi + (DEC18 - 1)) / DEC18;
        if (s_hi > DEC18) s_hi = DEC18;
    }
    lo54 = static_cast<uint64_t>((s_lo * static_cast<u128>(HI_ONE)) / DEC18);
    hi54 = static_cast<uint64_t>((s_hi * static_cast<u128>(HI_ONE) + (DEC18 - 1)) / DEC18);
    if (hi54 > HI_ONE) hi54 = HI_ONE;
}

static std::string fmt54_12_up(uint64_t v54) {
    u128 scaled = (static_cast<u128>(v54) * 1000000000000ULL + HI_MASK) >> HI_BITS;
    uint64_t v12 = static_cast<uint64_t>(scaled);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%" PRIu64 ".%012" PRIu64,
                  v12 / 1000000000000ULL, v12 % 1000000000000ULL);
    return std::string(buf);
}

struct CertDoc {
    int64_t claim_num = 0, claim_den = 0;
    int N = 0, S = 0, H = 0, XN = 0, MOVES = 0, d_proxy = 0;
    int inv_h = 0, n_nodes = 0;
    int enable_m1_backup = 0, enable_m3_circle = 0, enable_mlast_sort = 0;
    int64_t score_scale = 0, wf = 0;
    std::vector<int> E_buckets;
    std::vector<int64_t> U1;
    std::vector<std::vector<int64_t>> Um;
};

struct JsonCursor {
    const std::string &src;
    size_t pos = 0;

    void ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r'))
            pos++;
    }
    bool str(std::string &out) {
        ws();
        if (pos >= src.size() || src[pos] != '"') return false;
        pos++;
        out.clear();
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\') return false;
            out.push_back(src[pos++]);
        }
        if (pos >= src.size() || src[pos] != '"') return false;
        pos++;
        return true;
    }
    bool i64(int64_t &out) {
        ws();
        bool neg = false;
        if (pos < src.size() && src[pos] == '-') { neg = true; pos++; }
        if (pos >= src.size() || !std::isdigit(static_cast<unsigned char>(src[pos]))) return false;
        uint64_t v = 0;
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos])))
            v = v * 10ULL + static_cast<uint64_t>(src[pos++] - '0');
        if (pos < src.size() && (src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E')) return false;
        out = neg ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
        return true;
    }
    bool i64_vec(std::vector<int64_t> &vec) {
        ws();
        if (pos >= src.size() || src[pos] != '[') return false;
        pos++;
        vec.clear();
        ws();
        if (pos < src.size() && src[pos] == ']') { pos++; return true; }
        for (;;) {
            int64_t v = 0;
            if (!i64(v)) return false;
            vec.push_back(v);
            ws();
            if (pos < src.size() && src[pos] == ',') { pos++; continue; }
            if (pos < src.size() && src[pos] == ']') { pos++; return true; }
            return false;
        }
    }
};

static bool read_cert_doc(const std::string &path, CertDoc &doc) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string raw = ss.str();
    if (raw.empty()) return false;

    JsonCursor cur{raw, 0};
    cur.ws();
    if (cur.pos >= raw.size() || raw[cur.pos] != '{') return false;
    cur.pos++;

    int req_mask = 0;
    std::vector<std::pair<int, std::vector<int64_t>>> um_pairs;
    for (;;) {
        cur.ws();
        if (cur.pos < raw.size() && raw[cur.pos] == '}') { cur.pos++; break; }
        std::string key;
        if (!cur.str(key)) return false;
        cur.ws();
        if (cur.pos >= raw.size() || raw[cur.pos] != ':') return false;
        cur.pos++;
        cur.ws();

        int64_t iv = 0;
        std::string sv;
        if (key == "schema") {
            if (!cur.str(sv) || sv != "c109a-upper-bound-v1") return false;
            req_mask |= (1 << 0);
        } else if (key == "constant") {
            if (!cur.str(sv) || sv != "C_109a") return false;
            req_mask |= (1 << 1);
        } else if (key == "claim_num") {
            if (!cur.i64(doc.claim_num)) return false;
            req_mask |= (1 << 2);
        } else if (key == "claim_den") {
            if (!cur.i64(doc.claim_den)) return false;
            req_mask |= (1 << 3);
        } else if (key == "N") {
            if (!cur.i64(iv)) return false;
            doc.N = static_cast<int>(iv);
            req_mask |= (1 << 4);
        } else if (key == "S") {
            if (!cur.i64(iv)) return false;
            doc.S = static_cast<int>(iv);
            req_mask |= (1 << 5);
        } else if (key == "H") {
            if (!cur.i64(iv)) return false;
            doc.H = static_cast<int>(iv);
            req_mask |= (1 << 6);
        } else if (key == "XN") {
            if (!cur.i64(iv)) return false;
            doc.XN = static_cast<int>(iv);
            req_mask |= (1 << 7);
        } else if (key == "MOVES") {
            if (!cur.i64(iv)) return false;
            doc.MOVES = static_cast<int>(iv);
            req_mask |= (1 << 8);
        } else if (key == "d_proxy") {
            if (!cur.i64(iv)) return false;
            doc.d_proxy = static_cast<int>(iv);
            req_mask |= (1 << 9);
        } else if (key == "inv_h") {
            if (!cur.i64(iv)) return false;
            doc.inv_h = static_cast<int>(iv);
            req_mask |= (1 << 10);
        } else if (key == "n_nodes") {
            if (!cur.i64(iv)) return false;
            doc.n_nodes = static_cast<int>(iv);
            req_mask |= (1 << 11);
        } else if (key == "enable_m1_backup") {
            if (!cur.i64(iv)) return false;
            doc.enable_m1_backup = static_cast<int>(iv);
            req_mask |= (1 << 12);
        } else if (key == "enable_m3_circle") {
            if (!cur.i64(iv)) return false;
            doc.enable_m3_circle = static_cast<int>(iv);
            req_mask |= (1 << 13);
        } else if (key == "enable_mlast_sort") {
            if (!cur.i64(iv)) return false;
            doc.enable_mlast_sort = static_cast<int>(iv);
            req_mask |= (1 << 14);
        } else if (key == "score_scale") {
            if (!cur.i64(doc.score_scale)) return false;
            req_mask |= (1 << 15);
        } else if (key == "wf") {
            if (!cur.i64(doc.wf)) return false;
            req_mask |= (1 << 16);
        } else if (key == "E_buckets") {
            std::vector<int64_t> tmp;
            if (!cur.i64_vec(tmp)) return false;
            doc.E_buckets.clear();
            for (int64_t e : tmp) doc.E_buckets.push_back(static_cast<int>(e));
            req_mask |= (1 << 17);
        } else if (key == "U1") {
            if (!cur.i64_vec(doc.U1)) return false;
            req_mask |= (1 << 18);
        } else if (key == "Um") {
            if (cur.pos >= raw.size() || raw[cur.pos] != '{') return false;
            cur.pos++;
            for (;;) {
                cur.ws();
                if (cur.pos < raw.size() && raw[cur.pos] == '}') { cur.pos++; break; }
                std::string mk;
                if (!cur.str(mk)) return false;
                int m = std::atoi(mk.c_str());
                cur.ws();
                if (cur.pos >= raw.size() || raw[cur.pos] != ':') return false;
                cur.pos++;
                std::vector<int64_t> arr;
                if (!cur.i64_vec(arr)) return false;
                um_pairs.push_back({m, std::move(arr)});
                cur.ws();
                if (cur.pos < raw.size() && raw[cur.pos] == ',') { cur.pos++; continue; }
                if (cur.pos < raw.size() && raw[cur.pos] == '}') { cur.pos++; break; }
                return false;
            }
            req_mask |= (1 << 19);
        } else {
            return false;
        }
        cur.ws();
        if (cur.pos < raw.size() && raw[cur.pos] == ',') { cur.pos++; continue; }
        if (cur.pos < raw.size() && raw[cur.pos] == '}') { cur.pos++; break; }
        return false;
    }
    cur.ws();
    if (cur.pos != raw.size() || req_mask != ((1 << 20) - 1)) return false;

    if (doc.claim_num <= 0 || doc.claim_den <= 0) return false;
    if (doc.N < 2 || doc.N > 120 || doc.S < 1 || doc.H != doc.S * doc.N) return false;
    if (doc.XN < doc.N || doc.XN > 4 * doc.N) return false;
    if (doc.MOVES < 2 || doc.MOVES > 30) return false;
    if (doc.d_proxy < 0 || doc.d_proxy >= doc.N) return false;
    if (doc.inv_h < 1 || doc.inv_h > 256 || doc.n_nodes < 1 || doc.n_nodes > 512) return false;
    if ((doc.enable_m1_backup & ~1) || (doc.enable_m3_circle & ~1) || (doc.enable_mlast_sort & ~1)) return false;
    if (doc.score_scale <= 0 || doc.wf < 0) return false;
    if (doc.E_buckets.size() < 2 || doc.E_buckets.front() != 0 || doc.E_buckets.back() != doc.N) return false;
    for (size_t k = 1; k < doc.E_buckets.size(); k++)
        if (doc.E_buckets[k] <= doc.E_buckets[k - 1]) return false;
    if (static_cast<int>(doc.U1.size()) != doc.N * doc.N) return false;

    doc.Um.assign(static_cast<size_t>(doc.MOVES + 1), {});
    for (auto &pr : um_pairs) {
        if (pr.first < 2 || pr.first >= doc.MOVES || !doc.Um[pr.first].empty()) return false;
        doc.Um[pr.first] = std::move(pr.second);
    }
    for (int m = 2; m < doc.MOVES; m++)
        if (static_cast<int>(doc.Um[m].size()) != doc.XN * doc.N) return false;
    return true;
}

/* Direct active-strip chord accumulation (NO difference arrays!) */
static void direct_chord_table(const int64_t *env, int64_t *F, int N, int S, int H, const int64_t *Lh) {
    const int64_t step = 128LL * static_cast<int64_t>(S);
    for (int i = 0; i < N; i++) {
        int64_t *row = &F[i * N];
        for (int j = 0; j < N; j++) row[j] = 0;
        for (int l = 0; l < H; l++) {
            int64_t B = Lh[l + 1 + (i + 1) * S];
            if (!B) break;
            int64_t e = env[l];
            int64_t j0 = (B - e > 0) ? 0 : ((e - B) / step + 1);
            if (j0 >= N) continue;
            int64_t j1 = (e + B + step - 1) / step;
            if (j1 > N) j1 = N;
            int64_t base_v = step * j0 + B - e;
            for (int j = static_cast<int>(j0); j < static_cast<int>(j1); j++) {
                row[j] += base_v;
                base_v += step;
            }
            int64_t twoB = 2 * B;
            for (int j = static_cast<int>(j1); j < N; j++) row[j] += twoB;
        }
        for (int j = 0; j < N; j++) row[j] /= 128;
    }
}

static int64_t direct_fine_area(int i, int j, const int64_t *env, int H, const int64_t *Lh) {
    int64_t acc = 0;
    for (int l = 0; l < H; l++) {
        int64_t B = Lh[l + 1 + (i + 1)];
        if (!B) break;
        int64_t v = 128LL * static_cast<int64_t>(j) + B - env[l];
        if (v > 0) acc += (v < 2 * B) ? v : (2 * B);
    }
    return acc / 128;
}

struct RankedEntry { int i, j, loc; };

/* Flush one reverse Horner block of length L (1..BLK_SZ):
 *   acc[q] = min(FIX_ONE, ceil((Q1B[L][q] * acc[q] + bsum[q]) / 2^30))
 */
static inline void flush_horner_block(uint32_t * __restrict acc, uint64_t * __restrict bsum,
                                      const uint32_t * __restrict q1L, int BNT) {
    for (int q = 0; q < BNT; q++) {
        uint64_t s = static_cast<uint64_t>(q1L[q]) * static_cast<uint64_t>(acc[q]) + bsum[q];
        uint64_t r = (s + FIX_MASK) >> FIX_BITS;
        acc[q] = (r > FIX_ONE) ? static_cast<uint32_t>(FIX_ONE) : static_cast<uint32_t>(r);
        bsum[q] = 0;
    }
}

static int run_v2(int argc, char **argv) {
    std::string cert_path = "c109a_certificate.json";
    std::string dump_w_path;
    int num_threads = 0;
    int node_limit = 0;

    for (int a = 1; a < argc; a++) {
        if (std::strcmp(argv[a], "--cert") == 0 && a + 1 < argc) cert_path = argv[++a];
        else if (std::strcmp(argv[a], "--dump-w") == 0 && a + 1 < argc) dump_w_path = argv[++a];
        else if (std::strcmp(argv[a], "--threads") == 0 && a + 1 < argc) num_threads = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--node-limit") == 0 && a + 1 < argc) node_limit = std::atoi(argv[++a]);
        else return 2;
    }
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    CertDoc doc;
    if (!read_cert_doc(cert_path, doc)) {
        std::fprintf(stderr, "V2_FAIL: invalid certificate '%s'\n", cert_path.c_str());
        return 1;
    }

    const int N = doc.N, S = doc.S, H = doc.H, XN = doc.XN, MOVES = doc.MOVES;
    const int NB = static_cast<int>(doc.E_buckets.size());
    const int64_t M = static_cast<int64_t>(H) * static_cast<int64_t>(H);
    const int64_t N2 = static_cast<int64_t>(N) * static_cast<int64_t>(N);
    const int R2N = 2 * N + 2;

    std::vector<int> e_bucket_of(static_cast<size_t>(N + 1), 0);
    for (int E = 0; E <= N; E++) {
        int b = 0;
        for (int k = 0; k < NB; k++) if (doc.E_buckets[k] <= E) b = k;
        e_bucket_of[E] = b;
    }

    int LEN = H + S * (XN + 2) + H + 8;
    std::vector<int64_t> Lh(static_cast<size_t>(LEN), 0), Uh(static_cast<size_t>(LEN), 0);
    for (int l = 0; l <= H; l++) {
        uint64_t v2 = static_cast<uint64_t>(static_cast<int64_t>(H) * H - static_cast<int64_t>(l) * l) * 16384ULL;
        uint64_t r = bs_root64(v2);
        if (r * r > v2 || (r + 1) * (r + 1) <= v2) { std::fprintf(stderr, "V2_FAIL: bs_root64\n"); return 1; }
        Lh[l] = static_cast<int64_t>(r);
        Uh[l] = static_cast<int64_t>(r + (r * r < v2 ? 1ULL : 0ULL));
    }

    std::vector<std::pair<int64_t, int>> f1_pairs;
    f1_pairs.reserve(static_cast<size_t>(H) * static_cast<size_t>(H));
    for (int i = 0; i < H; i++) {
        for (int j = 0; j < H; j++) {
            if (static_cast<int64_t>(i + 1) * (i + 1) + static_cast<int64_t>(j + 1) * (j + 1) <= M) {
                int64_t f = direct_fine_area(i, j, Uh.data(), H, Lh.data());
                if (f < 0 || f > 2 * M) return 1;
                f1_pairs.push_back({-doc.wf * f + doc.U1[(i / S) * N + (j / S)], i * H + j});
            }
        }
    }
    std::sort(f1_pairs.begin(), f1_pairs.end());
    const int F1_len = static_cast<int>(f1_pairs.size());
    std::vector<int> F1(static_cast<size_t>(F1_len));
    std::vector<int64_t> f1_area(static_cast<size_t>(F1_len));
    std::vector<uint8_t> seen_f1(static_cast<size_t>(H) * static_cast<size_t>(H), 0);
    for (int k = 0; k < F1_len; k++) {
        int cell = f1_pairs[k].second;
        if (seen_f1[cell]) return 1;
        seen_f1[cell] = 1;
        F1[k] = cell;
        f1_area[k] = direct_fine_area(cell / H, cell % H, Uh.data(), H, Lh.data());
    }

    std::vector<std::vector<std::vector<int>>> LST(static_cast<size_t>(MOVES + 1));
    std::vector<std::vector<int16_t>> rk(static_cast<size_t>(MOVES + 1));
    for (int m = 2; m <= MOVES; m++) {
        int slim = (m == 2) ? N : XN;
        LST[m].resize(static_cast<size_t>(slim));
        rk[m].assign(static_cast<size_t>(slim) * static_cast<size_t>(XN) * static_cast<size_t>(R2N), 32000);
    }

    int max_row = 0;
    #pragma omp parallel for schedule(dynamic) reduction(max:max_row)
    for (int c = 0; c < XN; c++) {
        std::vector<int64_t> env(static_cast<size_t>(H)), F0(static_cast<size_t>(N * N));
        for (int l = 0; l < H; l++)
            env[l] = std::max(Uh[l + S * c], Uh[l] - 128LL * static_cast<int64_t>(S) * static_cast<int64_t>(doc.d_proxy));
        direct_chord_table(env.data(), F0.data(), N, S, H, Lh.data());

        std::vector<std::pair<int64_t, int>> items;
        items.reserve(static_cast<size_t>(XN * N));
        for (int m = 2; m <= MOVES; m++) {
            if (m == 2 && c >= N) continue;
            items.clear();
            for (int i = 0; i < XN; i++) {
                int dx = (c > i) ? (c - i) : (i - c);
                for (int j = 0; j < N; j++) {
                    if (static_cast<int64_t>(dx + 1) * (dx + 1) + static_cast<int64_t>(j + 1) * (j + 1) > N2) continue;
                    if (m == MOVES && doc.enable_mlast_sort && i >= N) continue;
                    int64_t f = (i < N) ? F0[i * N + j] : 0;
                    int64_t key = (m < MOVES) ? (-doc.wf * f + doc.Um[m][i * N + j])
                                              : (-(f * 1000000LL) + static_cast<int64_t>(i * N + j));
                    items.push_back({key, i * N + j});
                }
            }
            std::sort(items.begin(), items.end());
            LST[m][c].resize(items.size());
            if (static_cast<int>(items.size()) > max_row) max_row = static_cast<int>(items.size());
            size_t rbase = static_cast<size_t>(c) * static_cast<size_t>(XN) * static_cast<size_t>(R2N);
            for (size_t k = 0; k < items.size(); k++) {
                int cell = items[k].second;
                LST[m][c][k] = cell;
                rk[m][rbase + static_cast<size_t>(cell / N) * static_cast<size_t>(R2N) + static_cast<size_t>(cell % N)] =
                    static_cast<int16_t>(k);
            }
        }
    }

    if (static_cast<u128>(F1_len) * static_cast<u128>(N2) > static_cast<u128>(max_row) * static_cast<u128>(M)) return 1;

    std::vector<int> off(static_cast<size_t>(XN) * static_cast<size_t>(XN) * static_cast<size_t>(N), -1);
    size_t NS = 0;
    for (int a = 0; a < XN; a++) {
        for (int c = 0; c < XN; c++) {
            int dx = (a > c) ? (a - c) : (c - a);
            for (int d = 0; d < N; d++) {
                if (static_cast<int64_t>(dx + 1) * (dx + 1) + static_cast<int64_t>(d + 1) * (d + 1) > N2) continue;
                off[(static_cast<size_t>(a) * static_cast<size_t>(XN) + static_cast<size_t>(c)) * static_cast<size_t>(N) + static_cast<size_t>(d)] =
                    static_cast<int>(NS);
                NS += static_cast<size_t>(NB - e_bucket_of[d]);
            }
        }
    }

    /* High-precision 2^54 quadrature error bounds Q and tail */
    const u128 D_ALL = static_cast<u128>(2) * static_cast<u128>(N2) * static_cast<u128>(DEC18);
    const u128 A_num = static_cast<u128>(PI18_HI) * static_cast<u128>(N2)
                     + static_cast<u128>(4) * static_cast<u128>(MOVES + 1) * static_cast<u128>(max_row) * static_cast<u128>(DEC18)
                     + static_cast<u128>(8) * static_cast<u128>(MOVES) * static_cast<u128>(N2) * static_cast<u128>(DEC18);
    const uint64_t A_hi_1e9 = hi_ceil_div128(A_num * static_cast<u128>(1000000000ULL), D_ALL);
    const u128 pi18_sq = static_cast<u128>(PI18_LO) * static_cast<u128>(PI18_LO);
    const uint64_t pi2_lo_1e9 = static_cast<uint64_t>(pi18_sq / static_cast<u128>(1000000000000000000ULL) / static_cast<u128>(1000000000ULL));
    const u128 z1_P = static_cast<u128>(pi2_lo_1e9) * static_cast<u128>(doc.inv_h) * static_cast<u128>(doc.inv_h);
    const u128 z1_Q = static_cast<u128>(A_hi_1e9);
    const int deg2 = 2 * MOVES;
    if (z1_P <= z1_Q * static_cast<u128>(deg2)) { std::fprintf(stderr, "V2_FAIL: z1_lo <= 2*MOVES\n"); return 1; }
    {
        uint64_t rlo = 0, rhi = 0;
        dec_exp_bracket54(z1_P * 3, z1_Q * static_cast<u128>(deg2), rlo, rhi);
        u128 b4 = static_cast<u128>(rhi) * 4;
        if (b4 >= HI_ONE) return 1;
        uint64_t pw = HI_ONE;
        for (int k = 0; k < deg2; k++) pw = hi54_mul_up(pw, static_cast<uint64_t>(b4));
        if (pw >= (HI_ONE >> 1)) return 1;
    }
    uint64_t Q_hi54 = 0;
    {
        uint64_t elo = 0, ehi = 0;
        dec_exp_bracket54(z1_P, z1_Q * static_cast<u128>(deg2), elo, ehi);
        u128 poly_1e6 = ((z1_Q + 2 * z1_P) * static_cast<u128>(1000000ULL) + z1_Q - 1) / z1_Q;
        u128 base_hi = (static_cast<u128>(ehi) * poly_1e6 + 999999ULL) / 1000000ULL;
        if (base_hi >= HI_ONE) return 1;
        uint64_t pw = HI_ONE;
        for (int k = 0; k < deg2; k++) pw = hi54_mul_up(pw, static_cast<uint64_t>(base_hi));
        u128 sq2_q = (static_cast<u128>(pw) * 2 * static_cast<u128>(SQRT2_18HI) + (DEC18 - 1)) / DEC18;
        if (sq2_q >= HI_ONE) return 1;
        Q_hi54 = static_cast<uint64_t>(sq2_q);
    }
    uint64_t tail_hi54 = 0;
    {
        uint64_t np1 = static_cast<uint64_t>(doc.n_nodes + 1);
        u128 ih2 = static_cast<u128>(doc.inv_h) * static_cast<u128>(doc.inv_h);
        uint64_t e0_lo = 0, e0_hi = 0, r_lo = 0, r_hi = 0;
        dec_exp_bracket54(static_cast<u128>(PI18_LO) * static_cast<u128>(np1) * static_cast<u128>(np1),
                          static_cast<u128>(2) * ih2 * static_cast<u128>(DEC18), e0_lo, e0_hi);
        dec_exp_bracket54(static_cast<u128>(PI18_LO) * static_cast<u128>(np1),
                          ih2 * static_cast<u128>(DEC18), r_lo, r_hi);
        if (r_hi >= HI_ONE) return 1;
        u128 t_hi = (static_cast<u128>(e0_hi) * HI_ONE + static_cast<u128>(doc.inv_h) * (HI_ONE - r_hi) - 1)
                  / (static_cast<u128>(doc.inv_h) * (HI_ONE - r_hi));
        if (t_hi >= HI_ONE) return 1;
        tail_hi54 = static_cast<uint64_t>(t_hi);
    }

    /* Evaluate W_hi[q] in 2^30 fixed-point via Backward 32-Cell Blocked-Horner! */
    const int TOTAL_NT = (node_limit > 0 && node_limit < doc.n_nodes) ? node_limit : doc.n_nodes;
    const int BATCH = 13;
    const size_t NQF = static_cast<size_t>(2 * M + 2);
    const size_t NQ1P = static_cast<size_t>(max_row + 4);
    std::vector<uint32_t> W_hi30(static_cast<size_t>(TOTAL_NT), 0);

    std::vector<std::vector<int>> cd_ks(static_cast<size_t>(N * N));
    for (int k = 0; k < F1_len; k++) cd_ks[(F1[k] / H / S) * N + (F1[k] % H / S)].push_back(k);

    for (int q0 = 0; q0 < TOTAL_NT; q0 += BATCH) {
        int BNT = std::min(BATCH, TOTAL_NT - q0);
        std::vector<uint64_t> q1_hi54(static_cast<size_t>(BNT)), c1_hi54(static_cast<size_t>(BNT));
        std::vector<uint64_t> qf_hi54(static_cast<size_t>(BNT)), cf_hi54(static_cast<size_t>(BNT));
        std::vector<uint32_t> c1_hi30(static_cast<size_t>(BNT));
        for (int q = 0; q < BNT; q++) {
            uint64_t idx = static_cast<uint64_t>(q0 + q + 1);
            u128 t_num = static_cast<u128>(idx) * static_cast<u128>(idx);
            u128 t_den = static_cast<u128>(doc.inv_h) * static_cast<u128>(doc.inv_h);
            uint64_t lo = 0, hi = 0;
            dec_exp_bracket54(t_num, t_den * static_cast<u128>(N2), lo, hi);
            q1_hi54[q] = hi;
            c1_hi54[q] = HI_ONE - lo;
            c1_hi30[q] = hi54_to_fix30_up(c1_hi54[q]);
            dec_exp_bracket54(t_num, t_den * static_cast<u128>(M), lo, hi);
            qf_hi54[q] = hi;
            cf_hi54[q] = HI_ONE - lo;
        }

        /* Block powers Q1B[u * BNT + q] >= q1^u for u = 0..BLK_SZ, plus Q1P for Move 2 dead-end */
        std::vector<uint32_t> Q1B(static_cast<size_t>(BLK_SZ + 1) * static_cast<size_t>(BNT));
        std::vector<uint32_t> Q1P(NQ1P * static_cast<size_t>(BNT));
        std::vector<uint32_t> Qf_c1(NQF * static_cast<size_t>(BNT));
        std::vector<uint64_t> Qf_cf54(NQF * static_cast<size_t>(BNT));
        #pragma omp parallel for
        for (int q = 0; q < BNT; q++) {
            uint64_t x = HI_ONE;
            for (size_t k = 0; k < NQ1P; k++) {
                uint32_t v30 = hi54_to_fix30_up(x);
                Q1P[k * static_cast<size_t>(BNT) + static_cast<size_t>(q)] = v30;
                if (k <= static_cast<size_t>(BLK_SZ)) Q1B[k * static_cast<size_t>(BNT) + static_cast<size_t>(q)] = v30;
                x = hi54_mul_up(x, q1_hi54[q]);
            }
            x = HI_ONE;
            for (size_t f = 0; f < NQF; f++) {
                Qf_c1[f * static_cast<size_t>(BNT) + static_cast<size_t>(q)] = hi54_to_fix30_up(hi54_mul_up(c1_hi54[q], x));
                Qf_cf54[f * static_cast<size_t>(BNT) + static_cast<size_t>(q)] = hi54_mul_up(cf_hi54[q], x);
                x = hi54_mul_up(x, qf_hi54[q]);
            }
        }

        std::vector<uint32_t> Vn(NS * static_cast<size_t>(BNT), static_cast<uint32_t>(FIX_ONE));
        std::vector<uint32_t> Vc(NS * static_cast<size_t>(BNT), static_cast<uint32_t>(FIX_ONE));

        for (int m = MOVES; m >= 3; m--) {
            std::fill(Vc.begin(), Vc.end(), static_cast<uint32_t>(FIX_ONE));

            /* c-outer loop (orthogonal to V1's flat (c, d) parallelization!) */
            #pragma omp parallel for schedule(dynamic)
            for (int c = 0; c < XN; c++) {
                const auto &L = LST[m][c];
                const int Lsz = static_cast<int>(L.size());
                std::vector<int> Li(static_cast<size_t>(Lsz)), Lj(static_cast<size_t>(Lsz));
                for (int idx = 0; idx < Lsz; idx++) { Li[idx] = L[idx] / N; Lj[idx] = L[idx] % N; }
                std::vector<uint32_t> V_loc(static_cast<size_t>(Lsz) * static_cast<size_t>(BNT));
                std::vector<int64_t> env(static_cast<size_t>(H));
                int cache_sz = (N + 1) * (N + 1);
                std::vector<int> cache_ver(static_cast<size_t>(cache_sz), -1);
                std::vector<std::vector<int64_t>> cache_F(static_cast<size_t>(cache_sz));
                int cur_ver = 0;
                std::vector<RankedEntry> surv;
                surv.reserve(static_cast<size_t>(Lsz));
                std::vector<int> act;
                act.reserve(static_cast<size_t>(Lsz));
                std::vector<int64_t> fs;
                fs.reserve(static_cast<size_t>(Lsz));

                for (int d = 0; d < N; d++) {
                    cur_ver++;
                    if (m < MOVES) {
                        for (int idx = 0; idx < Lsz; idx++) {
                            int i = Li[idx], j = Lj[idx];
                            int bk = e_bucket_of[std::min(d + j, N)] - e_bucket_of[j];
                            int o = off[(static_cast<size_t>(c) * static_cast<size_t>(XN) + static_cast<size_t>(i)) * static_cast<size_t>(N) + static_cast<size_t>(j)];
                            const uint32_t *src = &Vn[(static_cast<size_t>(o) + static_cast<size_t>(bk)) * static_cast<size_t>(BNT)];
                            uint32_t *dst = &V_loc[static_cast<size_t>(idx) * static_cast<size_t>(BNT)];
                            if (i >= N) {
                                for (int q = 0; q < BNT; q++) dst[q] = fix30_mul_up(c1_hi30[q], src[q]);
                            } else {
                                std::memcpy(dst, src, static_cast<size_t>(BNT) * sizeof(uint32_t));
                            }
                        }
                    }

                    int a_lo = std::max(0, c - N), a_hi = std::min(XN - 1, c + N);
                    if (m == 3) a_hi = std::min(a_hi, N - 1);

                    for (int a = a_lo; a <= a_hi; a++) {
                        int dx = (a > c) ? (a - c) : (c - a);
                        if (static_cast<int64_t>(dx + 1) * (dx + 1) + static_cast<int64_t>(d + 1) * (d + 1) > N2) continue;
                        int a_eff = (a >= c || a >= N || static_cast<int64_t>(a) * a + static_cast<int64_t>(d) * d >= N2) ? N : a;
                        const int16_t *Rp = &rk[m - 1][static_cast<size_t>(a) * static_cast<size_t>(XN) * static_cast<size_t>(R2N)];
                        int16_t rc = Rp[static_cast<size_t>(c) * static_cast<size_t>(R2N) + static_cast<size_t>(d)];
                        if (rc == 32000) continue;

                        surv.clear();
                        for (int idx = 0; idx < Lsz; idx++) {
                            int i = Li[idx], j = Lj[idx];
                            if (Rp[static_cast<size_t>(i) * static_cast<size_t>(R2N) + static_cast<size_t>(d + j)] <= rc ||
                                Rp[static_cast<size_t>(i) * static_cast<size_t>(R2N) + static_cast<size_t>(d + j + 1)] <= rc) continue;
                            surv.push_back({i, j, idx});
                        }

                        int base_out = off[(static_cast<size_t>(a) * static_cast<size_t>(XN) + static_cast<size_t>(c)) * static_cast<size_t>(N) + static_cast<size_t>(d)];
                        int bk0 = e_bucket_of[d];
                        for (int bk = bk0; bk < NB; bk++) {
                            int E = doc.E_buckets[bk];
                            if ((m >= 4 || !doc.enable_m3_circle) && E == 0) continue;
                            int E_eff = (E >= N || c == 0) ? N : E;
                            int ckey = a_eff * (N + 1) + E_eff;
                            if (cache_ver[ckey] != cur_ver) {
                                cache_ver[ckey] = cur_ver;
                                if (cache_F[ckey].empty()) cache_F[ckey].resize(static_cast<size_t>(N * N));
                                for (int l = 0; l < H; l++) {
                                    int64_t e = Uh[l + S * c];
                                    if (a_eff < N) e = std::max(e, Uh[l + S * a_eff] - 128LL * static_cast<int64_t>(S) * static_cast<int64_t>(d));
                                    if (E_eff < N) e = std::max(e, Uh[l] - 128LL * static_cast<int64_t>(S) * static_cast<int64_t>(E_eff));
                                    env[l] = e;
                                }
                                direct_chord_table(env.data(), cache_F[ckey].data(), N, S, H, Lh.data());
                            }
                            const int64_t *F = cache_F[ckey].data();

                            uint32_t acc[13];
                            uint64_t bsum[13];
                            for (int q = 0; q < BNT; q++) { acc[q] = static_cast<uint32_t>(FIX_ONE); bsum[q] = 0; }

                            if (m == MOVES && doc.enable_mlast_sort) {
                                int min_j = N - E;
                                fs.clear();
                                for (const auto &sv : surv) {
                                    if (sv.j < min_j) continue;
                                    if (sv.i < N) fs.push_back(F[sv.i * N + sv.j]);
                                }
                                std::sort(fs.begin(), fs.end(), std::greater<int64_t>());
                                int n_act = static_cast<int>(fs.size());
                                for (int hi = n_act; hi > 0; hi -= BLK_SZ) {
                                    int lo = std::max(0, hi - BLK_SZ);
                                    int blen = hi - lo;
                                    for (int u = 0; u < blen; u++) {
                                        const uint32_t * __restrict q1u = &Q1B[static_cast<size_t>(u) * static_cast<size_t>(BNT)];
                                        const uint32_t * __restrict pf  = &Qf_c1[static_cast<size_t>(fs[lo + u]) * static_cast<size_t>(BNT)];
                                        for (int q = 0; q < BNT; q++) bsum[q] += static_cast<uint64_t>(q1u[q]) * static_cast<uint64_t>(pf[q]);
                                    }
                                    flush_horner_block(acc, bsum, &Q1B[static_cast<size_t>(blen) * static_cast<size_t>(BNT)], BNT);
                                }
                            } else {
                                act.clear();
                                if (m == 3 && doc.enable_m3_circle) {
                                    for (int p = 0; p < static_cast<int>(surv.size()); p++)
                                        if (static_cast<int64_t>(surv[p].i) * surv[p].i + static_cast<int64_t>(E + surv[p].j) * (E + surv[p].j) >= N2)
                                            act.push_back(p);
                                } else {
                                    int min_j = N - E;
                                    for (int p = 0; p < static_cast<int>(surv.size()); p++)
                                        if (surv[p].j >= min_j) act.push_back(p);
                                }
                                int n_act = static_cast<int>(act.size());
                                for (int hi = n_act; hi > 0; hi -= BLK_SZ) {
                                    int lo = std::max(0, hi - BLK_SZ);
                                    int blen = hi - lo;
                                    for (int u = 0; u < blen; u++) {
                                        const auto &sv = surv[act[lo + u]];
                                        const uint32_t * __restrict q1u = &Q1B[static_cast<size_t>(u) * static_cast<size_t>(BNT)];
                                        if (m == MOVES) {
                                            int64_t fv = (sv.i < N) ? F[sv.i * N + sv.j] : 0;
                                            const uint32_t * __restrict pf = &Qf_c1[static_cast<size_t>(fv) * static_cast<size_t>(BNT)];
                                            for (int q = 0; q < BNT; q++) bsum[q] += static_cast<uint64_t>(q1u[q]) * static_cast<uint64_t>(pf[q]);
                                        } else {
                                            const uint32_t * __restrict vv = &V_loc[static_cast<size_t>(sv.loc) * static_cast<size_t>(BNT)];
                                            if (sv.i >= N) {
                                                for (int q = 0; q < BNT; q++) bsum[q] += static_cast<uint64_t>(q1u[q]) * static_cast<uint64_t>(vv[q]);
                                            } else {
                                                const uint32_t * __restrict pf = &Qf_c1[static_cast<size_t>(F[sv.i * N + sv.j]) * static_cast<size_t>(BNT)];
                                                for (int q = 0; q < BNT; q++) {
                                                    uint64_t pv = (static_cast<uint64_t>(pf[q]) * static_cast<uint64_t>(vv[q]) + FIX_MASK) >> FIX_BITS;
                                                    bsum[q] += static_cast<uint64_t>(q1u[q]) * pv;
                                                }
                                            }
                                        }
                                    }
                                    flush_horner_block(acc, bsum, &Q1B[static_cast<size_t>(blen) * static_cast<size_t>(BNT)], BNT);
                                }
                            }
                            std::memcpy(&Vc[(static_cast<size_t>(base_out) + static_cast<size_t>(bk - bk0)) * static_cast<size_t>(BNT)],
                                        acc, static_cast<size_t>(BNT) * sizeof(uint32_t));
                        }
                    }
                }
            }
            Vn.swap(Vc);
        }

        /* Move 2: Backward Blocked-Horner from 0 for V2_acc, plus Q1P[k2] for V2_dead */
        std::vector<uint32_t> V2_acc(static_cast<size_t>(N * N) * static_cast<size_t>(BNT), 0);
        std::vector<uint32_t> V2_dead(static_cast<size_t>(N * N) * static_cast<size_t>(BNT), static_cast<uint32_t>(FIX_ONE));
        #pragma omp parallel for schedule(dynamic)
        for (int cd = 0; cd < N * N; cd++) {
            int c = cd / N, d = cd % N;
            if (static_cast<int64_t>(c) * c + static_cast<int64_t>(d) * d >= N2) continue;
            std::vector<int64_t> env(static_cast<size_t>(H)), F(static_cast<size_t>(N * N));
            for (int l = 0; l < H; l++)
                env[l] = std::max(Uh[l + S * c], Uh[l] - 128LL * static_cast<int64_t>(S) * static_cast<int64_t>(d));
            direct_chord_table(env.data(), F.data(), N, S, H, Lh.data());

            std::vector<int> act;
            for (int cell : LST[2][c]) {
                int i = cell / N, j = cell % N;
                if (static_cast<int64_t>(i) * i + static_cast<int64_t>(d + j) * (d + j) >= N2) act.push_back(cell);
            }
            uint32_t acc[13];
            uint64_t bsum[13];
            for (int q = 0; q < BNT; q++) { acc[q] = 0; bsum[q] = 0; }
            int n_act = static_cast<int>(act.size());
            for (int hi = n_act; hi > 0; hi -= BLK_SZ) {
                int lo = std::max(0, hi - BLK_SZ);
                int blen = hi - lo;
                for (int u = 0; u < blen; u++) {
                    int cell = act[lo + u], i = cell / N, j = cell % N;
                    int64_t fv = (i < N) ? F[i * N + j] : 0;
                    const uint32_t * __restrict q1u = &Q1B[static_cast<size_t>(u) * static_cast<size_t>(BNT)];
                    const uint32_t * __restrict pf  = &Qf_c1[static_cast<size_t>(fv) * static_cast<size_t>(BNT)];
                    int bk = e_bucket_of[std::min(d + j, N)] - e_bucket_of[j];
                    int o = off[(static_cast<size_t>(c) * static_cast<size_t>(XN) + static_cast<size_t>(i)) * static_cast<size_t>(N) + static_cast<size_t>(j)];
                    const uint32_t * __restrict vv = &Vn[(static_cast<size_t>(o) + static_cast<size_t>(bk)) * static_cast<size_t>(BNT)];
                    for (int q = 0; q < BNT; q++) {
                        uint64_t pv = (static_cast<uint64_t>(pf[q]) * static_cast<uint64_t>(vv[q]) + FIX_MASK) >> FIX_BITS;
                        bsum[q] += static_cast<uint64_t>(q1u[q]) * pv;
                    }
                }
                flush_horner_block(acc, bsum, &Q1B[static_cast<size_t>(blen) * static_cast<size_t>(BNT)], BNT);
            }
            for (int q = 0; q < BNT; q++) {
                V2_acc[static_cast<size_t>(cd) * static_cast<size_t>(BNT) + static_cast<size_t>(q)] = acc[q];
                V2_dead[static_cast<size_t>(cd) * static_cast<size_t>(BNT) + static_cast<size_t>(q)] =
                    Q1P[static_cast<size_t>(n_act) * static_cast<size_t>(BNT) + static_cast<size_t>(q)];
            }
        }

        /* Move-1 Dead-End Backup Seed p1' in exact 2^54 backward Horner */
        std::vector<uint32_t> W_bak;
        if (doc.enable_m1_backup) {
            W_bak.assign(static_cast<size_t>(F1_len) * static_cast<size_t>(BNT), static_cast<uint32_t>(FIX_ONE));
            #pragma omp parallel for schedule(dynamic)
            for (int cd = 0; cd < N * N; cd++) {
                if (cd_ks[cd].empty()) continue;
                int c = cd / N, d = cd % N;
                std::vector<int64_t> env_bak(static_cast<size_t>(H));
                for (int l = 0; l < H; l++) {
                    int64_t e1 = (Uh[l + S * c] > 0) ? (Uh[l + S * c] + 128LL * static_cast<int64_t>(S) * static_cast<int64_t>(d + 1)) : 0;
                    env_bak[l] = std::max(Uh[l], e1);
                }
                int min_k = cd_ks[cd].front();
                size_t ptr = cd_ks[cd].size();
                uint64_t B[13];
                for (int q = 0; q < BNT; q++) B[q] = HI_ONE;
                for (int k = F1_len; k-- > min_k;) {
                    if (ptr > 0 && cd_ks[cd][ptr - 1] == k) {
                        for (int q = 0; q < BNT; q++)
                            W_bak[static_cast<size_t>(k) * static_cast<size_t>(BNT) + static_cast<size_t>(q)] = hi54_to_fix30_up(B[q]);
                        ptr--;
                    }
                    int64_t fbak = direct_fine_area(F1[k] / H, F1[k] % H, env_bak.data(), H, Lh.data());
                    const uint64_t *pfb = &Qf_cf54[static_cast<size_t>(fbak) * static_cast<size_t>(BNT)];
                    for (int q = 0; q < BNT; q++) {
                        uint64_t s = hi54_mul_up(qf_hi54[q], B[q]) + pfb[q];
                        B[q] = (s > HI_ONE) ? HI_ONE : s;
                    }
                }
            }
        }

        /* Move 1 exact 2^54 backward Horner */
        #pragma omp parallel for
        for (int q = 0; q < BNT; q++) {
            uint64_t acc = HI_ONE;
            uint64_t qfq = qf_hi54[q];
            for (int k = F1_len; k-- > 0;) {
                int cd = (F1[k] / H / S) * N + (F1[k] % H / S);
                uint32_t vd = V2_dead[static_cast<size_t>(cd) * static_cast<size_t>(BNT) + static_cast<size_t>(q)];
                if (doc.enable_m1_backup) vd = fix30_mul_up(vd, W_bak[static_cast<size_t>(k) * static_cast<size_t>(BNT) + static_cast<size_t>(q)]);
                uint32_t v2_tot = fix30_add_cap(vd, V2_acc[static_cast<size_t>(cd) * static_cast<size_t>(BNT) + static_cast<size_t>(q)]);
                uint64_t v2_54 = static_cast<uint64_t>(v2_tot) << DOWN_SH;
                uint64_t pf = Qf_cf54[static_cast<size_t>(f1_area[k]) * static_cast<size_t>(BNT) + static_cast<size_t>(q)];
                u128 s = static_cast<u128>(qfq) * static_cast<u128>(acc) + static_cast<u128>(pf) * static_cast<u128>(v2_54);
                uint64_t r = static_cast<uint64_t>((s + HI_MASK) >> HI_BITS);
                acc = (r > HI_ONE) ? HI_ONE : r;
            }
            W_hi30[q0 + q] = hi54_to_fix30_up(acc);
        }
    }

    if (!dump_w_path.empty()) {
        std::ofstream dw(dump_w_path, std::ios::binary);
        if (dw) {
            dw << "node,W_hi_2p30\n";
            for (int q = 0; q < TOTAL_NT; q++) dw << (q + 1) << "," << W_hi30[q] << "\n";
        }
    }

    if (TOTAL_NT < doc.n_nodes) {
        std::printf("V2_SUBSET_DONE nodes=%d/%d W[1]=%" PRIu32 " W[%d]=%" PRIu32 "\n",
                    TOTAL_NT, doc.n_nodes, W_hi30[0], TOTAL_NT, W_hi30[TOTAL_NT - 1]);
        return 0;
    }

    /* Final certified quadrature assembly in 2^54 arithmetic */
    u128 sum_F = static_cast<u128>(HI_ONE >> 1);
    for (int q = 0; q < doc.n_nodes; q++) {
        uint64_t idx = static_cast<uint64_t>(q + 1);
        uint64_t elo = 0, ehi = 0;
        dec_exp_bracket54(static_cast<u128>(PI18_LO) * static_cast<u128>(idx) * static_cast<u128>(idx),
                          static_cast<u128>(2) * static_cast<u128>(doc.inv_h) * static_cast<u128>(doc.inv_h) * static_cast<u128>(DEC18),
                          elo, ehi);
        uint64_t w54 = static_cast<uint64_t>(W_hi30[q]) << DOWN_SH;
        uint64_t w2 = hi54_mul_up(w54, w54);
        sum_F += static_cast<u128>(hi54_mul_up(ehi, w2));
    }
    uint64_t T_hi54 = hi_ceil_div128(sum_F, static_cast<u128>(doc.inv_h));
    uint64_t C_hi54 = T_hi54 + Q_hi54 + tail_hi54;

    std::string sT = fmt54_12_up(T_hi54);
    std::string sQ = fmt54_12_up(Q_hi54);
    std::string sTail = fmt54_12_up(tail_hi54);
    std::string sC = fmt54_12_up(C_hi54);

    std::printf("V2_SUMMARY N=%d S=%d XN=%d MOVES=%d NB=%d nodes=%d inv_h=%d max_row=%d\n",
                N, S, XN, MOVES, NB, doc.n_nodes, doc.inv_h, max_row);
    std::printf("V2_BOUNDS T_hi=%s sqrt2_Q_hi=%s tail_hi=%s C_hi=%s (raw54=%" PRIu64 ")\n",
                sT.c_str(), sQ.c_str(), sTail.c_str(), sC.c_str(), C_hi54);

    u128 lhs = static_cast<u128>(C_hi54) * static_cast<u128>(doc.claim_den);
    u128 rhs = static_cast<u128>(doc.claim_num) * static_cast<u128>(HI_ONE);
    if (lhs <= rhs) {
        std::printf("V2_PASS: C_109a <= %" PRId64 "/%" PRId64 " CERTIFIED (C_hi <= %s)\n",
                    doc.claim_num, doc.claim_den, sC.c_str());
        return 0;
    } else {
        std::fprintf(stderr, "V2_FAIL: C_hi (%s) EXCEEDS claim %" PRId64 "/%" PRId64 "\n",
                     sC.c_str(), doc.claim_num, doc.claim_den);
        return 1;
    }
}

} // namespace c109a_v2

int main(int argc, char **argv) {
    return c109a_v2::run_v2(argc, argv);
}
