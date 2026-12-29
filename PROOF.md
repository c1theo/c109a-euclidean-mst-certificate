# Self-Contained Proof of the Certified Upper Bound for C_109a

## 1. Constant Definition and Local Palm Reduction

Let $X_1, \dots, X_n$ be i.i.d. uniform points in $[0, 1]^2$, and let $L_n$ denote the total Euclidean edge length of a minimum spanning tree on $\{X_1, \dots, X_n\}$. By Steele's theorem (Steele 1988; Yukich 1998), $L_n / \sqrt{n} \to C_{109a}$ almost surely and in mean as $n \to \infty$.

Following Gilbert (1965), Eriksson (`[Eri2026-109a]`, Sections 2 and 5), and Gupta (`[Gup2026-109a]`), integrating the edge-count threshold function gives

$$C_{109a} = \int_0^\infty C(r)\,dr,$$

where $C(r)$ is the limiting probability that a fixed sample point $o = (0, 0)$ is the leftmost point (strictly minimum $x$-coordinate) of its connected component in the unit-distance random geometric graph on a homogeneous Poisson point process $\mathcal{P}_t$ of intensity $t = r^2$ in $\mathbb{R}^2$.

Define the open left unit half-disk $D_o = \{(x, y) : x < 0,\; x^2 + y^2 \le 1\}$, of area $\pi / 2$. Any sequential exploration that inspects only finite unions of regions inside $[-1, XN/N] \times [0, \text{MOVES}+1]$ (the upper search) and its reflection across the $x$-axis inside $[-1, XN/N] \times [-(\text{MOVES}+1), 0]$ (the lower search) exposes three pairwise disjoint parts of $\mathbb{R}^2$: $D_o$, the upper search regions in $\{y \ge 0\} \setminus D_o$, and the lower search regions in $\{y \le 0\} \setminus D_o$. Since the upper and lower searches are mirror images and conditioned on $D_o$ empty,

$$C(r) \le F(r) := e^{-\pi r^2 / 2}\, W(r^2)^2,$$

where $W(t)$ is any uniform upper bound on the probability that the upper search fails to connect $o$ to a point in $\{x < 0\}$ via a finite chain of Poisson points with consecutive Euclidean distances at most $1$.

## 2. Grids, Chord Tables, and Exact Probe Areas

Fix integers $N \ge 2$, $S \ge 1$, $H = S N$, $M = H^2$, $XN \ge N$, and $\text{MOVES} \ge 2$. In our production certificate:

- $N = 56$, $S = 5$, $H = 280$, $M = 78400$, $XN = 112$ ($x < 2$), $\text{MOVES} = 8$, $h = 1/26$, $n_{\text{nodes}} = 85$.

Define $h(u) = \sqrt{1 - u^2}$ for $0 \le u \le 1$ and $h(u) = 0$ for $u > 1$. For integers $l \ge 0$, define the exact integer chord tables

$$L_l = \left\lfloor 128 H\, h(l / H) \right\rfloor = \left\lfloor \sqrt{16384 (H^2 - l^2)} \right\rfloor, \qquad U_l = \left\lceil 128 H\, h(l / H) \right\rceil,$$

with $L_l = U_l = 0$ for $l \ge H$. Both verifiers compute $L_l$ and $U_l$ strictly using integer square roots (bit-by-bit non-restoring in V1; binary search in V2) and assert $L_l^2 \le 16384(H^2 - l^2) < (L_l + 1)^2$.

For a point $p = (x_p, y_p)$ located in a cell $[i s / H, (i + 1) s / H) \times [y_0 + j s / H, y_0 + (j + 1) s / H)$ (with $s = 1$ for fine Move-1 cells and $s = S$ for coarse Move-$m$ cells, $m \ge 2$) and an integer barrier $e_l \ge 0$ such that every previously probed point in the vertical strip $x \in [-(l+1)/H, -l/H]$ satisfies $y - y_0 \le e_l / (128 H)$, the unprobed area of $\mathrm{disk}(p, 1) \cap \{x < 0, y \ge y_0\}$ strictly above the barrier is at least $f / M$, where

$$f = \left\lfloor \frac{1}{128} \sum_{l=0}^{H-1} \max\!\bigl(0,\; \min(2 B_l,\; 128 s j + B_l - e_l)\bigr) \right\rfloor, \qquad B_l = L_{l + 1 + (i + 1) s}.$$

**Proof of area lower bound.** For any $x \in [-(l+1)/H, -l/H]$, $x_p - x \le (l + 1 + (i + 1) s) / H$, so $\sqrt{1 - (x_p - x)^2} \ge B_l / (128 H)$. Thus the vertical segment $[y_p - B_l/(128 H),\, y_p + B_l/(128 H)]$ lies entirely inside $\mathrm{disk}(p, 1)$. The length of its intersection with $[y_0 + e_l/(128 H), \infty)$ is $\operatorname{clamp}(y_p - y_0 + B_l/(128 H) - e_l/(128 H), 0, 2 B_l/(128 H))$, which is non-decreasing in $y_p - y_0 \ge j s / H$. Multiplying each strip width $1/H$ by this vertical length and summing over $l = 0, \dots, H - 1$ gives area $\ge f / H^2 = f / M$. Because $e_l \ge U_{l + S c} \ge 0$ at every move and $y_0 \ge 0$, every counted probe point lies in $\{x < 0, y \ge 0\}$ (disjoint from the lower half-plane). Moreover, $\mathrm{area}(\mathrm{disk}(p, 1) \cap \{x < 0\}) \le \pi / 2 < 2$, so $0 \le f \le 2 M$.

For $i \ge N$ (relay cells with $1 \le x < XN/N$), $B_l = 0$ for all $l \ge 0$, so $f = 0$; relay points do not probe $\{x < 0\}$ directly but extend the chain toward $\{x < 0\}$ at later moves.

## 3. Compact Deterministic Orderings, Monotone E-Bucketing, and Freshness

### 3.1 Fixed Candidate Sets and Deterministic Permutations

- **Move 1 (fine grid):** Candidate set $F_1 = \{(u, v) \in \mathbb{Z}_{\ge 0}^2 : (u + 1)^2 + (v + 1)^2 \le H^2\}$. Every $(x, y) \in [u/H, (u+1)/H) \times [v/H, (v+1)/H)$ satisfies $x^2 + y^2 < 1$, so every fine cell lies strictly inside $\mathrm{disk}(o, 1) \cap \{x \ge 0, y \ge 0\}$.
- **Moves $2, \dots, \text{MOVES}$ (coarse grid):** From horizontal index $c \in \{0, \dots, XN - 1\}$, candidate set
  $$K(c) = \{(i, j) \in \{0, \dots, XN - 1\} \times \{0, \dots, N - 1\} : (|c - i| + 1)^2 + (j + 1)^2 \le N^2\}.$$
  Every point in $[c/N, (c+1)/N) \times \{y_{m-1}\}$ has Euclidean distance at most $1$ to every point in $[i/N, (i+1)/N) \times [y_{m-1} + j/N, y_{m-1} + (j+1)/N)$.

Rather than storing multi-hundred-megabyte explicit permutation files, the certificate stores compact integer score tables $U_1 \in \mathbb{Z}^{N^2}$, $U_m \in \mathbb{Z}^{XN \cdot N}$ ($m = 2, \dots, \text{MOVES} - 1$), and integers $(w_f, d_{\text{proxy}})$, independent of $t = r^2$:

- $F_1$ is sorted in ascending order of $-w_f f_1(u, v) + U_1[\lfloor u/S \rfloor N + \lfloor v/S \rfloor]$ (ties by $u H + v$).
- For $m \in \{2, \dots, \text{MOVES} - 1\}$ and $c$ ($0 \le c < N$ for $m = 2$; $0 \le c < XN$ for $m \ge 3$), $\pi_m(c)$ sorts $K(c)$ in ascending order of $-w_f f_0(c, d_{\text{proxy}}; i, j) + U_m[i N + j]$ (ties by $i N + j$).

Because these keys depend exclusively on fixed integers and never on $t$, every list is a fixed bijection of its candidate set across all radii $r > 0$. Let $\mathrm{rk}_m(c; i, j)$ denote the 0-based position of $(i, j)$ in $\pi_m(c)$ (and $32000$ if $(i, j) \notin K(c)$).

### 3.2 Monotone E-Bucket Quantization

Fix a strictly increasing integer grid $0 = e_0 < e_1 < \dots < e_{NB - 1} = N$. For any $E \in \{0, \dots, N\}$, define $\hat{E}(E) = \max\{e_k : e_k \le E\} \le E$. In our certificate, $E_{\text{buckets}} = [0, 25, 39, 47, 51, 54, 56]$ ($NB = 7$).

Whenever a state has cumulative two-step vertical rise $b + d$, we pass $\hat{E} = \hat{E}(\min(b + d, N)) \le b + d$ into Move $m$. Replacing $b + d$ by a smaller $\hat{E} \le b + d$:
1. increases the third barrier term $U_l - 128 S \hat{E} \ge U_l - 128 S (b + d)$, which only reduces probe areas $f$;
2. tightens the freshness condition ($i^2 + (\hat{E} + j)^2 \ge N^2$ at Move 3; $\hat{E} + j \ge N$ at Moves $m \ge 4$), which only shrinks the set of explored cells.

Both effects strictly preserve validity of the upper bound while unifying Moves $3, \dots, \text{MOVES}$ into a single $O(N^3 \cdot NB)$ state space indexed by $(a, c, d, b_k)$.

### 3.3 Freshness Invariants Across All Moves

We prove every cell inspected by the upper search is disjoint from all previously exposed regions:

1. **Move 1:** Scans $F_1 = (C_0, \dots, C_{K-1})$ sequentially inside $\mathrm{disk}(o, 1) \cap \{x \ge 0, y \ge 0\}$. Every cell $C_k$ is pairwise disjoint and disjoint from $D_o$.
2. **Move 2:** Given $p_1 \in C_k$ with coarse label $(c, d) = (\lfloor u_k/S \rfloor, \lfloor v_k/S \rfloor)$ ($c^2 + d^2 < N^2$), scans the subsequence of $\pi_2(c)$ satisfying $i^2 + (d + j)^2 \ge N^2$. Every point $(x, y)$ in such a cell satisfies $x \ge i/N$ and $y \ge y_1 + j/N \ge (d + j)/N$, hence $x^2 + y^2 \ge (i^2 + (d + j)^2)/N^2 \ge 1$. Because every Move-1 cell in $F_1$ satisfies $x^2 + y^2 < 1$, every Move-2 cell is strictly disjoint from ALL cells of $F_1$.
3. **Move 1 Dead-End Backup Seed ($p_1'$):** On the exact event that Move 2 scans all $k_2$ cells of $S_2(c, d)$ and finds ALL of them empty (probability $e^{-t k_2 / N^2}$), the only exposed regions in $\{x \ge 0, y \ge 0\}$ are $C_0, \dots, C_k$ (inside $\mathrm{disk}(o, 1)$) and $S_2(c, d)$ (strictly outside $\mathrm{disk}(o, 1)$). Therefore the remaining unscanned Move-1 cells $C_{k+1}, \dots, C_{K-1} \subset \mathrm{disk}(o, 1)$ are 100% disjoint from all exposed regions and retain the unconditioned $\mathcal{P}_t$ law. Scanning $C_{k+1}, \dots, C_{K-1}$ in order for a second neighbor $p_1' \in C_r$ ($r > k$) of $o$ and probing $\mathrm{disk}(p_1', 1) \setminus (D_o \cup \mathrm{disk}(p_1, 1))$ in $\{x < 0, y \ge 0\}$ uses the barrier
   $$e_{\text{bak}}(c, d)_l = \max\bigl(U_l,\; \mathbf{1}_{U_{l + S c} > 0}\,(U_{l + S c} + 128 S (d + 1))\bigr).$$
   Since $x_1 \ge c/N$ and $y_1 < (d + 1)/N$, for $x \in [-(l+1)/H, -l/H]$ we have $x_1 - x \ge (l + S c)/H$; if $l + S c \ge H$ then $\mathrm{disk}(p_1, 1)$ does not intersect strip $l$, and otherwise $y \le y_1 + \sqrt{1 - (x_1 - x)^2} \le (128 S(d + 1) + U_{l + S c})/(128 H)$. Thus $e_{\text{bak}}(c, d)$ bounds $D_o \cup \mathrm{disk}(p_1, 1)$ from above across every strip $l$, yielding a certified conditional failure bound $W_{\text{bak}}(k; c, d) \le 1$.
4. **Move 3 (Exact Circle Freshness $F_1'$ + $F_2$):** Given $p_1$ in $(a, b_{\text{prev}})$, $p_2$ in $(c, d)$ with rank $r_c = \mathrm{rk}_2(a; c, d)$, and bucket $\hat{E} \le \min(b_{\text{prev}} + d, N)$, Move 3 scans the subsequence of $\pi_3(c)$ satisfying:
   - ($F_1'$) $i^2 + (\hat{E} + j)^2 \ge N^2$: since $y_3 \ge y_2 + j/N \ge (b_{\text{prev}} + d + j)/N \ge (\hat{E} + j)/N$, every point in the cell satisfies $x^2 + y^2 \ge 1$, hence is disjoint from Move 1 ($F_1 \subset \{x^2 + y^2 < 1\}$);
   - ($F_2$) $\mathrm{rk}_2(a; i, d + j) > r_c$ and $\mathrm{rk}_2(a; i, d + j + 1) > r_c$: because Move 2 scanned only a subset of $\{(u, v) \in K(a) : \mathrm{rk}_2(a; u, v) \le r_c\}$ and $y_3 - y_1 \in [(d + j)/N, (d + j + 2)/N)$, the cell overlaps only Move-2 rows $d + j$ and $d + j + 1$, neither of which was scanned at Move 2.
5. **Moves $m = 4, \dots, \text{MOVES}$ ($F_1$ + $F_2$):** Scans the subsequence of $\pi_m(c)$ satisfying:
   - ($F_1$) $\hat{E} + j \ge N$: implies $y_m \ge y_{m-3} + 1 \ge y_k + 1$ for all $k \le m - 3$ (since $y_0 \le y_1 \le \dots \le y_{m-3}$), so the cell lies strictly above every cell ever scanned at Moves $1, \dots, m - 2$;
   - ($F_2$) $\mathrm{rk}_{m-1}(a; i, d + j) > r_c$ and $\mathrm{rk}_{m-1}(a; i, d + j + 1) > r_c$, guaranteeing disjointness from Move $m - 1$.
6. **Final Move $m = \text{MOVES}$ Exact Probe Sorting:** Because no Move $\text{MOVES} + 1$ queries $\mathrm{rk}_{\text{MOVES}}$, we drop zero-value relay cells ($i \ge N$, equivalent to placing them at the end where the remaining survival is $1$) and sort the surviving $i < N$ cells of state $(a, c, d, b_k)$ in decreasing order of their exact integer probe area $F[i N + j]$. Since $F[i N + j]$ depends only on $(a, c, d, b_k)$ and not on $t$, this permutation is fixed across all $r > 0$.

### 3.4 Three-Term Probe Barrier

At Move $m \ge 3$, every earlier probe disk is bounded above relative to $y_{m-1}$ on strip $l$ by

$$e_l = \max\!\bigl(U_{l + S c},\; U_{l + S a} - 128 S d,\; U_l - 128 S \hat{E}\bigr).$$

Indeed, $\mathrm{disk}(p_{m-1}, 1)$ reaches at most $U_{l + S c}/(128 H)$ above $y_{m-1}$; $\mathrm{disk}(p_{m-2}, 1)$ reaches at most $(U_{l + S a} - 128 S d)/(128 H)$ above $y_{m-1} \ge y_{m-2} + d/N$; and every earlier $\mathrm{disk}(p_k, 1)$ ($k \le m - 3$) has $x_k \ge 0$ and $y_k \le y_{m-3}$, so it reaches at most $(U_l - 128 S \hat{E})/(128 H)$ above $y_{m-1} \ge y_{m-3} + \hat{E}/N$. At Move 2, $e_l = \max(U_{l + S c}, U_l - 128 S d)$.

## 4. Exact Recursion and Positive-Mixture Quadrature Bound

Let $q_1 = e^{-t / N^2}$, $c_1 = 1 - q_1$, $q_f = e^{-t / M}$, and $c_f = 1 - q_f$. With $V_{\text{MOVES}+1} \equiv 1$, each move evaluates

$$V_m = q_1^K + \sum_{k=0}^{K-1} c_1\, q_1^k\, q_f^{f_k}\, V_{m+1}(k),$$

and at Move 1, splitting Move 2 into its non-empty sum $V_2^{\text{acc}}(c, d)$ and empty-row probability $q_1^{k_2(c, d)}$ with backup survival $W_{\text{bak}}(k; c, d) = q_f^{K - 1 - k} + \sum_{r = k+1}^{K-1} c_f q_f^{r - 1 - k + f_{\text{bak}}(r)}$,

$$W(t) = q_f^{|F_1|} + \sum_{k=0}^{|F_1|-1} c_f\, q_f^{k + f_1(k)}\,\bigl(q_1^{k_2(c_k, d_k)} W_{\text{bak}}(k; c_k, d_k) + V_2^{\text{acc}}(c_k, d_k)\bigr).$$

By backward induction, $0 \le W_{\text{bak}} \le 1$, $0 \le V_m \le 1$, and $0 \le W(t) \le 1$.

Writing $1 - e^{-t \delta} = \int_0^\delta t e^{-t z}\,dz$ shows that $W(t)$ is a non-negative mixture (with weights independent of $t$) of terms $t^j e^{-t \alpha}$ with $0 \le j \le \text{MOVES}$. Specifically:
- Every main-chain path has at most $\text{MOVES}$ factors $(1 - e^{-t \delta})$ and exponent at most $\text{MOVES}(\rho + 2) + \rho$, where $\rho = (\text{max\_row}) / N^2 \ge |F_1| / M$.
- Every Move-1 dead-end backup term has degree at most $2 \le \text{MOVES}$ (one factor at Move 1, zero at empty Move 2, and at most one at backup $p_1'$) and exponent at most $(|F_1| + 1)/M + 4 + \rho \le \pi/4 + 4 + \rho < \text{MOVES}(\rho + 2) + \rho$ for all $\text{MOVES} \ge 2$.

Therefore $F(r) = e^{-\pi r^2 / 2} W(r^2)^2$ is a non-negative mixture of even Schwartz functions $g(r) = r^{2 j} e^{-a r^2}$ with $0 \le j \le 2\,\text{MOVES}$ and $\pi / 2 \le a \le A := \pi / 2 + 2(\text{MOVES}(\rho + 2) + \rho)$.

By Poisson summation (following `[Eri2026-109a]` Section 6 and `[Gup2026-109a]` Section 6), for step size $h = 1 / \text{inv\_h}$ and $n_{\text{nodes}}$ positive nodes $r_q = q h$:

$$\int_0^\infty F(r)\,dr \le T + \sqrt{2}\,Q + \text{tail},$$

where

$$T = h\!\left(\frac{1}{2} + \sum_{q=1}^{n_{\text{nodes}}} e^{-\pi (q h)^2 / 2}\, W((q h)^2)^2\right), \qquad z_1 = \frac{\pi^2}{h^2 A},$$

provided $z_1 > 2\,\text{MOVES}$ and $e^{-3 z_1} 4^{2\,\text{MOVES}} < \frac{1}{2}$, we have

$$Q \le 2\, e^{-z_1} (1 + 2 z_1)^{2\,\text{MOVES}} = 2\,\Bigl(e^{-z_1 / (2\,\text{MOVES})} (1 + 2 z_1)\Bigr)^{2\,\text{MOVES}},$$

and because $F(r) \le e^{-\pi r^2 / 2}$ and $(n_{\text{nodes}} + 1 + k)^2 \ge (n_{\text{nodes}} + 1)^2 + 2 k (n_{\text{nodes}} + 1)$ for all $k \ge 0$,

$$\text{tail} = h \sum_{q > n_{\text{nodes}}} e^{-\pi (q h)^2 / 2} \le \frac{h\, e^{-\pi ((n_{\text{nodes}} + 1) h)^2 / 2}}{1 - e^{-\pi (n_{\text{nodes}} + 1) h^2}}.$$

## 5. Dual Independent Zero-Float Directed-Rounding Verification

Two completely independent programs (zero shared non-`main` functions, zero floating-point types, zero `<math.h>`/`<cmath>`) verify the exact same JSON certificate `c109a_certificate.json`:

1. **`verify_c109a_v1.c` (Pure C99):** 31-bit binary fixed-point (`2^{31}`) state values with exact 64-bit forward prefix-power row accumulation (`1 ULP/row` rounding, `uint32_t * uint32_t -> uint64_t` SIMD), 62-bit (`2^{62}`) high-precision quadrature / $Q$ / $\text{tail}$ / final sum, bit-by-bit non-restoring `v1_isqrt64`, difference-array probe tables (periodically cross-checked against direct strip sums), 22-term alternating Taylor `exp(-x)` with argument halving to $y \le 1/4$, 17-digit rational $\pi$ and $\sqrt{2}$ brackets, flat $(c, d)$ OpenMP loop, batch size 16.
2. **`verify_c109a_v2.cpp` (Pure C++20):** 30-bit binary fixed-point (`2^{30}`) state values with backward 32-cell Blocked-Horner 64-bit accumulation, 54-bit (`2^{54}`) high-precision `exp(-x)` / $Q$ / $\text{tail}$ / final sum, binary-search `bs_root64`, direct active-strip chord accumulation (no difference arrays), 18-term decimal-scaled `exp(-x)` with argument halving to $y \le 1/8$, 18-digit rational $\pi$ and $\sqrt{2}$ brackets, $c$-outer OpenMP loop, batch size 13.

Every operation rounds strictly upward (and caps valid probabilities at $1$, preserving upper bounds since every true probability satisfies $V \le 1$), while $1 - q_1$ and $1 - q_f$ use downward-rounded $q_{1,\text{lo}}$ and $q_{f,\text{lo}}$. Both programs check `C_hi * claim_den <= claim_num * ONE` in exact 128-bit integer arithmetic.
