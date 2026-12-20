#  No-Three-Way Interaction ML Degree

Companion code for:

> Shankar Sivarajan, *The maximum likelihood degree of no-three-way interaction models*, [hexagon:2611.00734](https://hexagonmath.org/2611.00734) (2026).

This repository provides exact formulas, a command-line lookup tool, full exact-arithmetic verification of the paper's proofs, and independent consistency and finite-field point-count checks.

By Theorem 2.1 of the paper, the maximum likelihood (ML) degree of the $I \times J \times K$ no-three-way interaction model is

$$
\mathrm{mldeg}(I\times J\times K) = (-1)^{(I-1)(J-1)} \sum_s W_{I,J}(s)\, s^K,
$$

where the integer weights $W_{I,J}(s)$ are the Euler characteristics of the sets of $I \times J$ matrices whose matroid has beta invariant $s$. The paper determines $W_{2,J}$ for all $J$ (Corollary 5.3), as well as $W_{3,3}$, $W_{3,4}$, $W_{3,5}$, $W_{3,6}$, $W_{3,7}$, and $W_{4,4}$ (Propositions 7.1, 7.4, 7.7–7.9, and 8.4). It also gives $W_{3,8}$ and $W_{4,5}$ as Computations 7.10 and 8.5: values obtained by computer calculations that do not amount to a proof (see [below](#computations-38-45)). Because $\mathrm{mldeg}(I \times J \times K)$ is symmetric in $I$, $J$, and $K$, these weights determine the ML degree for every three-way format in which at least two dimensions belong to one of these pairs.

## Installation

Requires Python 3.10 or later. Install the package and its dependencies (`numpy`, `numba`, `sympy`, `python-flint`, `networkx`, `pynauty`) with:

```bash
pip install -e .
```

## Computing degrees

Once installed, use `ntwi-mldeg` (or `python -m ntwi_mldeg`) to evaluate individual ML degrees, display closed-form formulas in $K$, or print tables of known values:

```console
$ ntwi-mldeg 3 4 5
mldeg(3 x 4 x 5) = 3797491
  from W_3,4 (Proposition 7.4) and Theorem 2.1 with K = 5

$ ntwi-mldeg 3 3
mldeg(3 x 3 x K) = 26*6^K - 60*5^K + 36*4^K + 6*3^K - 9*2^K + 1
  from W_3,3 (Proposition 7.1) and Theorem 2.1

$ ntwi-mldeg table 2 7      # Table 3, extended with the 2 x J x K rows
```

- `ntwi-mldeg I J K` computes $\mathrm{mldeg}(I \times J \times K)$ for any dimensions $I, J, K \ge 2$ (in any order) covered by the known weights.
- `ntwi-mldeg I J` prints the formula for $\mathrm{mldeg}(I \times J \times K)$ as a function of $K$.
- `ntwi-mldeg table [K1 K2]` prints a table of all known formats for $K = K_1 \dots K_2$ (default $K = 2 \dots 7$).

These lookups read precomputed weights from [`data/weights.json`](data/weights.json) and run instantaneously. The remaining commands recompute and verify those weights from first principles.

## Closed-form formulas

### Binary case ($2 \times J \times K$)

When one variable is binary (Corollary 5.3, first proved in another form by Brysiewicz and Maraj),

$$
\mathrm{mldeg}(2\times J\times K)=(-1)^{J-1}\sum_{m=1}^{J}(-1)^{m-1}(m-1)!\,{J \brace m}\,m^K,
$$

where ${J \brace m}$ is a Stirling number of the second kind (the number of partitions of $[J]$ into $m$ blocks). For $J = 2, \dots, 7$:

$$
\begin{aligned}
\mathrm{mldeg}(2\times 2\times K) &= 2^K - 1 \\
\mathrm{mldeg}(2\times 3\times K) &= 2\cdot 3^K - 3\cdot 2^K + 1 \\
\mathrm{mldeg}(2\times 4\times K) &= 6\cdot 4^K - 12\cdot 3^K + 7\cdot 2^K - 1 \\
\mathrm{mldeg}(2\times 5\times K) &= 24\cdot 5^K - 60\cdot 4^K + 50\cdot 3^K - 15\cdot 2^K + 1 \\
\mathrm{mldeg}(2\times 6\times K) &= 120\cdot 6^K - 360\cdot 5^K + 390\cdot 4^K - 180\cdot 3^K + 31\cdot 2^K - 1 \\
\mathrm{mldeg}(2\times 7\times K) &= 720\cdot 7^K - 2520\cdot 6^K + 3360\cdot 5^K - 2100\cdot 4^K + 602\cdot 3^K - 63\cdot 2^K + 1
\end{aligned}
$$

### Three-level and $4 \times 4$ cases

**$3\times 3\times K$** (Proposition 7.1)

$$
\begin{aligned}
\mathrm{mldeg}(3\times3\times K) &= 26\cdot 6^K - 60\cdot 5^K + 36\cdot 4^K + 6\cdot 3^K \\
&\quad - 9\cdot 2^K + 1
\end{aligned}
$$

**$3\times 4\times K$** (Proposition 7.4)

$$
\begin{aligned}
\mathrm{mldeg}(3\times4\times K) &= 1272\cdot 10^K - 4224\cdot 9^K + 4878\cdot 8^K - 2088\cdot 7^K \\
&\quad + 252\cdot 6^K - 288\cdot 5^K + 204\cdot 4^K + 14\cdot 3^K \\
&\quad - 21\cdot 2^K + 1
\end{aligned}
$$

**$3\times 5\times K$** (Proposition 7.7)

$$
\begin{aligned}
\mathrm{mldeg}(3\times5\times K) &= 188112\cdot 15^K - 849600\cdot 14^K + 1506240\cdot 13^K - 1286040\cdot 12^K \\
&\quad + 487440\cdot 11^K + 480\cdot 10^K - 88440\cdot 9^K + 63180\cdot 8^K \\
&\quad - 23040\cdot 7^K + 1610\cdot 6^K - 708\cdot 5^K + 780\cdot 4^K \\
&\quad + 30\cdot 3^K - 45\cdot 2^K + 1
\end{aligned}
$$

**$3\times 6\times K$** (Proposition 7.8)

$$
\begin{aligned}
\mathrm{mldeg}(3\times6\times K) &= 74570400\cdot 21^K - 438750000\cdot 20^K + 1082211840\cdot 19^K - 1432087920\cdot 18^K \\
&\quad + 1062738000\cdot 17^K - 392337360\cdot 16^K + 15302880\cdot 15^K + 31727520\cdot 14^K \\
&\quad + 7858080\cdot 13^K - 17962320\cdot 12^K + 7459920\cdot 11^K - 149520\cdot 10^K \\
&\quad - 957480\cdot 9^K + 533070\cdot 8^K - 168120\cdot 7^K + 8220\cdot 6^K \\
&\quad + 360\cdot 5^K + 2460\cdot 4^K + 62\cdot 3^K - 93\cdot 2^K \\
&\quad + 1
\end{aligned}
$$

**$3\times 7\times K$** (Proposition 7.9)

$$
\begin{aligned}
\mathrm{mldeg}(3\times7\times K) &= 73015788960\cdot 28^K - 540872035200\cdot 27^K + 1748787516000\cdot 26^K - 3214074155040\cdot 25^K \\
&\quad + 3643099246080\cdot 24^K - 2544307279920\cdot 23^K + 968958753840\cdot 22^K - 61382643840\cdot 21^K \\
&\quad - 122107623120\cdot 20^K + 69941738160\cdot 19^K - 35415848160\cdot 18^K + 21459044880\cdot 17^K \\
&\quad - 7998883200\cdot 16^K + 261275280\cdot 15^K + 823062240\cdot 14^K - 100044000\cdot 13^K \\
&\quad - 151919880\cdot 12^K + 71280720\cdot 11^K - 2289000\cdot 10^K - 7734720\cdot 9^K \\
&\quad + 3723300\cdot 8^K - 1031040\cdot 7^K + 33866\cdot 6^K + 17220\cdot 5^K \\
&\quad + 6636\cdot 4^K + 126\cdot 3^K - 189\cdot 2^K + 1
\end{aligned}
$$

**$3\times 8\times K$** (Computation 7.10; not proved, see [below](#computations-38-45))

$$
\begin{aligned}
\mathrm{mldeg}(3\times8\times K) &= 164920767258240\cdot 36^K - 1495170131212800\cdot 35^K + 6076197124824960\cdot 34^K - 14539554328199040\cdot 33^K \\
&\quad + 22569125972813280\cdot 32^K - 23474251820557440\cdot 31^K + 16089006700005120\cdot 30^K - 6513829697934720\cdot 29^K \\
&\quad + 750825744187680\cdot 28^K + 672782910347520\cdot 27^K - 333229454953920\cdot 26^K - 23844508410240\cdot 25^K \\
&\quad + 108380898939600\cdot 24^K - 75242345048640\cdot 23^K + 27753611901120\cdot 22^K - 1871831545920\cdot 21^K \\
&\quad - 3250907019360\cdot 20^K + 1610172244800\cdot 19^K - 530841780000\cdot 18^K + 258539248800\cdot 17^K \\
&\quad - 97616912400\cdot 16^K + 2757928320\cdot 15^K + 11162571840\cdot 14^K - 2378577600\cdot 13^K \\
&\quad - 990528000\cdot 12^K + 549148320\cdot 11^K - 23615928\cdot 10^K - 53013744\cdot 9^K \\
&\quad + 23402358\cdot 8^K - 5759208\cdot 7^K + 92652\cdot 6^K + 140112\cdot 5^K \\
&\quad + 14364\cdot 4^K + 254\cdot 3^K - 381\cdot 2^K + 1
\end{aligned}
$$

**$4\times 4\times K$** (Proposition 8.4)

$$
\begin{aligned}
\mathrm{mldeg}(4\times4\times K) &= 5211816\cdot 20^K - 27383616\cdot 19^K + 59692752\cdot 18^K - 70319520\cdot 17^K \\
&\quad + 50100306\cdot 16^K - 24257232\cdot 15^K + 8915640\cdot 14^K - 1878600\cdot 13^K \\
&\quad - 197352\cdot 12^K + 85176\cdot 11^K + 9960\cdot 10^K + 54144\cdot 9^K \\
&\quad - 53646\cdot 8^K + 22752\cdot 7^K - 2664\cdot 6^K + 1200\cdot 5^K \\
&\quad - 1212\cdot 4^K + 48\cdot 3^K + 49\cdot 2^K - 1
\end{aligned}
$$

**$4\times 5\times K$** (Computation 8.5; not proved, see [below](#computations-38-45))

$$
\begin{aligned}
\mathrm{mldeg}(4\times5\times K) &= 350488832544\cdot 35^K - 2723172404400\cdot 34^K + 9411097004640\cdot 33^K - 19095577292160\cdot 32^K \\
&\quad + 25332040555920\cdot 31^K - 23215378158720\cdot 30^K + 15198184812960\cdot 29^K - 7296236904960\cdot 28^K \\
&\quad + 2674396392960\cdot 27^K - 845989955760\cdot 26^K + 294773644080\cdot 25^K - 111726316080\cdot 24^K \\
&\quad + 31081041360\cdot 23^K - 3359100600\cdot 22^K - 1152944160\cdot 21^K + 723518040\cdot 20^K \\
&\quad - 94853880\cdot 19^K - 453823200\cdot 18^K + 690207120\cdot 17^K - 510129060\cdot 16^K \\
&\quad + 247448592\cdot 15^K - 94591080\cdot 14^K + 27203880\cdot 13^K - 5666040\cdot 12^K \\
&\quad + 2066280\cdot 11^K - 223320\cdot 10^K - 670680\cdot 9^K + 450690\cdot 8^K \\
&\quad - 165960\cdot 7^K + 18540\cdot 6^K - 1752\cdot 5^K + 4680\cdot 4^K \\
&\quad - 370\cdot 3^K - 105\cdot 2^K + 1
\end{aligned}
$$

### Small values (Table 3)

The resulting ML degrees for $K = 2, \dots, 7$ (Table 3 of the paper, together with the $2 \times J \times K$ rows). The $3\times 8\times K$ and $4\times 5\times K$ rows come from Computations 7.10 and 8.5; by symmetry, their entries for $K \le 7$ and $K \le 4$, respectively, are proved:

| Format              | $K = 2$ | $K = 3$  | $K = 4$     | $K = 5$       | $K = 6$          | $K = 7$            |
| ------------------- | -------:| --------:| -----------:| -------------:| ----------------:| ------------------:|
| $2\times 2\times K$ | 3       | 7        | 15          | 31            | 63               | 127                |
| $2\times 3\times K$ | 7       | 31       | 115         | 391           | 1267             | 3991               |
| $2\times 4\times K$ | 15      | 115      | 675         | 3451          | 16275            | 72955              |
| $2\times 5\times K$ | 31      | 391      | 3451        | 25231         | 164731           | 999391             |
| $2\times 6\times K$ | 63      | 1267     | 16275       | 164731        | 1441923          | 11467387           |
| $2\times 7\times K$ | 127     | 3991     | 72955       | 999391        | 11467387         | 116914351          |
| $3\times 3\times K$ | 31      | 511      | 5755        | 52711         | 426811           | 3192631            |
| $3\times 4\times K$ | 115     | 5755     | 172951      | 3797491       | 68382295         | 1078502755         |
| $3\times 5\times K$ | 391     | 52711    | 3797491     | 183308911     | 6785333491       | 209126347711       |
| $3\times 6\times K$ | 1267    | 426811   | 68382295    | 6785333491    | 486261533527     | 27692462846371     |
| $3\times 7\times K$ | 3991    | 3192631  | 1078502755  | 209126347711  | 27692462846371   | 2790121140243151   |
| $3\times 8\times K$ | 12355   | 22628875 | 15497224711 | 5650363511491 | 1332984432644935 | 229552248604148275 |
| $4\times 4\times K$ | 675     | 172951   | 21353871    | 1705024111    | 101323813695     | 4889010715471      |
| $4\times 5\times K$ | 3451    | 3797491  | 1705024111  | 431957838091  | 74787346887151   | 9854706567079291   |

### The $3\times 8$ and $4\times 5$ computations

Computations 7.10 and 8.5 of the paper give $W_{3,8}$ (Table 8) and $W_{4,5}$ (Table 11), so `ntwi-mldeg` gives $\mathrm{mldeg}(3\times 8\times K)$ and $\mathrm{mldeg}(4\times 5\times K)$ for every $K$:

```console
$ ntwi-mldeg 3 8 8
mldeg(3 x 8 x 8) = 31235348823066292471
  from W_3,8 (Computation 7.10) and Theorem 2.1 with K = 8
```

They come from the same deletion recursions as the weights of the same rank (Sections 7.6 and 8.3 of the paper). Each base value is stored together with the method that produced it:

| Weights   | Base cases                                             | exact | msolve | Leading weight                |
| --------- | ------------------------------------------------------ | -----:| ------:| ----------------------------- |
| $W_{3,8}$ | [`data/base_cases_11.json`](data/base_cases_11.json)   | 15288 | 946    | $164920767258240$ at $s = 36$ |
| $W_{4,5}$ | [`data/base_cases_4x5.json`](data/base_cases_4x5.json) | 40869 | 5868   | $350488832544$ at $s = 35$    |

- **exact**: computed in exact arithmetic, like the base cases of the proved weights;
- **msolve**: $\chi = (-1)^{\dim}$ times the number of critical points of a generic master function on $X(M)$ (Huh's theorem), computed as the degree of the zero-dimensional critical ideal (solutions over $\overline{\mathbb F}_p$) with [msolve](https://msolve.lip6.fr) modulo a prime near $2^{30}$. For $W_{3,8}$ the realization spaces are smooth by Corey and Luber; linear elimination splits $X(M)$ into an open piece (smooth and verified very affine) and a degenerate locus evaluated in exact arithmetic. For $W_{4,5}$ recursive splitting along common factors or linear parameters produces zero-dimensional pieces (counted directly), open pieces (smooth), and single squarefree hypersurface pieces whose smoothness was checked via $\{f=0,\nabla f=0,U\neq0\}=\emptyset$ with msolve over $\mathbb Q$.

What is not proved is that each count modulo a prime equals the count over $\mathbb C$, that the random exponents are generic, and (for $W_{4,5}$) the smoothness checks (whose msolve outputs over $\mathbb Q$ are not independently certified). That is why the two weight vectors are Computations, not theorems. Up to sign, the leading weights are the ML degrees of the very affine varieties $X(3,11)$ and $X(4,9)$.

The `msolve` driver scripts themselves are not bundled in this package; `data/base_cases_11.json` and `data/base_cases_4x5.json` store the resulting base values together with their source (`exact` or `msolve`). `ntwi-mldeg verify w38` recomputes $W_{3,8}$ from the stored base values; `ntwi-mldeg check w38` and `check w45` compare the weights with the proved ones (for $K \le 7$ and $K \le 4$). There is no `verify w45` target. None of these tests the stored base values themselves.

## Verifying the weights

```bash
ntwi-mldeg verify            # run all verification targets
ntwi-mldeg verify w44        # run a single target
ntwi-mldeg list              # list all verify and check targets
```

`verify` recomputes each weight vector in exact arithmetic by the method of its proof and compares it against `data/weights.json` and the values printed in the paper. Each statement checked is reported as `ok` or `FAIL`, ending with a summary count (`n/n statements passed`). Default targets run in seconds to a few minutes (`ntwi-mldeg list` prints per-target estimates).

| Target     | Statements covered                                                                                                | Method                                                                                                                                       |
| ---------- | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `w33`      | Proposition 7.1                                                                                                   | Fibering over a column                                                                                                                       |
| `w34`      | Lemmas 7.2, 7.3, Proposition 7.4, Table 4                                                                         | Column recursion over the arrangement $\mathcal A_2(v)$                                                                                      |
| `w35`      | Lemma 7.5, Propositions 7.6, 7.7, Table 5                                                                         | Deletion recursion on rank-three matroid strata                                                                                              |
| `w36`      | Proposition 7.8, Table 6                                                                                          | Deletion recursion on rank-three matroid strata                                                                                              |
| `w37`      | Proposition 7.9, Table 7                                                                                          | Deletion recursion on rank-three matroid strata (151 ten-element base cases)                                                                 |
| `w38`      | Computation 7.10, Table 8 (not a proof: base values as stored)                                                    | Deletion recursion on rank-three matroid strata (16234 eleven-element base values from [`data/base_cases_11.json`](data/base_cases_11.json)) |
| `w44`      | Lemmas 8.1, 8.2, Propositions 8.3, 8.4, Tables 9, 10                                                              | Deletion recursion on rank-four matroid strata                                                                                               |
| `formulas` | Table 3, formulas (4)–(6), (10), Proposition 6.2, Corollaries 7.11, 8.6, Section 7.7, evidence for Conjecture 9.1 | Exact arithmetic from the weights                                                                                                            |

Every target is computed from scratch except the 151 ten-element base cases in `w37`, which are read by default from [`data/base_cases_10.json`](data/base_cases_10.json) because recomputing all of them takes hours. Pass `--from-scratch` to recompute them as well, and `--procs N` to set the number of parallel workers (default `24`):

```bash
ntwi-mldeg verify w37 --from-scratch --procs 24
```

The 50 base cases for `w44` are always recomputed from scratch; [`data/base_cases_4x4.json`](data/base_cases_4x4.json) stores them for reference and for the independent checks.

## Independent checks

```bash
ntwi-mldeg check             # run all independent checks
ntwi-mldeg check consistency # run a single check target
```

`check` runs the independent confirmations described in the paper. These rely on methods separate from the proofs (such as structural consistency and finite-field point counts) and are not part of the proofs themselves. By default, each target runs in seconds to a few minutes.

| Target          | Statements covered                                                                                                                                                                             |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `consistency`   | Sections 7.4, 7.5, 8.2: symmetry of Table 3, values for $K = 1$ and $K = 2$, sums of the weights                                                                                               |
| `recursion`     | Sections 7.4, 8.2: rank-three recursion recovers $W_{3,3}, W_{3,4}$, and rank-four recursion recovers $W_{4,2}, W_{4,3}$                                                                       |
| `w38`           | Computation 7.10: $K = 1, 2$ and symmetry with the proved weights for $K \le 7$; sums of the weights; $\sum_s V_8(s) = -7!$, $V_8(s) = 0$ for $s < 8$, $V_8(8) = -3\cdot 7!$                   |
| `w45`           | Computation 8.5: $K = 1, 2$ and symmetry with the proved weights for $K \le 4$; sums of the weights; $\sum_s V^{(4)}_5(s) = 4!$                                                                |
| `bases3`        | Section 7.3: the 12 base cases of Table 5 evaluated by two independent solvers                                                                                                                 |
| `direct`        | Section 7.3: direct evaluation of 150 strata encountered by the recursion                                                                                                                      |
| `bases4`        | Section 8.2: the 50 rank-four base cases evaluated from a second parametrization                                                                                                               |
| `degree0`       | Sections 7.4, 8.2: $\chi(X(M))$ for the 16 strata listed with ML degree 0 by Agostini et al.                                                                                                   |
| `binary`        | Corollaries 5.2, 5.3: $W_{2,J}$ from point counts over $\mathbb F_p$ with $\beta$ computed from its definition ($J \le 5$), and symmetry of $\mathrm{mldeg}(2\times J\times K)$ in $J$ and $K$ |
| `example42`     | Example 4.2: point counts for the line of structural zeros                                                                                                                                     |
| `counts34`      | Appendix A.1, Table 12: $W_{3,4}$ and $W_{4,3}$ from point counts over $\mathbb F_p$                                                                                                           |
| `counts35`      | Appendix A.2, Table 13: $W_{3,5}$ from point counts over $\mathbb F_q$, and the term $\rho(q)$                                                                                                 |
| `counts-bases3` | Appendix A.3: Euler characteristics of the rank-three base cases from point counts                                                                                                             |
| `counts-bases4` | Appendix A.4: Euler characteristics of the rank-four base cases from point counts                                                                                                              |

By default, the point-count checks (`counts*`) read precomputed counts from `data/counts_*.json`. Passing `--recount` recomputes them first, which takes hours for most targets (use `--procs N` to adjust parallelism). The 16 degree-0 strata are stored as matroids in [`data/strata_degree0.json`](data/strata_degree0.json).

## Repository layout

### Data (`data/`)

| File                                                                                                                                                                     | Contents                                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`data/weights.json`](data/weights.json)                                                                                                                                 | $W_{I,J}$ for the six pairs $(3,3), \dots, (3,7), (4,4)$ and for $(3,8)$, $(4,5)$ (Computations 7.10, 8.5), and the stratum sums $V_m$ of Tables 6, 7, 8, 10, and 11 |
| [`data/base_cases_10.json`](data/base_cases_10.json)                                                                                                                     | The 151 rank-three base cases on ten elements (lines, parameter count, $\chi$, solver used)                                                                          |
| [`data/base_cases_11.json`](data/base_cases_11.json)                                                                                                                     | The 16234 rank-three base cases on eleven elements, for $W_{3,8}$ (lines, $\chi$, method: exact or msolve)                                                           |
| [`data/base_cases_4x4.json`](data/base_cases_4x4.json)                                                                                                                   | The 50 rank-four base cases of Section 8.1 (lines, planes, $\chi$)                                                                                                   |
| [`data/base_cases_4x5.json`](data/base_cases_4x5.json)                                                                                                                   | The 46737 rank-four base cases for $W_{4,5}$ (lines, planes, $\chi$, method: exact or msolve)                                                                        |
| [`data/strata_degree0.json`](data/strata_degree0.json)                                                                                                                   | The 9 rank-three and 7 rank-four strata of Sections 7.4 and 8.2, with $\chi$ and rank-four point counts                                                              |
| [`data/counts_3x4.json`](data/counts_3x4.json), [`data/counts_3x5.json`](data/counts_3x5.json)                                                                           | Point counts for Appendices A.1 and A.2                                                                                                                              |
| [`data/counts_bases3.json`](data/counts_bases3.json), [`data/counts_bases3_ext.json`](data/counts_bases3_ext.json), [`data/counts_bases4.json`](data/counts_bases4.json) | Point counts for Appendices A.3 and A.4                                                                                                                              |

### Code (`ntwi_mldeg/`)

| Module                                           | Contents                                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`ntwi_mldeg/weights.py`](ntwi_mldeg/weights.py) | Stored weights, $W_{2,J}$ (Corollary 5.3), and $\mathrm{mldeg}$ evaluation (Theorem 2.1)                                                                                                                                                                                                                    |
| [`ntwi_mldeg/w33.py`](ntwi_mldeg/w33.py)         | Proposition 7.1 ($W_{3,3}$ by fibering over a column)                                                                                                                                                                                                                                                       |
| [`ntwi_mldeg/w34/`](ntwi_mldeg/w34)              | Section 7.2 ($W_{3,4}$): Lemmas 7.2 (`plane.py`) and 7.3 (`fibre.py`), arrangement $\mathcal A_2(v)$ and its 53 curves (`vplane.py`), 738 intersection points in 344 Galois orbits (`orbits.py`), assembly of $W_{3,4}$ and Table 4 (`assemble.py`), and verification of assembly assumptions (`checks.py`) |
| [`ntwi_mldeg/rank3/`](ntwi_mldeg/rank3)          | Section 7.3 ($W_{3,5}$–$W_{3,7}$, and $W_{3,8}$ from stored base values): deletion recursion (`recursion.py`), base cases (`bases.py`), $\chi$ from parametrizations (`param.py`, `nf.py`, and `general.py`), and point counts (`fpcount.py`, `pointcounts.py`)                                             |
| [`ntwi_mldeg/rank4/`](ntwi_mldeg/rank4)          | Section 8 ($W_{4,4}$; see above for $W_{4,5}$): deletion recursion (`recursion.py`), $\chi$ from a $\mathbb P^3$ parametrization (`param.py`), and point counts (`fpcount.py`)                                                                                                                              |
| [`ntwi_mldeg/counts/`](ntwi_mldeg/counts)        | Appendices A.1 and A.2: matrix point counts over $\mathbb F_p$ (`primes.py`) and $\mathbb F_q$ (`fq.py`), and analysis of the $3 \times 5$ counts (`three5.py`)                                                                                                                                             |
| [`ntwi_mldeg/derived.py`](ntwi_mldeg/derived.py) | Derived formulas and consistency checks that follow arithmetically from the weights                                                                                                                                                                                                                         |

All proof computations are exact. Values at irrational special points are evaluated over their residue fields $\mathbb Q[t]/(h)$, or—in `w34`—via reduction modulo a split prime after verifying that the reduction preserves all relevant incidences.

## Related

The case of a binary variable and determinantal formulas for the fitted values are treated in [hexagon:2611.00705](https://hexagonmath.org/2611.00705) and its companion repository [`ipf-binary-eliminant`](https://github.com/shankarsivarajan/ipf-binary-eliminant).
