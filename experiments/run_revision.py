#!/usr/bin/env python3
"""Additional measurements added in the revision of the SC-ABE article.

Writes results/revision.json.  Sections:
  tight_bound   exhaustive check of the exact worst-case cover size 2(b-1)d - b (d >= 2)
  same_intervals  mean cover size AND mean recipient count of the SAME random intervals (per universe size)
  timing        one timing protocol (median of repeated runs of the same function) for both parameter sets
  noise         decryption-noise margin of the stand-in IBE (measured) and a core-SVP estimate of the LWE instance
  packing       key size and noise margin when t key bits are packed into one column
Usage:  python experiments/run_revision.py [--quick]
"""
import argparse, json, math, os, random, statistics, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from scabe import IBE, SCABE, cover, prime_below  # noqa: E402

SEED = 2026
KAPPA = 128


# ---------------------------------------------------------------- tight bound
def tight_bound():
    rows = []
    for (b, d) in [(2, 2), (2, 4), (2, 6), (2, 8), (2, 9), (3, 3), (3, 4), (3, 5), (4, 2), (4, 3), (4, 4),
                   (5, 3), (6, 3), (8, 2), (8, 3), (16, 2)]:
        L = b ** d
        worst = 0
        for a in range(L):
            for c in range(a, L):
                if a == 0 and c == L - 1:
                    continue                      # whole universe: single root node
                worst = max(worst, len(cover(a, c, b, d)))
        rows.append(dict(b=b, d=d, L=L, worst=worst, tight=2 * (b - 1) * d - b, old=2 * (b - 1) * d,
                         equal=(worst == 2 * (b - 1) * d - b)))
    return rows


# ---------------------------------------------------- identical sampled intervals
def same_intervals(trials):
    out = []
    for d in [6, 10, 14, 18, 20, 22, 26, 30]:
        L = 2 ** d
        random.seed(SEED if d == 20 else SEED + d)
        covs, recs = [], []
        for _ in range(trials):
            v = sorted(random.sample(range(L - 1), 2))
            a, c = v[0], v[1]          # identical to rand_runs(1, L) of run_experiments.py
            covs.append(len(cover(a, c, 2, d)))
            recs.append(c - a + 1)
        out.append(dict(d=d, trials=trials, mean_cover=float(np.mean(covs)), max_cover=int(max(covs)),
                        mean_recipients=float(np.mean(recs)), ratio=float(np.mean(recs) / np.mean(covs))))
    return out


# ------------------------------------------------------------------------ timing
def timing(reps):
    res = {}
    rng = np.random.default_rng(SEED)
    for name, (n, qb) in {"P1": (256, 16), "P2": (512, 20)}.items():
        q = prime_below(2 ** qb)
        ibe = IBE(n, q, KAPPA, seed=SEED)
        t = time.perf_counter(); ibe.setup(); t_setup = time.perf_counter() - t
        kg = []
        for r in range(max(5, reps // 3)):
            t = time.perf_counter(); E = ibe.keygen(1000 + r); kg.append(time.perf_counter() - t)
        sc = SCABE(2, 20, ibe, seed=SEED)
        mu = rng.integers(0, 2, KAPPA)
        sc.encrypt_nodes([(20, 1)], mu)                          # warm-up
        series = []
        for N in [1, 2, 4, 8, 16, 32, 64]:
            P = [(20, 5 * i + 1) for i in range(N)]
            ts = []
            for _ in range(reps):
                t = time.perf_counter(); sc.encrypt_nodes(P, mu); ts.append(time.perf_counter() - t)
            series.append(dict(N=N, ms=1000 * statistics.median(ts)))
        per_node = series[-1]["ms"] / 64                          # slope-style per-node cost (N=64)
        K = rng.integers(0, 2, KAPPA)
        ct = ibe.enc(77, K); E7 = ibe.keygen(77)
        dc = []
        for _ in range(reps):
            t = time.perf_counter(); out = ibe.dec(E7, ct); dc.append(time.perf_counter() - t)
        assert np.array_equal(out, K)
        res[name] = dict(n=n, qbits=qb, setup_s=t_setup, keygen_ms=1000 * statistics.median(kg),
                         enc_node_ms=per_node, dec_ms=1000 * statistics.median(dc), series=series, reps=reps)
    return res


# ----------------------------------------------------------------------- noise
def qfun(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def delta_beta(beta):
    return ((math.pi * beta) ** (1 / beta) * beta / (2 * math.pi * math.e)) ** (1 / (2 * (beta - 1)))


def core_svp(n, q, sigma, m_max):
    """Smallest block size beta of the primal uSVP attack (uniform secret, Q-ary embedding of dimension m+1,
    volume q^(m-n)); optimised over the number of samples m <= m_max.  Core-SVP exponents 0.292 / 0.265."""
    best = None
    for m in range(n + 50, min(m_max, 4 * n) + 1, 16):
        d = m + 1
        lq = (m - n) * math.log(q)
        for beta in range(60, d):
            lhs = math.log(sigma * math.sqrt(beta))
            rhs = (2 * beta - d - 1) * math.log(delta_beta(beta)) + lq / d
            if lhs <= rhs:
                if best is None or beta < best[0]:
                    best = (beta, m)
                break
    beta, m = best
    return dict(beta=beta, m=m, classical_bits=0.292 * beta, quantum_bits=0.265 * beta)


def noise(trials):
    res = {}
    rng = np.random.default_rng(SEED + 1)
    for name, (n, qb) in {"P1": (256, 16), "P2": (512, 20), "P3": (1024, 24)}.items():
        q = prime_below(2 ** qb)
        k = q.bit_length(); w = n * k; mb = 2 * n; mt = mb + w
        sigma = 3.2
        # analytic: |e_j|^2 ~ mb*w/3*(1/2)... use the exact second moment of  [-R z; z]  for R in {-1,0,1} (var 2/3), z bits (mean 1/2)
        e2 = mb * (w / 2) * (2 / 3) + w / 2           # E|R z|^2 = mb * (w/2) * 2/3 ;  |z|^2 = w/2
        std = sigma * math.sqrt(e2 + 1)
        row = dict(n=n, q=q, qbits=qb, mt=mt, sigma=sigma, e2=e2, std_analytic=std,
                   margin_sigma=(q / 4) / std, per_bit_fail=2 * qfun((q / 4) / std),
                   key_fail=1 - (1 - 2 * qfun((q / 4) / std)) ** KAPPA)
        if name in ("P1", "P2"):
            ibe = IBE(n, q, KAPPA, seed=SEED); ibe.setup()
            E = ibe.keygen(5)
            res_all = []
            for _ in range(trials):
                K = rng.integers(0, 2, KAPPA)
                c0, c1 = ibe.enc(5, K)
                v = (c0 - E.T @ c1) % q
                r = (v - K * (q // 2)) % q
                r = np.where(r > q // 2, r - q, r)
                res_all.append(r)
            r = np.concatenate(res_all).astype(float)
            row["std_measured"] = float(r.std()); row["max_abs_measured"] = float(np.abs(r).max())
            row["samples"] = int(r.size)
            row["margin_measured_sigma"] = (q / 4) / float(r.std())
        row["svp"] = core_svp(n, q, sigma, mt)
        res[name] = row
    return res


# ---------------------------------------------------------------------- packing
def packing():
    n, qb = 512, 20
    q = prime_below(2 ** qb)
    k = q.bit_length(); w = n * k; mb = 2 * n; mt = mb + w
    e2 = mb * (w / 2) * (2 / 3) + w / 2
    std = 3.2 * math.sqrt(e2 + 1)
    rows = []
    for t in [1, 2, 3, 4]:
        thr = q / (2 ** (t + 1))
        cols = KAPPA // t
        key_node_mib = 2 * cols * mt * qb / 8 / 2 ** 20           # adaptive profile (x2)
        rows.append(dict(t=t, columns=cols, threshold=thr, margin_sigma=thr / std,
                         per_symbol_fail=2 * qfun(thr / std), key_node_mib=key_node_mib,
                         key_attr_mib=21 * key_node_mib))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "revision.json"))
    a = ap.parse_args()
    T = 20 if a.quick else 300
    out = {}
    out["tight_bound"] = tight_bound(); print("tight", out["tight_bound"], flush=True)
    out["same_intervals"] = same_intervals(T); print("same", out["same_intervals"], flush=True)
    out["timing"] = timing(5 if a.quick else 21); print("timing", {k: (v['enc_node_ms'], v['keygen_ms'], v['dec_ms']) for k, v in out['timing'].items()}, flush=True)
    out["noise"] = noise(3 if a.quick else 10); print("noise", json.dumps(out["noise"], indent=1), flush=True)
    out["packing"] = packing(); print("packing", out["packing"], flush=True)
    out["env"] = dict(python=sys.version.split()[0], numpy=np.__version__, cpus=os.cpu_count())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
