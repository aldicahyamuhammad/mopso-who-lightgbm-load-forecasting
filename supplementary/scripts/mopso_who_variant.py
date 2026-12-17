"""Diagnostic variants of the sequential MOPSO-WHO scheme (post hoc, not part of the original design).

The two shortfalls named in the manuscript are tested separately and together:
  * archive-preserving hand-over: the WHO stage starts from the external MOPSO archive (merged with the
    non-dominated personal bests) instead of rebuilding its archive from the personal bests only;
  * duplicate rejection: a candidate whose decoded configuration was already evaluated in the run is
    moved by a small Gaussian step (sd 0.05 in the unit cube, up to 50 tries, then a uniform draw)
    before it is evaluated, so every one of the 100 evaluations is a distinct configuration.
The MOPSO and WHO update rules are copied from cells 20 and 22 of the authors' notebook without other
changes; the perturbation uses its own random streams (seed + 10_000 and seed + 20_000), so a run follows the original
trajectory until its first duplicate.
"""
import numpy as np, pandas as pd


def make_variants(g):
    KEYS, decode, f_eval = g["KEYS"], g["decode"], g["f_eval"]
    norm_F, pareto_mask, crowding, dominates = g["norm_F"], g["pareto_mask"], g["crowding"], g["dominates"]

    def key_of(p):
        return tuple(round(float(p[k]), 12) for k in KEYS)

    def make_ev(seed, log, seen, dedup, pseed):
        prng = np.random.default_rng(pseed)

        def ev(x, it):
            x = np.asarray(x, float).copy()
            p = decode(x); k = key_of(p)
            if dedup and k in seen:
                for _ in range(50):
                    x = np.clip(x + prng.normal(0, 0.05, len(x)), 0, 1)
                    p = decode(x); k = key_of(p)
                    if k not in seen:
                        break
                else:
                    while k in seen:
                        x = prng.random(len(x)); p = decode(x); k = key_of(p)
            seen.add(k)
            row = f_eval(p, seed); row["iter"] = it; log.append(row)
            return x, norm_F(row["rmse"], row["leaves"])[0]
        return ev

    def mopso_v(seed, n_iter, dedup, log, seen, n_particles=10, archive_max=20, w_hi=0.9, w_lo=0.4, c1=1.5, c2=1.5):
        rng = np.random.default_rng(seed); D = len(KEYS)
        X = rng.random((n_particles, D)); V = np.zeros_like(X)
        ev = make_ev(seed, log, seen, dedup, seed + 10_000)
        F = np.zeros((n_particles, 2))
        for i in range(n_particles):
            X[i], F[i] = ev(X[i], 0)
        pbX, pbF = X.copy(), F.copy()
        m = pareto_mask(F); AX, AF = X[m].copy(), F[m].copy()
        for it in range(1, n_iter + 1):
            w = w_hi - (w_hi - w_lo) * (it - 1) / max(n_iter - 1, 1)
            for i in range(len(X)):
                cd = crowding(AF)
                a, b = rng.integers(len(AX), size=2)
                gb = AX[a] if cd[a] >= cd[b] else AX[b]
                r1, r2 = rng.random(D), rng.random(D)
                V[i] = w * V[i] + c1 * r1 * (pbX[i] - X[i]) + c2 * r2 * (gb - X[i])
                X[i] = X[i] + V[i]
                out = (X[i] < 0) | (X[i] > 1)
                X[i] = np.clip(X[i], 0, 1); V[i][out] *= -0.5
                X[i], F[i] = ev(X[i], it)
                if dominates(F[i], pbF[i]) or (not dominates(pbF[i], F[i]) and rng.random() < 0.5):
                    pbX[i], pbF[i] = X[i].copy(), F[i].copy()
                AX = np.vstack([AX, X[i]]); AF = np.vstack([AF, F[i]])
                m = pareto_mask(AF); AX, AF = AX[m], AF[m]
                while len(AX) > archive_max:
                    k = int(np.argmin(crowding(AF)))
                    keep = np.ones(len(AX), bool); keep[k] = False
                    AX, AF = AX[keep], AF[keep]
        return AX, AF, pbX, pbF

    def who_v(seed, n_iter, dedup, log, seen, X0, F0, A0=None, n_horses=10, n_groups=3, archive_max=20, PC=0.13):
        rng = np.random.default_rng(seed); D = len(KEYS)
        ev = make_ev(seed, log, seen, dedup, seed + 20_000)
        X = np.array(X0, float); F = np.array(F0, float)
        grp = np.arange(n_horses) % n_groups
        if A0 is None:
            m = pareto_mask(F); AX, AF = X[m].copy(), F[m].copy()
        else:
            AX = np.vstack([A0[0], X]); AF = np.vstack([A0[1], F])
            m = pareto_mask(AF); AX, AF = AX[m], AF[m]
            while len(AX) > archive_max:
                k = int(np.argmin(crowding(AF)))
                keep = np.ones(len(AX), bool); keep[k] = False
                AX, AF = AX[keep], AF[keep]

        def leaders():
            st = {}
            for gg in range(n_groups):
                idx = np.where(grp == gg)[0]
                sc = np.array([sum(dominates(F[j], F[i]) for j in idx if j != i) for i in idx])
                st[gg] = int(rng.choice(idx[sc == sc.min()]))
            return st

        def zvec(tdr):
            P = rng.random(D) < tdr; idx = ~P
            return rng.random() * idx + rng.random(D) * (~idx)

        for it in range(1, n_iter + 1):
            tdr = 1 - it / n_iter
            st = leaders(); stset = set(st.values())
            cd = crowding(AF); a, b = rng.integers(len(AX), size=2)
            WH = AX[a] if cd[a] >= cd[b] else AX[b]
            Xn = X.copy()
            for i in range(n_horses):
                gg = grp[i]; z = zvec(tdr); R = rng.uniform(-2, 2, D)
                if i == st[gg]:
                    sgn = 1 if rng.random() > 0.5 else -1
                    Xn[i] = 2 * z * np.cos(2 * np.pi * R * z) * (WH - X[i]) + sgn * WH
                elif rng.random() < PC:
                    pool = [j for j in range(n_horses) if grp[j] != gg and j not in stset]
                    if len(pool) >= 2:
                        j, k = rng.choice(pool, 2, replace=False)
                        Xn[i] = (X[j] + X[k]) / 2
                    else:
                        s = X[st[gg]]
                        Xn[i] = 2 * z * np.cos(2 * np.pi * R * z) * (s - X[i]) + s
                else:
                    s = X[st[gg]]
                    Xn[i] = 2 * z * np.cos(2 * np.pi * R * z) * (s - X[i]) + s
            Xn = np.clip(Xn, 0, 1)
            for i in range(n_horses):
                Xn[i], fn = ev(Xn[i], it)
                if not dominates(F[i], fn):
                    X[i], F[i] = Xn[i].copy(), fn
                AX = np.vstack([AX, Xn[i]]); AF = np.vstack([AF, fn])
                m = pareto_mask(AF); AX, AF = AX[m], AF[m]
                while len(AX) > archive_max:
                    k = int(np.argmin(crowding(AF)))
                    keep = np.ones(len(AX), bool); keep[k] = False
                    AX, AF = AX[keep], AF[keep]

    def run_seq_variant(seed, keep_archive, dedup, n_mopso_iter=5, n_who_iter=4):
        log, seen = [], set()
        AX, AF, pbX, pbF = mopso_v(seed, n_mopso_iter, dedup, log, seen)
        who_v(seed, n_who_iter, dedup, log, seen, pbX, pbF, A0=(AX, AF) if keep_archive else None)
        return pd.DataFrame(log)

    return run_seq_variant
