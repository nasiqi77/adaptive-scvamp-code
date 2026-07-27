#!/usr/bin/env python3
"""Build the arXiv-figure data files from the stored ESSS results .npz (the
1000-trial SNR sweep is reused verbatim; only the cheap fixed-start panels are
(re)computed here):

  * MSE-vs-iteration convergence curves (oracle / frozen / adaptive) under the
    same fixed-mismatched-start conditions as the parameter-recovery panel;
  * for one-bit CS, the parameter-recovery panel is recomputed at a shorter
    horizon (--niter-1bit, default 40) so both iteration panels share it.

NMSE = mean((x-xhat)^2)/mean(x^2), averaged over --trials Monte-Carlo runs.

Writes arxiv_lin.npz and arxiv_1bit.npz next to this script; the ESSS
result .npz files are left unchanged.
"""
import os
import argparse
import numpy as np

import adaptive_scvamp_linear as L
import adaptive_scvamp_1bit as B


def conv_linear(trials, n_iter, seed=1234):
    seeds = np.random.SeedSequence(seed).spawn(trials)
    O, F, A = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x, Amat, y, nv = L.gen_linear(rng, L.N, L.M, L.RHO_TRUE, L.SX_TRUE, L.SNR_A)
        sp = np.mean(x**2)
        mo, _ = L.run_scvamp(y, Amat, x, L.RHO_TRUE, L.SX_TRUE, nv, False, 1.0, n_iter)
        mf, _ = L.run_scvamp(y, Amat, x, L.RHO0_A, L.SX0_A, L.NVSC0_A * nv, False, 1.0, n_iter)
        ma, _ = L.run_scvamp(y, Amat, x, L.RHO0_A, L.SX0_A, L.NVSC0_A * nv, True, 1.0, n_iter)
        O.append(mo / sp); F.append(mf / sp); A.append(ma / sp)
    return np.mean(O, 0), np.mean(F, 0), np.mean(A, 0)


def _gen_1bit_x(rng):
    """gen_1bit but also return the true signal x (needed for NMSE)."""
    rmin = min(B.M, B.N)
    x = (rng.random(B.N) < B.RHO_TRUE) * np.sqrt(B.SX_TRUE_A) * rng.standard_normal(B.N)
    U, _ = np.linalg.qr(rng.standard_normal((B.M, B.M)))
    V, _ = np.linalg.qr(rng.standard_normal((B.N, B.N)))
    Vx = V.T @ x
    z = U @ np.concatenate([Vx[:rmin], np.zeros(B.M - rmin)])
    y = np.sign(z + np.sqrt(B.SW2) * rng.standard_normal(B.M)); y[y == 0] = 1
    return x, U, V, y


def conv_1bit(trials, n_iter, seed=5678):
    seeds = np.random.SeedSequence(seed).spawn(trials)
    O, F, A = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x, U, V, y = _gen_1bit_x(rng)
        mo, _ = B.run_1bit(y, U, V, x, B.RHO_TRUE, B.SX_TRUE_A, B.SW2, False, 1.0, n_iter)
        mf, _ = B.run_1bit(y, U, V, x, B.RHO0_A, B.SX0_A, B.SW2, False, 1.0, n_iter)
        ma, _ = B.run_1bit(y, U, V, x, B.RHO0_A, B.SX0_A, B.SW2, True, B.EM_DAMP, n_iter)
        O.append(mo); F.append(mf); A.append(ma)   # run_1bit already returns NMSE
    return np.mean(O, 0), np.mean(F, 0), np.mean(A, 0)


def partA_1bit(trials, n_iter, seed=9012):
    """Recompute the one-bit parameter-recovery panel at a shorter horizon."""
    seeds = np.random.SeedSequence(seed).spawn(trials)
    PA = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        y, U, V = B.gen_1bit(rng, B.N, B.M, B.RHO_TRUE, B.SX_TRUE_A, B.SW2)
        _, ph = B.run_1bit(y, U, V, np.zeros(B.N), B.RHO0_A, B.SX0_A, B.SW2,
                           True, B.EM_DAMP, n_iter)
        PA.append(ph / np.array([B.RHO_TRUE, B.SX_TRUE_A]))
    PA = np.stack(PA, axis=2)
    return PA.mean(axis=2), PA.std(axis=2, ddof=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--niter-1bit", type=int, default=40,
                    help="iteration horizon for the one-bit fixed-start panels")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))

    # ---- linear: param recovery (25 iters) reused from ESSS npz; add conv ----
    dl = dict(np.load(os.path.join(here, "adaptive_scvamp_linear_results.npz")))
    co, cf, ca = conv_linear(args.trials, L.N_ITER)
    np.savez(os.path.join(here, "arxiv_lin.npz"),
             p1m=dl["p1m"], p1s=dl["p1s"], p05m=dl["p05m"], n_iter=L.N_ITER,
             conv_o=co, conv_f=cf, conv_a=ca,
             snr_list=dl["snr_list"], nmse_o=dl["nmse_o"],
             la_m=dl["la_m"], la_lo=dl["la_lo"], la_hi=dl["la_hi"],
             lf_m=dl["lf_m"], lf_lo=dl["lf_lo"], lf_hi=dl["lf_hi"])
    print(f"arxiv_lin.npz: conv end o/f/a = {co[-1]:.3e}/{cf[-1]:.3e}/{ca[-1]:.3e}")

    # ---- one-bit: recompute param recovery + conv at niter-1bit; SNR reused ----
    db = dict(np.load(os.path.join(here, "adaptive_scvamp_1bit_results.npz")))
    ni = args.niter_1bit
    pAm, pAs = partA_1bit(args.trials, ni)
    co, cf, ca = conv_1bit(args.trials, ni)
    np.savez(os.path.join(here, "arxiv_1bit.npz"),
             pAm=pAm, pAs=pAs, n_iter=ni,
             conv_o=co, conv_f=cf, conv_a=ca,
             snr_list=db["snr_list"], nmse_o=db["nmse_o"],
             la_m=db["la_m"], la_lo=db["la_lo"], la_hi=db["la_hi"],
             lf_m=db["lf_m"], lf_lo=db["lf_lo"], lf_hi=db["lf_hi"])
    print(f"arxiv_1bit.npz (n_iter={ni}): param end rho/sx2={pAm[-1,0]:.2f}/{pAm[-1,1]:.2f}, "
          f"conv end o/f/a = {co[-1]:.3e}/{cf[-1]:.3e}/{ca[-1]:.3e}")


if __name__ == "__main__":
    main()
