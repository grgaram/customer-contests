"""The baseline of the paper (round 24): estimates from changes within firms (jmp_within.py), rounded as in the text.
x = 0.79 (0.058), delta = 0.017 (0.0089) a quarter, alpha = 0.62 (0.124); theta = 2.66, at which the steady-state margin
equals the gross margin of firms founded 41+ years before (33.6%, Compustat); beta = 0.99.
GMM covariance of (x, delta, alpha) at the unrounded estimates (0.7871, 0.0171, 0.6230)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jmp_loyal as jl

X, DELTA, ALPHA, THETA, BETA = 0.79, 0.017, 0.62, 2.66, 0.99
L_REF = 0.336                                   # gross margin of firms founded 41+ years before (Compustat 1980-2024)
P = jl.Params(theta=THETA, beta=BETA, delta=DELTA, alpha=ALPHA, x=X)
EST = np.array([0.7871, 0.0171, 0.6230])
SE = np.array([0.0582, 0.0089, 0.1239])
COV = np.array([[3.383596e-03, -1.920156e-05, -5.314061e-03],
                [-1.920156e-05, 7.955456e-05, 3.259511e-04],
                [-5.314061e-03, 3.259511e-04, 1.533965e-02]])
ADV_SHARE = 0.148                               # advertising / SG&A excluding R&D at those firms
LEVELS = dict(adv=0.028, sga_xrd=0.190, gm=0.336, opm=0.154)   # opm: operating margin before R&D and depreciation
OLD = jl.Params(theta=6.0, beta=0.99, delta=0.0063, alpha=0.79, x=0.73)   # the estimates of rounds 19-23 (cross-cohort gaps)


def theta_for(L_ref, x, delta, alpha, beta=BETA):
    k = beta * delta / (1 - beta * (1 - delta)) * x * (1 - alpha)
    return (1 / L_ref + k) / (1 + k)


def draws(n=5000, seed=24):
    """Draws of (x, delta, alpha) from the GMM covariance, theta re-solved for the margin in each draw."""
    rng = np.random.default_rng(seed); Z = rng.multivariate_normal(EST, COV, 3 * n)
    ok = (Z[:, 0] > 0.03) & (Z[:, 0] < 0.97) & (Z[:, 1] > 5e-4) & (Z[:, 1] < 0.24) & (Z[:, 2] > 0.005) & (Z[:, 2] < 0.999)
    Z = Z[ok][:n]
    return [jl.Params(theta=theta_for(L_REF, z[0], z[1], z[2]), beta=BETA, x=z[0], delta=z[1], alpha=z[2]) for z in Z]


def chis(p=P):
    return dict(alpha=-1 / (p.theta - 1) - p.kappa * p.x, alpha_pass=-1 / (p.theta - 1), theta=1 - p.alpha * p.kappa * p.x, theta_pass=1.0,
                Z=1 + p.alpha * p.theta / ((p.theta - 1) * (1 - p.alpha)))
