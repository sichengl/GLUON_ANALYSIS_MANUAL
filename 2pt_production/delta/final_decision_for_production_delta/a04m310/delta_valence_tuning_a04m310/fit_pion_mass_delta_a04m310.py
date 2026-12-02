#a04m310 pion mass tuning, the fit (Sergey's plan): the pion mass at every bare mass that pion_point_delta_a04m310.py has measured, then the chiral fit
#(a M_pi)^2 = A (m - B) and the bare mass m at which the pion equals the sea pion of the ensemble in lattice units, a M_pi = TARGET_AMPI.
#Run anywhere with numpy (matplotlib for the two plots), read only apart from --out:
#    on Delta:        python3 fit_pion_mass_delta_a04m310.py
#    on the laptop:   python3 fit_pion_mass_delta_a04m310.py --data <folder with the pion_a04m310_point_m* folders> --out <folder>
#Steps, per bare mass: C(tau) = mean over the 8 t_src of a cfg (each file already averages its 4 spatial sources), real part; folded,
#C(tau) -> (C(tau) + C(T - tau)) / 2 for tau = 0 .. T/2; jackknife over the cfgs (one cfg left out per sample); cosh effective mass for the plot;
#fit of A cosh(M (T/2 - tau)) on FIT_TMIN .. FIT_TMAX (uncorrelated chi^2, errors of the full sample, the same weights in every jackknife sample).
#Then, per jackknife sample, the fit of (a M_pi)^2 against m: linear (Sergey's form), and quadratic as a check when there are 4 or more masses.
#Every mass uses the same cfgs (those complete at every mass), so a jackknife sample leaves out the same cfg everywhere.
import argparse
import glob
import os
import re
import numpy as np

#======== choices of the fit: all here ========
CSW = "1.03144"                     # c_SW of the runs to use (part of the folder name)
T = 192                             # time extent of the lattice
N_TSRC = 8                          # t_src per cfg in the setup: a cfg is used only when all of them are saved
FIT_TMIN, FIT_TMAX = 25, 80         # window of the cosh fit on the folded correlator (tau = 0 .. 96)
TARGET_AMPI = 0.068                 # sea pion of a04m310 in lattice units: 315 MeV x 0.04259 fm / 197.327 MeV fm (MILC, arXiv:1712.09262 Tables 1 and 9)
MASSES_IN_CHIRAL_FIT = None         # None: the masses complete on the most cfgs (a mass still running is shown, not fitted); or a list, e.g. [-0.020, -0.022, -0.024]

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str, default="/work/hdd/biqz/sliu54/2pt_production/a04m310_valence_tuning")    # out_dir of the setup
parser.add_argument("--out", type=str, default="/work/hdd/biqz/sliu54/2pt_production/a04m310_valence_tuning/fit")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
lines = []                                                       # the summary, printed and written to a text file at the end
def say(text=""):
    print(text)
    lines.append(text)


#======== read every file of every mass ========
corr_by_mass = {}                                                # bare mass -> {cfg: list of (T,) real correlators, one per t_src}
plaquette = {}                                                   # (mass, cfg) -> HYP plaquette (total)
max_imag = 0.0
for folder in sorted(glob.glob(f"{args.data}/pion_a04m310_point_m*_csw{CSW}")):
    mass = float(re.search(r"_m(-?[0-9.]+)_csw", os.path.basename(folder)).group(1))
    by_cfg = {}
    for name in sorted(glob.glob(f"{folder}/cfg*/pion_*_t*.npz")):
        d = np.load(name)
        corr = d["corr"]                                         # (T,) complex: C[tau] = C(t_src + tau), mean over the spatial sources
        cfg = int(d["cfg"])
        max_imag = max(max_imag, float(np.max(np.abs(corr.imag) / np.abs(corr.real))))
        by_cfg.setdefault(cfg, []).append(corr.real)
        plaquette[(mass, cfg)] = float(d["plaquette_hyp"][0])
    corr_by_mass[mass] = by_cfg
assert corr_by_mass, f"no folder pion_a04m310_point_m*_csw{CSW} in {args.data}"
masses = sorted(corr_by_mass)                                    # every mass found, lightest (most negative) first
say(f"masses found (c_SW {CSW}): {masses}")
for m in masses:
    say(f"    m = {m:+.4f}: {len(corr_by_mass[m])} cfgs with files, complete (all {N_TSRC} t_src): "
        f"{sorted(c for c, v in corr_by_mass[m].items() if len(v) == N_TSRC)}")
say(f"largest |Im C| / |Re C| of any number: {max_imag:.1e} (should be ~0: the pion correlator is real)")

#the masses of the chiral fit and their cfgs: the cfgs complete at every one of them, so that a jackknife sample leaves out the same cfg everywhere;
#a mass outside the fit uses its own complete cfgs
complete = {m: sorted(c for c, v in corr_by_mass[m].items() if len(v) == N_TSRC) for m in masses}
if MASSES_IN_CHIRAL_FIT is None:
    fit_masses = [m for m in masses if len(complete[m]) == max(len(v) for v in complete.values())]
else:
    fit_masses = sorted(MASSES_IN_CHIRAL_FIT)
assert all(m in masses for m in fit_masses), f"MASSES_IN_CHIRAL_FIT {fit_masses}: not all of them were measured ({masses})"
cfgs = sorted(set.intersection(*[set(complete[m]) for m in fit_masses]))
n_cfg = len(cfgs)
assert n_cfg >= 2, f"only {n_cfg} cfgs are complete at every mass of the fit {fit_masses}: not enough for a jackknife"
say(f"masses in the chiral fit: {fit_masses}; their common complete cfgs: {n_cfg}: {cfgs}")
cfgs_of = {m: (cfgs if m in fit_masses else complete[m]) for m in masses}
for m in masses:
    if m not in fit_masses:
        say(f"    m = {m:+.4f} is not in the chiral fit (shown with its own {len(complete[m])} complete cfgs)")

#plaquette check: the same cfg must give the same plaquette at every mass; two cfgs with the same plaquette would be the same gauge field
all_cfgs = sorted(set().union(*[set(complete[m]) for m in masses]))
for c in all_cfgs:
    p = [plaquette[(m, c)] for m in masses if (m, c) in plaquette]
    assert max(p) - min(p) < 1e-10, f"cfg {c}: different HYP plaquettes at different masses {p}"
plaq_cfg = np.array([[plaquette[(m, c)] for m in masses if (m, c) in plaquette][0] for c in all_cfgs])      # (number of cfgs,)
for i in range(len(all_cfgs)):
    for j in range(i + 1, len(all_cfgs)):
        if abs(plaq_cfg[i] - plaq_cfg[j]) < 1e-10:
            say(f"WARNING: cfgs {all_cfgs[i]} and {all_cfgs[j]} have the same HYP plaquette {plaq_cfg[i]:.12f}: probably the same gauge field")
say(f"mean HYP plaquette {plaq_cfg.mean():.9f} -> c_SW = P^(-3/4) = {plaq_cfg.mean()**-0.75:.6f} (runs used {CSW})")


#======== per mass: folded correlator, jackknife, effective mass, cosh fit ========
half = T // 2
taus = np.arange(half + 1)                                       # (half+1,): tau = 0 .. T/2
window = np.arange(FIT_TMIN, FIT_TMAX + 1)                       # (n_window,)

def cosh_meff(c):
    #cosh effective mass: c (half+1,) folded correlator -> (half,), M(tau) from C(tau) / C(tau + 1) = cosh(M (T/2 - tau)) / cosh(M (T/2 - tau - 1))
    out = np.full(half, np.nan)
    for tau in range(half):
        r = c[tau] / c[tau + 1]
        if not r > 1:
            continue
        lo, hi = 1e-8, 3.0                                       # the ratio grows with M: bisection
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if np.cosh(mid * (half - tau)) / np.cosh(mid * (half - tau - 1)) > r:
                hi = mid
            else:
                lo = mid
        out[tau] = 0.5 * (lo + hi)
    return out

def fit_cosh(c, sigma):
    #fit of A cosh(M (T/2 - tau)) to c on the window: c, sigma (n_window,) -> M, A, chi^2. A is linear: for each M its best value is
    #A(M) = sum(w c f) / sum(w f f), w = 1 / sigma^2, f = cosh(M (T/2 - tau)); M by a scan of chi^2(M), then a golden-section search around the best point
    w = 1.0 / sigma**2
    def chi2(M):
        f = np.cosh(M * (half - window))
        A = np.sum(w * c * f) / np.sum(w * f * f)
        return np.sum(w * (c - A * f)**2), A
    grid = np.linspace(0.005, 1.0, 400)
    k = int(np.argmin([chi2(M)[0] for M in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(100):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if chi2(a)[0] < chi2(b)[0]:
            hi = b
        else:
            lo = a
    M = 0.5 * (lo + hi)
    x2, A = chi2(M)
    return M, A, x2

def jk_error(samples):
    #jackknife error of the samples (n_cfg, ...) along axis 0
    n = len(samples)
    return np.sqrt((n - 1) / n * np.sum((samples - samples.mean(axis=0))**2, axis=0))

ampi_central = {}                                                # mass -> a M_pi of the full sample
ampi_jk = {}                                                     # mass -> (n_cfg,) a M_pi of the jackknife samples
meff_plot = {}                                                   # mass -> (central (half,), error (half,)) for the plot
say(f"\ncosh fit A cosh(M (T/2 - tau)) on tau {FIT_TMIN} .. {FIT_TMAX} ({len(window)} points, 2 parameters, uncorrelated chi^2)")
say(f"    {'m':>8s} {'kappa':>9s} {'a M_pi':>16s} {'chi2/dof':>9s} {'M_pi L':>7s}")
for m in masses:
    n = len(cfgs_of[m])                                                         # n_cfg for a mass in the chiral fit
    if n < 2:
        say(f"    {m:+8.4f}: only {n} complete cfgs, no fit")
        continue
    C = np.array([np.mean(corr_by_mass[m][c], axis=0) for c in cfgs_of[m]])    # (n, T): mean over the t_src of each cfg
    Cf = 0.5 * (C[:, taus] + C[:, (T - taus) % T])                              # (n, half+1): folded
    jk = (Cf.sum(axis=0) - Cf) / (n - 1)                                        # (n, half+1): jackknife samples
    center = Cf.mean(axis=0)                                                    # (half+1,)
    sigma = jk_error(jk)                                                        # (half+1,)
    M_c, A_c, x2 = fit_cosh(center[window], sigma[window])
    M_k = np.array([fit_cosh(jk[k][window], sigma[window])[0] for k in range(n)])         # (n,)
    ampi_central[m], ampi_jk[m] = M_c, M_k
    meff_k = np.array([cosh_meff(jk[k]) for k in range(n)])                    # (n, half)
    meff_plot[m] = (cosh_meff(center), jk_error(meff_k))
    say(f"    {m:+8.4f} {1 / (2 * (m + 4)):9.6f} {M_c:9.5f}({jk_error(M_k[:, None])[0]:.5f}) {x2 / (len(window) - 2):9.2f} {M_c * 64:7.2f}   ({n} cfgs)")
fitted = [m for m in masses if m in ampi_central]                # the masses with a pion mass (2 or more complete cfgs)


#======== chiral fit: (a M_pi)^2 against the bare mass, per jackknife sample ========
x = np.array(fit_masses)                                         # (n_m,)
y_c = np.array([ampi_central[m]**2 for m in fit_masses])         # (n_m,): (a M_pi)^2 of the full sample
y_k = np.array([ampi_jk[m]**2 for m in fit_masses]).T            # (n_cfg, n_m): of the jackknife samples
sig_y = jk_error(y_k)                                            # (n_m,)
w = 1.0 / sig_y**2
target2 = TARGET_AMPI**2
say(f"\nchiral fit of (a M_pi)^2 against m with masses {fit_masses}; target a M_pi = {TARGET_AMPI} ((a M_pi)^2 = {target2:.6f})")

def poly_fit(y, degree):
    #weighted least squares of y (n_m,) on 1, x, ..., x^degree: coefficients (degree+1,) from the constant up, and chi^2
    V = np.vander(x, degree + 1, increasing=True)                # (n_m, degree+1)
    coef = np.linalg.solve(V.T @ (w[:, None] * V), V.T @ (w * y))
    return coef, float(np.sum(w * (y - V @ coef)**2))

def mass_at_target(coef, guess):
    #the bare mass where the polynomial equals target2: the real root closest to guess
    roots = np.roots((coef - np.r_[target2, np.zeros(len(coef) - 1)])[::-1])
    roots = roots[np.abs(roots.imag) < 1e-12].real
    return float(roots[np.argmin(np.abs(roots - guess))]) if len(roots) else np.nan

results = {}                                                     # degree -> (central coefficients, jackknife coefficients (n_cfg, degree+1), m_target central, jackknife)
for degree, name in [(1, "linear (a M_pi)^2 = A (m - B)"), (2, "quadratic (check)")]:
    if len(x) < degree + 2:
        say(f"    {name}: needs at least {degree + 2} masses, {len(x)} in the fit -> not done")
        continue
    coef_c, x2 = poly_fit(y_c, degree)
    coef_k = np.array([poly_fit(y_k[k], degree)[0] for k in range(n_cfg)])        # (n_cfg, degree+1)
    guess = -coef_c[0] / coef_c[1]
    mt_c = mass_at_target(coef_c, guess)
    mt_k = np.array([mass_at_target(coef_k[k], mt_c) for k in range(n_cfg)])      # (n_cfg,)
    results[degree] = (coef_c, coef_k, mt_c, mt_k)
    say(f"    {name}: chi2/dof {x2 / (len(x) - degree - 1):.2f} (uncorrelated: the masses share the cfgs)")
    if degree == 1:
        A_c, B_c = coef_c[1], -coef_c[0] / coef_c[1]
        A_k, B_k = coef_k[:, 1], -coef_k[:, 0] / coef_k[:, 1]
        say(f"        A = {A_c:.5f}({jk_error(A_k[:, None])[0]:.5f}),  B = m_crit = {B_c:+.5f}({jk_error(B_k[:, None])[0]:.5f})  "
            f"(kappa_crit = {1 / (2 * (B_c + 4)):.6f})")
    else:
        say(f"        coefficients (constant, m, m^2): {coef_c}")
    say(f"        bare mass at a M_pi = {TARGET_AMPI}: m = {mt_c:+.5f}({jk_error(mt_k[:, None])[0]:.5f})  (kappa = {1 / (2 * (mt_c + 4)):.6f})")
    if not (x.min() <= mt_c <= x.max()):
        say(f"        NOTE: this m lies outside the measured masses {x.min()} .. {x.max()} (an extrapolation): add a mass on the other side")


#======== plots ========
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    say("\nno matplotlib here: plots skipped (run on the laptop for them)")
if plt is not None:
    #effective masses, with the cosh fit result as a band over the fit window
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, m in enumerate(fitted):
        cen, err = meff_plot[m]
        color = f"C{i}"
        ax.errorbar(np.arange(half) + 0.04 * i, cen, err, fmt="o", ms=2.5, color=color, label=f"m = {m:+.4f}: a M_pi = {ampi_central[m]:.5f}")
        e = jk_error(ampi_jk[m][:, None])[0]
        ax.fill_between(window, ampi_central[m] - e, ampi_central[m] + e, color=color, alpha=0.3)
    ax.axhline(TARGET_AMPI, color="k", ls="--", lw=1, label=f"target a M_pi = {TARGET_AMPI}")
    ax.set_xlabel("tau")
    ax.set_ylabel("cosh effective mass")
    ax.set_title(f"a04m310 pion, point source and sink, c_SW {CSW}, {n_cfg} cfgs; bands: fit on {FIT_TMIN}-{FIT_TMAX}")
    lo = min([np.nanmin(meff_plot[m][0][FIT_TMIN // 2:]) for m in fitted] + [TARGET_AMPI])      # the target line stays visible
    hi = max(np.nanmax(meff_plot[m][0][FIT_TMIN // 2:]) for m in fitted)
    ax.set_ylim(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{args.out}/meff_a04m310_csw{CSW}.png", dpi=150)

    #chiral fit: every measured mass (open symbols: not in the fit), the fits with their jackknife bands, the target and the bare mass found
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in fitted:
        e = jk_error((ampi_jk[m]**2)[:, None])[0]
        ax.errorbar(m, ampi_central[m]**2, e, fmt="o", color="C0", mfc="C0" if m in fit_masses else "none")
    xx = np.linspace(np.nanmin([min(masses)] + [r[2] for r in results.values()]) - 0.002, max(masses) + 0.002, 200)    # (200,)
    for degree, color in [(1, "C1"), (2, "C2")]:
        if degree not in results:
            continue
        coef_c, coef_k, mt_c, mt_k = results[degree]
        V = np.vander(xx, degree + 1, increasing=True)          # (200, degree+1)
        band = jk_error((coef_k @ V.T))                          # (200,)
        ax.plot(xx, V @ coef_c, color=color, label=f"{'linear' if degree == 1 else 'quadratic'}: m = {mt_c:+.5f}({jk_error(mt_k[:, None])[0]:.5f})")
        ax.fill_between(xx, V @ coef_c - band, V @ coef_c + band, color=color, alpha=0.25)
        ax.axvline(mt_c, color=color, ls=":", lw=1)
    ax.axhline(target2, color="k", ls="--", lw=1, label=f"target (a M_pi)^2 = {TARGET_AMPI}^2")
    ax.set_xlabel("bare light mass m")
    ax.set_ylabel("(a M_pi)^2")
    ax.set_title(f"a04m310 chiral fit, c_SW {CSW}, {n_cfg} cfgs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{args.out}/chiral_fit_a04m310_csw{CSW}.png", dpi=150)
    say(f"\nplots: {args.out}/meff_a04m310_csw{CSW}.png, {args.out}/chiral_fit_a04m310_csw{CSW}.png")

with open(f"{args.out}/summary_a04m310_csw{CSW}.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"summary: {args.out}/summary_a04m310_csw{CSW}.txt")
