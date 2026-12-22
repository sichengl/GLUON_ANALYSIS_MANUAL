#Checks of the final a09m310 2pt test (final_glu_xyz_test_a09m310_streame_frontier.sh). Usage: python3 compare_final_glu_xyz_a09m310_frontier.py <job folder>
#Every check prints PASS or REVIEW with its number and limit; the exit code is 0 only if all pass. The limits were fixed before the run.
#  1 log       every solve converged, theta after both gauge fixings, the restart of the y run used the saved t_src
#  2 files     14 files per direction, all pairs, finite, the GLU file was read
#  3 arm E     z, forward: the same field, sources and correlators as arm E of the six-arm test (job 6208988)
#  4 x, y, z   the unboosted smearing does not know the boost direction: at the same lattice momenta p_f, p_i the three runs must agree
#  5 boost     the boosted smearing: x and y against z on this one cfg (statistical, only a wrong sign or axis of the boost would fail)
#  6 times     seconds per source and what they mean for the production
import glob
import re
import sys
import numpy as np
import h5py

out = sys.argv[1]
cfg = 210
tsep_check = 12                 #limits apply to tsep 0..12; later tsep are printed only (the signal is gone, the solver precision shows)
limit_arm_E = 1e-5              #largest |difference| / |arm E|: arm E read a GLU field from slightly different input links (row projection, ~1e-7)
limit_xyz = 1e-6                #largest |difference| / |plain 2pt at the same p_f|
limit_boost = 0.5               #largest |C_x / C_z - 1| at tsep 1-3, pz 2-6
limit_theta = 2e-12             #fixingOVR stops at 1e-12
directions = ["z", "x", "y"]
cases = ["forward", "sym_0xi", "sym_non0xi", "asy_0xi", "asy_non0xi", "Equal_energy_perp_q", "plain"]
all_pass = True

def report(name, ok, text):
    global all_pass
    all_pass = all_pass and bool(ok)
    print(f"{'PASS  ' if ok else 'REVIEW'} {name}: {text}", flush=True)

#files of one direction: (direction, case, particle) -> open h5 file
files = {}
for d in directions:
    for case in cases:
        for particle in ["pion", "proton"]:
            found = glob.glob(f"{out}/direction_{d}/*_GEVP_sepq_*/cfg{cfg}/{particle}_*_GEVP_sepq_pair_{case}_phyp_*_cfg{cfg}.h5")
            if len(found) == 1:
                files[d, case, particle] = h5py.File(found[0], "r")


#======== 1 log ========
print("\n1 LOG")
solve = re.compile(r"GCR: Convergence at (\d+) iterations,(?: n = \d+,)? L2 relative residual: iterated = (\S+), true = (\S+) \(requested = (\S+)\)")
times = {}
for name in ["direction_z", "direction_x", "direction_y_first", "direction_y_second"]:
    try:
        log = open(f"{out}/flux_logs/{name}.log", errors="replace").read()
    except OSError:
        report(name, False, "no log")
        continue
    solves = [(int(a), float(c) / float(r)) for a, b, c, r in solve.findall(log)]
    maxiter = log.count("WARNING: Exceeded maximum iterations")
    thetas = [float(t) for t in re.findall(r"COULOMB GAUGE FIXING \(.*?\): \S+ secs, theta (\S+)", log)]
    fix_secs = [float(t) for t in re.findall(r"COULOMB GAUGE FIXING \(.*?\): (\S+) secs", log)]
    times[name] = dict(source=[float(t) for t in re.findall(r"UNTIL CONTRACTION: (\S+) secs", log)], save=[float(t) for t in re.findall(r"SAVE T_SRC \d+: (\S+) secs", log)],
                       merge=[float(t) for t in re.findall(r"SAVING SECTION:(\S+) secs", log)])
    n_source = len(times[name]["source"])
    ok = len(solves) >= 36 * n_source > 0 and maxiter == 0 and max(r for it, r in solves) <= 1
    report(f"{name} solves", ok, f"{len(solves)} solves in {n_source} sources, iterations mean {np.mean([it for it, r in solves] or [0]):.1f} max {max([it for it, r in solves] or [0])}, "
                                 f"worst true / requested residual {max([r for it, r in solves] or [np.nan]):.3f}, maxiter hits {maxiter}")
    report(f"{name} theta", len(thetas) == 2 and max(thetas) <= limit_theta, f"after the fixing of the GLU field and after HYP: {thetas}, {fix_secs} s (limit {limit_theta})")
    if name != "direction_y_first":
        report(f"{name} finished", f"END CFG #{cfg}" in log, "END CFG found" if f"END CFG #{cfg}" in log else "no END CFG line")
    if name == "direction_y_second":
        skipped = len(re.findall(r"SKIP T_SRC", log))
        report("y restart", skipped >= 1 and skipped * 8 + n_source == 32, f"{skipped} t_src taken from the cancelled run, {n_source} sources computed again (together 32)")


#======== 2 files ========
print("\n2 FILES")
for d in directions:
    present = [k for k in files if k[0] == d]
    n_pairs, n_finite, n_blocks, gauge = 0, 0, 0, set()
    for k in present:
        f = files[k]
        gauge.add(str(f.attrs["gauge_file"]).split("/")[-1])
        for pf, pi in zip(f["pf_list"][:], f["pi_list"][:]):
            n_pairs += 1
            for pt2 in ["pt2_forward", "pt2_backward"]:
                block = f[f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}/{pt2}"][()]
                n_blocks += 1
                n_finite += bool(np.isfinite(block).all() and np.abs(block).max() > 0)
    report(f"direction {d}", len(present) == 14 and n_pairs == 2 * 2570 and n_finite == n_blocks == 4 * 2570 and gauge == {f"l3296f211b630m0074m037m440e_nersc.{cfg}"},
           f"{len(present)} files, {n_pairs} pairs (pion + proton), {n_finite} of {n_blocks} datasets finite and not zero, gauge file {sorted(gauge)}")
if any(sum(k[0] == d for k in files) < 14 for d in directions):
    print("\nRESULT REVIEW: files are missing, the comparisons were not made")
    sys.exit(1)
try:
    print("       storage check:", open(f"{out}/storage_check.txt").read().strip().splitlines()[-1])
except (OSError, IndexError):
    report("storage check", False, "no output")


#======== 3 arm E ========
print("\n3 ARM E (z, forward, G5-G5)")
ref = np.loadtxt("reference_arm_E_cfg210.txt")
ref = (ref[:, 0] + 1j * ref[:, 1]).reshape(2, 2, 2, 2, 7, 20)         # (particle, direction, smear_sink, smear_source, pz, tsep)
new = np.empty(ref.shape, complex)
for i, particle in enumerate(["pion", "proton"]):
    f = files["z", "forward", particle]
    for j, pt2 in enumerate(["pt2_forward", "pt2_backward"]):
        for pz in range(7):
            c = f[f"pf_0_0_{pz}_pi_0_0_{pz}/{pt2}"][()][:, :, 0, 0]    # G5-G5: (smear_sink, smear_source, [dirac_sink, dirac_source,] t_src, tsep)
            if particle == "proton":
                parity, sign = (f["parity_p"][()], 1) if j == 0 else (f["parity_m"][()], -1)
                c = sign * np.einsum("kl,ablkit->abit", parity, c)     # sum_kl parity[k,l] M[l,k], l = dirac_sink, k = dirac_source
            new[i, j, :, :, pz] = c.mean(axis=2)                       # mean over the 4 t_src
rel = np.abs(new - ref) / np.abs(ref)
rel[1, 1, ..., 0] = 0                                                  # proton backward tsep 0 is a contact term, not used
for i, particle in enumerate(["pion", "proton"]):
    print(f"       {particle}: largest relative difference at tsep 0..19: " + " ".join(f"{rel[i, ..., t].max():.0e}" for t in range(20)))
    report(f"{particle} against arm E", rel[i, ..., :tsep_check + 1].max() <= limit_arm_E, f"largest {rel[i, ..., :tsep_check + 1].max():.1e} up to tsep {tsep_check} (limit {limit_arm_E})")


#======== 4 the three directions at the same lattice momenta ========
print("\n4 X, Y, Z AT THE SAME LATTICE MOMENTA (unboosted source and sink, G5 and G5G4, all spin entries)")
#label (a, b, c), c along the boost -> lattice momentum
to_lattice = {"z": lambda p: (p[0], p[1], p[2]), "x": lambda p: (p[2], p[0], p[1]), "y": lambda p: (p[1], p[2], p[0])}
where = {}                                                             # direction -> {(lattice p_f, lattice p_i): (case, group)}
for d in directions:
    where[d] = {}
    for case in cases:
        f = files[d, case, "pion"]
        for pf, pi in zip(f["pf_list"][:].tolist(), f["pi_list"][:].tolist()):
            where[d].setdefault((to_lattice[d](pf), to_lattice[d](pi)), (case, f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}"))
def unboosted(d, pair, particle, pt2):
    case, group = where[d][pair]
    return files[d, case, particle][f"{group}/{pt2}"][1, 1, :2, :2]    # (gamma_sink, gamma_source, [dirac_sink, dirac_source,] t_src, tsep)
for d in ["x", "y"]:
    common = sorted(set(where["z"]) & set(where[d]))
    for particle in ["pion", "proton"]:
        worst = {"q = 0": np.zeros(20), "q != 0": np.zeros(20)}
        for pf, pi in common:
            for pt2 in ["pt2_forward", "pt2_backward"]:
                a, b = unboosted("z", (pf, pi), particle, pt2), unboosted(d, (pf, pi), particle, pt2)
                scale = np.abs(unboosted("z", (pf, pf), particle, pt2)).reshape(-1, 20).max(axis=0)      # the plain 2pt at the same p_f, per tsep
                key = "q = 0" if pf == pi else "q != 0"
                worst[key] = np.maximum(worst[key], np.abs(a - b).reshape(-1, 20).max(axis=0) / scale)
        for key, n in [("q = 0", sum(a == b for a, b in common)), ("q != 0", sum(a != b for a, b in common))]:
            w = worst[key]
            report(f"{d} against z, {particle}, {key}", n > 0 and w[:tsep_check + 1].max() <= limit_xyz, f"{n} pairs, largest {w[:tsep_check + 1].max():.1e} up to tsep {tsep_check} (limit {limit_xyz}), {w.max():.1e} up to tsep 19")


#======== 5 boosted smearing ========
print("\n5 BOOSTED SMEARING (G5-G5, forward, mean of 32 sources)")
for d in ["x", "y"]:
    for particle in ["pion", "proton"]:
        dev = 0
        for pz in range(2, 7):
            c = {}
            for e in ["z", d]:
                f = files[e, "forward", particle]
                m = f[f"pf_0_0_{pz}_pi_0_0_{pz}/pt2_forward"][()][0, 0, 0, 0]
                c[e] = (np.einsum("kl,lkit->it", f["parity_p"][()], m) if particle == "proton" else m).mean(axis=0).real
            dev = max(dev, np.abs(c[d][1:4] / c["z"][1:4] - 1).max())
        report(f"{d} against z, {particle}", dev <= limit_boost, f"C(t) at tsep 1-3, pz 2-6 differs by at most {100 * dev:.0f} % (limit {100 * limit_boost:.0f} %)")


#======== 6 times ========
print("\n6 TIMES (information)")
later = []
for name, t in times.items():
    if t["source"]:
        later += t["source"][1:]
        print(f"       {name}: first source {t['source'][0]:.1f} s, later ones median {np.median(t['source'][1:] or [np.nan]):.2f} s, save one t_src {np.median(t['save'] or [np.nan]):.1f} s, merge {t['merge']} s")
if later:
    per_tsrc = 128 * np.median(later) / 3600
    print(f"       production, 24 x 128 sources: {24 * per_tsrc:.1f} h per cfg and direction, one t_src {60 * per_tsrc:.0f} min")
size = sum(glob.os.path.getsize(files[k].filename) for k in files if k[0] == "z") / 1e9
print(f"       size {size:.2f} GB per direction with 4 t_src, about {6 * size:.1f} GB with 24")

print(f"\nRESULT {'PASS' if all_pass else 'REVIEW'}")
sys.exit(0 if all_pass else 1)
