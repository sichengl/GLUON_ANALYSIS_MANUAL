"""Adapt the a06 resident copy for three directions with one gauge and MG.

Wrap original direction setup, checkpoints and HDF5 writers in local functions.
The common loop can then share a solve without sharing direction-specific data.
"""
from textwrap import indent


def joint_main(src, delta):
    def block(a, b):
        if src.count(a) != 1 or src.count(b) != 1 or src.index(a) >= src.index(b):
            raise ValueError(f"Unexpected a06 layout between {a!r} and {b!r}")
        return src[src.index(a):src.index(b)]

    direction = "#======== DIRECTION:"
    configurations = "#======== configurations and sources"
    gammas = "#======== gamma matrices"
    cfgloop = "for i_cfg, cfg in tqdm("
    save = "        #SAVE THIS T_SRC:"
    merge = "    #MERGE:"
    end = "\n    free, total = cp.cuda.runtime.memGetInfo()"
    header = src[:src.index(direction)].replace(
        'default="z", choices=["x", "y", "z"]', 'default="xyz", choices=["xyz"]')
    if 'choices=["xyz"]' not in header:
        raise ValueError("Unexpected boost options")
    init = block(configurations, gammas)
    axis = block(direction, configurations) + block(gammas, cfgloop)
    precheck = block('    cfg_dir = f"{gevp_dir}', "\n    for key in corr_dic:")
    tcheck = block("        if all_on_disk([part_name", "        for x_idx, x0 in")
    gauge = block("    _wall_start = ", "    for t_idx, t0 in enumerate(t_src[i_cfg]):")
    positions = block("        for x_idx, x0 in", "                    measure(dirac,")
    after = block("                    free, total = cp.cuda.runtime.memGetInfo()", save)
    return (header + init + '''
from copy import deepcopy
from types import SimpleNamespace
from measure import measure_axes

def make_axis(boost_direction, i_cfg, cfg, delta_params, smear_tag):
''' + indent(axis, "    ") + '''
    positions = delta_params.make_sources(measurement_list)
    for ref, other in zip((t_src, x_src, y_src, z_src), positions):
        if not np.array_equal(ref, other):
            raise ValueError("Joint measurements require equal ordered source grids")
''' + precheck.replace("        continue", "        return None") + '''
    def begin(t_idx, t0):
''' + tcheck.replace("            continue", "            return False") + '''
        return True

    def save(t_idx, t0):
''' + block(save, merge) + '''
    def merge():
''' + indent(block(merge, end), "    ") + '''
    return SimpleNamespace(sink=_sink, corr=corr_dic, begin=begin, save=save, merge=merge)


for i_cfg, cfg in tqdm(enumerate(measurement_list), desc="Processing cfgs"):
    axes = [make_axis(d, i_cfg, cfg, deepcopy(delta_params), smear_tag) for d in "xyz"]
    axes = [a for a in axes if a is not None]
    if not axes:
        continue
    release_cupy_cache()
    latt_info.mpi_comm.Barrier()
''' + gauge + '''
    for t_idx, t0 in enumerate(t_src[i_cfg]):
        active = [a for a in axes if a.begin(t_idx, t0)]
        if not active:
            continue
        targets = [(a.sink, a.corr) for a in active]
''' + positions + f'''
                    measure_axes(dirac, targets, src_pos, src_phase_sign, n_spatial_src,
                                 {delta}, release_cupy_cache, core.getLogger())
''' + after + '''
        for axis in active:
            axis.save(t_idx, t0)
    for axis in axes:
        axis.merge()
''' + src[src.index(end):])
