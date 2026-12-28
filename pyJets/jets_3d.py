import analysator as pt
import os, subprocess
import sys
import struct
from random import choice
from copy import deepcopy

from pyJets.jet_aux import CB_color_cycle

from scipy.linalg import eig, lstsq
from scipy.fft import rfft2
from scipy.signal import butter, sosfilt, argrelextrema
from scipy.ndimage import uniform_filter1d
from scipy.fft import fft, fftfreq
from scipy.interpolate import LinearNDInterpolator
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.lines as mlines
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
from multiprocessing import Pool

mpl.rcParams["hatch.linewidth"] = 0.1

from matplotlib.ticker import MaxNLocator, ScalarFormatter

# from mpl_toolkits.axes_grid1 import make_axes_locatable
# from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation, FFMpegFileWriter

# import plot_contours as pc
# import jet_analyser as ja
# import jet_io as jio
# import jet_jh2020 as jh20

# mpl.rc("text", usetex=True)
# params = {"text.latex.preamble": [r"\usepackage{amsmath}"]}
# plt.rcParams.update(params)
import analysator.plot
from analysator.calculations import lineout

from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

plt.rcParams.update(
    {
        "ps.useafm": True,
        "pdf.use14corefonts": True,
        "text.usetex": True,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold",
        "mathtext.fallback": None,
        "font.family": "sans-serif",
        "font.sans-serif": "Helvetica",
        "text.latex.preamble": r"\usepackage{siunitx} \sisetup{detect-all} \usepackage{helvet} \usepackage{sansmath} \sansmath",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

r_e = 6.371e6
m_p = 1.672621898e-27
q_p = 1.602176634e-19
mu0 = 1.25663706212e-06
kb = 1.380649e-23

wrkdir_DNR = os.environ["WRK"] + "/"
homedir = os.environ["HOME"] + "/"
try:
    vlasdir = os.environ["VLAS"]
except:
    vlasdir = "/proj/vlasov"

try:
    tavgdir = os.environ["TAVG"] + "/"
except:
    tavgdir = wrkdir_DNR + "tavg/"

# wrkdir_DNR = wrkdir_DNR + "jets_3D/"
wrkdir_NEW = "/turso/home/jesuni/wrk/jets_3D/"
wrkdir_DNR = wrkdir_NEW
wrkdir_other = os.environ["WRK"] + "/"

bulkpath_FIF = "/turso/group/spacephysics/vlasiator/data/L0/3D/FIF/bulk1/"
bulkpath_FIL = "/turso/group/spacephysics/vlasiator/data/L0/3D/FIL/bulk1/"

plot_B_vdfs = False
slicethick_g = 1
calc_rel_dens_g = True
plot_gmm = None
scale_g = 1.3
clip_to_jet_interval = False


def array_to_disjoint_naive(data_arr, bool_arr, len_thresh=1):

    out_arr = []
    sub_arr = []
    for idx in range(data_arr.size):
        if bool_arr[idx]:
            sub_arr.append(data_arr[idx])
        else:
            if len(sub_arr) >= len_thresh:
                out_arr.append(deepcopy(sub_arr))
                sub_arr = []
            else:
                pass
    if len(sub_arr) >= len_thresh:
        out_arr.append(sub_arr)

    return out_arr


def get_msh_VDF_coordinates_new(runid="FIF", radius=15):

    if runid == "FIF":
        extrafix = ""
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIL

    outdir = wrkdir_DNR + "{}/msh_vdf_locs_new/".format(runid)
    create_dir_if_not_exist(outdir)

    for fnr in fnr_arr:
        fname = "bulk1.{}.vlsv".format(str(fnr).zfill(7))
        vlsvobj = pt.vlsvfile.VlsvReader(bulkpath + fname)
        cellids = vlsvobj.read_variable("CellID")
        fsaved = vlsvobj.read_variable("vg_f_saved")
        vdf_cellids = cellids[fsaved == 1]
        coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        coeff_mp = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr))
        x, y, z = np.array(
            [vlsvobj.get_cell_coordinates(ci) / r_e for ci in vdf_cellids]
        ).T

        x_bs = polyval_2d(coeff_ms, y, z)
        x_mp = polyval_2d(coeff_mp, y, z)

        maskx = np.logical_and(x >= x_mp, x <= x_bs)
        maskr = y**2 + z**2 <= radius**2
        mask = np.logical_and(maskx, maskr)

        outarr = np.array([vdf_cellids[mask], x[mask], y[mask], z[mask]])
        np.savetxt(outdir + "{}.txt".format(fnr), outarr.T)


def get_msh_VDF_coordinates():

    outdir = wrkdir_DNR + "FIF/msh_vdf_locs/"

    fnr0 = 600
    fnr1 = 991
    boxre = [8, 15, -10, 0, -10, 10]

    for fnr in range(fnr0, fnr1):
        fname = "bulk1.{}.vlsv".format(str(fnr).zfill(7))
        vlsvobj = pt.vlsvfile.VlsvReader(bulkpath_FIF + fname)
        cellids = vlsvobj.read_variable("CellID")
        fsaved = vlsvobj.read_variable("vg_f_saved")
        vdf_cellids = cellids[fsaved == 1]
        x, y, z = np.array(
            [vlsvobj.get_cell_coordinates(ci) / r_e for ci in vdf_cellids]
        ).T
        maskx = np.logical_and(x >= boxre[0], x <= boxre[1])
        masky = np.logical_and(y >= boxre[2], y <= boxre[3])
        maskz = np.logical_and(z >= boxre[4], z <= boxre[5])
        mask = np.logical_and(maskx, np.logical_and(masky, maskz))

        outarr = np.array([vdf_cellids[mask], x[mask], y[mask], z[mask]])
        np.savetxt(outdir + "{}.txt".format(fnr), outarr.T)


def process_timestep_VSC_timeseries(args):
    """Helper function for parallel processing in VSC_timeseries"""
    (
        fnr,
        var_list,
        scales,
        bulkpath,
        ops,
        x0,
        y0,
        z0,
    ) = args
    try:
        result = np.zeros(len(var_list) + 7, dtype=float)
        vlsvobj = pt.vlsvfile.VlsvReader(
            bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7))
        )
        for idx2, var in enumerate(var_list):
            result[idx2] = (
                vlsvobj.read_interpolated_variable(
                    var, [x0 * r_e, y0 * r_e, z0 * r_e], operator=ops[idx2]
                )
                * scales[idx2]
            )
        return fnr, result
    except Exception as e:
        print(f"Error processing timestep {fnr}: {str(e)}")
        return fnr, None


def VSC_timeseries(
    runid,
    cellid,
    coords,
    t0,
    t1,
    pdx=False,
    delta=None,
    vlines=[],
    fmt="-",
    dirprefix="",
    skip=False,
    fromtxt=False,
    jett0=0.0,
    n_processes=1,
    draw=True,
):

    if runid == "FIF":
        extrafix = ""
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIF
        Bimf = 5e-9
    elif runid == "FIL":
        extrafix = "/FIL/"
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIL
        Bimf = 3e-9

    x0, y0, z0 = coords

    figdir = wrkdir_DNR + extrafix + "Figs/timeseries/{}".format(dirprefix)
    txtdir = wrkdir_DNR + extrafix + "txts/timeseries/{}".format(dirprefix)
    create_dir_if_not_exist(figdir)
    create_dir_if_not_exist(txtdir)
    if skip and os.path.isfile(
        figdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.png".format(
            runid, x0, y0, z0, t0, t1, delta
        )
    ):
        print("Skip is True and file already exists, exiting.")
        return None

    var_list = [
        "proton/vg_rho",
        "proton/vg_v",
        "proton/vg_v",
        "proton/vg_v",
        "proton/vg_v",
        "proton/vg_Pdyn",
        "vg_b_vol",
        "vg_b_vol",
        "vg_b_vol",
        "vg_b_vol",
        "vg_e_vol",
        "vg_e_vol",
        "vg_e_vol",
        "vg_e_vol",
        "proton/vg_t_parallel",
        "proton/vg_t_perpendicular",
    ]
    plot_labels = [
        None,
        "$v_x$",
        "$v_y$",
        "$v_z$",
        "$|v|$",
        "$P_\\mathrm{dyn}$",
        "$B_x$",
        "$B_y$",
        "$B_z$",
        "$|B|$",
        "$E_x$",
        "$E_y$",
        "$E_z$",
        "$|E|$",
        "$T_\\parallel$",
        "$T_\\perp$",
    ]
    scales = [
        1e-6,
        1e-3,
        1e-3,
        1e-3,
        1e-3,
        1e9,
        1e9,
        1e9,
        1e9,
        1e9,
        1e3,
        1e3,
        1e3,
        1e3,
        1e-6,
        1e-6,
    ]
    draw_legend = [
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    ylabels = [
        "$\\rho~[\\mathrm{cm}^{-3}]$",
        "$v~[\\mathrm{km/s}]$",
        "$P_\\mathrm{dyn}~[\\mathrm{nPa}]$",
        "$B~[\\mathrm{nT}]$",
        "$E~[\\mathrm{mV/m}]$",
        "$T~[\\mathrm{MK}]$",
    ]
    if delta:
        for idx in range(len(ylabels)):
            ylabels[idx] = "$\\delta " + ylabels[idx][1:]
    e_sw = 750e3 * Bimf * q_p / m_p * 1e3
    pdsw_npa = m_p * 1e6 * 750e3 * 750e3 / 1e-9
    ops = [
        "pass",
        "x",
        "y",
        "z",
        "magnitude",
        "pass",
        "x",
        "y",
        "z",
        "magnitude",
        "x",
        "y",
        "z",
        "magnitude",
        "pass",
        "pass",
    ]
    plot_index = [0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5]
    plot_colors = [
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
    ]

    t_arr = np.arange(t0, t1 + 0.1, 1)
    fnr0 = int(t0)
    fnr_arr = np.arange(fnr0, int(t1) + 1, dtype=int)
    data_arr = np.zeros((len(var_list) + 7, fnr_arr.size), dtype=float)
    tavg_arr = np.zeros(fnr_arr.size, dtype=float)
    tavg_x_arr = np.zeros(fnr_arr.size, dtype=float)

    if fromtxt:
        data_arr = np.loadtxt(
            txtdir
            + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
                runid, x0, y0, z0, t0, t1, delta
            )
        )
        tavg_arr = data_arr[-1, :]
    else:
        # Prepare arguments for parallel processing
        args_list = [
            (
                fnr,
                var_list,
                scales,
                bulkpath,
                ops,
                x0,
                y0,
                z0,
            )
            for fnr in fnr_arr
        ]

        # Use multiprocessing Pool

        with Pool(processes=n_processes) as pool:
            results = pool.map(process_timestep_VSC_timeseries, args_list)

            # Process results
            for fnr, result in results:
                if result is not None:
                    idx = np.where(fnr_arr == fnr)[0][0]
                    data_arr[:, idx] = result

    tavg_arr = uniform_filter1d(
        data_arr[5, :], 180, mode="constant", cval=np.nanmean(data_arr[5, :])
    )
    pdynx = m_p * data_arr[0] * 1e6 * data_arr[1] * 1e3 * data_arr[1] * 1e3 * 1e9
    tavg_x_arr = uniform_filter1d(pdynx, 180, mode="constant", cval=np.nanmean(pdynx))

    if draw:
        fig, ax_list = plt.subplots(
            len(ylabels) + 1, 1, sharex=True, figsize=(7, 9), constrained_layout=True
        )
        ax_list[0].set_title(
            "Run: {}, $x_0$: {:.3f}, $y_0$: {:.3f}, $z_0$: {:.3f}, cell: {}".format(
                runid, x0, y0, z0, int(cellid)
            )
        )
        for idx in range(len(var_list)):
            ax = ax_list[plot_index[idx]]
            for vline in vlines:
                ax.axvline(vline, linestyle="dashed", linewidth=0.6)
            if delta:
                ax.plot(
                    t_arr,
                    data_arr[idx] - uniform_filter1d(data_arr[idx], size=delta),
                    fmt,
                    color=plot_colors[idx],
                    label=plot_labels[idx],
                )
            else:
                ax.plot(
                    t_arr,
                    data_arr[idx],
                    fmt,
                    color=plot_colors[idx],
                    label=plot_labels[idx],
                )
            if idx == 5 and True and not delta:
                ax.plot(
                    t_arr,
                    2 * tavg_arr,
                    color=CB_color_cycle[1],
                    linestyle="dashed",
                    label="$2\\langle P_\\mathrm{dyn}\\rangle$",
                )
                # ax.axhline(
                #     0.5 * pdsw_npa,
                #     color=CB_color_cycle[2],
                #     linestyle="dotted",
                #     label="$0.5P_\\mathrm{dyn,sw}$",
                # )
                # ax.axhline(
                #     0.25 * pdsw_npa,
                #     color=CB_color_cycle[3],
                #     linestyle="dotted",
                #     label="$0.25P_\\mathrm{dyn,sw}$",
                # )
            if idx == 5 and pdx:
                if delta:
                    ax.plot(
                        t_arr,
                        pdynx - uniform_filter1d(pdynx, size=delta),
                        fmt,
                        color=CB_color_cycle[0],
                        label="$P_{\\mathrm{dyn},x}$",
                    )
                else:
                    ax.plot(
                        t_arr,
                        pdynx,
                        fmt,
                        color=CB_color_cycle[0],
                        label="$P_{\\mathrm{dyn},x}$",
                    )
                    ax.plot(
                        t_arr,
                        3 * tavg_x_arr,
                        color=CB_color_cycle[2],
                        linestyle="dashed",
                        label="$3\\langle P_{\\mathrm{dyn},x}\\rangle$",
                    )

            ax.set_xlim(t_arr[0] + 90, t_arr[-1] - 90)
            if draw_legend[idx]:
                ncols = 1
                if idx == 5:
                    ncols = 1
                ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncols=ncols)
        ylabels.append("$P_\\mathrm{dyn}$\ncontribution")

    rho_lp = m_p * data_arr[0, :] * 1e6
    vx_lp = data_arr[1, :] * 1e3
    vy_lp = data_arr[2, :] * 1e3
    vz_lp = data_arr[3, :] * 1e3
    vt_lp = data_arr[4, :] * 1e3
    pd_lp = data_arr[5, :] * 1e-9

    rho_term = rho_lp * np.nanmean(vt_lp**2) / np.nanmean(pd_lp)
    vx_term = np.nanmean(rho_lp) * vx_lp**2 / np.nanmean(pd_lp)
    vy_term = np.nanmean(rho_lp) * vy_lp**2 / np.nanmean(pd_lp)
    vz_term = np.nanmean(rho_lp) * vz_lp**2 / np.nanmean(pd_lp)

    data_arr[-7, :] = rho_term
    data_arr[-6, :] = vx_term
    data_arr[-5, :] = vy_term
    data_arr[-4, :] = vz_term
    data_arr[-3, :] = tavg_arr
    data_arr[-2, :] = t_arr
    data_arr[-1, :] = np.ones_like(t_arr) * jett0

    if draw:
        ax_list[-1].plot(t_arr, rho_term, color="black", label="$\\rho$")
        ax_list[-1].plot(t_arr, vx_term, color=CB_color_cycle[0], label="$v_x^2$")
        ax_list[-1].plot(t_arr, vy_term, color=CB_color_cycle[1], label="$v_y^2$")
        ax_list[-1].plot(t_arr, vz_term, color=CB_color_cycle[2], label="$v_z^2$")

        ax_list[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncols=1)
        for vline in vlines:
            ax_list[-1].axvline(vline, linestyle="dashed", linewidth=0.6)
        ax_list[-1].set_xlim(t_arr[0] + 90, t_arr[-1] - 90)
        ax_list[-1].set_xlabel("Simulation time [s]")
        for idx, ax in enumerate(ax_list):
            ax.grid()
            ax.set_ylabel(ylabels[idx])
            ax.axvline(t0, linestyle="dashed")
            if True:
                ax.fill_between(
                    t_arr,
                    0,
                    1,
                    where=data_arr[5, :] > 2 * tavg_arr,
                    color="red",
                    alpha=0.2,
                    transform=ax.get_xaxis_transform(),
                    linewidth=0,
                )
                ax.fill_between(
                    t_arr,
                    0,
                    1,
                    where=pdynx > 3 * tavg_x_arr,
                    color="green",
                    alpha=0.2,
                    transform=ax.get_xaxis_transform(),
                    linewidth=0,
                )

        fig.savefig(
            figdir
            + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.png".format(
                runid, x0, y0, z0, t0, t1, delta
            ),
            dpi=300,
        )
        plt.close(fig)
    np.savetxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            runid, x0, y0, z0, t0, t1, delta
        ),
        data_arr,
    )


def L3_vdf_timeseries(runid, n_processes=16, skip=False, fromtxt=False):

    if runid == "FIF":
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIL

    fnr0 = fnr_arr[0]
    fnr1 = fnr_arr[-1]

    data_first = np.loadtxt(
        wrkdir_DNR + "{}/msh_vdf_locs_new/{}.txt".format(runid, fnr0)
    )
    cellids = data_first.T[0]
    vobj_first = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(fnr0).zfill(7))
    )

    for ci in cellids:
        refl = vobj_first.read_variable("vg_reflevel", cellids=int(ci))
        print(refl)
        if refl != 3:
            continue

        coords = vobj_first.get_cell_coordinates(ci) / r_e
        try:
            VSC_timeseries(
                runid,
                ci,
                coords,
                fnr0,
                fnr1,
                pdx=True,
                delta=None,
                vlines=[],
                fmt="-",
                dirprefix="",
                skip=skip,
                fromtxt=fromtxt,
                jett0=0.0,
                n_processes=n_processes,
                draw=True,
            )
        except:
            pass


def L3_good_timeseries_global_vdfs_all():

    cellids, t0, t1 = np.loadtxt(
        wrkdir_DNR + "FIF/good_jet_intervals_1.txt", dtype=int
    ).T
    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    for idx in range(len(cellids)):
        coords = vobj_600.get_cell_coordinates(cellids[idx]) / r_e

        outdir = "/tmp/FIF/{}".format(idx)

        if not os.path.exists(outdir):
            try:
                os.makedirs(outdir)
            except OSError:
                pass

        make_timeseries_global_vdf_anim(
            cellids[idx], coords, t0[idx], t1[idx], outdir=outdir
        )


def L3_good_timeseries_global_vdfs_one(
    idx, limitedsize=True, n_processes=16, plot_type=1
):

    global limitedsize_g

    limitedsize_g = limitedsize

    # cellids, t0, t1 = np.loadtxt(
    #     wrkdir_DNR + "FIF/good_jet_intervals_1.txt", dtype=int
    # ).T
    cellids, t0, t1 = np.loadtxt(wrkdir_DNR + "good.txt", dtype=float).astype(int).T
    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    try:
        print(t0[idx])
        coords = vobj_600.get_cell_coordinates(cellids[idx]) / r_e
    except:
        print("Index out of range, exiting gracefully!")

    outdir = "/tmp/FIF/{}/".format(idx)

    if not os.path.exists(outdir):
        try:
            os.makedirs(outdir)
        except OSError:
            pass

    # DEBUG ONLY
    # make_timeseries_global_vdf_anim(
    #     cellids[idx], coords, t0[idx], t0[idx] + 5, outdir=outdir
    # )

    # make_timeseries_global_vdf_anim(
    #     cellids[idx], coords, t0[idx], t1[idx], outdir=outdir
    # )

    args_list = []
    fnr_range = np.arange(t0[idx], t1[idx] + 0.1, 1, dtype=int)

    for fnr in fnr_range:
        args_list.append(
            (cellids[idx], coords, t0[idx], t1[idx], fnr, limitedsize, outdir)
        )

    # Use multiprocessing Pool

    if plot_type == 2:
        outfilename = (
            "/wrk-vakka/users/jesuni/jets_3D/ani_1d/FIF/c{}_t{}_{}.mp4".format(
                cellids[idx], t0[idx], t1[idx]
            )
        )
        with Pool(processes=n_processes) as pool:
            pool.map(make_timeseries_1d_vdf_one, args_list)
    elif plot_type == 1:
        outfilename = "/wrk-vakka/users/jesuni/jets_3D/ani/FIF/c{}_t{}_{}.mp4".format(
            cellids[idx], t0[idx], t1[idx]
        )
        with Pool(processes=n_processes) as pool:
            result = pool.map(make_timeseries_global_vdf_one, args_list)

        np.savetxt(
            wrkdir_DNR
            + "txts/rel_dens/c{}_t{}_{}.txt".format(cellids[idx], t0[idx], t1[idx]),
            result,
        )
    elif plot_type == 3:
        outfilename = (
            "/wrk-vakka/users/jesuni/jets_3D/ani_vdf/FIF/c{}_t{}_{}.mp4".format(
                cellids[idx], t0[idx], t1[idx]
            )
        )
        with Pool(processes=n_processes) as pool:
            pool.map(make_global_vdf_one, args_list)

    # os.environ["FIF_ANIM_FILENAME"] = "/wrk-vakka/users/jesuni/jets_3D/ani/FIF/c{}_t{}_{}.mp4"
    # subprocess.run(
    #     "cat $(find {} -maxdepth 1 -name '*.png' | sort -V) | ffmpeg -framerate 5 -i - -pix_fmt yuv420p -b:v 2000k -vf scale=1600:-2 -y {}".format(
    #         outdir, outfilename
    #     ),
    #     shell=True,
    # )
    subprocess.run(
        "cat $(find {} -maxdepth 1 -name '*.png' | sort -V) | ffmpeg -framerate 5 -i - -b:v 2500k -vf scale=1600:-2 -y {}".format(
            outdir, outfilename
        ),
        shell=True,
    )
    subprocess.run("rm {} -rf".format(outdir), shell=True)


def extract_all_vdf(
    runid="FIF", n_processes=16, fmin=1e-16, prepost_time=30, skip=False
):

    if runid == "FIF":
        extrafix = ""
    elif runid == "FIL":
        extrafix = "/FIL/"

    archer_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archer_intervals_new.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/koller_intervals_new.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archerkoller_intervals_new.txt",
        dtype=int,
    )

    for p in archer_data:
        ci, t0, t1, tjet = p
        args_list = []
        for fnr in np.arange(t0 - prepost_time, t1 + prepost_time + 0.1, 1, dtype=int):
            args_list.append([runid, ci, fnr, fmin, skip])
        with Pool(processes=n_processes) as pool:
            pool.map(vspace_extracter, args_list)

    for p in koller_data:
        ci, t0, t1, tjet = p
        args_list = []
        for fnr in np.arange(t0 - prepost_time, t1 + prepost_time + 0.1, 1, dtype=int):
            args_list.append([runid, ci, fnr, fmin, skip])
        with Pool(processes=n_processes) as pool:
            pool.map(vspace_extracter, args_list)

    for p in archerkoller_data:
        ci, t0, t1, tjet = p
        args_list = []
        for fnr in np.arange(t0 - prepost_time, t1 + prepost_time + 0.1, 1, dtype=int):
            args_list.append([runid, ci, fnr, fmin, skip])
        with Pool(processes=n_processes) as pool:
            pool.map(vspace_extracter, args_list)


def create_dir_if_not_exist(outdir):

    if not os.path.exists(outdir):
        try:
            os.makedirs(outdir)
            print("Created directory {}".format(outdir))
        except OSError:
            print("Directory {} already exists".format(outdir))
            pass


def jet_interval_snap_all(
    limitedsize=False,
    B_vdfs=False,
    slicethick=0,
    calc_rel_dens=False,
    gmm=None,
    scale=1.3,
    skip=False,
    cliptojet=False,
    plot_a=True,
    plot_k=True,
    plot_ak=True,
):

    global limitedsize_g, scale_g, clip_to_jet_interval

    limitedsize_g = limitedsize
    scale_g = scale
    clip_to_jet_interval = cliptojet

    archer_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archer_intervals_new.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/koller_intervals_new.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archerkoller_intervals_new.txt", dtype=int
    )
    create_dir_if_not_exist(wrkdir_DNR + "Figs/jet_gmm_new/archer/")
    create_dir_if_not_exist(wrkdir_DNR + "Figs/jet_gmm_new/koller/")
    create_dir_if_not_exist(wrkdir_DNR + "Figs/jet_gmm_new/archerkoller/")

    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    global plot_B_vdfs, slicethick_g, calc_rel_dens_g, plot_gmm
    plot_B_vdfs = B_vdfs
    slicethick_g = slicethick
    calc_rel_dens_g = calc_rel_dens
    plot_gmm = gmm

    print("Plot GMM is {}".format(plot_gmm))

    if plot_a:
        for p in archer_data:
            ci, t0, t1, tjet = p
            coords = vobj_600.get_cell_coordinates(ci) / r_e
            outdir = wrkdir_DNR + "Figs/jet_gmm_new/archer/{}_{}_{}_".format(ci, t0, t1)
            args = (ci, coords, t0, t1, tjet, limitedsize, outdir)
            if skip and os.path.isfile(outdir + "{}.png".format(int(tjet))):
                print(
                    "Skip is true and file {} exists, skipping!".format(
                        outdir + "{}.png".format(int(tjet))
                    )
                )
                continue
            else:
                make_timeseries_global_vdf_one(args)

    if plot_k:
        for p in koller_data:
            ci, t0, t1, tjet = p
            coords = vobj_600.get_cell_coordinates(ci) / r_e
            outdir = wrkdir_DNR + "Figs/jet_gmm_new/koller/{}_{}_{}_".format(ci, t0, t1)
            args = (ci, coords, t0, t1, tjet, limitedsize, outdir)
            if skip and os.path.isfile(outdir + "{}.png".format(int(tjet))):
                print(
                    "Skip is true and file {} exists, skipping!".format(
                        outdir + "{}.png".format(int(tjet))
                    )
                )
                continue
            else:
                make_timeseries_global_vdf_one(args)

    if plot_ak:
        for p in archerkoller_data:
            ci, t0, t1, tjet = p
            coords = vobj_600.get_cell_coordinates(ci) / r_e
            outdir = wrkdir_DNR + "Figs/jet_gmm_new/archerkoller/{}_{}_{}_".format(
                ci, t0, t1
            )
            args = (ci, coords, t0, t1, tjet, limitedsize, outdir)
            if skip and os.path.isfile(outdir + "{}.png".format(int(tjet))):
                print(
                    "Skip is true and file {} exists, skipping!".format(
                        outdir + "{}.png".format(int(tjet))
                    )
                )
                continue
            else:
                make_timeseries_global_vdf_one(args)


def jet_interval_gmm_timeseries(nMaxwellians):

    archer_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archer_intervals_new.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/koller_intervals_new.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archerkoller_intervals_new.txt", dtype=int
    )
    create_dir_if_not_exist(
        wrkdir_DNR + "Figs/gmm_timeseries_new/archer/n{}".format(nMaxwellians)
    )
    create_dir_if_not_exist(
        wrkdir_DNR + "Figs/gmm_timeseries_new/koller/n{}".format(nMaxwellians)
    )
    create_dir_if_not_exist(
        wrkdir_DNR + "Figs/gmm_timeseries_new/archerkoller/n{}".format(nMaxwellians)
    )

    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    for p in archer_data:
        ci, t0, t1, tjet = p
        coords = vobj_600.get_cell_coordinates(ci) / r_e
        outdir = wrkdir_DNR + "Figs/gmm_timeseries_new/archer/n{}/{}_{}_{}_".format(
            nMaxwellians, ci, t0, t1
        )
        args = (ci, coords, t0 - 30, t1 + 30, tjet, nMaxwellians, outdir)
        make_gmm_timeseries(args)

    for p in koller_data:
        ci, t0, t1, tjet = p
        coords = vobj_600.get_cell_coordinates(ci) / r_e
        outdir = wrkdir_DNR + "Figs/gmm_timeseries_new/koller/n{}/{}_{}_{}_".format(
            nMaxwellians, ci, t0, t1
        )
        args = (ci, coords, t0 - 30, t1 + 30, tjet, nMaxwellians, outdir)
        make_gmm_timeseries(args)

    for p in archerkoller_data:
        ci, t0, t1, tjet = p
        coords = vobj_600.get_cell_coordinates(ci) / r_e
        outdir = (
            wrkdir_DNR
            + "Figs/gmm_timeseries_new/archerkoller/n{}/{}_{}_{}_".format(
                nMaxwellians, ci, t0, t1
            )
        )
        args = (ci, coords, t0 - 30, t1 + 30, tjet, nMaxwellians, outdir)
        make_gmm_timeseries(args)


def jet_interval_anim_all(
    limitedsize=False,
    n_processes=16,
    plot_type=1,
    only_rel_dens=False,
    prepost_time=10,
    B_vdfs=False,
    slicethick=1,
    calc_rel_dens=True,
    gmm=None,
):

    archer_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archer_intervals.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/koller_intervals.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archerkoller_intervals.txt", dtype=int
    )

    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    global plot_B_vdfs, slicethick_g, calc_rel_dens_g, plot_gmm
    plot_B_vdfs = B_vdfs
    slicethick_g = slicethick
    calc_rel_dens_g = calc_rel_dens
    plot_gmm = gmm

    print("Plot GMM is {}".format(plot_gmm))

    for p in archer_data:
        ci, t0, t1, tjet = p
        coords = vobj_600.get_cell_coordinates(ci) / r_e
        # t0 = t0 - prepost_time
        # t1 = t1 + prepost_time
        if not only_rel_dens:
            jet_intervals_anim_one(
                ci,
                coords,
                t0,
                t1,
                limitedsize=limitedsize,
                n_processes=n_processes,
                plot_type=plot_type,
                jet_type="archer",
                prepost_time=prepost_time,
                tjet=int(tjet),
            )
        if only_rel_dens:
            rel_dens_plotter(
                ci, t0, t1, tjet, jet_type="archer", prepost_time=prepost_time
            )

    for p in koller_data:
        ci, t0, t1, tjet = p
        coords = vobj_600.get_cell_coordinates(ci) / r_e
        # t0 = t0 - prepost_time
        # t1 = t1 + prepost_time
        if not only_rel_dens:
            jet_intervals_anim_one(
                ci,
                coords,
                t0,
                t1,
                limitedsize=limitedsize,
                n_processes=n_processes,
                plot_type=plot_type,
                jet_type="koller",
                prepost_time=prepost_time,
                tjet=int(tjet),
            )
        if only_rel_dens:
            rel_dens_plotter(
                ci, t0, t1, tjet, jet_type="koller", prepost_time=prepost_time
            )

    for p in archerkoller_data:
        ci, t0, t1, tjet = p
        coords = vobj_600.get_cell_coordinates(ci) / r_e
        # t0 = t0 - prepost_time
        # t1 = t1 + prepost_time
        if not only_rel_dens:
            jet_intervals_anim_one(
                ci,
                coords,
                t0,
                t1,
                limitedsize=limitedsize,
                n_processes=n_processes,
                plot_type=plot_type,
                jet_type="archerkoller",
                prepost_time=prepost_time,
                tjet=int(tjet),
            )
        if only_rel_dens:
            rel_dens_plotter(
                ci, t0, t1, tjet, jet_type="archerkoller", prepost_time=prepost_time
            )


def rel_dens_plotter(ci, t0, t1, tjet, jet_type="archer", prepost_time=10):

    data = np.loadtxt(wrkdir_DNR + "txts/rel_dens/c{}_t{}_{}.txt".format(ci, t0, t1))

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), layout="compressed")

    t_arr = np.arange(t0 - prepost_time, t1 + prepost_time + 0.001, 1)
    ax.plot(t_arr, data)
    ax.set_xlim(t0 - prepost_time, t1 + prepost_time)
    ax.set_ylim(0, 1.1)
    ax.grid()
    ax.axvline(tjet, linestyle="dashed", color="red")
    ax.fill_between(
        t_arr,
        0,
        1,
        where=np.logical_and(t_arr >= t0, t_arr <= t1),
        color="green",
        alpha=0.2,
        transform=ax.get_xaxis_transform(),
        linewidth=0,
    )
    ax.label_outer()
    ax.tick_params(labelsize=12)
    ax.set_xlabel("t [s]", fontsize=24, labelpad=10)
    ax.set_ylabel("$r_\\mathrm{sw}$", fontsize=24, labelpad=10)

    fig.savefig(
        wrkdir_DNR + "Figs/rel_dens/{}/c{}_t{}_{}.png".format(jet_type, ci, t0, t1),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def jet_intervals_anim_one(
    ci,
    coords,
    t0,
    t1,
    limitedsize=True,
    n_processes=16,
    plot_type=1,
    jet_type="archer",
    prepost_time=10,
    tjet=None,
):

    global limitedsize_g

    limitedsize_g = limitedsize

    outdir = "/tmp/FIF/{}/".format(ci)

    if not os.path.exists(outdir):
        try:
            os.makedirs(outdir)
        except OSError:
            pass

    args_list = []
    fnr_range = np.arange(t0 - prepost_time, t1 + prepost_time + 0.1, 1, dtype=int)

    for fnr in fnr_range:
        args_list.append(
            (ci, coords, t0 - prepost_time, t1 + prepost_time, fnr, limitedsize, outdir)
        )

    # Use multiprocessing Pool

    if plot_type == 2:
        outfilename = wrkdir_DNR + "ani_1d/FIF/{}/c{}_t{}_{}.mp4".format(
            jet_type, ci, t0, t1
        )
        with Pool(processes=n_processes) as pool:
            pool.map(make_timeseries_1d_vdf_one, args_list)
    elif plot_type == 1:
        outfilename = wrkdir_DNR + "ani/FIF/{}/c{}_t{}_{}.mp4".format(
            jet_type, ci, t0, t1
        )
        with Pool(processes=n_processes) as pool:
            result = pool.map(make_timeseries_global_vdf_one, args_list)

        if calc_rel_dens_g:
            np.savetxt(
                wrkdir_DNR + "txts/rel_dens/c{}_t{}_{}.txt".format(ci, t0, t1), result
            )
    elif plot_type == 3:
        outfilename = wrkdir_DNR + "ani_vdf/FIF/{}/c{}_t{}_{}.mp4".format(
            jet_type, ci, t0, t1
        )
        with Pool(processes=n_processes) as pool:
            pool.map(make_global_vdf_one, args_list)

    subprocess.run(
        "cat $(find {} -maxdepth 1 -name '*.png' | sort -V) | ffmpeg -framerate 5 -i - -b:v 2500k -vf scale=1600:-2 -y {}".format(
            outdir, outfilename
        ),
        shell=True,
    )
    subprocess.run("rm {} -rf".format(outdir), shell=True)


def jet_interval_sorter(runid, len_thresh=1):

    if runid == "FIF":
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIF
        extrafix = ""
    elif runid == "FIL":
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
        bulkpath = bulkpath_FIL
        extrafix = "/FIL/"

    cellids, xarr, yarr, zarr = (
        np.loadtxt(
            wrkdir_DNR + "{}/msh_vdf_locs_new/600.txt".format(runid), dtype=float
        )
        .astype(int)
        .T
    )
    vobj_first = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(fnr_arr[0]).zfill(7))
    )
    fnr0 = fnr_arr[0]
    fnr1 = fnr_arr[-1]

    pd_intervals_all = []
    pdx_intervals_all = []

    for idx in range(1000):
        try:
            print(cellids[idx])
            coords = vobj_first.get_cell_coordinates(cellids[idx]) / r_e
        except:
            print("Index out of range, exiting gracefully!")
            break

        ci = cellids[idx]

        refl = vobj_first.read_variable("vg_reflevel", cellids=int(ci))
        print(refl)
        if refl != 3:
            continue

        txtdir = wrkdir_DNR + extrafix + "txts/timeseries/{}".format("")
        ts_data = np.loadtxt(
            txtdir
            + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
                "FIF", coords[0], coords[1], coords[2], fnr0, fnr1, None
            )
        )

        t_arr = np.arange(fnr0, fnr1 + 0.1, 1)
        t_restr = np.arange(fnr0 + 90, fnr1 - 90 + 0.1, 1)
        tavg_arr = uniform_filter1d(
            ts_data[5, :], 180, mode="constant", cval=np.nanmean(ts_data[5, :])
        )
        pdynx = m_p * ts_data[0] * 1e6 * ts_data[1] * 1e3 * ts_data[1] * 1e3 * 1e9
        tavg_x_arr = uniform_filter1d(
            pdynx, 180, mode="constant", cval=np.nanmean(pdynx)
        )

        bool_arr = ts_data[5, :] >= 2 * tavg_arr
        bool_x_arr = pdynx >= 3 * tavg_x_arr

        pd_intervals = array_to_disjoint_naive(t_arr, bool_arr, len_thresh)
        pdx_intervals = array_to_disjoint_naive(t_arr, bool_x_arr, len_thresh)

        for intval in pd_intervals:
            t_masked = t_arr[np.isin(t_arr, intval)]
            pd_masked = ts_data[5, :][np.isin(t_arr, intval)]
            t_pdmax = t_masked[np.argmax(pd_masked)]
            if np.isin(t_restr, [t_pdmax]).any():
                pd_intervals_all.append([ci, intval[0], intval[-1], t_pdmax])

        for intval in pdx_intervals:
            t_masked = t_arr[np.isin(t_arr, intval)]
            pd_masked = ts_data[5, :][np.isin(t_arr, intval)]
            t_pdmax = t_masked[np.argmax(pd_masked)]
            if np.isin(t_restr, [t_pdmax]).any():
                pdx_intervals_all.append([ci, intval[0], intval[-1], t_pdmax])

    a_intervals = []
    k_intervals = []
    ak_intervals = []

    pd_intervals_all_short = np.array(pd_intervals_all)[:, [0, 3]].tolist()
    pdx_intervals_all_short = np.array(pdx_intervals_all)[:, [0, 3]].tolist()

    for intval in pd_intervals_all:
        if [intval[0], intval[3]] in pdx_intervals_all_short:
            pdx_intval = pdx_intervals_all[
                pdx_intervals_all_short.index([intval[0], intval[3]])
            ]
            intval[1] = min(intval[1], pdx_intval[1])
            intval[2] = max(intval[2], pdx_intval[2])
            ak_intervals.append(intval)
        else:
            a_intervals.append(intval)

    for intval in pdx_intervals_all:
        if [intval[0], intval[3]] in pd_intervals_all_short:
            pass
        else:
            k_intervals.append(intval)

    outdir = wrkdir_DNR + extrafix + "txts/jet_intervals/"
    create_dir_if_not_exist(outdir)
    np.savetxt(
        outdir + "archer_intervals_new.txt",
        a_intervals,
        fmt="%d",
    )
    np.savetxt(
        outdir + "koller_intervals_new.txt",
        k_intervals,
        fmt="%d",
    )
    np.savetxt(
        outdir + "archerkoller_intervals_new.txt",
        ak_intervals,
        fmt="%d",
    )


def location_plot():

    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    archer_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archer_intervals.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/koller_intervals.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archerkoller_intervals.txt", dtype=int
    )

    cat_coords = [[], [], []]

    cat_list = [archer_data, koller_data, archerkoller_data]

    for idx in range(len(cat_list)):
        for p in cat_list[idx]:
            ci, t0, t1, tjet = p
            coords = vobj_600.get_cell_coordinates(ci) / r_e
            cat_coords[idx].append(coords)

    fig, ax_list = plt.subplots(3, 3, figsize=(20, 20), layout="compressed")

    titles = ["Archer", "Koller", "Archerkoller"]

    # boxre = [8, 15, -10, 0, -10, 10]
    dr = 1000e3 / r_e
    # xbins = np.arange(8, 15 + dr / 2.0, dr)
    # ybins = np.arange(-10, 0 + dr / 2.0, dr)
    # zbins = np.arange(-10, 10 + dr / 2.0, dr)
    xbins = np.linspace(8, 15, 20)
    ybins = np.linspace(-10, 0, 20)
    zbins = np.linspace(-10, 10, 20)

    for idx in range(len(cat_list)):
        ax_col = ax_list[:, idx]
        data = np.array(cat_coords[idx])
        xarr, yarr, zarr = data.T
        hxy, xedges, yedges = np.histogram2d(
            xarr,
            yarr,
            bins=[xbins, ybins],
        )
        hxz, xedges, zedges = np.histogram2d(
            xarr,
            zarr,
            bins=[xbins, zbins],
        )
        hyz, yedges, zedges = np.histogram2d(
            yarr,
            zarr,
            bins=[ybins, zbins],
        )

        hxy[hxy == 0] = np.nan
        im_xy = ax_col[0].pcolormesh(xedges, yedges, hxy.T, cmap="batlow", zorder=6)
        cb_xy = fig.colorbar(im_xy, ax=ax_col[0])
        cb_xy.set_label("Count", fontsize=12, labelpad=10, rotation=270)
        ax_col[0].set_title(titles[idx], fontsize=24, pad=10)
        pt.plot.plot_colormap3dslice(
            vlsvobj=vobj_600,
            axes=ax_col[0],
            var="vg_connection",
            vmin=42,
            vmax=43,
            colormap="Grays",
            nocb=True,
            normal="z",
            title="",
            external=ext_rho,
            pass_vars=["proton/vg_rho"],
        )
        ax_col[0].set(xlim=(8, 15), ylim=(-10, 0))

        hxz[hxz == 0] = np.nan
        im_xz = ax_col[1].pcolormesh(xedges, zedges, hxz.T, cmap="batlow", zorder=6)
        cb_xz = fig.colorbar(im_xz, ax=ax_col[1])
        cb_xz.set_label("Count", fontsize=12, labelpad=10, rotation=270)
        pt.plot.plot_colormap3dslice(
            vlsvobj=vobj_600,
            axes=ax_col[1],
            var="vg_connection",
            vmin=42,
            vmax=43,
            colormap="Grays",
            nocb=True,
            normal="y",
            title="",
            external=ext_rho,
            pass_vars=["proton/vg_rho"],
        )
        ax_col[1].set(xlim=(8, 15), ylim=(-10, 10))

        hyz[hyz == 0] = np.nan
        im_yz = ax_col[2].pcolormesh(yedges, zedges, hyz.T, cmap="batlow", zorder=6)
        cb_yz = fig.colorbar(im_yz, ax=ax_col[2])
        cb_yz.set_label("Count", fontsize=12, labelpad=10, rotation=270)
        pt.plot.plot_colormap3dslice(
            vlsvobj=vobj_600,
            axes=ax_col[2],
            var="vg_connection",
            vmin=42,
            vmax=43,
            colormap="Grays",
            nocb=True,
            normal="x",
            title="",
            external=ext_rho,
            pass_vars=["proton/vg_rho"],
        )
        ax_col[2].set(xlim=(-10, 0), ylim=(-10, 10))

    for ax in ax_list.flatten():
        ax.grid()
        ax.tick_params(labelsize=12)

    fig.savefig(wrkdir_DNR + "Figs/locplot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ext_rho(ax, XmeshXY, YmeshXY, pass_maps):

    rho = pass_maps["proton/vg_rho"]

    ax.contour(XmeshXY, YmeshXY, rho, [2e6], colors=["red"], zorder=7)


def archerplot(prejet_window_size=30):

    vobj_600 = pt.vlsvfile.VlsvReader(bulkpath_FIF + "bulk1.0000600.vlsv")

    archer_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archer_intervals.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/koller_intervals.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + "txts/jet_intervals/archerkoller_intervals.txt", dtype=int
    )

    a_toplot = archer_data[:, [0, 3]].tolist()
    k_toplot = koller_data[:, [0, 3]].tolist()
    ak_toplot = archerkoller_data[:, [0, 3]].tolist()

    a_contribs = []
    k_contribs = []
    ak_contribs = []
    all_contribs = []

    cat_contribs = [a_contribs, k_contribs, ak_contribs]
    cat_toplot = [a_toplot, k_toplot, ak_toplot]

    for idx in range(len(cat_toplot)):
        for p in cat_toplot[idx]:
            ci, t0 = p
            t0_idx = t0 - 600
            # print(t0_idx)
            coords = vobj_600.get_cell_coordinates(ci) / r_e
            data_arr = np.loadtxt(
                wrkdir_DNR
                + "txts/timeseries/{}".format("")
                + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
                    "FIF", coords[0], coords[1], coords[2], 600, 991, None
                )
            )
            pdyn = data_arr[5, :]
            v = data_arr[4, :]
            v2 = v**2
            rho = data_arr[0, :]

            rhocontrib = (
                rho[t0_idx] - np.nanmean(rho[t0_idx - prejet_window_size : t0_idx])
            ) / np.nanmean(rho[t0_idx - prejet_window_size : t0_idx])
            vcontrib = (
                v2[t0_idx] - np.nanmean(v2[t0_idx - prejet_window_size : t0_idx])
            ) / np.nanmean(v2[t0_idx - prejet_window_size : t0_idx])
            pdyncontrib = (
                pdyn[t0_idx] - np.nanmean(pdyn[t0_idx - prejet_window_size : t0_idx])
            ) / np.nanmean(pdyn[t0_idx - prejet_window_size : t0_idx])

            cat_contribs[idx].append([rhocontrib / pdyncontrib, vcontrib / pdyncontrib])
            all_contribs.append([rhocontrib / pdyncontrib, vcontrib / pdyncontrib])

    fig, ax_list = plt.subplots(
        2, 2, figsize=(16, 16), layout="compressed", sharex=True, sharey=True
    )
    ax_flat = ax_list.flatten()

    titles = ["Archer", "Koller", "Archer-Koller", ""]

    for idx in range(len(cat_contribs)):
        ax = ax_flat[idx]
        xvals, yvals = np.array(cat_contribs[idx]).T
        ax.plot(xvals, yvals, "o")
        ax.set_title(titles[idx], fontsize=24, pad=10)

    ax = ax_flat[3]
    xvals, yvals = np.array(all_contribs).T
    h, xedges, yedges = np.histogram2d(
        xvals,
        yvals,
        bins=[np.arange(-1, 2.5 + 0.0001, 0.1), np.arange(-1, 2.5 + 0.0001, 0.1)],
    )
    h[h == 0] = np.nan
    im = ax.pcolormesh(xedges, yedges, h.T, cmap="batlow")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Count", fontsize=24, labelpad=20, rotation=270)
    # ax.plot(xvals, yvals, "o")
    ax.set_title("All", fontsize=24, pad=10)

    for ax in ax_flat:
        ax.set_xlabel(
            "$\\frac{\\delta\\rho(P_\\mathrm{dyn,max})}{\\langle \\rho \\rangle_\\mathrm{pre-jet}} / \\frac{\\delta P_\\mathrm{dyn} (P_\\mathrm{dyn,max})}{\\langle P_\\mathrm{dyn} \\rangle_\\mathrm{pre-jet}}$",
            fontsize=24,
            labelpad=10,
        )
        ax.set_ylabel(
            "$\\frac{\\delta v^2 (P_\\mathrm{dyn,max})}{\\langle v^2 \\rangle_\\mathrm{pre-jet}} / \\frac{\\delta P_\\mathrm{dyn} (P_\\mathrm{dyn,max})}{\\langle P_\\mathrm{dyn} \\rangle_\\mathrm{pre-jet}}$",
            fontsize=24,
            labelpad=10,
        )
        # ax.legend()
        ax.axvline(0, linestyle="dashed", linewidth=0.6)
        ax.axhline(0, linestyle="dashed", linewidth=0.6)
        ax.grid()
        ax.set_xlim(-1, 2.5)
        ax.set_ylim(-1, 2.5)
        ax.label_outer()
        ax.tick_params(labelsize=12)

    fig.savefig(wrkdir_DNR + "Figs/archerplot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_global_vdf_one(args):
    ci, coords, t0, t1, fnr, limitedsize, outdir = args

    fig, axes = plt.subplots(3, 3, figsize=(16, 16), layout="compressed")
    cmap_axes = axes[0, :]
    vdf_xyz_axes = axes[1, :]
    vdf_b_axes = axes[2, :]

    cmap_cb_ax = fig.add_axes((0, 1.01, 1, 0.01))
    vdf_cb_ax = fig.add_axes((0, -0.03, 1, 0.01))

    cmap_axes = np.append(cmap_axes, cmap_cb_ax)
    vdf_xyz_axes = np.append(vdf_xyz_axes, vdf_cb_ax)
    vdf_b_axes = np.append(vdf_b_axes, vdf_cb_ax)

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )
    generate_cmap_plots(
        cmap_axes, vlsvobj, coords[0], coords[1], coords[2], limitedsize
    )
    try:
        generate_vdf_plots(vdf_xyz_axes, vlsvobj, ci)
        generate_vdf_B_plots(vdf_b_axes, vlsvobj, ci)
    except:
        pass

    fig.savefig(outdir + "/{}.png".format(int(fnr)), dpi=300, bbox_inches="tight")

    print("Saved frame of cellid {} at time {}".format(ci, fnr))
    plt.close(fig)


def make_timeseries_1d_vdf_one(args):

    ci, coords, t0, t1, fnr, limitedsize, outdir = args

    txtdir = wrkdir_DNR + "txts/timeseries/{}".format("")
    ts_data = np.loadtxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            "FIF", coords[0], coords[1], coords[2], 600, 991, None
        )
    )
    fig, axes = plt.subplots(8, 1, figsize=(16, 24), layout="compressed")
    ts_axes = axes[2:]
    vdf_axes = axes[:2]

    generate_ts_plot(ts_axes, ts_data, ci, coords, t0, t1)
    axvlines = []
    for ax in ts_axes:
        axvlines.append(ax.axvline(t0, linestyle="dashed"))

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )
    vdf_axes[0].set_title("t = {}s".format(int(vlsvobj.read_parameter("time"))))
    vdf_axes[1].set_xlabel("v [km/s]")

    for ax in vdf_axes:
        ax.grid()
        ax.set_ylabel("$f_v$ [$s/m^4$]")
        ax.set_xlim(-2000, 2000)
        ax.set_ylim(0, 15)
    try:
        generate_1d_vdf_plots(vdf_axes, vlsvobj, ci)
    except:
        pass
    for linepl in axvlines:
        linepl.set_xdata([fnr, fnr])

    fig.savefig(outdir + "{}.png".format(int(fnr)), dpi=300, bbox_inches="tight")

    print("Saved frame of cellid {} at time {}".format(ci, fnr))
    plt.close(fig)


def make_gmm_timeseries(args):

    ci, coords, t0, t1, fnr, nMaxwellians, outdir = args
    print("Plotting CI {} t0 {} t1 {} with nMax {}".format(ci, t0, t1, nMaxwellians))

    txtdir = wrkdir_DNR + "txts/timeseries/{}".format("")
    ts_data = np.loadtxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            "FIF", coords[0], coords[1], coords[2], 600, 991, None
        )
    )

    weights_arr = np.zeros((t1 - t0 + 1, nMaxwellians), dtype=float)
    means_arr = np.zeros((t1 - t0 + 1, nMaxwellians, 3), dtype=float)
    covs_arr = np.zeros((t1 - t0 + 1, nMaxwellians, 3, 3), dtype=float)
    dens_arr = np.zeros((t1 - t0 + 1, nMaxwellians), dtype=float)
    tpar_arr = np.zeros((t1 - t0 + 1, nMaxwellians), dtype=float)
    tperp_arr = np.zeros((t1 - t0 + 1, nMaxwellians), dtype=float)
    gmm_tarr = np.arange(t0, t1 + 1)
    full_tarr = np.arange(600, 991 + 1)
    for idx, gmm_fnr in enumerate(range(t0, t1 + 1)):
        rho = ts_data[0, gmm_fnr - 600] * 1e6
        B = (
            np.array(
                [
                    ts_data[6, gmm_fnr - 600],
                    ts_data[7, gmm_fnr - 600],
                    ts_data[8, gmm_fnr - 600],
                ]
            )
            * 1e-9
        )
        try:
            res = get_gmm_params(nMaxwellians, ci, int(gmm_fnr))
            for idx2 in range(nMaxwellians):
                elpars = ellipse_params(
                    res[0][idx2], res[1][idx2], res[2][idx2], "z", rho, B
                )  # (mean_proj, width, height, angle, dens, Tpar, Tperp)
                weights_arr[idx, idx2] = res[0][idx2]
                means_arr[idx, idx2, :] = res[1][idx2] * 1e3
                covs_arr[idx, idx2, :, :] = res[2][idx2] * 1e6
                dens_arr[idx, idx2] = elpars[4] * 1e6
                tpar_arr[idx, idx2] = elpars[5] * 1e6
                tperp_arr[idx, idx2] = elpars[6] * 1e6
        except:
            for idx2 in range(nMaxwellians):
                weights_arr[idx, idx2] = np.nan
                means_arr[idx, idx2, :] = np.nan
                covs_arr[idx, idx2, :, :] = np.nan
                dens_arr[idx, idx2] = np.nan
                tpar_arr[idx, idx2] = np.nan
                tperp_arr[idx, idx2] = np.nan

    tavg_arr = uniform_filter1d(
        ts_data[5, :], 180, mode="constant", cval=np.nanmean(ts_data[5, :])
    )
    pdynx = m_p * ts_data[0] * 1e6 * ts_data[1] * 1e3 * ts_data[1] * 1e3 * 1e9
    tavg_x_arr = uniform_filter1d(pdynx, 180, mode="constant", cval=np.nanmean(pdynx))

    plot_labels = [
        "$\\rho\\,[\\mathrm{cm^{-3}}]$",
        # "$j_{\\mathrm{m},x}\\,[\\mathrm{kg\\,m^{-2}\\,s^{-1}}]$",
        # "$j_{\\mathrm{m},y}\\,[\\mathrm{kg\\,m^{-2}\\,s^{-1}}]$",
        # "$j_{\\mathrm{m},z}\\,[\\mathrm{kg\\,m^{-2}\\,s^{-1}}]$",
        # "$P_\\parallel\\,[\\mathrm{nPa}]$",
        # "$P_\\perp\\,[\\mathrm{nPa}]$",
        "$v_x\\,[\\mathrm{km^{-2}\\,s^{-1}}]$",
        "$v_y\\,[\\mathrm{km^{-2}\\,s^{-1}}]$",
        "$v_z\\,[\\mathrm{km^{-2}\\,s^{-1}}]$",
        "$T_\\parallel\\,[\\mathrm{MK}]$",
        "$T_\\perp\\,[\\mathrm{MK}]$",
    ]

    fig, ax_list = plt.subplots(
        len(plot_labels), 1, figsize=(10, 16), layout="compressed"
    )
    full_vars = [
        ts_data[0, :],
        # m_p * ts_data[0, :] * 1e6 * ts_data[1, :] * 1e3,
        # m_p * ts_data[0, :] * 1e6 * ts_data[2, :] * 1e3,
        # m_p * ts_data[0, :] * 1e6 * ts_data[3, :] * 1e3,
        # kb * ts_data[0, :] * 1e6 * ts_data[14, :] * 1e6 / 1e-9,
        # kb * ts_data[0, :] * 1e6 * ts_data[15, :] * 1e6 / 1e-9,
        ts_data[1, :],
        ts_data[2, :],
        ts_data[3, :],
        ts_data[14, :],
        ts_data[15, :],
    ]
    gmm_vars = [
        [
            dens_arr[:, idx] / 1e6,
            # m_p * dens_arr[:, idx] * means_arr[:, idx, 0],
            # m_p * dens_arr[:, idx] * means_arr[:, idx, 1],
            # m_p * dens_arr[:, idx] * means_arr[:, idx, 2],
            # kb * dens_arr[:, idx] * tpar_arr[:, idx] / 1e-9,
            # kb * dens_arr[:, idx] * tperp_arr[:, idx] / 1e-9,
            means_arr[:, idx, 0] / 1e3,
            means_arr[:, idx, 1] / 1e3,
            means_arr[:, idx, 2] / 1e3,
            tpar_arr[:, idx] / 1e6,
            tperp_arr[:, idx] / 1e6,
        ]
        for idx in range(nMaxwellians)
    ]
    for idx, ax in enumerate(ax_list):
        ax.plot(full_tarr, full_vars[idx], linestyle="dashed", color="k", label="Bulk")
        for idx2 in range(nMaxwellians):
            ax.plot(
                gmm_tarr,
                gmm_vars[idx2][idx],
                color=CB_color_cycle[idx2],
                label="GMM {}".format(idx2),
            )
        ax.set_xlim(t0, t1)
        ax.set_ylabel(plot_labels[idx])
        ax.set_xlabel("$t\\,[\\mathrm{s}]$")
        ax.label_outer()
        ax.axvline(fnr, linestyle="dashed")
        ax.fill_between(
            full_tarr,
            0,
            1,
            where=ts_data[5, :] > 2 * tavg_arr,
            color="red",
            alpha=0.2,
            transform=ax.get_xaxis_transform(),
            linewidth=0,
        )
        ax.fill_between(
            full_tarr,
            0,
            1,
            where=pdynx > 3 * tavg_x_arr,
            color="green",
            alpha=0.2,
            transform=ax.get_xaxis_transform(),
            linewidth=0,
        )
        if idx == 0:
            ax.legend()

    ax_list[0].set_title(
        "X,Y,Z = ({:.3f}, {:.3f}, {:.3f})".format(coords[0], coords[1], coords[2])
    )
    fig.savefig(outdir + "{}.png".format(fnr), dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyse_timeseries_enhancement(ci, coords, t0, t1, tjet):

    plot_labels = [
        "$\\rho$",
        "$v_x$",
        "$v_y$",
        "$v_z$",
        "$|v|$",
        "$P_\\mathrm{dyn}$",
        "$B_x$",
        "$B_y$",
        "$B_z$",
        "$|B|$",
        "$E_x$",
        "$E_y$",
        "$E_z$",
        "$|E|$",
        "$T_\\parallel$",
        "$T_\\perp$",
    ]

    txtdir = wrkdir_DNR + "txts/timeseries/{}".format("")
    ts_data = np.loadtxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            "FIF", coords[0], coords[1], coords[2], 600, 991, None
        )
    )
    ts_idx = tjet - 600
    ts_avgs = np.nanmean(ts_data, axis=1)

    t_arr = np.arange(600, 991 + 0.1, 1)
    tavg_arr = uniform_filter1d(
        ts_data[5, :], 180, mode="constant", cval=np.nanmean(ts_data[5, :])
    )
    pdynx = m_p * ts_data[0] * 1e6 * ts_data[1] * 1e3 * ts_data[1] * 1e3 * 1e9
    tavg_x_arr = uniform_filter1d(pdynx, 180, mode="constant", cval=np.nanmean(pdynx))

    avgs_data = []

    print(
        "\nCellid is {}, coords are ({:.3f}, {:.3f}, {:.3f}), tjet is {}".format(
            ci, coords[0], coords[1], coords[2], tjet
        )
    )

    for idx in range(len(plot_labels)):
        curr_data = ts_data[idx, :]
        curr_avg = uniform_filter1d(
            curr_data, 180, mode="constant", cval=np.nanmean(curr_data)
        )

        print("\nVariable is {}".format(plot_labels[idx]))
        print("3 minute average is {}".format(curr_avg[ts_idx]))
        print("Value at peak pdyn is {}".format(curr_data[ts_idx]))
        print(
            "Enhancement is {}".format(curr_data[ts_idx] / (curr_avg[ts_idx] + 1e-27))
        )

    curr_data = pdynx
    curr_avg = tavg_x_arr

    print("\nVariable is {}".format("$P_{\\mathrm{dyn},x}$"))
    print("3 minute average is {}".format(curr_avg[ts_idx]))
    print("Value at peak pdyn is {}".format(curr_data[ts_idx]))
    print("Enhancement is {}".format(curr_data[ts_idx] / (curr_avg[ts_idx] + 1e-27)))


def make_timeseries_global_vdf_one(args):

    ci, coords, t0, t1, fnr, limitedsize, outdir = args

    txtdir = wrkdir_DNR + "txts/timeseries/{}".format("")
    ts_data = np.loadtxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            "FIF", coords[0], coords[1], coords[2], 600, 991, None
        )
    )
    fig = plt.figure(figsize=(24, 16), layout="compressed")
    axes = generate_axes(fig)
    ts_axes = []
    for axname in ["rho", "v", "pdyn", "b", "e", "t"]:
        ts_axes.append(axes[axname])
    vdf_axes = [axes["vdf_xy"], axes["vdf_xz"], axes["vdf_yz"], axes["vdf_cb"]]
    cmap_axes = [axes["cmap_xy"], axes["cmap_xz"], axes["cmap_yz"], axes["cmap_cb"]]

    generate_ts_plot(ts_axes, ts_data, ci, coords, t0, t1)
    axvlines = []
    for ax in ts_axes:
        axvlines.append(ax.axvline(t0, linestyle="dashed"))

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )
    generate_cmap_plots(
        cmap_axes, vlsvobj, coords[0], coords[1], coords[2], limitedsize
    )
    res = None
    try:
        if plot_B_vdfs:
            generate_vdf_B_plots(vdf_axes, vlsvobj, ci)
        else:
            generate_vdf_plots(vdf_axes, vlsvobj, ci)
        if calc_rel_dens_g:
            res = density_rel_to_mb(vlsvobj, ci)
    except:
        pass
    for linepl in axvlines:
        linepl.set_xdata([fnr, fnr])

    fig.savefig(outdir + "{}.png".format(int(fnr)), dpi=300, bbox_inches="tight")

    print("Saved frame of cellid {} at time {}".format(ci, fnr))
    plt.close(fig)

    vlsvobj.optimize_clear_fileindex_for_cellid()

    if res is not None:
        return res
    else:
        return np.nan


def make_timeseries_global_vdf_anim(ci, coords, t0, t1, outdir=""):

    global vdf_axes, cmap_axes, ci_g, x_g, y_g, z_g, axvlines

    x_g, y_g, z_g = coords

    ci_g = ci

    txtdir = wrkdir_DNR + "txts/timeseries/{}".format("")
    ts_data = np.loadtxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            "FIF", coords[0], coords[1], coords[2], 600, 991, None
        )
    )
    fig = plt.figure(figsize=(25, 16), layout="compressed")
    axes = generate_axes(fig)
    ts_axes = []
    for axname in ["rho", "v", "pdyn", "b", "e", "t"]:
        ts_axes.append(axes[axname])
    vdf_axes = [axes["vdf_xy"], axes["vdf_xz"], axes["vdf_yz"], axes["vdf_cb"]]
    cmap_axes = [axes["cmap_xy"], axes["cmap_xz"], axes["cmap_yz"], axes["cmap_cb"]]

    generate_ts_plot(ts_axes, ts_data, ci, coords, t0, t1)
    axvlines = []
    for ax in ts_axes:
        axvlines.append(ax.axvline(t0, linestyle="dashed"))

    for fnr in np.arange(t0, t1 + 0.1, 1):
        ts_glob_vdf_update(fnr)
        fig.savefig(outdir + "{}.png".format(int(fnr)), dpi=300, bbox_inches="tight")

    print("Saved animation of cellid {} from t {} to {}".format(ci, t0, t1))
    plt.close(fig)


def ts_glob_vdf_update(fnr):
    print("Current time: {}".format(fnr))
    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )
    for ax in vdf_axes:
        ax.clear()
    for ax in cmap_axes:
        ax.clear()
    try:
        generate_vdf_plots(vdf_axes, vlsvobj, ci_g)
    except:
        pass
    generate_cmap_plots(cmap_axes, vlsvobj, x_g, y_g, z_g, limitedsize_g)
    for linepl in axvlines:
        linepl.set_xdata([fnr, fnr])


def density_rel_to_mb(
    vlsvobj, cellid, nsw=1e6, vsw=(-750e3, 0, 0), Tsw=500e3, fmin=1e-16, dv=40e3
):

    # Read velocity cell keys and values from vlsv file
    velcels = vlsvobj.read_velocity_cells(cellid)
    vc_coords = vlsvobj.get_velocity_cell_coordinates(list(velcels.keys()))
    vc_vals = np.array(list(velcels.values()))

    ii_fm = np.where(vc_vals >= fmin)
    vc_vals = vc_vals[ii_fm]
    vc_coords = vc_coords[ii_fm, :][0, :, :]

    vc_coords_sw_frame = np.subtract(vc_coords, vsw)
    vc_coords_mag_sw_frame = np.linalg.norm(vc_coords_sw_frame, axis=-1)

    mb_vals = (
        nsw
        * (m_p / 2.0 / np.pi / kb / Tsw) ** (3.0 / 2)
        * np.exp(-m_p * vc_coords_mag_sw_frame**2 / 2.0 / kb / Tsw)
    )
    vc_vals_weighted = np.sqrt(mb_vals * vc_vals)

    res = np.sum(dv * dv * dv * vc_vals_weighted) / vlsvobj.read_variable(
        "proton/vg_rho", cellids=cellid
    )

    return res


def vspace_smasher(
    vlsvobj,
    cellid,
    operator,
    dv=40e3,
    vmin=None,
    vmax=None,
    b=None,
    v=None,
    binw=40e3,
    fmin=1e-16,
):
    """
    Function for reducing a 3D VDF to 2D
    (object) vlsvobj = Analysator VLSV file object
    (int) cellid = ID of cell whose VDF you want
    (str) operator = "x", "y", or "z", which velocity component to retain after reduction, or "magnitude" to get the distribution of speeds (untested)
    (float) dv = Velocity space resolution in m/s
    """

    # List of valid operators from which to get an index
    op_list = ["x", "y", "z"]
    op_pairs = [[1, 2], [0, 2], [0, 1]]

    bop_list = ["par", "perp1", "perp2"]

    # Read velocity cell keys and values from vlsv file
    velcels = vlsvobj.read_velocity_cells(cellid)
    vc_coords = vlsvobj.get_velocity_cell_coordinates(list(velcels.keys()))
    vc_vals = np.array(list(velcels.values()))

    ii_fm = np.where(vc_vals >= fmin)
    vc_vals = vc_vals[ii_fm]
    vc_coords = vc_coords[ii_fm, :][0, :, :]

    if operator in op_list:
        vc_coord_arr = vc_coords[:, op_pairs[op_list.index(operator)]]
    elif operator in bop_list:
        bxv = np.cross(b, v)
        bxbxv = np.cross(b, bxv)
        bxbxv = bxbxv / np.linalg.norm(bxbxv)
        bxv = bxv / np.linalg.norm(bxv)
        vc_coord_arr = np.array(
            [np.dot(vc_coords, b), np.dot(vc_coords, bxv), np.dot(vc_coords, bxbxv)]
        ).T
        vc_coord_arr = vc_coord_arr[:, op_pairs[bop_list.index(operator)]]

    vbins = np.sort(np.unique(vc_coords.flatten()))
    if vmin or vmax:
        vbins = np.arange(vmin - binw / 2, vmax + binw / 2 + binw / 4, binw)
    else:
        vbins = np.arange(
            np.min(vbins) - binw / 2, np.max(vbins) + binw / 2 + binw / 4, binw
        )

    vweights = vc_vals * dv

    # Integrate over the perpendicular direction
    hist, xedges, yedges = np.histogram2d(
        vc_coord_arr[:, 0], vc_coord_arr[:, 1], bins=[vbins, vbins], weights=vweights
    )

    # Return the 2D VDF values in units of s^2/m^5 as well as the bin edges to assist in plotting
    return (hist, xedges / 1e3, yedges / 1e3)


def vspace_rotator(
    vlsvobj,
    cellid,
    b=None,
    v=None,
    vlim=8e6,
    dv=40e3,
    fmin=1e-16,
):

    binw = dv

    # Read velocity cell keys and values from vlsv file
    velcels = vlsvobj.read_velocity_cells(cellid)
    vc_coords = vlsvobj.get_velocity_cell_coordinates(list(velcels.keys()))
    vc_vals = np.array(list(velcels.values()))

    ii_fm = np.where(vc_vals >= fmin)
    vc_vals = vc_vals[ii_fm]
    vc_coords = vc_coords[ii_fm, :][0, :, :]

    bxv = np.cross(b, v)
    bxbxv = np.cross(b, bxv)
    bxbxv = bxbxv / np.linalg.norm(bxbxv)
    bxv = bxv / np.linalg.norm(bxv)
    vc_coord_arr = np.array(
        [np.dot(vc_coords, b), np.dot(vc_coords, bxv), np.dot(vc_coords, bxbxv)]
    ).T

    vbins = np.arange(-vlim - binw / 2, vlim + binw / 2 + binw / 4, binw)

    hist, xedges, yedges, zedges = np.histogramdd(
        vc_coord_arr, bins=[vbins, vbins, vbins], weights=vc_vals
    )

    xmesh, ymesh, zmesh = np.meshgrid(
        xedges[:-1] + binw / 2, yedges[:-1] + binw / 2, zedges[:-1] + binw / 2
    )

    vc_vals = hist.flatten()
    vc_coords = np.array([xmesh.flatten(), ymesh.flatten(), zmesh.flatten()]).T

    ii_fm = np.where(vc_vals >= fmin)
    vc_vals = vc_vals[ii_fm]
    vc_coords = vc_coords[ii_fm, :][0, :, :]

    return (vc_coords, vc_vals)


def vspace_extracter(args):

    runid, cellid, fnr, fmin, skip = args
    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )
    outdir = wrkdir_DNR + extrafix + "vdf_txts_new/"

    if skip:
        if os.path.isfile(outdir + "c{}/f{}.txt".format(cellid, fnr)):
            if os.path.getsize(outdir + "c{}/f{}.txt".format(cellid, fnr)) > 0:
                print("File exists and is not empty, skipping!")
                return None

    try:
        velcels = vlsvobj.read_velocity_cells(cellid)
        if not velcels:
            print("velcels is empty")
            return None
        create_dir_if_not_exist(outdir)
        vc_coords = vlsvobj.get_velocity_cell_coordinates(list(velcels.keys()))
        vc_vals = np.array(list(velcels.values()))

        ii_fm = np.where(vc_vals >= fmin)
        vc_vals = vc_vals[ii_fm]
        vc_coords = vc_coords[ii_fm, :][0, :, :]

        vc_x, vc_y, vc_z = vc_coords.T

        out_arr = np.array([vc_x, vc_y, vc_z, vc_vals]).T

        if not os.path.exists(outdir + "c{}".format(cellid)):
            try:
                os.makedirs(outdir + "c{}".format(cellid))
            except OSError:
                pass

        np.savetxt(outdir + "c{}/f{}.txt".format(cellid, fnr), out_arr)

        vlsvobj.optimize_clear_fileindex_for_cellid()
    except:
        vlsvobj.optimize_clear_fileindex_for_cellid()
        return None


def vspace_reducer(
    vlsvobj,
    cellid,
    operator,
    dv=40e3,
    vmin=None,
    vmax=None,
    b=None,
    v=None,
    binw=40e3,
    fmin=1e-16,
):
    """
    Function for reducing a 3D VDF to 1D
    (object) vlsvobj = Analysator VLSV file object
    (int) cellid = ID of cell whose VDF you want
    (str) operator = "x", "y", or "z", which velocity component to retain after reduction, or "magnitude" to get the distribution of speeds (untested)
    (float) dv = Velocity space resolution in m/s
    """

    # List of valid operators from which to get an index
    op_list = ["x", "y", "z"]

    # Read velocity cell keys and values from vlsv file
    velcels = vlsvobj.read_velocity_cells(cellid)
    vc_coords = vlsvobj.get_velocity_cell_coordinates(list(velcels.keys()))
    vc_vals = np.array(list(velcels.values()))

    ii_fm = np.where(vc_vals >= fmin)
    vc_vals = vc_vals[ii_fm]
    vc_coords = vc_coords[ii_fm, :][0, :, :]

    # Select coordinates of chosen velocity component
    if operator in op_list:
        vc_coord_arr = vc_coords[:, op_list.index(operator)]
    elif operator == "magnitude":
        vc_coord_arr = np.sqrt(
            vc_coords[:, 0] ** 2 + vc_coords[:, 1] ** 2 + vc_coords[:, 2] ** 2
        )
    elif operator == "par":
        # print("par")
        vc_coord_arr = np.dot(vc_coords, b)
    elif operator == "perp1":
        # print("perp")
        bxv = np.cross(b, v)
        bxv = bxv / np.linalg.norm(bxv)
        vc_coord_arr = np.dot(vc_coords, bxv)
    elif operator == "perp2":
        bxv = np.cross(b, v)
        bxbxv = np.cross(b, bxv)
        bxbxv = bxbxv / np.linalg.norm(bxbxv)
        vc_coord_arr = np.dot(vc_coords, bxbxv)

    # Create histogram bins, one for each unique coordinate of the chosen velocity component
    vbins = np.sort(np.unique(vc_coords.flatten()))
    if vmin or vmax:
        vbins = np.arange(vmin - binw / 2, vmax + binw / 2 + binw / 4, binw)
    else:
        vbins = np.arange(
            np.min(vbins) - binw / 2, np.max(vbins) + binw / 2 + binw / 4, binw
        )

    # Create weights, <3D VDF value>*<vspace cell side area>, so that the histogram binning essentially performs an integration
    vweights = vc_vals * dv * dv

    # Integrate over the perpendicular directions
    hist, bin_edges = np.histogram(vc_coord_arr, bins=vbins, weights=vweights)

    # Return the 1D VDF values in units of s/m^4 as well as the bin edges to assist in plotting
    return (hist, bin_edges / 1e3)


def generate_1d_vdf_plots(vdf_axes, vobj, ci):

    B = vobj.read_variable("vg_b_vol", cellids=ci)
    V = vobj.read_variable("proton/vg_v", cellids=ci)
    b = B / np.linalg.norm(B)
    v = V / np.linalg.norm(V)

    hist, bin_edges = vspace_reducer(vobj, ci, "x", b=b, v=v, vmin=-2000e3, vmax=2000e3)
    bin_centers = bin_edges[:-1] + 0.5 * (bin_edges[1] - bin_edges[0])
    vdf_axes[0].plot(bin_centers, hist, "-", color=CB_color_cycle[0], label="x")

    hist, bin_edges = vspace_reducer(vobj, ci, "y", b=b, v=v, vmin=-2000e3, vmax=2000e3)
    bin_centers = bin_edges[:-1] + 0.5 * (bin_edges[1] - bin_edges[0])
    vdf_axes[0].plot(bin_centers, hist, "-", color=CB_color_cycle[1], label="y")

    hist, bin_edges = vspace_reducer(vobj, ci, "z", b=b, v=v, vmin=-2000e3, vmax=2000e3)
    bin_centers = bin_edges[:-1] + 0.5 * (bin_edges[1] - bin_edges[0])
    vdf_axes[0].plot(bin_centers, hist, "-", color=CB_color_cycle[2], label="z")

    hist, bin_edges = vspace_reducer(
        vobj, ci, "par", b=b, v=v, vmin=-2000e3, vmax=2000e3
    )
    bin_centers = bin_edges[:-1] + 0.5 * (bin_edges[1] - bin_edges[0])
    vdf_axes[1].plot(bin_centers, hist, "-", color=CB_color_cycle[0], label="par")

    hist, bin_edges = vspace_reducer(
        vobj, ci, "perp1", b=b, v=v, vmin=-2000e3, vmax=2000e3
    )
    bin_centers = bin_edges[:-1] + 0.5 * (bin_edges[1] - bin_edges[0])
    vdf_axes[1].plot(bin_centers, hist, "-", color=CB_color_cycle[1], label="perp1")

    hist, bin_edges = vspace_reducer(
        vobj, ci, "perp2", b=b, v=v, vmin=-2000e3, vmax=2000e3
    )
    bin_centers = bin_edges[:-1] + 0.5 * (bin_edges[1] - bin_edges[0])
    vdf_axes[1].plot(bin_centers, hist, "-", color=CB_color_cycle[2], label="perp2")

    vdf_axes[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncols=1)
    vdf_axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncols=1)


def ellipse_params(weight, mean, cov, normal, rho, B):
    normals = ["x", "y", "z"]
    idx = normals.index(normal)

    pairs = [[1, 2], [0, 2], [0, 1]]

    mean_proj = mean[pairs[idx]]
    cov_proj = cov[pairs[idx], :][:, pairs[idx]]

    vals, vecs = np.linalg.eigh(cov_proj)
    order = np.argsort(vals)[::-1]
    major_val, minor_val = vals[order]
    major_vec = vecs[:, order[0]]

    width, height = 2 * np.sqrt(major_val), 2 * np.sqrt(minor_val)
    angle = np.degrees(np.arctan2(major_vec[1], major_vec[0]))

    Ttensor = cov * m_p / kb
    TtensorRot = pt.vlsvfile.reduction.rotateTensorToVector(Ttensor, B)
    Tpar = TtensorRot[2, 2]
    Tperp = 0.5 * (TtensorRot[0, 0] + TtensorRot[1, 1])
    dens = rho * weight / 1e6

    return (mean_proj, width, height, angle, dens, Tpar, Tperp)


def plot_ellipses(means, covs, weights, ax, normal, B, rho, leg=False):

    # edgecolors = [
    #     "#000000",
    #     "#377eb8",
    #     "#e41a1c",
    #     "#999999",
    #     "#a65628",
    #     "#4daf4a",
    #     "#ff7f00",
    #     "#f781bf",
    #     "#984ea3",
    #     "#dede00",
    # ]
    edgecolors = CB_color_cycle
    linestyles = ["solid", "dashed", "dotted", "dashdot"]

    niter = plot_gmm

    for idx in range(niter):
        mean, width, height, angle, dens, Tpar, Tperp = ellipse_params(
            weights[idx], means[idx], covs[idx], normal, rho, B
        )
        ellipse = mpatches.Ellipse(
            mean,
            width,
            height,
            angle=angle,
            edgecolor=edgecolors[idx],
            facecolor="none",
            lw=2.5,
        )
        ax.add_patch(ellipse)
        ax.plot(
            mean[0],
            mean[1],
            "o",
            color=edgecolors[idx],
            label="$G{},\\rho = {:.1f},\\,v=({:.0f},{:.0f},{:.0f}),$\n$\\,T_\\parallel={:.1f},\\,T_\\perp={:.1f}$".format(
                idx + 1,
                dens,
                means[idx][0],
                means[idx][1],
                means[idx][2],
                Tpar,
                Tperp,
            ),
        )
        if leg:
            print(
                "\n"
                + "$G{},\\rho = {:.1f},\\,v=({:.0f},{:.0f},{:.0f}),$\n$\\,T_\\parallel={:.1f},\\,T_\\perp={:.1f}$".format(
                    idx + 1,
                    dens,
                    means[idx][0],
                    means[idx][1],
                    means[idx][2],
                    Tpar,
                    Tperp,
                )
                + "\n"
            )
    if leg:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=16)


def get_gmm_params(nMaxwellians, ci, fnr):

    try:
        gmm_fit = np.loadtxt(
            wrkdir_DNR
            + "vdf_gmm_new/n{}/c{}/f{}.fit".format(nMaxwellians, int(ci), fnr)
        )
    except:
        raise Exception("Could not read GMM file")

    weights = []
    means = []
    covs = []
    traces = []
    for idx in range(nMaxwellians):
        weights.append(gmm_fit[idx, 0])
        means.append(gmm_fit[idx, 1:4] / 1e3)
        covs.append(np.reshape(gmm_fit[idx, 4:13], (3, 3)) / 1e6)
        traces.append(np.trace(np.reshape(gmm_fit[idx, 4:13], (3, 3))))
    # weights_sorted = np.array(weights)[np.argsort(traces)]
    # means_sorted = np.array(means)[np.argsort(traces), :]
    # covs_sorted = np.array(covs)[np.argsort(traces), :, :]
    weights_sorted = weights
    means_sorted = means
    covs_sorted = covs

    return (weights_sorted, means_sorted, covs_sorted)


def generate_vdf_plots(vdf_axes, vobj, ci):

    gmm_success = True

    print("Plot GMM is {}".format(plot_gmm))
    B = vobj.read_variable("vg_b_vol", cellids=ci)
    rho = vobj.read_variable("proton/vg_rho", cellids=ci)
    cmap = "buda"

    boxwidth = 3000e3
    fnr = int(vobj.read_parameter("time"))
    if plot_gmm:
        try:
            weights_sorted, means_sorted, covs_sorted = get_gmm_params(
                plot_gmm, ci, fnr
            )
        except:
            gmm_success = False

    pt.plot.plot_vdf(
        axes=vdf_axes[0],
        vlsvobj=vobj,
        cellids=[ci],
        colormap=cmap,
        bvector=1,
        xy=1,
        slicethick=slicethick_g,
        box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
        # setThreshold=1e-16,
        scale=scale_g,
        fmin=1e-10,
        fmax=1e-4,
        contours=7,
        nocb=True,
        title="",
        useimshow=True,
    )
    pt.plot.plot_vdf(
        axes=vdf_axes[1],
        vlsvobj=vobj,
        cellids=[ci],
        colormap=cmap,
        bvector=1,
        xz=1,
        slicethick=slicethick_g,
        box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
        # setThreshold=1e-16,
        scale=scale_g,
        fmin=1e-10,
        fmax=1e-4,
        contours=7,
        nocb=True,
        title="",
        useimshow=True,
    )
    pt.plot.plot_vdf(
        axes=vdf_axes[2],
        vlsvobj=vobj,
        cellids=[ci],
        colormap=cmap,
        bvector=1,
        yz=1,
        slicethick=slicethick_g,
        box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
        # setThreshold=1e-16,
        scale=scale_g,
        fmin=1e-10,
        fmax=1e-4,
        contours=7,
        cbaxes=vdf_axes[3],
        cb_horizontal=True,
        cbtitle="",
        title="",
        useimshow=True,
    )
    if plot_gmm and gmm_success:
        plot_ellipses(
            means_sorted,
            covs_sorted,
            weights_sorted,
            vdf_axes[0],
            "z",
            B,
            rho,
            leg=True,
        )
        plot_ellipses(
            means_sorted, covs_sorted, weights_sorted, vdf_axes[1], "y", B, rho
        )
        plot_ellipses(
            means_sorted,
            covs_sorted,
            weights_sorted,
            vdf_axes[2],
            "x",
            B,
            rho,
        )


def generate_vdf_B_plots(vdf_axes, vobj, ci):

    boxwidth = 3000e3

    pt.plot.plot_vdf(
        axes=vdf_axes[0],
        vlsvobj=vobj,
        cellids=[ci],
        colormap="batlow",
        # bvector=1,
        bpara=1,
        slicethick=slicethick_g,
        box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
        setThreshold=1e-16,
        scale=scale_g,
        fmin=1e-10,
        fmax=1e-4,
        contours=7,
        nocb=True,
        title="",
    )
    pt.plot.plot_vdf(
        axes=vdf_axes[1],
        vlsvobj=vobj,
        cellids=[ci],
        colormap="batlow",
        # bvector=1,
        bpara1=1,
        slicethick=slicethick_g,
        box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
        setThreshold=1e-16,
        scale=scale_g,
        fmin=1e-10,
        fmax=1e-4,
        contours=7,
        nocb=True,
        title="",
    )
    pt.plot.plot_vdf(
        axes=vdf_axes[2],
        vlsvobj=vobj,
        cellids=[ci],
        colormap="batlow",
        # bvector=1,
        bperp=1,
        slicethick=slicethick_g,
        box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
        setThreshold=1e-16,
        scale=scale_g,
        fmin=1e-10,
        fmax=1e-4,
        contours=7,
        cbaxes=vdf_axes[3],
        cb_horizontal=True,
        title="",
    )


def ext_bs_mp(ax, XmeshXY, YmeshXY, pass_maps):
    beta_star = pass_maps["vg_beta_star"]
    rho = pass_maps["proton/vg_rho"]
    pdynx = pass_maps["proton/vg_pdynx"]

    # ax.contour(XmeshXY, YmeshXY, rho, [2e6], colors=["red"])
    # try:
    #     ax.contour(XmeshXY, YmeshXY, Tcore, [1.5e6], colors=["red"])
    # except:
    #     pass
    ax.contour(XmeshXY, YmeshXY, beta_star, [0.3], colors=["white"])
    ax.contour(
        XmeshXY, YmeshXY, pdynx, [0.5 * m_p * 1e6 * 750e3 * 750e3], colors=["black"]
    )


def generate_cmap_plots(cmap_axes, vobj, x0, y0, z0, limitedsize):

    boxwidth = 4
    # fsaved = "yellow"
    fsaved = None
    lw = 1

    fnr = int(vobj.read_parameter("time"))

    rawpoints_ms = np.loadtxt(
        wrkdir_DNR + "" + "raw_bs_coords/{}.coords.ms".format(fnr)
    )
    interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])

    pt.plot.plot_colormap3dslice(
        axes=cmap_axes[0],
        vlsvobj=vobj,
        var="proton/vg_Pdyn",
        vmin=0.05,
        vmax=2,
        lin=5,
        vscale=1e9,
        cbtitle="$P_\\mathrm{dyn}$ [nPa]",
        usesci=0,
        boxre=[x0 - boxwidth, x0 + boxwidth, y0 - boxwidth, y0 + boxwidth],
        nocb=True,
        colormap="batlow",
        scale=scale_g,
        tickinterval=2.0,
        normal="z",
        cutpointre=z0,
        title="",
        limitedsize=limitedsize,
        # external=ext_bs_mp,
        pass_vars=["vg_beta_star", "proton/vg_rho", "proton/vg_pdynx"],
        fsaved=fsaved,
        useimshow=True,
    )
    cmap_axes[0].axvline(x0, linestyle="dashed", linewidth=lw, color="k")
    cmap_axes[0].axhline(y0, linestyle="dashed", linewidth=lw, color="k")
    y_arr = np.linspace(y0 - boxwidth, y0 + boxwidth, 100)
    z_arr = np.ones_like(y_arr) * z0
    x_arr = polyval_bs_at_time(fnr, y_arr, z_arr, ms=True)
    ms_x_of_y = interpolator_ms(y_arr, np.ones_like(z_arr) * z0)
    cmap_axes[0].plot(ms_x_of_y, y_arr, linewidth=lw, color="red")
    cmap_axes[0].plot(x_arr, y_arr, linewidth=lw, color="black")

    pt.plot.plot_colormap3dslice(
        axes=cmap_axes[1],
        vlsvobj=vobj,
        var="proton/vg_Pdyn",
        vmin=0.05,
        vmax=2,
        lin=5,
        vscale=1e9,
        cbtitle="$P_\\mathrm{dyn}$ [nPa]",
        usesci=0,
        boxre=[x0 - boxwidth, x0 + boxwidth, z0 - boxwidth, z0 + boxwidth],
        nocb=True,
        colormap="batlow",
        scale=scale_g,
        tickinterval=2.0,
        normal="y",
        cutpointre=y0,
        title="",
        limitedsize=limitedsize,
        # external=ext_bs_mp,
        pass_vars=["vg_beta_star", "proton/vg_rho", "proton/vg_pdynx"],
        fsaved=fsaved,
        useimshow=True,
    )
    cmap_axes[1].axvline(x0, linestyle="dashed", linewidth=lw, color="k")
    cmap_axes[1].axhline(z0, linestyle="dashed", linewidth=lw, color="k")
    z_arr = np.linspace(z0 - boxwidth, z0 + boxwidth, 100)
    y_arr = np.ones_like(z_arr) * y0
    x_arr = polyval_bs_at_time(fnr, y_arr, z_arr, ms=True)
    ms_x_of_z = interpolator_ms(np.ones_like(y_arr) * y0, z_arr)
    cmap_axes[1].plot(ms_x_of_z, z_arr, linewidth=lw, color="red")
    cmap_axes[1].plot(x_arr, z_arr, linewidth=lw, color="black")

    pt.plot.plot_colormap3dslice(
        axes=cmap_axes[2],
        vlsvobj=vobj,
        var="proton/vg_Pdyn",
        vmin=0.05,
        vmax=2,
        lin=5,
        vscale=1e9,
        # cbtitle="$P_\\mathrm{dyn}$ [nPa]",
        usesci=0,
        boxre=[y0 - boxwidth, y0 + boxwidth, z0 - boxwidth, z0 + boxwidth],
        cbaxes=cmap_axes[3],
        cb_horizontal=True,
        colormap="batlow",
        scale=scale_g,
        tickinterval=2.0,
        normal="x",
        cutpointre=x0,
        title="",
        limitedsize=limitedsize,
        # external=ext_bs_mp,
        pass_vars=["vg_beta_star", "proton/vg_rho", "proton/vg_pdynx"],
        fsaved=fsaved,
        useimshow=True,
        cbtitle="",
    )
    cmap_axes[2].axvline(y0, linestyle="dashed", linewidth=lw, color="k")
    cmap_axes[2].axhline(z0, linestyle="dashed", linewidth=lw, color="k")
    y_arr = np.linspace(y0 - boxwidth, y0 + boxwidth, 100)
    z_arr = z_arr = np.linspace(z0 - boxwidth, z0 + boxwidth, 100)
    ymesh, zmesh = np.meshgrid(y_arr, z_arr)
    xmesh = polyval_bs_at_time(fnr, ymesh, zmesh, ms=True)
    xmesh_raw = interpolator_ms(ymesh, zmesh)
    cmap_axes[2].contour(ymesh, zmesh, xmesh_raw, [x0], linewidths=[lw], colors=["red"])
    cmap_axes[2].contour(ymesh, zmesh, xmesh, [x0], linewidths=[lw], colors=["black"])


def generate_ts_plot(ts_axes, ts_data, ci, coords, t0, t1):

    plot_labels = [
        "$\\rho$",
        "$v_x$",
        "$v_y$",
        "$v_z$",
        None,  # "$|v|$",
        None,  # "$P_\\mathrm{dyn}$",
        "$B_x$",
        "$B_y$",
        "$B_z$",
        None,  # "$|B|$",
        "$E_x$",
        "$E_y$",
        "$E_z$",
        None,  # "$|E|$",
        "$T_\\parallel$",
        "$T_\\perp$",
    ]
    draw_legend = [
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    ylabels = [
        "$\\rho~[\\mathrm{cm}^{-3}]$",
        "$v~[\\mathrm{km/s}]$",
        "$P_\\mathrm{dyn}~[\\mathrm{nPa}]$",
        "$B~[\\mathrm{nT}]$",
        "$E~[\\mathrm{mV/m}]$",
        "$T~[\\mathrm{MK}]$",
    ]
    plot_index = [0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5]
    plot_colors = [
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
    ]
    ts_avgs = np.nanmean(ts_data, axis=1)

    t_arr = np.arange(600, 991 + 0.1, 1)
    tavg_arr = uniform_filter1d(
        ts_data[5, :], 180, mode="constant", cval=np.nanmean(ts_data[5, :])
    )
    pdynx = m_p * ts_data[0] * 1e6 * ts_data[1] * 1e3 * ts_data[1] * 1e3 * 1e9
    tavg_x_arr = uniform_filter1d(pdynx, 180, mode="constant", cval=np.nanmean(pdynx))

    ts_axes[0].set_title(
        "Run: {}, $x_0$: {:.3f}, $y_0$: {:.3f}, $z_0$: {:.3f}, cell: {}".format(
            "FIF", coords[0], coords[1], coords[2], int(ci)
        ),
        fontsize=28,
        pad=20,
    )
    ts_axes[-1].set_xlabel("$t$ [s]", fontsize=24, labelpad=10)
    for idx in range(len(plot_labels)):
        ax = ts_axes[plot_index[idx]]
        curr_lab = plot_labels[idx]
        # if idx in [0, 1, 2, 3, 14, 15]:
        #     curr_lab = curr_lab + ", avg={:.0f}".format(ts_avgs[idx])
        ax.plot(
            t_arr,
            ts_data[idx],
            "-",
            color=plot_colors[idx],
            label=curr_lab,
        )
        if idx == 5:
            ax.plot(
                t_arr,
                2 * tavg_arr,
                color=CB_color_cycle[1],
                linestyle="dashed",
                label="$2\\langle P_\\mathrm{dyn}\\rangle$",
            )
            ax.plot(
                t_arr,
                pdynx,
                "-",
                color=CB_color_cycle[0],
                label="$P_{\\mathrm{dyn},x}$",
            )
            ax.plot(
                t_arr,
                3 * tavg_x_arr,
                color=CB_color_cycle[2],
                linestyle="dashed",
                label="$3\\langle P_{\\mathrm{dyn},x}\\rangle$",
            )

        if clip_to_jet_interval:
            ax.set_xlim(max(t0 - 30, 690), min(t1 + 30, 900))
        else:
            ax.set_xlim(min(t0, 690), max(t1, 900))
        if draw_legend[idx]:
            ncols = 1
            if idx == 5:
                ncols = 1
            ax.legend(
                loc="center left", bbox_to_anchor=(1.01, 0.5), ncols=ncols, fontsize=20
            )

    pdynx_peaks = argrelextrema(pdynx, np.greater)[0]
    pdyn_peaks = argrelextrema(ts_data[5, :], np.greater)[0]

    if pdynx_peaks.size > 0:
        pdynx_peak_times = t_arr[
            pdynx_peaks[pdynx[pdynx_peaks] >= 3 * tavg_x_arr[pdynx_peaks]]
        ]
    if pdyn_peaks.size > 0:
        pdyn_peak_times = t_arr[
            pdyn_peaks[ts_data[5, :][pdyn_peaks] >= 2 * tavg_arr[pdyn_peaks]]
        ]

    for idx, ax in enumerate(ts_axes):
        ax.grid()
        ax.set_ylabel(ylabels[idx], fontsize=24, labelpad=10)
        ax.fill_between(
            t_arr,
            0,
            1,
            where=ts_data[5, :] > 2 * tavg_arr,
            color="red",
            alpha=0.2,
            transform=ax.get_xaxis_transform(),
            linewidth=0,
        )
        ax.fill_between(
            t_arr,
            0,
            1,
            where=pdynx > 3 * tavg_x_arr,
            color="green",
            alpha=0.2,
            transform=ax.get_xaxis_transform(),
            linewidth=0,
        )
        ax.tick_params(labelsize=24)
        [ax.axvline(x, color="red", linestyle="dotted") for x in pdyn_peak_times]
        [ax.axvline(x, color="green", linestyle="dotted") for x in pdynx_peak_times]


def generate_axes(fig):
    gridspec = fig.add_gridspec(nrows=6, ncols=9)
    axes = {}
    axes["cmap_xy"] = fig.add_subplot(gridspec[0:2, 0:2])
    axes["cmap_xz"] = fig.add_subplot(gridspec[2:4, 0:2])
    axes["cmap_yz"] = fig.add_subplot(gridspec[4:6, 0:2])
    axes["vdf_xy"] = fig.add_subplot(gridspec[0:2, 2:4])
    axes["vdf_xz"] = fig.add_subplot(gridspec[2:4, 2:4])
    axes["vdf_yz"] = fig.add_subplot(gridspec[4:6, 2:4])
    axes["rho"] = fig.add_subplot(gridspec[0:1, 4:9])
    axes["v"] = fig.add_subplot(gridspec[1:2, 4:9])
    axes["pdyn"] = fig.add_subplot(gridspec[2:3, 4:9])
    axes["b"] = fig.add_subplot(gridspec[3:4, 4:9])
    axes["e"] = fig.add_subplot(gridspec[4:5, 4:9])
    axes["t"] = fig.add_subplot(gridspec[5:6, 4:9])
    axes["cmap_cb"] = fig.add_axes((0, -0.03, 0.2, 0.01))
    axes["vdf_cb"] = fig.add_axes((0.25, -0.03, 0.2, 0.01))
    return axes


def make_yz_slice_one(fnr):

    global fnr_g
    fnr_g = fnr
    global xcut_g

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )

    fig, ax_list = plt.subplots(2, 2, figsize=(12, 12), layout="compressed")
    ax_flat = ax_list.flatten()
    cbax = fig.add_axes((1.01, 0, 0.05, 1))

    # xcuts = [11, 11.5, 12, 12.5]
    xcuts = [11, 12, 12.5, 13]

    pdynsw = m_p * 1e6 * 750e3 * 750e3 * 1e9

    for idx in range(4):
        xcut_g = xcuts[idx]
        pt.plot.plot_colormap3dslice(
            axes=ax_flat[idx],
            vlsvobj=vlsvobj,
            cbaxes=cbax,
            var="proton/vg_Pdyn",
            vmin=0.0 * pdynsw,
            vmax=2.0 * pdynsw,
            lin=5,
            vscale=1e9,
            cbtitle="$P_\\mathrm{dyn}$ [nPa]",
            usesci=0,
            boxre=[-15, 15, -15, 15],
            # nocb=True,
            colormap="roma_r",
            scale=1.3,
            tickinterval=3.0,
            normal="x",
            cutpointre=xcuts[idx],
            limitedsize=True,
            external=ext_jet,
            pass_vars=[
                "vg_beta_star",
                "proton/vg_rho",
                "proton/vg_pdynx",
                "proton/vg_pdyn",
            ],
        )
        ax_flat[idx].label_outer()

    fig.savefig(
        wrkdir_DNR + "xcuts/{}.png".format(int(fnr)), dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def save_yz_slice_one(fnr):

    normal = "x"
    # normal = [0.8660254037844387, -0.5, 0]

    global fnr_g
    fnr_g = fnr
    global xcut_g

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )

    fig, ax_list = plt.subplots(2, 2, figsize=(15, 15), layout="compressed")
    ax_flat = ax_list.flatten()
    cbax = fig.add_axes((1.01, 0, 0.05, 1))

    # xcuts = [11, 11.5, 12, 12.5]
    xcuts = [13, 13.5, 14, 14.5]

    pdynsw = m_p * 1e6 * 750e3 * 750e3 * 1e9

    for idx in range(4):
        xcut_g = xcuts[idx]
        pt.plot.plot_colormap3dslice(
            axes=ax_flat[idx],
            vlsvobj=vlsvobj,
            cbaxes=cbax,
            var="proton/vg_Pdyn",
            vmin=0.0 * pdynsw,
            vmax=2 * pdynsw,
            lin=5,
            vscale=1e9,
            cbtitle="$P_\\mathrm{dyn}$ [nPa]",
            usesci=0,
            boxre=[-15, 15, -15, 15],
            # nocb=True,
            colormap="roma_r",
            scale=1.3,
            tickinterval=3.0,
            normal=normal,
            cutpointre=xcuts[idx],
            limitedsize=True,
            external=ext_save,
            pass_vars=["proton/vg_pdynx", "proton/vg_pdyn"],
        )

    plt.close(fig)


def ext_save(ax, XmeshXY, YmeshXY, pass_maps):
    pdyn = pass_maps["proton/vg_pdyn"]
    pdynx = pass_maps["proton/vg_pdynx"]

    np.savetxt(
        "/wrk-vakka/users/jesuni/jets_3D/txts/xcuts/{}_{}.pdyn".format(fnr_g, xcut_g),
        pdyn,
    )
    np.savetxt(
        "/wrk-vakka/users/jesuni/jets_3D/txts/xcuts/{}_{}.pdynx".format(fnr_g, xcut_g),
        pdynx,
    )


def ext_jet(ax, XmeshXY, YmeshXY, pass_maps):

    beta_star = pass_maps["vg_beta_star"]
    rho = pass_maps["proton/vg_rho"]
    pdynx = pass_maps["proton/vg_pdynx"]
    pdyn = pass_maps["proton/vg_pdyn"]

    pdynx_avg = np.loadtxt(
        "/wrk-vakka/users/jesuni/jets_3D/txts/xcut_avgs/{}_{}.pdynx".format(
            fnr_g, xcut_g
        )
    )
    pdyn_avg = np.loadtxt(
        "/wrk-vakka/users/jesuni/jets_3D/txts/xcut_avgs/{}_{}.pdyn".format(
            fnr_g, xcut_g
        )
    )

    ax.contour(XmeshXY, YmeshXY, rho, [2e6], colors=["orange"])
    ax.contour(XmeshXY, YmeshXY, beta_star, [0.3], colors=["white"])
    ax.contour(
        XmeshXY, YmeshXY, pdynx, [0.5 * m_p * 1e6 * 750e3 * 750e3], colors=["black"]
    )
    ax.contour(XmeshXY, YmeshXY, pdynx / pdynx_avg, [3.0], colors=["green"])
    ax.contour(XmeshXY, YmeshXY, pdyn / pdyn_avg, [2.0], colors=["red"])


def calc_xcut_avgs(xcut):

    fnr_range_full = np.arange(600, 991, 1)
    fnr_range = np.arange(690, 901, 1)
    template_arr_shape = np.loadtxt(
        "/wrk-vakka/users/jesuni/jets_3D/txts/xcuts/600_11.pdyn"
    ).shape
    full_arr = np.zeros(
        (template_arr_shape[0], template_arr_shape[1], fnr_range_full.size), dtype=float
    )
    full_arr_x = np.zeros(
        (template_arr_shape[0], template_arr_shape[1], fnr_range_full.size), dtype=float
    )
    for idx in range(fnr_range_full.size):
        full_arr[:, :, idx] = np.loadtxt(
            "/wrk-vakka/users/jesuni/jets_3D/txts/xcuts/{}_{}.pdyn".format(
                fnr_range_full[idx], xcut
            )
        )
        full_arr_x[:, :, idx] = np.loadtxt(
            "/wrk-vakka/users/jesuni/jets_3D/txts/xcuts/{}_{}.pdynx".format(
                fnr_range_full[idx], xcut
            )
        )
    for idx in range(fnr_range.size):
        avg = np.nanmean(full_arr[:, :, idx : idx + 180], axis=-1)
        avgx = np.nanmean(full_arr_x[:, :, idx : idx + 180], axis=-1)
        np.savetxt(
            "/wrk-vakka/users/jesuni/jets_3D/txts/xcut_avgs/{}_{}.pdyn".format(
                fnr_range[idx], xcut
            ),
            avg,
        )
        np.savetxt(
            "/wrk-vakka/users/jesuni/jets_3D/txts/xcut_avgs/{}_{}.pdynx".format(
                fnr_range[idx], xcut
            ),
            avgx,
        )


def make_yz_anim(n_processes=16, sav=False):

    fnr_range = np.arange(690, 901, 1)
    # fnr_range = np.arange(690, 701, 1)

    if sav:
        fnr_range = np.arange(600, 991, 1)
        with Pool(processes=n_processes) as pool:
            pool.map(save_yz_slice_one, fnr_range)
    else:
        outfilename = "/wrk-vakka/users/jesuni/jets_3D/yz_cuts.mp4"
        with Pool(processes=n_processes) as pool:
            pool.map(make_yz_slice_one, fnr_range)

        subprocess.run(
            "cat $(find /wrk-vakka/users/jesuni/jets_3D/xcuts -maxdepth 1 -name '*.png' | sort -V) | ffmpeg -framerate 5 -i - -b:v 2500k -vf scale=1600:-2 -y {}".format(
                outfilename
            ),
            shell=True,
        )
        subprocess.run("rm /wrk-vakka/users/jesuni/jets_3D/xcuts/* -f", shell=True)


def make_shell_anim(n_processes=16, shellre=13.5):

    fnr_range = np.arange(690, 901, 1)

    outfilename = "/wrk-vakka/users/jesuni/jets_3D/shell_{}.mp4".format(shellre)
    args = [[fnr, shellre] for fnr in fnr_range]
    with Pool(processes=n_processes) as pool:
        pool.map(make_shell_map_one, args)

    subprocess.run(
        "cat $(find /wrk-vakka/users/jesuni/jets_3D/shells/{} -maxdepth 1 -name '*.png' | sort -V) | ffmpeg -framerate 5 -i - -b:v 2500k -vf scale=1600:-2 -y {}".format(
            shellre, outfilename
        ),
        shell=True,
    )
    subprocess.run(
        "rm /wrk-vakka/users/jesuni/jets_3D/shells/{}/* -f".format(shellre), shell=True
    )


def spherical_to_cartesian(r, theta, phi):

    x = r * np.cos(theta) * np.cos(phi)
    y = r * np.cos(theta) * np.sin(phi)
    z = r * np.sin(theta)

    return (x, y, z)


def find_bs(vlsvobj, r0, theta, phi, dr=1000e3, tol=1e-3, maxiter=1000):

    coord = np.array(spherical_to_cartesian(r0, theta, phi))
    u = coord / np.linalg.norm(coord)

    rho_thresh = 2e6
    iter = 0

    rho = vlsvobj.read_interpolated_variable("proton/vg_rho", coord)
    diff = np.abs(rho - rho_thresh)
    old_diff = np.abs(rho - rho_thresh)

    while np.abs(diff) / rho_thresh >= tol:
        coord = coord + u * dr
        rho = vlsvobj.read_interpolated_variable("proton/vg_rho", coord)
        diff = np.abs(rho - rho_thresh)
        # print("BS", diff, old_diff)
        if diff > old_diff:
            dr = -dr / 2.0

        iter += 1
        if iter > maxiter:
            break

    return coord


def find_bs_cart(vlsvobj, x0, y, z, dr=1000e3, maxiter=1000):

    coord = np.array([x0, y, z])

    rho_thresh = 2e6
    iter = 0

    rho = vlsvobj.read_interpolated_variable("proton/vg_rho", coord)

    v = vlsvobj.read_interpolated_variable("proton/vg_v", coord)
    dt = dr / np.linalg.norm(v)

    while rho < rho_thresh:
        coord = coord + v * dt
        rho = vlsvobj.read_interpolated_variable("proton/vg_rho", coord)

        v = vlsvobj.read_interpolated_variable("proton/vg_v", coord)
        dt = dr / np.linalg.norm(v)

        iter += 1
        if iter > maxiter:
            print("Flowtracing reached maximum iterations, returning nan")
            return np.array([np.nan, np.nan, np.nan])

    return coord


def find_bs_cart_ms(vlsvobj, x0, y, z, dr=1000e3, maxiter=1000):
    # NOTE: Calculating the local fast mode speed in the direction of bulk velocity and comparing that to the bulk speed does not result in a shock at M = 1, you still need to know the shock normal

    coord = np.array([x0, y, z])
    fnr = int(vlsvobj.read_parameter("time"))
    coeff = np.loadtxt(wrkdir_DNR + "bs_mp/{}.bs".format(fnr))
    n = bs_mp_normal(coeff, coord[1] / r_e, coord[2] / r_e)

    iter = 0

    # print("Reading variables from cache for fnr {}".format(fnr))
    vms = vlsvobj.read_interpolated_variable("vg_vms", coord)

    v = vlsvobj.read_interpolated_variable("proton/vg_v", coord)

    dt = dr / np.linalg.norm(v)
    # print("Done reading variables from cache for fnr {}".format(fnr))

    Mms = np.abs(np.dot(v, n)) / vms

    while Mms > 1:
        coord = coord + v * dt
        n = bs_mp_normal(coeff, coord[1] / r_e, coord[2] / r_e)
        # print("Reading variables from cache for fnr {}".format(fnr))
        vms = vlsvobj.read_interpolated_variable("vg_vms", coord)

        v = vlsvobj.read_interpolated_variable("proton/vg_v", coord)
        dt = dr / np.linalg.norm(v)
        # print("Done reading variables from cache for fnr {}".format(fnr))

        Mms = np.abs(np.dot(v, n)) / vms

        iter += 1
        if iter > maxiter:
            print("Flowtracing reached maximum iterations, returning nan")
            return np.array([np.nan, np.nan, np.nan])

    return coord


def find_mp(vlsvobj, r0, theta, phi, dr=1000e3, tol=1e-3, maxiter=1000):

    coord = np.array(spherical_to_cartesian(r0, theta, phi))
    u = coord / np.linalg.norm(coord)

    bstar_thresh = 0.3
    iter = 0

    bstar = vlsvobj.read_interpolated_variable("proton/vg_beta_star", coord)
    diff = np.abs(bstar - bstar_thresh)
    old_diff = np.abs(bstar - bstar_thresh)

    while np.abs(diff) >= tol:
        coord = coord + u * dr
        bstar = vlsvobj.read_interpolated_variable("proton/vg_beta_star", coord)
        diff = np.abs(bstar - bstar_thresh)
        # print("MP", diff, old_diff)
        if diff > old_diff:
            dr = -dr / 2.0

        iter += 1
        if iter > maxiter:
            break

    return coord


def bs_mp_normal(coeff, y, z):

    nx = 1
    ny = -(
        coeff[1]
        + 2 * coeff[3] * y
        + 2 * coeff[4] * y * z
        + 2 * coeff[5] * y * z**2
        + coeff[6] * z**2
        + coeff[8] * z
    )
    nz = -(
        coeff[2]
        + coeff[4] * y**2
        + 2 * coeff[5] * y**2 * z
        + 2 * coeff[6] * y * z
        + 2 * coeff[7] * z
        + coeff[8] * y
    )

    n = np.array([nx, ny, nz]) / np.linalg.norm([nx, ny, nz])

    return n


def polyfit_2d(coord_arr):

    x, y, z = coord_arr.T

    mix_arr = np.array(
        [
            1.0 + 0 * y,
            y,
            z,
            y**2,
            z * y**2,
            z**2 * y**2,
            z**2 * y,
            z**2,
            z * y,
        ]
    ).T

    coeff, r, rank, s = lstsq(mix_arr, x)

    return coeff


def polyval_2d(coeff, y, z):

    return (
        coeff[0]
        + coeff[1] * y
        + coeff[2] * z
        + coeff[3] * y**2
        + coeff[4] * z * y**2
        + coeff[5] * z**2 * y**2
        + coeff[6] * z**2 * y
        + coeff[7] * z**2
        + coeff[8] * z * y
    )


def polyval_bs_at_time(fnr, y, z, ms=False, runid="FIF"):

    if ms:
        fit = np.loadtxt(
            "/turso/group/spacephysics/vlasiator/data/L1/3D/{}/bs_600_991.dat.ms".format(
                runid
            )
        )
    else:
        fit = np.loadtxt(
            "/turso/group/spacephysics/vlasiator/data/L1/3D/{}/bs_600_991.dat".format(
                runid
            )
        )
    coeff = fit[int(fnr) - 600, 1:]

    return polyval_2d(coeff, y, z)


def make_single_bs_mp_file(kind, runid="FIF"):

    extrafix = ""
    if runid == "FIL":
        extrafix = "/FIL/"

    arr = np.zeros((392, 10), dtype=float)
    for idx, fnr in enumerate(np.arange(600, 991 + 0.1, 1, dtype=int)):
        if kind == "ms":
            data = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        elif kind == "rho":
            data = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs".format(fnr))
        elif kind == "mp":
            data = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr))
        arr[idx, 0] = fnr
        arr[idx, 1:] = data

    if kind == "ms":
        fname = "/turso/group/spacephysics/vlasiator/data/L1/3D/{}/bs_600_991.dat.ms".format(
            runid
        )
    elif kind == "rho":
        fname = (
            "/turso/group/spacephysics/vlasiator/data/L1/3D/{}/bs_600_991.dat".format(
                runid
            )
        )
    elif kind == "mp":
        fname = (
            "/turso/group/spacephysics/vlasiator/data/L1/3D/{}/mp_600_991.dat".format(
                runid
            )
        )

    if kind != "mp":
        np.savetxt(
            fname,
            arr,
            header="2D 2nd-degree polynomial fit coefficients of the bow shock at different times (column 1)\n"
            + "columns 2-10 = c0-c8 s.t. X = c0 + c1*Y + c2*Z + c3*Y^2 + c4*Z*Y^2 + c5*Z^2*Y^2 + c6*Z^2*Y + c7*Z^2 + c8*Z*Y",
        )
    else:
        np.savetxt(
            fname,
            arr,
            header="2D 2nd-degree polynomial fit coefficients of the magnetopause at different times (column 1)\n"
            + "columns 2-10 = c0-c8 s.t. X = c0 + c1*Y + c2*Z + c3*Y^2 + c4*Z*Y^2 + c5*Z^2*Y^2 + c6*Z^2*Y + c7*Z^2 + c8*Z*Y",
        )


def stopcond_rho(vlsvReader, points, vars):

    rho = vlsvReader.read_interpolated_variable("proton/vg_rho", points)

    return rho > 2.0e6


def stopcond_ms(vlsvReader, points, vars):

    fnr = int(vlsvReader.read_parameter("time"))
    coeff = np.loadtxt(wrkdir_DNR + extrafix_g + "bs_mp/{}.bs".format(fnr))
    n = np.array(
        [
            bs_mp_normal(coeff, points[idx, 1] / r_e, points[idx, 2] / r_e)
            for idx in range(points.shape[0])
        ]
    )

    vms = vlsvReader.read_interpolated_variable("vg_vms", points)
    v = vars
    vn = np.array([np.dot(n[idx], v[idx]) for idx in range(points.shape[0])])
    # print(n, v, np.abs(vn), vms)

    return np.abs(vn) < vms


def bs_trace(vlsvobj, seedpoints, stopcond):

    outarr = pt.calculations.static_field_tracer_3d(
        vlsvobj,
        seedpoints,
        1000,
        100e3,
        direction="+",
        grid_var="proton/vg_v",
        stop_condition=stopcond,
    )

    respoints = []
    for idx in range(outarr.shape[0]):
        currarr = outarr[idx]
        anynan = np.isnan(currarr).any(axis=1)
        if ~(np.isnan(currarr).any()):
            respoints.append([np.nan, np.nan, np.nan])
        elif anynan[~anynan].size > 10:
            respoints.append(currarr[~anynan, :][-1])
        else:
            respoints.append([np.nan, np.nan, np.nan])

    return np.array(respoints)


def make_mp_map_one(args):

    fnr, coords_exist, vcache, runid = args

    if runid == "FIF":
        bulkpath = bulkpath_FIF
        extrafix = ""
    elif runid == "FIL":
        bulkpath = bulkpath_FIL
        extrafix = "/FIL/"

    outdir = wrkdir_DNR + extrafix + "bs_mp"
    create_dir_if_not_exist(outdir)
    create_dir_if_not_exist(wrkdir_DNR + extrafix + "raw_mp_coords")

    if coords_exist:
        mp_xyz = np.loadtxt(wrkdir_DNR + "raw_mp_coords/{}.coords".format(int(fnr)))
    else:
        vlsvobj = pt.vlsvfile.VlsvReader(
            bulkpath + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7)),
            indexer="dict",
        )
        if vcache:
            vlsvobj.read_variable_to_cache("vg_beta_star", "pass")
            vlsvobj.read_variable_to_cache("proton/vg_v", "pass")

        yarr = np.linspace(-10 * r_e, 10 * r_e, 120)
        zarr = np.linspace(-10 * r_e, 10 * r_e, 120)

        ymesh, zmesh = np.meshgrid(yarr, zarr)
        yflat = ymesh.flatten()
        zflat = zmesh.flatten()

        mp_xyz = np.zeros((yflat.size, 3), dtype=float)

        seedpoints = np.array([20 * r_e * np.ones_like(yflat), yflat, zflat]).T

        vertices, surface = pt.calculations.find_magnetopause_sw_streamline_3d(
            bulkpath + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7)),
            vlsvreader=vlsvobj,
            streamline_seeds=seedpoints,
            # seeds_range=[-10 * r_e, 10 * r_e],
            # seeds_n=50,
            # seeds_x0=20 * r_e,
            dl=500e3,
            iterations=500,
            end_x=0 * r_e,
            x_point_n=20,
            sector_n=18,
        )
        mp_xyz = vertices / r_e

        # nchunks = int(np.ceil(yflat.size / 100))

        # for idx in range(nchunks):
        #     print("Processing chunk {:d} of {:d}".format(idx, nchunks - 1))
        #     vertices, surface = pt.calculations.find_magnetopause_sw_streamline_3d(
        #         bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7)),
        #         vlsvreader=vlsvobj,
        #         streamline_seeds=seedpoints[idx * 100 : (idx + 1) * 100, :],
        #         dl=100e3,
        #         iterations=1000,
        #         end_x=-10 * r_e,
        #         x_point_n=50,
        #         sector_n=50,
        #     )
        #     mp_xyz[idx * 100 : (idx + 1) * 100, :] = vertices / r_e

    mp_xyz = mp_xyz[~np.isnan(mp_xyz).any(axis=1), :]
    print("Flowline tracing done for fnr {}".format(fnr))
    mp_coeff = polyfit_2d(mp_xyz)

    np.savetxt(outdir + "/{}.mp".format(int(fnr)), mp_coeff)
    if not coords_exist:
        np.savetxt(
            wrkdir_DNR + extrafix + "raw_mp_coords/{}.coords".format(int(fnr)), mp_xyz
        )


def make_bs_map_one(args):

    fnr, coords_exist, ms, vcache, runid = args

    if runid == "FIF":
        bulkpath = bulkpath_FIF
        extrafix = ""
    elif runid == "FIL":
        bulkpath = bulkpath_FIL
        extrafix = "/FIL/"

    global extrafix_g
    extrafix_g = extrafix

    outdir = wrkdir_DNR + extrafix + "bs_mp"
    create_dir_if_not_exist(outdir)
    create_dir_if_not_exist(wrkdir_DNR + extrafix + "raw_bs_coords")

    if coords_exist:
        if ms:
            bs_xyz = np.loadtxt(
                wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(int(fnr))
            )
        else:
            bs_xyz = np.loadtxt(
                wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords".format(int(fnr))
            )
    else:
        vlsvobj = pt.vlsvfile.VlsvReader(
            bulkpath + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7)),
            indexer="dict",
        )
        # print("Reading variables to cache for fnr {}".format(fnr))
        if vcache:
            vlsvobj.read_variable_to_cache("proton/vg_rho", "pass")
            vlsvobj.read_variable_to_cache("proton/vg_v", "pass")
            vlsvobj.read_variable_to_cache("vg_vms", "pass")
        # print("Done reading variables to cache for fnr {}".format(fnr))

        yarr = np.linspace(-15 * r_e, 15 * r_e, 200)
        zarr = np.linspace(-15 * r_e, 15 * r_e, 200)

        ymesh, zmesh = np.meshgrid(yarr, zarr)
        yflat = ymesh.flatten()
        zflat = zmesh.flatten()

        bs_xyz = np.zeros((yflat.size, 3), dtype=float)

        seedpoints = np.array([20 * r_e * np.ones_like(yflat), yflat, zflat]).T
        nchunks = int(np.ceil(yflat.size / 100))
        if ms:
            stopcond = stopcond_ms
        else:
            stopcond = stopcond_rho
        for idx in range(nchunks):
            print("Processing chunk {:d} of {:d}".format(idx, nchunks - 1))
            bs_xyz[idx * 100 : (idx + 1) * 100, :] = (
                bs_trace(vlsvobj, seedpoints[idx * 100 : (idx + 1) * 100, :], stopcond)
                / r_e
            )

    bs_xyz = bs_xyz[~np.isnan(bs_xyz).any(axis=1), :]
    print("Flowline tracing done for fnr {}".format(fnr))
    bs_coeff = polyfit_2d(bs_xyz)

    if ms:
        np.savetxt(outdir + "/{}.bs.ms".format(int(fnr)), bs_coeff)
    else:
        np.savetxt(outdir + "/{}.bs".format(int(fnr)), bs_coeff)
    if not coords_exist:
        if ms:
            np.savetxt(
                wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(int(fnr)),
                bs_xyz,
            )
        else:
            np.savetxt(
                wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords".format(int(fnr)),
                bs_xyz,
            )


def make_bs_mp_map_all(
    fnr0, fnr1, n_processes=16, coords_exist=False, ms=False, vcache=True, runid="FIF"
):

    fnr_arr = np.arange(fnr0, fnr1 + 0.1, 1, dtype=int)
    args_list = []
    for idx in range(fnr_arr.size):
        args_list.append([fnr_arr[idx], coords_exist, ms, vcache, runid])

    if n_processes > 1:
        with Pool(processes=n_processes) as pool:
            pool.map(make_bs_map_one, args_list)
    else:
        for args in args_list:
            make_bs_map_one(args)

    if ms:
        make_single_bs_mp_file(kind="ms")
    else:
        make_single_bs_mp_file(kind="rho")


def plot_raw_bs(runid="FIF", interpolate=True):

    if runid == "FIF":
        extrafix = ""
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
    elif runid == "FIL":
        extrafix = "/FIL/"
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
    y_arr = np.linspace(-15, 15, 201)
    z_arr = np.linspace(-15, 15, 201)

    outdir = wrkdir_DNR + extrafix + "Figs/raw_bs"
    create_dir_if_not_exist(outdir)

    ymesh, zmesh = np.meshgrid(y_arr, z_arr)

    yflat = ymesh.flatten()
    zflat = zmesh.flatten()

    for fnr in fnr_arr:
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
        ms_x_of_yz = interpolator_ms(yflat, zflat)

        fig, ax = plt.subplots(1, 1, figsize=(10, 10), layout="compressed")
        if interpolate:
            im = ax.pcolormesh(
                ymesh,
                zmesh,
                np.reshape(ms_x_of_yz, ymesh.shape),
                shading="nearest",
                cmap="batlow",
                vmin=6,
                vmax=20,
            )
        else:
            im = ax.scatter(
                rawpoints_ms[:, 1],
                rawpoints_ms[:, 2],
                c=rawpoints_ms[:, 0],
                cmap="batlow",
                vmin=6,
                vmax=20,
                marker="o",
            )
        plt.colorbar(im, ax=ax, label="BS x coordinate [RE]")
        ax.set_xlim(-15, 15)
        ax.set_ylim(-15, 15)
        ax.set_xlabel("Y [RE]")
        ax.set_ylabel("Z [RE]")
        ax.set_title("t = {}s".format(fnr))

        fig.savefig(outdir + "/{}.png".format(fnr), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Plotted raw bow shock for fnr {}".format(fnr))


def plot_bs_deflection(runid="FIF", interpolate=True):

    if runid == "FIF":
        extrafix = ""
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
    elif runid == "FIL":
        extrafix = "/FIL/"
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
    y_arr = np.linspace(-15, 15, 201)
    z_arr = np.linspace(-15, 15, 201)

    outdir = wrkdir_DNR + extrafix + "Figs/bs_deflec"
    create_dir_if_not_exist(outdir)

    ymesh, zmesh = np.meshgrid(y_arr, z_arr)

    yflat = ymesh.flatten()
    zflat = zmesh.flatten()

    for fnr in fnr_arr:
        coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
        ms_x_of_yz = interpolator_ms(yflat, zflat)
        ms_x_of_yz_fit = polyval_2d(coeff_ms, yflat, zflat)

        ms_x_of_yz_fit_at_raw = polyval_2d(
            coeff_ms, rawpoints_ms[:, 1], rawpoints_ms[:, 2]
        )
        var_alt = rawpoints_ms[:, 0] - ms_x_of_yz_fit_at_raw

        fig, ax = plt.subplots(1, 1, figsize=(10, 10), layout="compressed")
        var = np.reshape(ms_x_of_yz - ms_x_of_yz_fit, ymesh.shape)
        if interpolate:
            im = ax.pcolormesh(
                ymesh,
                zmesh,
                var,
                shading="nearest",
                cmap="vik",
                vmin=-1,
                vmax=1,
            )
        else:
            # print(rawpoints_ms[:, 1].shape)
            # print(rawpoints_ms[:, 2].shape)
            # print(var_alt.shape)
            im = ax.scatter(
                rawpoints_ms[:, 1],
                rawpoints_ms[:, 2],
                c=var_alt,
                cmap="vik",
                vmin=-1,
                vmax=1,
                marker="o",
            )
        plt.colorbar(im, ax=ax, label="BS deflection [RE]")
        ax.set_xlim(-15, 15)
        ax.set_ylim(-15, 15)
        ax.set_xlabel("Y [RE]")
        ax.set_ylabel("Z [RE]")
        ax.set_title("t = {}s".format(fnr))

        fig.savefig(outdir + "/{}.png".format(fnr), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Plotted bow shock deflection for fnr {}".format(fnr))


def plot_bs_mp_map_all(runid="FIF"):

    if runid == "FIF":
        extrafix = ""
        fnr_arr = np.arange(600, 991 + 0.1, 1, dtype=int)
    elif runid == "FIL":
        extrafix = "/FIL/"
        fnr_arr = np.arange(601, 1199 + 0.1, 1, dtype=int)
    y_arr = np.linspace(-15, 15, 201)
    z_arr = np.linspace(-15, 15, 201)

    outdir = wrkdir_DNR + extrafix + "Figs/bs_mp"
    create_dir_if_not_exist(outdir)

    for fnr in fnr_arr:
        coeff = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs".format(fnr))
        rawpoints_rho = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords".format(fnr)
        )
        interpolator_rho = LinearNDInterpolator(
            rawpoints_rho[:, 1:], rawpoints_rho[:, 0]
        )
        rho_x_of_y = interpolator_rho(y_arr, np.zeros_like(z_arr))
        rho_x_of_z = interpolator_rho(np.zeros_like(y_arr), z_arr)
        rho_x_of_y_fit = polyval_2d(coeff, y_arr, np.zeros_like(z_arr))
        rho_x_of_z_fit = polyval_2d(coeff, np.zeros_like(y_arr), z_arr)

        coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
        ms_x_of_y = interpolator_ms(y_arr, np.zeros_like(z_arr))
        ms_x_of_z = interpolator_ms(np.zeros_like(y_arr), z_arr)
        ms_x_of_y_fit = polyval_2d(coeff_ms, y_arr, np.zeros_like(z_arr))
        ms_x_of_z_fit = polyval_2d(coeff_ms, np.zeros_like(y_arr), z_arr)

        coeff_mp = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr))
        rawpoints_mp = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_mp_coords/{}.coords".format(fnr)
        )
        interpolator_mp = LinearNDInterpolator(rawpoints_mp[:, 1:], rawpoints_mp[:, 0])
        mp_x_of_y = interpolator_mp(y_arr, np.zeros_like(z_arr))
        mp_x_of_z = interpolator_mp(np.zeros_like(y_arr), z_arr)
        mp_x_of_y_fit = polyval_2d(coeff_mp, y_arr, np.zeros_like(z_arr))
        mp_x_of_z_fit = polyval_2d(coeff_mp, np.zeros_like(y_arr), z_arr)

        fig, ax_list = plt.subplots(1, 2, figsize=(20, 10), layout="compressed")

        ax_list[0].plot(ms_x_of_y, y_arr, ".", color="k")
        ax_list[0].plot(ms_x_of_y_fit, y_arr, color="k")

        ax_list[0].plot(rho_x_of_y, y_arr, ".", color="red")
        ax_list[0].plot(rho_x_of_y_fit, y_arr, color="red")

        ax_list[0].plot(mp_x_of_y, y_arr, ".", color="k")
        ax_list[0].plot(mp_x_of_y_fit, y_arr, color="k")

        ax_list[1].plot(ms_x_of_z, z_arr, ".", color="k")
        ax_list[1].plot(ms_x_of_z_fit, z_arr, color="k")

        ax_list[1].plot(rho_x_of_z, z_arr, ".", color="red")
        ax_list[1].plot(rho_x_of_z_fit, z_arr, color="red")

        ax_list[1].plot(mp_x_of_z, z_arr, ".", color="k")
        ax_list[1].plot(mp_x_of_z_fit, z_arr, color="k")

        for ax in ax_list:
            ax.grid()
            ax.set_xlabel("X")
            ax.set_xlim(-10, 20)
            ax.set_ylim(-15, 15)
            ax.set_title("t = {}s".format(fnr))
        ax_list[0].set_ylabel("Y")
        ax_list[1].set_ylabel("Z")

        fig.savefig(outdir + "/{}.png".format(fnr), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Plotted bow shock, magnetopause and fits for fnr {}".format(fnr))


def make_shell_map_one(args):

    fnr, shellre = args

    outdir = wrkdir_DNR + "shells/{}".format(shellre)

    if not os.path.exists(outdir):
        try:
            os.makedirs(outdir)
        except OSError:
            pass

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )

    yrange = np.arange(-15 * r_e, 15 * r_e + 1, 1000e3)
    zrange = np.arange(-15 * r_e, 15 * r_e + 1, 1000e3)

    pdyn_sw = m_p * 1e6 * 750e3 * 750e3

    ymesh, zmesh = np.meshgrid(yrange, zrange)

    pdyn_arr = np.empty_like(ymesh, dtype=float)
    pdyn_arr.fill(np.nan)

    pdynx_arr = np.empty_like(ymesh, dtype=float)
    pdynx_arr.fill(np.nan)

    for idy in range(yrange.size):
        for idz in range(zrange.size):
            y = ymesh[idy, idz]
            z = zmesh[idy, idz]
            xsq = (shellre * r_e) ** 2 - y**2 - z**2
            if xsq < 0:
                continue
            x = np.sqrt(xsq)
            pdyn_arr[idy, idz] = vlsvobj.read_interpolated_variable(
                "proton/vg_pdyn", [x, y, z]
            )
            pdynx_arr[idy, idz] = vlsvobj.read_interpolated_variable(
                "proton/vg_pdynx", [x, y, z]
            )

    fig, ax = plt.subplots(1, 1, figsize=(8, 8), layout="compressed")
    ax.set_aspect(1)
    cax = fig.add_axes((1.01, 0, 0.02, 1))
    im = ax.pcolormesh(
        ymesh / r_e,
        zmesh / r_e,
        pdyn_arr / 1e-9,
        cmap="roma_r",
        vmin=0,
        vmax=2,
        shading="nearest",
    )
    ax.contour(ymesh / r_e, zmesh / r_e, pdynx_arr, [0.5 * pdyn_sw], colors=["black"])
    fig.colorbar(im, cax=cax)

    fig.savefig(outdir + "/{}.png".format(fnr), dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_ptr2_file(file):
    f = open(file, "rb")
    _size = f.read(8)
    _datasize = f.read(8)
    size = int.from_bytes(_size, "little")
    datasize = int.from_bytes(_datasize, "little")
    datatype = np.float32
    if datasize == 8:
        datatype = np.float64
    x = np.fromfile(f, count=size, dtype=datatype)
    y = np.fromfile(f, count=size, dtype=datatype)
    z = np.fromfile(f, count=size, dtype=datatype)
    vx = np.fromfile(f, count=size, dtype=datatype)
    vy = np.fromfile(f, count=size, dtype=datatype)
    vz = np.fromfile(f, count=size, dtype=datatype)
    return x, y, z, vx, vy, vz


def calc_detailed_trace_times(tstart, cellid, runid="FIF", dt=0.1):

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    vobj_first = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))
    )

    loginvdt = np.log10(1 / dt)

    tfirst_exact = vobj_first.read_parameter("time")
    tfirst_floor = np.floor(tfirst_exact)
    tfirst_closest = np.floor(tfirst_exact * (10**loginvdt)) / (10**loginvdt)

    fw_dir = wrkdir_DNR + "traces/{}/detailed_tracking/{}_{}/fw".format(
        runid, cellid, tstart
    )
    bw_dir = wrkdir_DNR + "traces/{}/detailed_tracking/{}_{}/bw".format(
        runid, cellid, tstart
    )

    fw_num = len(os.listdir(fw_dir))
    bw_num = len(os.listdir(bw_dir))

    bw_time_arr = np.arange(
        tfirst_floor - (bw_num - 1) * dt, tfirst_floor + dt / 10.0, dt
    )
    fw_time_arr = np.arange(
        tfirst_closest, tfirst_closest + (fw_num - 1) * dt + dt / 10.0, dt
    )

    bw_state_arr = np.arange(bw_num)[::-1]
    fw_state_arr = np.arange(fw_num)

    return (bw_state_arr, bw_time_arr, fw_state_arr, fw_time_arr)


def interpolate_boundary_coeffs(t, kind="ms", runid="FIF"):

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    t_round = np.round(t)
    if t >= t_round:
        t0 = int(t_round)
        t1 = int(t_round) + 1
    else:
        t0 = int(t_round) - 1
        t1 = int(t_round)

    if kind == "ms":
        coeff0 = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(t0))
        coeff1 = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(t1))
    elif kind == "mp":
        coeff0 = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(t0))
        coeff1 = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(t1))

    s = (t - t0) / (t1 - t0)

    return coeff0 * (1 - s) + coeff1 * s


def plot_detailed_trace(cellid, tstart_list, runid="FIF", plot_every=1):

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    bw_state_arrs = []
    bw_time_arrs = []
    fw_state_arrs = []
    fw_time_arrs = []
    fwdirs = []
    bwdirs = []

    vobj_first = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(tstart_list[0]).zfill(7))
    )

    tstart_all = "_".join(map(str, tstart_list))
    outdir = (
        wrkdir_DNR
        + extrafix
        + "Figs/detailed_particle_tracing/{}_{}/".format(cellid, tstart_all)
    )
    create_dir_if_not_exist(outdir)

    coords = vobj_first.get_cell_coordinates(cellid)

    meanx = coords[0] / r_e
    meany = coords[1] / r_e
    meanz = coords[2] / r_e

    y_arr = np.linspace(-20, 20, 401)
    z_arr = np.linspace(-20, 20, 401)

    tmin = -np.inf
    tmax = np.inf

    for idx in range(len(tstart_list)):
        tstart = tstart_list[idx]
        res = calc_detailed_trace_times(tstart, cellid, runid=runid, dt=0.1)
        bw_state_arrs.append(res[0])
        bw_time_arrs.append(np.round(res[1], 1))
        fw_state_arrs.append(res[2])
        fw_time_arrs.append(np.round(res[3], 1))
        fwdirs.append(
            wrkdir_DNR
            + "traces/{}/detailed_tracking/{}_{}/fw/".format(runid, cellid, tstart)
        )
        bwdirs.append(
            wrkdir_DNR
            + "traces/{}/detailed_tracking/{}_{}/bw/".format(runid, cellid, tstart)
        )
        tmin = max(tmin, np.min(np.round(res[1], 1)))
        tmax = min(tmax, np.max(np.round(res[3], 1)))

    print("Tmin", tmin)
    print("Tmax", tmax)

    time_arr_all = np.arange(tmin, tmax + 0.01, 0.1)

    for idx in range(time_arr_all.size):
        t = np.round(time_arr_all[idx], 1)
        print(t)

        coeff_ms = interpolate_boundary_coeffs(t, kind="ms", runid=runid)
        ms_x_of_y_fit = polyval_2d(coeff_ms, y_arr, np.ones_like(z_arr) * meanz)
        ms_x_of_z_fit = polyval_2d(coeff_ms, np.ones_like(y_arr) * meany, z_arr)

        coeff_mp = interpolate_boundary_coeffs(t, kind="mp", runid=runid)
        mp_x_of_y_fit = polyval_2d(coeff_mp, y_arr, np.ones_like(z_arr) * meanz)
        mp_x_of_z_fit = polyval_2d(coeff_mp, np.ones_like(y_arr) * meany, z_arr)

        fig, ax_list = plt.subplots(1, 2, figsize=(12, 8), layout="compressed")
        ax_list = ax_list.flatten()

        ax_list[0].plot(ms_x_of_y_fit, y_arr, color="k", zorder=5)
        ax_list[0].plot(mp_x_of_y_fit, y_arr, color="k", zorder=5)

        ax_list[1].plot(ms_x_of_z_fit, z_arr, color="k", zorder=5)
        ax_list[1].plot(mp_x_of_z_fit, z_arr, color="k", zorder=5)

        for idx2 in range(len(tstart_list)):
            if t in bw_time_arrs[idx2]:
                print("BW for tstart {}".format(idx2))
                indir = bwdirs[idx2]
                state_arr = bw_state_arrs[idx2]
                time_arr = bw_time_arrs[idx2]
            elif t in fw_time_arrs[idx2]:
                print("FW for tstart {}".format(idx2))
                indir = fwdirs[idx2]
                state_arr = fw_state_arrs[idx2]
                time_arr = fw_time_arrs[idx2]
            else:
                print("Time not found for tstart {}".format(idx2))
                continue

            current_state = state_arr[np.where(time_arr == t)][0]

            x, y, z, vx, vy, vz = read_ptr2_file(
                indir + "state.{}.ptr".format(str(int(current_state)).zfill(7))
            )

            ax_list[0].scatter(
                x[::plot_every] / r_e,
                y[::plot_every] / r_e,
                marker=".",
                color=CB_color_cycle[idx2],
                zorder=3,
                s=1,
                alpha=0.5,
                label="t0 = {}".format(tstart_list[idx2]),
            )

            ax_list[1].scatter(
                x[::plot_every] / r_e,
                z[::plot_every] / r_e,
                marker=".",
                color=CB_color_cycle[idx2],
                zorder=3,
                s=1,
                alpha=0.5,
            )

        for ax in ax_list:
            ax.grid()
            ax.set_xlabel("X")
            ax.set_xlim(meanx - 5, meanx + 5)
            ax.set_title("t = {}s".format(t))
        ax_list[0].legend(loc="upper right")
        ax_list[0].set_ylabel("Y")
        ax_list[1].set_ylabel("Z")
        ax_list[0].set_ylim(meany - 5, meany + 5)
        ax_list[1].set_ylim(meanz - 5, meanz + 5)

        fig.savefig(
            outdir + "{}.png".format(np.round(t, 1)), dpi=300, bbox_inches="tight"
        )
        plt.close(fig)
        print("Plotted particle trace time {}".format(t))


def detailed_trace(tstart, cellid, runid="FIF"):

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    sample_file = wrkdir_DNR + "traces/{}/detailed_samples/{}_{}.txt".format(
        runid, cellid, tstart
    )
    outdir = wrkdir_DNR + "traces/{}/detailed_tracking/{}_{}".format(
        runid, cellid, tstart
    )
    create_dir_if_not_exist(outdir)
    create_dir_if_not_exist(wrkdir_DNR + "traces/{}/detailed_samples".format(runid))
    startfile = bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))

    if not os.path.isfile(sample_file):
        subprocess.run(
            "/turso/home/jesuni/proj/jslibs/vlsvrs/target/release/vlsv_particle_sampler -o {} --init-time {} --sparse 8e-16 --ppc 65536 --target-cell {} {}".format(
                sample_file, tstart, cellid, startfile
            ),
            shell=True,
        )

    create_dir_if_not_exist(outdir + "/bw/")
    create_dir_if_not_exist(outdir + "/fw/")

    subprocess.run(
        "/turso/home/jesuni/proj/jslibs/vlsvrs/target/release/vlsv_tracer --vlsv {} --tstart {} --tmin {} --tmax {} --tout 0.1 --backward --input {} --output {}/state --buffer-size 30".format(
            bulkpath, tstart, tstart - 29, tstart + 1, sample_file, outdir + "/bw"
        ),
        shell=True,
    )

    subprocess.run(
        "/turso/home/jesuni/proj/jslibs/vlsvrs/target/release/vlsv_tracer --vlsv {} --tstart {} --tmin {} --tmax {} --tout 0.1 --input {} --output {}/state --buffer-size 30".format(
            bulkpath, tstart, tstart - 1, tstart + 29, sample_file, outdir + "/fw"
        ),
        shell=True,
    )


def trace_particles(tstart, cellid, runid="FIF"):

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    sample_file = wrkdir_DNR + "traces/{}/samples/{}_{}.txt".format(
        runid, cellid, tstart
    )
    outdir = wrkdir_DNR + "traces/{}/tracking/{}_{}".format(runid, cellid, tstart)
    create_dir_if_not_exist(outdir)
    startfile = bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))

    subprocess.run(
        "/turso/home/jesuni/proj/jslibs/vlsvrs/target/release/vlsv_particle_sampler -o {} --init-time {} --sparse 8e-16 --ppc 1048576 --target-cell {} {}".format(
            sample_file, tstart, cellid, startfile
        ),
        shell=True,
    )

    subprocess.run(
        "/turso/home/jesuni/proj/jslibs/vlsvrs/target/release/vlsv_tracer --vlsv {} --tstart {} --tmin {} --tmax {} --backward --input {} --output {}/state --buffer-size 30".format(
            bulkpath, tstart, tstart - 29, tstart + 1, sample_file, outdir
        ),
        shell=True,
    )

    # plot_traced_particles(tstart, cellid, runid=runid, histogram=True)


def trace_all_particles(runid="FIF", skip=False):

    if runid == "FIF":
        extrafix = ""
    elif runid == "FIL":
        extrafix = "/FIL/"

    archer_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archer_intervals_new.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/koller_intervals_new.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archerkoller_intervals_new.txt",
        dtype=int,
    )

    all_data = np.vstack((archer_data, koller_data, archerkoller_data))

    for p in all_data:
        ci, t0, t1, tjet = p
        if os.path.isfile(
            wrkdir_DNR + "vdf_txts_new/c{}/f{}.txt".format(int(ci), int(tjet))
        ):
            if (
                os.path.getsize(
                    wrkdir_DNR + "vdf_txts_new/c{}/f{}.txt".format(int(ci), int(tjet))
                )
                > 0
            ):
                if skip and os.path.isfile(
                    wrkdir_DNR
                    + "traces/{}/samples/{}_{}.txt".format(runid, int(ci), int(tjet))
                ):
                    print("Skip is True and sample file exists, skipping!")
                    continue
                else:
                    trace_particles(int(tjet), int(ci), runid="FIF")
            else:
                continue
        else:
            continue


class GMM:

    def __init__(self, nMaxwellians, weights, means, covs, temperature=1e-15):
        self.nMaxwellians = nMaxwellians
        self.loglikelihood = None
        self.member_probabilities = None
        self.temp = temperature
        self.weights = []
        self.means = []
        self.covs = []

        self.invcovs = []
        self.covdets = []

        self.update_parameters(weights, means, covs)

    def update_parameters(self, weights, means, covs):

        self.weights = weights
        self.means = means
        self.covs = covs

        self.invcovs = []
        self.covdets = []
        for idx in range(self.nMaxwellians):
            self.invcovs.append(np.linalg.inv(self.covs[idx]))
            self.covdets.append(np.linalg.det(self.covs[idx]))

    def evaluate_maxwellian(self, component, X):
        return self.weights[component] * (
            (2 * np.pi) ** (-3.0 / 2)
            * self.covdets[component] ** (-1.0 / 2)
            * np.exp(
                -0.5
                * np.vecdot(
                    (X - self.means[component][None, :]),
                    np.matmul(
                        self.invcovs[component], (X - self.means[component][None, :]).T
                    ).T,
                )
            )
        )

    def bic(self, X):

        d = self.nMaxwellians * (3 + 3 * (3 + 1) / 2)
        N = X.shape[0]

        return -2 * self.loglikelihood + np.log(N) * d

    def fit(self, X, sample_weights, tolerance=1):

        old_loglikelihood = 0.0
        member_probabilities, current_loglikelihood = self.ESTEP(X)
        best_loglike = -np.inf
        best_weights = []
        best_means = []
        best_covs = []
        best_memprobs = None

        while np.abs(current_loglikelihood - old_loglikelihood) > tolerance:

            new_weights, new_means, new_covs = self.MSTEP(
                X, sample_weights, member_probabilities
            )
            self.update_parameters(new_weights, new_means, new_covs)

            old_loglikelihood = current_loglikelihood
            member_probabilities, current_loglikelihood = self.ESTEP(X)

            print(
                "LL: {}, Improvement: {}".format(
                    current_loglikelihood,
                    current_loglikelihood - old_loglikelihood,
                )
            )
            if current_loglikelihood > best_loglike:
                best_loglike = current_loglikelihood
                best_weights = self.weights
                best_means = self.means
                best_covs = self.covs
                best_memprobs = self.member_probabilities

        self.update_parameters(best_weights, best_means, best_covs)
        self.loglikelihood = best_loglike
        self.member_probabilities = best_memprobs

        return best_loglike

    def ESTEP(self, X):

        # weighted_densities = np.random.uniform(
        #     0.0, 1e-15, (X.shape[0], self.nMaxwellians)
        # )
        weighted_densities = np.zeros((X.shape[0], self.nMaxwellians), dtype=float)
        member_probabilities = np.zeros((X.shape[0], self.nMaxwellians), dtype=float)

        # E STEP
        for idx in range(self.nMaxwellians):
            weighted_densities[:, idx] += self.weights[idx] * self.evaluate_maxwellian(
                idx, X
            )
            # weighted_densities[:, idx]

        weighted_densities = weighted_densities + np.random.uniform(
            0.0, self.temp, (X.shape[0], self.nMaxwellians)
        )

        for idx in range(self.nMaxwellians):
            member_probabilities[:, idx] = weighted_densities[:, idx] / np.sum(
                weighted_densities, axis=1
            )

        self.member_probabilities = member_probabilities

        # current_loglikelihood = self.loglike_wrong(X, weighted_densities)
        current_loglikelihood = self.loglike_wiki(X, weighted_densities)
        # current_loglikelihood = self.loglike_figueiredo(X, weighted_densities)
        # current_loglikelihood = self.loglike_ivan(X, weighted_densities)
        self.loglikelihood = current_loglikelihood

        return (member_probabilities, current_loglikelihood)

    def loglike_wiki(self, X, weighted_densities):

        member_probabilities = np.zeros((X.shape[0], self.nMaxwellians), dtype=float)
        for idx in range(self.nMaxwellians):
            member_probabilities[:, idx] = weighted_densities[:, idx] / np.sum(
                weighted_densities, axis=1
            )

        latent = np.argmax(member_probabilities, axis=1)

        current_loglikelihood = 0.0
        for idx in range(self.nMaxwellians):
            mask = latent == idx
            loglike = (
                -0.5
                * np.vecdot(
                    (X[mask, :] - self.means[idx][None, :]),
                    np.matmul(
                        self.invcovs[idx], (X[mask, :] - self.means[idx][None, :]).T
                    ).T,
                )
                + np.log(self.weights[idx])
                - 0.5 * np.log(self.covdets[idx])
                - 1.5 * np.log(2 * np.pi)
            )
            current_loglikelihood += np.sum(loglike)

        return current_loglikelihood

    def loglike_wrong(self, X, weighted_densities):

        member_probabilities = np.zeros((X.shape[0], self.nMaxwellians), dtype=float)
        for idx in range(self.nMaxwellians):
            member_probabilities[:, idx] = weighted_densities[:, idx] / np.sum(
                weighted_densities, axis=1
            )

        current_loglikelihood = 0.0
        for idx in range(self.nMaxwellians):
            loglike = member_probabilities[:, idx] * (
                -0.5
                * np.vecdot(
                    (X - self.means[idx][None, :]),
                    np.matmul(self.invcovs[idx], (X - self.means[idx][None, :]).T).T,
                )
                + np.log(self.weights[idx])
                - 0.5 * np.log(self.covdets[idx])
                - 1.5 * np.log(2 * np.pi)
            )
            current_loglikelihood += np.sum(loglike)

        return current_loglikelihood

    def loglike_figueiredo(self, X, weighted_densities):

        d = 3
        N = d + d * (d + 1) / 2
        n_samples = X.shape[0]

        loglike = (
            (self.nMaxwellians / 2.0) * np.log(n_samples / 12.0)
            + (self.nMaxwellians * N + self.nMaxwellians) / 2
            + np.sum(
                np.log(
                    np.sum(weighted_densities * np.array(self.weights)[None, :], axis=1)
                )
            )
        )
        for idx in range(self.nMaxwellians):
            loglike += (N / 2.0) * np.log(n_samples * self.weights[idx] / 12.0)

        return loglike

    def loglike_ivan(self, X, weighted_densities):

        return np.sum(
            np.log(np.sum(weighted_densities * np.array(self.weights)[None, :], axis=1))
        )

    def MSTEP(self, X, sample_weights, member_probabilities):

        new_weights = []
        new_means = []
        new_covs = []
        for idx in range(self.nMaxwellians):
            new_weight = np.sum(sample_weights * member_probabilities[:, idx]) / np.sum(
                sample_weights
            )
            new_weights.append(new_weight)

            new_mean = np.sum(
                sample_weights[:, None] * member_probabilities[:, idx][:, None] * X,
                axis=0,
            ) / np.sum(sample_weights * member_probabilities[:, idx])
            new_means.append(new_mean)

            new_cov = np.sum(
                (
                    sample_weights[:, None]
                    * member_probabilities[:, idx][:, None]
                    * (X - new_mean[None, :])
                )[:, :, None]
                * (X - new_mean[None, :])[:, None, :],
                axis=0,
            ) / np.sum(sample_weights * member_probabilities[:, idx])
            new_covs.append(new_cov)

        return (new_weights, new_means, new_covs)

    def component_lottery(self, X, deterministic=False, seed=42):

        comp_range = np.arange(self.nMaxwellians)
        # print(X)

        prob_arr = np.empty((X.shape[0], self.nMaxwellians), dtype=float)
        for idx in range(self.nMaxwellians):
            res = self.evaluate_maxwellian(idx, X)
            # print(res)
            prob_arr[:, idx] = res
        # print(prob_arr)
        prob_arr = prob_arr / np.sum(prob_arr, axis=1)[:, None]
        if deterministic:
            latent = np.argmax(prob_arr, axis=1)
        else:
            # cumprob_arr = np.cumsum(prob_arr,axis=1)
            rng = np.random.default_rng(seed)
            latent = np.empty(X.shape[0], dtype=int)
            for idx in range(latent.size):
                latent[idx] = rng.choice(
                    comp_range,
                    size=None,
                    replace=False,
                    p=prob_arr[idx],
                    axis=0,
                    shuffle=False,
                )

        return latent


def do_gmm_for_vdf(
    nMaxwellians,
    runid,
    ci,
    fnr,
    weights=None,
    means=None,
    covs=None,
    tolerance=1,
    random_sample=None,
    scikit=False,
    temperature=1e-15,
    savetxt=True,
):

    if runid == "FIF":
        extrafix = ""
    elif runid == "FIL":
        extrafix = "/FIL/"

    infile = wrkdir_DNR + extrafix + "vdf_txts_new/c{}/f{}.txt".format(ci, fnr)

    outdir = wrkdir_DNR + "vdf_gmm_new/"
    create_dir_if_not_exist(outdir)

    create_dir_if_not_exist(outdir + "n{}".format(nMaxwellians))

    create_dir_if_not_exist(outdir + "n{}/c{}".format(nMaxwellians, ci))

    try:
        vdfdata = np.loadtxt(infile)
    except:
        print("VDF file for ci {} and fnr {} not found!".format(ci, fnr))
        raise IOError

    X = vdfdata[:, :3]
    sample_weights = vdfdata[:, 3]

    if random_sample:
        rng = np.random.default_rng(random_sample)
        newX = rng.choice(
            X,
            size=10 * X.shape[0],
            replace=True,
            p=sample_weights / np.sum(sample_weights),
            shuffle=False,
        )
        X = newX
        sample_weights = np.ones(newX.shape[0])

    if not weights or not means or not covs:
        kmeans = KMeans(n_clusters=nMaxwellians, n_init=10, max_iter=1000)
        kmeans.fit(X, sample_weight=sample_weights)
        pred = kmeans.predict(X)
        # member_probabilities = np.zeros((X.shape[0],nMaxwellians),dtype=float)
        weights = []
        means = []
        covs = []
        for idx in range(nMaxwellians):
            member_probabilities = (pred == idx).astype(float)
            new_weight = np.sum(sample_weights * member_probabilities) / np.sum(
                sample_weights
            )
            weights.append(new_weight)

            new_mean = np.sum(
                sample_weights[:, None] * member_probabilities[:, None] * X,
                axis=0,
            ) / np.sum(sample_weights * member_probabilities)
            means.append(new_mean)

            new_cov = np.sum(
                (
                    sample_weights[:, None]
                    * member_probabilities[:, None]
                    * (X - new_mean[None, :])
                )[:, :, None]
                * (X - new_mean[None, :])[:, None, :],
                axis=0,
            ) / np.sum(sample_weights * member_probabilities)
            covs.append(new_cov)

    print("Weights", weights)
    print("Means", means)
    print("Covariances", covs)

    if scikit and random_sample:
        mixture = GaussianMixture(
            nMaxwellians,
            tol=tolerance,
            max_iter=100,
            weights_init=weights,
            means_init=means,
            verbose=2,
            precisions_init=[np.linalg.inv(cov) for cov in covs],
        )
        mixture.fit(X)
        print("LL", mixture.score(X))
    else:
        mixture = GMM(nMaxwellians, weights, means, covs, temperature=temperature)
        mixture.fit(X, sample_weights, tolerance)
        print("LL", mixture.loglikelihood)

    out_arr = []
    for idx in range(nMaxwellians):
        out_arr.append(
            [mixture.weights[idx]]
            + mixture.means[idx].tolist()
            + mixture.covs[idx].flatten().tolist()
            + [mixture.loglikelihood]
            + [X.shape[0]]
        )
    if savetxt:
        np.savetxt(outdir + "n{}/c{}/f{}.fit".format(nMaxwellians, ci, fnr), out_arr)
        predicted_cluster = mixture.member_probabilities
        if nMaxwellians > 1:
            np.savetxt(
                outdir + "n{}/c{}/f{}.pred".format(nMaxwellians, ci, fnr),
                predicted_cluster,
            )

    return mixture


def process_all_jet_gmm(
    runid="FIF", nMaxwellians=2, skip=True, prepost_time=30, tjet_only=False
):

    if runid == "FIF":
        extrafix = ""
    elif runid == "FIL":
        extrafix = "/FIL/"

    archer_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archer_intervals_new.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/koller_intervals_new.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archerkoller_intervals_new.txt",
        dtype=int,
    )

    all_data = np.vstack((archer_data, koller_data, archerkoller_data))

    for p in all_data:
        ci, t0, t1, tjet = p
        fnr_arr_pre = np.arange(t0 - prepost_time, tjet, 1, dtype=int)[::-1]
        fnr_arr_post = np.arange(tjet + 1, t1 + prepost_time + 0.1, 1, dtype=int)
        tjet_mixture = do_gmm_for_vdf(
            nMaxwellians=nMaxwellians,
            runid=runid,
            ci=ci,
            fnr=int(tjet),
            weights=None,
            means=None,
            covs=None,
            tolerance=1,
            random_sample=None,
            scikit=False,
            temperature=1e-30,
        )
        tjet_priors, tjet_means, tjet_covs = (
            tjet_mixture.weights,
            tjet_mixture.means,
            tjet_mixture.covs,
        )
        if not tjet_only:
            old_means, old_covs, old_priors = (tjet_means, tjet_covs, tjet_priors)
            for fnr in fnr_arr_pre:
                try:
                    out = do_gmm_for_vdf(
                        nMaxwellians=nMaxwellians,
                        runid=runid,
                        ci=ci,
                        fnr=int(fnr),
                        weights=old_priors,
                        means=old_means,
                        covs=old_covs,
                        tolerance=1,
                        random_sample=None,
                        scikit=False,
                        temperature=1e-30,
                    )
                    old_means, old_covs, old_priors = out.means, out.covs, out.weights
                except:
                    print("File not found, continuing.")
                    continue
            old_means, old_covs, old_priors = (tjet_means, tjet_covs, tjet_priors)
            for fnr in fnr_arr_post:
                try:
                    out = do_gmm_for_vdf(
                        nMaxwellians=nMaxwellians,
                        runid=runid,
                        ci=ci,
                        fnr=int(fnr),
                        weights=old_priors,
                        means=old_means,
                        covs=old_covs,
                        tolerance=1,
                        random_sample=None,
                        scikit=False,
                        temperature=1e-30,
                    )
                    old_means, old_covs, old_priors = out.means, out.covs, out.weights
                except:
                    print("File not found, continuing.")
                    continue


def plot_traced_particle_energy(
    tstart,
    cellid,
    runid="FIF",
    plot_every=1,
    color_by="e_kin",
    markersize=1,
    underplot=None,
):

    vmax = 2000

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))
    )
    x0, y0, z0 = vlsvobj.get_cell_coordinates(cellid) / r_e

    indir = wrkdir_DNR + "traces/{}/tracking/{}_{}/".format(runid, cellid, tstart)
    infiles = os.listdir(indir)
    numin = len(infiles)

    outdir = (
        wrkdir_DNR
        + extrafix
        + "Figs/particle_tracing_{}/{}_{}/".format(color_by, cellid, tstart)
    )
    create_dir_if_not_exist(outdir)

    fnr_range = np.arange(tstart - numin + 1, tstart + 1, dtype=int)[::-1]
    state_range = np.arange(numin, dtype=int)
    y_arr = np.linspace(-20, 20, 401)
    z_arr = np.linspace(-20, 20, 401)

    xhist = np.linspace(x0 - 5, x0 + 5, 1001, dtype=float)
    yhist = np.linspace(y0 - 5, y0 + 5, 1001, dtype=float)
    zhist = np.linspace(z0 - 5, z0 + 5, 1001, dtype=float)

    vxhist = np.linspace(-vmax, vmax, 1001, dtype=float)

    t0arr, x00, y00, z00, vx0, vy0, vz0 = np.loadtxt(
        wrkdir_DNR + "traces/{}/samples/{}_{}.txt".format(runid, cellid, tstart),
        delimiter=",",
    ).T

    if color_by == "e_kin":
        color_var = (0.5 * m_p * ((vx0) ** 2 + (vy0) ** 2 + (vz0) ** 2))[::plot_every]
    if color_by == "e_kin_log":
        color_var = np.log(0.5 * m_p * ((vx0) ** 2 + (vy0) ** 2 + (vz0) ** 2))[
            ::plot_every
        ]
    elif color_by == "temp":
        color_var = (
            0.5
            * m_p
            * (
                (vx0 - np.nanmean(vx0)) ** 2
                + (vy0 - np.nanmean(vy0)) ** 2
                + (vz0 - np.nanmean(vz0)) ** 2
            )
        )[::plot_every]
    elif color_by == "vx":
        color_var = vx0[::plot_every]
    elif color_by == "vy":
        color_var = vy0[::plot_every]
    elif color_by == "vz":
        color_var = vz0[::plot_every]

    for idx in state_range:
        fnr = fnr_range[idx]
        x, y, z, vx, vy, vz = read_ptr2_file(
            indir + "state.{}.ptr".format(str(idx).zfill(7))
        )
        meanx = np.nanmean(x) / r_e
        meany = np.nanmean(y) / r_e
        meanz = np.nanmean(z) / r_e
        coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
        ms_x_of_y = interpolator_ms(y_arr, np.ones_like(z_arr) * meanz)
        ms_x_of_z = interpolator_ms(np.ones_like(y_arr) * meany, z_arr)
        ms_x_of_y_fit = polyval_2d(coeff_ms, y_arr, np.ones_like(z_arr) * meanz)
        ms_x_of_z_fit = polyval_2d(coeff_ms, np.ones_like(y_arr) * meany, z_arr)

        coeff_mp = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr))
        rawpoints_mp = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_mp_coords/{}.coords".format(fnr)
        )
        interpolator_mp = LinearNDInterpolator(rawpoints_mp[:, 1:], rawpoints_mp[:, 0])
        mp_x_of_y = interpolator_mp(y_arr, np.ones_like(z_arr) * meanz)
        mp_x_of_z = interpolator_mp(np.ones_like(y_arr) * meany, z_arr)
        mp_x_of_y_fit = polyval_2d(coeff_mp, y_arr, np.ones_like(z_arr) * meanz)
        mp_x_of_z_fit = polyval_2d(coeff_mp, np.ones_like(y_arr) * meany, z_arr)

        fig, ax_list = plt.subplots(2, 2, figsize=(12, 12), layout="compressed")
        ax_list = ax_list.flatten()

        # e_kin = (
        #     0.5
        #     * m_p
        #     * (
        #         (vx - np.nanmean(vx)) ** 2
        #         + (vy - np.nanmean(vy)) ** 2
        #         + (vz - np.nanmean(vz)) ** 2
        #     )
        # )

        if underplot:
            pt.plot.plot_colormap3dslice(
                filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7)),
                axes=ax_list[0],
                var="vg_b_vol",
                operator="z",
                vmin=-5.1,
                vmax=4.9,
                colormap="vik",
                lin=10,
                # nocb=True,
                normal="z",
                title="",
                noxlabels=1,
                noylabels=1,
                vscale=1e9,
                usesci=False,
                cutpointre=meanz,
            )

        ax_list[0].plot(ms_x_of_y, y_arr, color="red", zorder=4)
        ax_list[0].plot(ms_x_of_y_fit, y_arr, color="k", zorder=5)

        ax_list[0].plot(mp_x_of_y, y_arr, color="red", zorder=4)
        ax_list[0].plot(mp_x_of_y_fit, y_arr, color="k", zorder=5)

        ax_list[0].scatter(
            x[::plot_every] / r_e,
            y[::plot_every] / r_e,
            marker=".",
            c=color_var,
            cmap="hot_desaturated",
            zorder=3,
            s=markersize,
        )
        ax_list[2].scatter(
            vx[::plot_every] / 1e3,
            vy[::plot_every] / 1e3,
            marker=".",
            c=color_var,
            cmap="hot_desaturated",
            zorder=3,
            s=markersize,
        )

        if underplot:
            pt.plot.plot_colormap3dslice(
                filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7)),
                axes=ax_list[1],
                var="vg_b_vol",
                operator="z",
                vmin=-5.1,
                vmax=4.9,
                colormap="vik",
                lin=10,
                # nocb=True,
                normal="y",
                title="",
                noxlabels=1,
                noylabels=1,
                vscale=1e9,
                usesci=False,
                cutpointre=meany,
            )

        ax_list[1].plot(ms_x_of_z, z_arr, color="red", zorder=4)
        ax_list[1].plot(ms_x_of_z_fit, z_arr, color="k", zorder=5)

        ax_list[1].plot(mp_x_of_z, z_arr, color="red", zorder=54)
        ax_list[1].plot(mp_x_of_z_fit, z_arr, color="k", zorder=5)

        ax_list[1].scatter(
            x[::plot_every] / r_e,
            z[::plot_every] / r_e,
            marker=".",
            c=color_var,
            cmap="hot_desaturated",
            zorder=3,
            s=markersize,
        )
        ax_list[3].scatter(
            vx[::plot_every] / 1e3,
            vz[::plot_every] / 1e3,
            marker=".",
            c=color_var,
            cmap="hot_desaturated",
            zorder=3,
            s=markersize,
        )

        for ax in ax_list[:2]:
            ax.grid()
            ax.set_xlabel("X")
            ax.set_xlim(x0 - 5, x0 + 5)
            ax.set_title("t = {}s".format(fnr))
        for ax in ax_list[2:]:
            ax.grid()
            ax.set_xlabel("vx")
            ax.set_xlim(-vmax, vmax)
            ax.set_ylim(-vmax, vmax)
        ax_list[2].set_ylabel("vy")
        ax_list[3].set_ylabel("vz")
        ax_list[0].set_ylabel("Y")
        ax_list[1].set_ylabel("Z")
        ax_list[0].set_ylim(y0 - 5, y0 + 5)
        ax_list[1].set_ylim(z0 - 5, z0 + 5)

        fig.savefig(outdir + "{}.png".format(fnr), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Plotted particle trace fnr {}".format(fnr))


def make_all_trace_plots(runid="FIF", skip=False, skiparcher=False, skipkoller=False):

    if runid == "FIF":
        extrafix = ""
    elif runid == "FIL":
        extrafix = "/FIL/"

    archer_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archer_intervals_new.txt", dtype=int
    )
    koller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/koller_intervals_new.txt", dtype=int
    )
    archerkoller_data = np.loadtxt(
        wrkdir_DNR + extrafix + "txts/jet_intervals/archerkoller_intervals_new.txt",
        dtype=int,
    )

    if not skiparcher and not skipkoller:
        all_data = np.vstack((archer_data, koller_data, archerkoller_data))
    elif skiparcher and not skipkoller:
        all_data = np.vstack((koller_data, archerkoller_data))
    elif skipkoller and not skiparcher:
        all_data = np.vstack((archer_data, archerkoller_data))
    else:
        all_data = archerkoller_data

    for p in all_data:
        ci, t0, t1, tjet = p
        if os.path.isfile(
            wrkdir_DNR + "traces/{}/samples/{}_{}.txt".format(runid, int(ci), int(tjet))
        ):
            if (
                os.path.getsize(
                    wrkdir_DNR
                    + "traces/{}/samples/{}_{}.txt".format(runid, int(ci), int(tjet))
                )
                > 0
            ):
                plot_traced_particles(
                    tjet,
                    ci,
                    runid=runid,
                    gmm=2,
                    deterministic=True,
                    underplot=True,
                    plot_every=16,
                    skip=skip,
                )
            else:
                continue
        else:
            continue


def plot_traced_particles(
    tstart,
    cellid,
    runid="FIF",
    histogram=False,
    gmm=None,
    deterministic=False,
    ud_splitting=False,
    underplot=None,
    plot_every=1,
    skip=False,
):

    vmax = 2000

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))
    )
    x0, y0, z0 = vlsvobj.get_cell_coordinates(cellid) / r_e

    indir = wrkdir_DNR + "traces/{}/tracking/{}_{}/".format(runid, cellid, tstart)
    infiles = os.listdir(indir)
    numin = len(infiles)

    outdir = (
        wrkdir_DNR + extrafix + "Figs/particle_tracing/{}_{}/".format(cellid, tstart)
    )
    create_dir_if_not_exist(outdir)

    if skip and os.path.isfile(outdir + "{}.png".format(tstart)):
        print("Skip is true and file exists, skipping!")
        return None

    fnr_range = np.arange(tstart - numin + 1, tstart + 1, dtype=int)[::-1]
    state_range = np.arange(numin, dtype=int)
    y_arr = np.linspace(-20, 20, 401)
    z_arr = np.linspace(-20, 20, 401)

    xhist = np.linspace(x0 - 5, x0 + 5, 1001, dtype=float)
    yhist = np.linspace(y0 - 5, y0 + 5, 1001, dtype=float)
    zhist = np.linspace(z0 - 5, z0 + 5, 1001, dtype=float)

    vxhist = np.linspace(-vmax, vmax, 1001, dtype=float)

    if gmm:
        weights, means, covs = get_gmm_params(gmm, cellid, tstart)
        for idx in range(gmm):
            means[idx] *= 1e3
            covs[idx] *= 1e6
        mixture = GMM(gmm, weights, means, covs)
        t0arr, x00, y00, z00, vx0, vy0, vz0 = np.loadtxt(
            wrkdir_DNR + "traces/{}/samples/{}_{}.txt".format(runid, cellid, tstart),
            delimiter=",",
        ).T

        varr = np.array([vx0, vy0, vz0]).T
        latent = mixture.component_lottery(varr, deterministic=deterministic)[
            ::plot_every
        ]

    elif ud_splitting:

        x00, y00, z00, vx0, vy0, vz0 = read_ptr2_file(
            indir + "state.{}.ptr".format(str(state_range[-1]).zfill(7))
        )
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr_range[-1])
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])

        x_bs = interpolator_ms(y00 / r_e, z00 / r_e)

        latent = (x_bs < x00 / r_e).astype(int)[::plot_every]

    for idx in state_range:
        fnr = fnr_range[idx]
        x, y, z, vx, vy, vz = read_ptr2_file(
            indir + "state.{}.ptr".format(str(idx).zfill(7))
        )
        meanx = np.nanmean(x) / r_e
        meany = np.nanmean(y) / r_e
        meanz = np.nanmean(z) / r_e
        coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
        ms_x_of_y = interpolator_ms(y_arr, np.ones_like(z_arr) * meanz)
        ms_x_of_z = interpolator_ms(np.ones_like(y_arr) * meany, z_arr)
        ms_x_of_y_fit = polyval_2d(coeff_ms, y_arr, np.ones_like(z_arr) * meanz)
        ms_x_of_z_fit = polyval_2d(coeff_ms, np.ones_like(y_arr) * meany, z_arr)

        coeff_mp = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr))
        rawpoints_mp = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_mp_coords/{}.coords".format(fnr)
        )
        interpolator_mp = LinearNDInterpolator(rawpoints_mp[:, 1:], rawpoints_mp[:, 0])
        mp_x_of_y = interpolator_mp(y_arr, np.ones_like(z_arr) * meanz)
        mp_x_of_z = interpolator_mp(np.ones_like(y_arr) * meany, z_arr)
        mp_x_of_y_fit = polyval_2d(coeff_mp, y_arr, np.ones_like(z_arr) * meanz)
        mp_x_of_z_fit = polyval_2d(coeff_mp, np.ones_like(y_arr) * meany, z_arr)

        fig, ax_list = plt.subplots(2, 2, figsize=(12, 12), layout="compressed")
        ax_list = ax_list.flatten()

        if underplot:
            pt.plot.plot_colormap3dslice(
                filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7)),
                axes=ax_list[0],
                var="vg_b_vol",
                operator="z",
                vmin=-5.1,
                vmax=4.9,
                colormap="vik",
                lin=10,
                # nocb=True,
                normal="z",
                title="",
                # noxlabels=1,
                # noylabels=1,
                vscale=1e9,
                usesci=False,
                cutpointre=meanz,
            )

        ax_list[0].plot(ms_x_of_y, y_arr, color="red", zorder=4)
        ax_list[0].plot(ms_x_of_y_fit, y_arr, color="k", zorder=5)

        ax_list[0].plot(mp_x_of_y, y_arr, color="red", zorder=4)
        ax_list[0].plot(mp_x_of_y_fit, y_arr, color="k", zorder=5)

        if histogram:
            hist_xy, xedges, yedges = np.histogram2d(
                x[::plot_every] / r_e, y[::plot_every] / r_e, [xhist, yhist]
            )
            hist_xy[hist_xy == 0] = np.nan
            im_xy = ax_list[0].pcolormesh(
                xedges,
                yedges,
                hist_xy,
                vmin=1,
                vmax=2**10,
                cmap="batlow",
                norm="log",
                zorder=3,
            )
            cb_xy = plt.colorbar(im_xy, ax=ax_list[0], label="Particles")

            hist_vxy, vxedges, vyedges = np.histogram2d(
                vx[::plot_every] / 1e3, vy[::plot_every] / 1e3, [vxhist, vxhist]
            )
            hist_vxy[hist_vxy == 0] = np.nan
            im_vxy = ax_list[2].pcolormesh(
                vxedges,
                vyedges,
                hist_vxy,
                vmin=1,
                vmax=2**10,
                cmap="batlow",
                norm="log",
                zorder=3,
            )
            cb_vxy = plt.colorbar(im_vxy, ax=ax_list[2], label="Particles")

        else:
            if gmm:
                for idx in range(gmm):
                    mask = latent == idx
                    ax_list[0].scatter(
                        x[::plot_every][mask] / r_e,
                        y[::plot_every][mask] / r_e,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label="Component {}".format(idx),
                        s=1,
                        alpha=0.5,
                    )
                    ax_list[2].scatter(
                        vx[::plot_every][mask] / 1e3,
                        vy[::plot_every][mask] / 1e3,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label="Component {}".format(idx),
                        s=1,
                        alpha=0.5,
                    )
                    ax_list[0].plot(
                        np.nanmean(x[::plot_every][mask] / r_e),
                        np.nanmean(y[::plot_every][mask] / r_e),
                        "o",
                        color="black",
                        zorder=4,
                    )
                ax_list[0].legend(loc="upper right")
            elif ud_splitting:
                labs = ["Downstream", "Upstream"]
                for idx in range(2):
                    ax_list[0].scatter(
                        x[::plot_every][latent == idx] / r_e,
                        y[::plot_every][latent == idx] / r_e,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label=labs[idx],
                        s=1,
                        alpha=0.5,
                    )
                    ax_list[2].scatter(
                        vx[::plot_every][latent == idx] / 1e3,
                        vy[::plot_every][latent == idx] / 1e3,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label=labs[idx],
                        s=1,
                        alpha=0.5,
                    )
            else:
                ax_list[0].scatter(
                    x[::plot_every] / r_e,
                    y[::plot_every] / r_e,
                    marker=".",
                    color=CB_color_cycle[0],
                    zorder=3,
                    s=1,
                    alpha=0.5,
                )
                ax_list[2].scatter(
                    vx[::plot_every] / 1e3,
                    vy[::plot_every] / 1e3,
                    marker=".",
                    color=CB_color_cycle[0],
                    zorder=3,
                    s=1,
                    alpha=0.5,
                )

        ax_list[1].plot(ms_x_of_z, z_arr, color="red", zorder=4)
        ax_list[1].plot(ms_x_of_z_fit, z_arr, color="k", zorder=5)

        ax_list[1].plot(mp_x_of_z, z_arr, color="red", zorder=4)
        ax_list[1].plot(mp_x_of_z_fit, z_arr, color="k", zorder=5)

        if underplot:
            pt.plot.plot_colormap3dslice(
                filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7)),
                axes=ax_list[1],
                var="vg_b_vol",
                operator="z",
                vmin=-5.1,
                vmax=4.9,
                colormap="vik",
                lin=10,
                # nocb=True,
                normal="y",
                title="",
                # noxlabels=1,
                # noylabels=1,
                vscale=1e9,
                usesci=False,
                cutpointre=meany,
            )

        if histogram:
            hist_xz, xedges, zedges = np.histogram2d(
                x[::plot_every] / r_e, z[::plot_every] / r_e, [xhist, zhist]
            )
            hist_xz[hist_xz == 0] = np.nan
            im_xz = ax_list[1].pcolormesh(
                xedges,
                zedges,
                hist_xz,
                vmin=1,
                vmax=2**10,
                cmap="batlow",
                norm="log",
                zorder=3,
            )
            cb_xz = plt.colorbar(im_xz, ax=ax_list[1], label="Particles")

            hist_vxz, vxedges, vzedges = np.histogram2d(
                vx[::plot_every] / 1e3, vz[::plot_every] / 1e3, [vxhist, vxhist]
            )
            hist_vxz[hist_vxz == 0] = np.nan
            im_vxz = ax_list[3].pcolormesh(
                vxedges,
                vzedges,
                hist_vxz,
                vmin=1,
                vmax=2**10,
                cmap="batlow",
                norm="log",
                zorder=3,
            )
            cb_vxz = plt.colorbar(im_vxz, ax=ax_list[3], label="Particles")
        else:
            if gmm:
                for idx in range(gmm):
                    mask = latent == idx
                    ax_list[1].scatter(
                        x[::plot_every][mask] / r_e,
                        z[::plot_every][mask] / r_e,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label="Component {}".format(idx),
                        s=1,
                        alpha=0.5,
                    )
                    ax_list[3].scatter(
                        vx[::plot_every][mask] / 1e3,
                        vz[::plot_every][mask] / 1e3,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label="Component {}".format(idx),
                        s=1,
                        alpha=0.5,
                    )
                    ax_list[1].plot(
                        np.nanmean(x[::plot_every][mask] / r_e),
                        np.nanmean(z[::plot_every][mask] / r_e),
                        "o",
                        color="black",
                        zorder=4,
                    )
            elif ud_splitting:
                labs = ["Downstream", "Upstream"]
                for idx in range(2):
                    ax_list[1].scatter(
                        x[::plot_every][latent == idx] / r_e,
                        z[::plot_every][latent == idx] / r_e,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label=labs[idx],
                        s=1,
                        alpha=0.5,
                    )
                    ax_list[3].scatter(
                        vx[::plot_every][latent == idx] / 1e3,
                        vz[::plot_every][latent == idx] / 1e3,
                        marker=".",
                        color=CB_color_cycle[idx],
                        zorder=3,
                        label=labs[idx],
                        s=1,
                        alpha=0.5,
                    )
            else:
                ax_list[1].scatter(
                    x[::plot_every] / r_e,
                    z[::plot_every] / r_e,
                    marker=".",
                    color=CB_color_cycle[0],
                    zorder=3,
                    s=1,
                    alpha=0.5,
                )
                ax_list[3].scatter(
                    vx[::plot_every] / 1e3,
                    vz[::plot_every] / 1e3,
                    marker=".",
                    color=CB_color_cycle[0],
                    zorder=3,
                    s=1,
                    alpha=0.5,
                )

        for ax in ax_list[:2]:
            ax.grid()
            ax.set_xlabel("X")
            ax.set_xlim(x0 - 5, x0 + 5)
            ax.set_title("t = {}s".format(fnr))
        for ax in ax_list[2:]:
            ax.grid()
            ax.set_xlabel("vx")
            ax.set_xlim(-vmax, vmax)
            ax.set_ylim(-vmax, vmax)
        ax_list[2].set_ylabel("vy")
        ax_list[3].set_ylabel("vz")
        ax_list[0].set_ylabel("Y")
        ax_list[1].set_ylabel("Z")
        ax_list[0].set_ylim(y0 - 5, y0 + 5)
        ax_list[1].set_ylim(z0 - 5, z0 + 5)

        fig.savefig(outdir + "{}.png".format(fnr), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Plotted particle trace fnr {}".format(fnr))


def cutthrough_three_times(
    coords0,
    coords1,
    t1,
    t2,
    t3,
    runid="FIF",
    npoints=None,
    dr=1000e3,
    cellid_highlight=None,
):

    var_list = [
        "proton/vg_rho",
        "proton/vg_v",
        "proton/vg_v",
        "proton/vg_v",
        "proton/vg_v",
        "proton/vg_Pdyn",
        "vg_b_vol",
        "vg_b_vol",
        "vg_b_vol",
        "vg_b_vol",
        "vg_e_vol",
        "vg_e_vol",
        "vg_e_vol",
        "vg_e_vol",
        "proton/vg_t_parallel",
        "proton/vg_t_perpendicular",
    ]
    plot_labels = [
        None,
        "$v_x$",
        "$v_y$",
        "$v_z$",
        "$|v|$",
        "$P_\\mathrm{dyn}$",
        "$B_x$",
        "$B_y$",
        "$B_z$",
        "$|B|$",
        "$E_x$",
        "$E_y$",
        "$E_z$",
        "$|E|$",
        "$T_\\parallel$",
        "$T_\\perp$",
    ]
    scales = [
        1e-6,
        1e-3,
        1e-3,
        1e-3,
        1e-3,
        1e9,
        1e9,
        1e9,
        1e9,
        1e9,
        1e3,
        1e3,
        1e3,
        1e3,
        1e-6,
        1e-6,
    ]
    draw_legend = [
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    ylabels = [
        "$\\rho~[\\mathrm{cm}^{-3}]$",
        "$v~[\\mathrm{km/s}]$",
        "$P_\\mathrm{dyn}~[\\mathrm{nPa}]$",
        "$B~[\\mathrm{nT}]$",
        "$E~[\\mathrm{mV/m}]$",
        "$T~[\\mathrm{MK}]$",
    ]
    ops = [
        "pass",
        "x",
        "y",
        "z",
        "magnitude",
        "pass",
        "x",
        "y",
        "z",
        "magnitude",
        "x",
        "y",
        "z",
        "magnitude",
        "pass",
        "pass",
    ]
    plot_index = [0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5]
    plot_colors = [
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
        CB_color_cycle[2],
        "k",
        CB_color_cycle[0],
        CB_color_cycle[1],
    ]

    if type(coords0) is not np.ndarray:
        coords0 = np.array(coords0)
        coords1 = np.array(coords1)

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    x0, y0, z0 = coords0
    x1, y1, z1 = coords1

    t_arr = [t1, t2, t3]

    outdir = wrkdir_DNR + "Figs/cut_three_times/"
    create_dir_if_not_exist(outdir)

    if not npoints:
        npoints = int(np.linalg.norm(coords1 - coords0) / dr) + 1

    xarr = np.linspace(x0, x1, npoints)
    yarr = np.linspace(y0, y1, npoints)
    zarr = np.linspace(z0, z1, npoints)

    data_arr = np.zeros((3, len(var_list), npoints), dtype=float)

    for idx in range(3):
        vlsvobj = pt.vlsvfile.VlsvReader(
            bulkpath + "bulk1.{}.vlsv".format(str(t_arr[idx]).zfill(7))
        )
        if cellid_highlight:
            cellid_coords = vlsvobj.get_cell_coordinates(cellid_highlight) / r_e
        for idx2 in range(len(var_list)):
            var = var_list[idx2]
            op = ops[idx2]
            scale = scales[idx2]
            for idx3 in range(npoints):
                coord = [xarr[idx3] * r_e, yarr[idx3] * r_e, zarr[idx3] * r_e]
                data_arr[idx, idx2, idx3] = (
                    vlsvobj.read_interpolated_variable(var, coord, operator=op) * scale
                )

    fig, ax_list = plt.subplots(
        len(ylabels),
        3,
        figsize=(30, 20),
        sharex="col",
        sharey="row",
        layout="compressed",
    )

    for idx in range(3):
        fnr = t_arr[idx]
        coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
        rawpoints_ms = np.loadtxt(
            wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
        )
        interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
        ms_x_of_yz = interpolator_ms(yarr, zarr)
        ms_x_of_yz_fit = polyval_2d(coeff_ms, yarr, zarr)
        x_bs = xarr[np.argmin(np.abs(xarr - ms_x_of_yz))]
        x_bs_fit = xarr[np.argmin(np.abs(xarr - ms_x_of_yz_fit))]
        for idx2 in range(len(var_list)):
            ax = ax_list[plot_index[idx2], idx]
            ax.plot(
                xarr,
                data_arr[idx, idx2],
                color=plot_colors[idx2],
                label=plot_labels[idx2],
            )
            if idx2 == len(var_list) - 1:
                T_total = (2 * data_arr[idx, idx2] + data_arr[idx, idx2 - 1]) / 3
                ax.plot(
                    xarr,
                    T_total,
                    color="black",
                    label="T",
                )
            if idx2 == 5:
                pdynx = m_p * data_arr[idx, 0] * 1e6 * data_arr[idx, 1] ** 2 * 1e6 * 1e9
                ax.plot(
                    xarr,
                    pdynx,
                    color=CB_color_cycle[0],
                    label="$P_{\\mathrm{dyn},x}$",
                )
            ax.axvline(x_bs, color="red")
            ax.axvline(x_bs_fit, linestyle="dashed", color="red")
            if cellid_highlight:
                ax.axvline(cellid_coords[0], color="blue", linestyle="dotted")
            if idx == 2 and draw_legend[idx2]:
                ncols = 1
                ax.legend(
                    loc="center left",
                    bbox_to_anchor=(1.01, 0.5),
                    ncols=ncols,
                    fontsize=16,
                )
            if idx2 == 0:
                ax.set_title("t = {}s".format(t_arr[idx]), fontsize=20, pad=10)
            if idx == 0:
                ax.set_ylabel(ylabels[plot_index[idx2]], fontsize=20, labelpad=10)
            if idx2 == len(var_list) - 1:
                ax.set_xlabel("X [RE]", fontsize=20, labelpad=10)

    for ax in ax_list.flatten():
        ax.grid()
        ax.set_xlim(xarr[0], xarr[-1])
        ax.tick_params(labelsize=16)

    fig.savefig(
        outdir
        + "x{:.3f}_{:.3f}_y{:.3f}_{:.3f}_z{:.3f}_{:.3f}_t{}_{}_{}.png".format(
            x0, x1, y0, y1, z0, z1, t1, t2, t3
        ),
        dpi=300,
    )
    plt.close(fig)


def fig2():

    ci = 159062320
    coords = [12.478, -4.944, -3.532]
    t0 = 885
    t1 = 895
    fnr = 890
    outdir = wrkdir_DNR + "Figs/"

    global limitedsize_g, scale_g, clip_to_jet_interval

    limitedsize_g = True
    scale_g = 2.5
    clip_to_jet_interval = True

    global plot_B_vdfs, slicethick_g, calc_rel_dens_g, plot_gmm
    plot_B_vdfs = False
    slicethick_g = 0
    calc_rel_dens_g = False
    plot_gmm = None

    txtdir = wrkdir_DNR + "txts/timeseries/{}".format("")
    ts_data = np.loadtxt(
        txtdir
        + "{}_x{:.3f}_y{:.3f}_z{:.3f}_t0{}_t1{}_delta{}.txt".format(
            "FIF", coords[0], coords[1], coords[2], 600, 991, None
        )
    )
    fig = plt.figure(figsize=(24, 16), layout="compressed")
    gridspec = fig.add_gridspec(nrows=6, ncols=9)
    axes = {}
    axes["cmap_xy"] = fig.add_subplot(gridspec[0:2, 5:7])
    axes["cmap_xz"] = fig.add_subplot(gridspec[2:4, 5:7])
    axes["cmap_yz"] = fig.add_subplot(gridspec[4:6, 5:7])
    # axes["cmap_cb"] = fig.add_axes((0.03 + 5.0 / 9 + 0.02, -0.01, 0.15, 0.01))
    axes["cmap_cb"] = fig.add_axes((0.03 + 5.0 / 9 + 0.02, 1.02, 0.15, 0.01))

    axes["vdf_xy"] = fig.add_subplot(gridspec[0:2, 7:9])
    axes["vdf_xz"] = fig.add_subplot(gridspec[2:4, 7:9])
    axes["vdf_yz"] = fig.add_subplot(gridspec[4:6, 7:9])
    # axes["vdf_cb"] = fig.add_axes((0.24 + 5.0 / 9 + 0.02, -0.03, 0.15, 0.01))
    axes["vdf_cb"] = fig.add_axes((0.24 + 5.0 / 9 + 0.02, 1.02, 0.15, 0.01))

    axes["rho"] = fig.add_subplot(gridspec[0:1, 0:5])
    axes["v"] = fig.add_subplot(gridspec[1:2, 0:5])
    axes["pdyn"] = fig.add_subplot(gridspec[2:3, 0:5])
    axes["b"] = fig.add_subplot(gridspec[3:4, 0:5])
    axes["e"] = fig.add_subplot(gridspec[4:5, 0:5])
    axes["t"] = fig.add_subplot(gridspec[5:6, 0:5])

    ts_axes = []
    for axname in ["rho", "v", "pdyn", "b", "e", "t"]:
        ts_axes.append(axes[axname])
    vdf_axes = [axes["vdf_xy"], axes["vdf_xz"], axes["vdf_yz"], axes["vdf_cb"]]
    cmap_axes = [axes["cmap_xy"], axes["cmap_xz"], axes["cmap_yz"], axes["cmap_cb"]]

    generate_ts_plot(ts_axes, ts_data, ci, coords, t0, t1)
    axvlines = []
    for ax in ts_axes:
        axvlines.append(ax.axvline(t0, linestyle="dashed"))

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(int(fnr)).zfill(7))
    )
    generate_cmap_plots(cmap_axes, vlsvobj, coords[0], coords[1], coords[2], True)
    try:
        generate_vdf_plots(vdf_axes, vlsvobj, ci)
    except:
        pass
    for linepl in axvlines:
        linepl.set_xdata([fnr, fnr])

    vlim_vdf = 2500
    for ax in vdf_axes[:-1]:
        ax.set_xlim(-vlim_vdf, vlim_vdf)
        ax.set_ylim(-vlim_vdf, vlim_vdf)
    for ax in vdf_axes:
        ax.tick_params(labelsize=24)
        ax.set_xlabel(ax.get_xlabel(), fontsize=24)
        ax.set_ylabel(ax.get_ylabel(), fontsize=24)
    for ax in cmap_axes:
        ax.tick_params(labelsize=24)
        ax.set_xlabel(ax.get_xlabel(), fontsize=24)
        ax.set_ylabel(ax.get_ylabel(), fontsize=24)
    for ax in ts_axes:
        ax.label_outer()

    vdf_cb = axes["vdf_yz"].images[-1].colorbar
    cmap_cb = axes["cmap_yz"].images[-1].colorbar

    vdf_cb.set_label("$f(v)\\,[\\mathrm{m^{-5}\\,s^2}]$", size=24, loc="center")
    cmap_cb.set_label("$P_\\mathrm{dyn}$ [nPa]", size=24, loc="center")

    # h, l = axes["vdf_xy"].get_legend_handles_labels()
    # axes["vdf_xy"].legend(handles=h, labels=["G1", "G2"], fontsize=20)

    fig.savefig(outdir + "fig2.png".format(int(fnr)), dpi=300, bbox_inches="tight")
    fig.savefig(outdir + "fig2.pdf".format(int(fnr)), dpi=300, bbox_inches="tight")

    print("Saved Figure 2")
    plt.close(fig)

    vlsvobj.optimize_clear_fileindex_for_cellid()


def fig3():

    ci = 159062320
    coords = [12.478, -4.944, -3.532]
    t0 = 885
    t1 = 895
    fnr = 890
    outdir = wrkdir_DNR + "Figs/"

    global plot_gmm
    plot_gmm = 2

    vobj = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(fnr).zfill(7))
    )
    vobj_pre = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(fnr - 10).zfill(7))
    )
    vobj_post = pt.vlsvfile.VlsvReader(
        bulkpath_FIF + "bulk1.{}.vlsv".format(str(fnr + 10).zfill(7))
    )
    B = vobj.read_variable("vg_b_vol", cellids=ci)
    rho = vobj.read_variable("proton/vg_rho", cellids=ci)
    vbulk = vobj.read_variable("proton/vg_v", cellids=ci)
    ttensor = vobj.read_variable("proton/vg_ttensor", cellids=ci)

    fig, ax_arr = plt.subplots(3, 3, figsize=(15, 18), layout="compressed")
    cb_ax = fig.add_axes((1.01, 0.25, 0.03, 0.6))

    ax_list = ax_arr[1, :]
    ax_pre = ax_arr[0, :]
    ax_post = ax_arr[2, :]

    boxwidth = 2500e3
    cmap = "buda"
    cut_tuples = [(1, None, None), (None, 1, None), (None, None, 1)]
    nocb = [True, True, None]
    normals = ["z", "y", "x"]
    pairs = [[0, 1], [0, 2], [1, 2]]
    legs = [False, False, True]

    v_mean_bg = np.array([-209.68777133246522, 5.612694475979316, -104.75084904513882])

    for idx in range(3):
        pt.plot.plot_vdf(
            axes=ax_list[idx],
            vlsvobj=vobj,
            cellids=[ci],
            colormap=cmap,
            bvector=1,
            xy=cut_tuples[idx][0],
            xz=cut_tuples[idx][1],
            yz=cut_tuples[idx][2],
            slicethick=0,
            box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
            scale=2,
            fmin=1e-10,
            fmax=1e-4,
            contours=7,
            nocb=nocb[idx],
            title="",
            useimshow=True,
            cbtitle="",
            cbaxes=cb_ax,
        )
        weights, means, covs = get_gmm_params(2, ci=ci, fnr=fnr)
        plot_ellipses(
            means, covs, weights, ax_list[idx], normals[idx], B, rho, leg=False
        )

        mean, width, height, angle, dens, Tpar, Tperp = ellipse_params(
            1.0, vbulk / 1e3, ttensor / 1e6 * kb / m_p, normals[idx], rho, B
        )
        # print(mean, width, height, angle)
        # ellipse = mpatches.Ellipse(
        #     mean,
        #     width,
        #     height,
        #     angle=angle,
        #     edgecolor="k",
        #     facecolor="none",
        #     lw=2.5,
        # )
        # ax_list[idx].add_patch(ellipse)
        ax_list[idx].plot(
            mean[0],
            mean[1],
            "o",
            color="k",
            label="$u(t_\\mathrm{max})$",
        )
        ax_list[idx].plot(
            v_mean_bg[pairs[idx]][0],
            v_mean_bg[pairs[idx]][1],
            "o",
            color="red",
            label="$\\langle u \\rangle_\\mathrm{3\\,min}$",
        )
        pt.plot.plot_vdf(
            axes=ax_pre[idx],
            vlsvobj=vobj_pre,
            cellids=[ci],
            colormap=cmap,
            bvector=1,
            xy=cut_tuples[idx][0],
            xz=cut_tuples[idx][1],
            yz=cut_tuples[idx][2],
            slicethick=0,
            box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
            scale=2,
            fmin=1e-10,
            fmax=1e-4,
            contours=7,
            nocb=True,
            title="",
            useimshow=True,
        )
        pt.plot.plot_vdf(
            axes=ax_post[idx],
            vlsvobj=vobj_post,
            cellids=[ci],
            colormap=cmap,
            bvector=1,
            xy=cut_tuples[idx][0],
            xz=cut_tuples[idx][1],
            yz=cut_tuples[idx][2],
            slicethick=0,
            box=[-boxwidth, boxwidth, -boxwidth, boxwidth],
            scale=2,
            fmin=1e-10,
            fmax=1e-4,
            contours=7,
            nocb=True,
            title="",
            useimshow=True,
        )

    times_list = [
        "$t_\\mathrm{max}-10\\,\\mathrm{s}$",
        "$t_\\mathrm{max}$",
        "$t_\\mathrm{max}+10\\,\\mathrm{s}$",
    ]
    ax_list[0].legend()
    for idx in range(len(ax_pre)):
        ax_pre[idx].set_xlabel("")
        ax_list[idx].set_xlabel("")
    for idx, ax in enumerate(ax_arr[:, 0]):
        ax.set_ylabel(
            times_list[idx] + "\n\n" + ax.get_ylabel(), fontsize=24, labelpad=10
        )
    for ax in ax_arr[:, 1:].flatten():
        ax.set_ylabel(ax.get_ylabel(), fontsize=24, labelpad=10)
    for ax in ax_arr[-1, :]:
        ax.set_xlabel(ax.get_xlabel(), fontsize=24, labelpad=10)

    h, l = ax_list[0].get_legend_handles_labels()
    ax_list[0].legend(handles=h, labels=["G1", "G2", l[2], l[3]], fontsize=16, ncols=2)

    vdf_cb = ax_list[2].images[-1].colorbar

    vdf_cb.set_label("$f(v)\\,[\\mathrm{m^{-5}\\,s^2}]$", size=24, loc="center")

    fig.savefig(outdir + "fig3.png".format(int(fnr)), dpi=300, bbox_inches="tight")
    fig.savefig(outdir + "fig3.pdf".format(int(fnr)), dpi=300, bbox_inches="tight")

    print("Saved Figure 3")
    plt.close(fig)

    vobj.optimize_clear_fileindex_for_cellid()


def fig4():

    cellid = 159062320
    coords = [12.478, -4.944, -3.532]
    t0 = 885
    t1 = 895
    runid = "FIF"
    tstart = 890
    outdir = wrkdir_DNR + "Figs/"
    gmm = 2
    plot_every = 1
    trace_every = 128
    deterministic = True
    trace_tot = 32
    al_step = 5
    alpha1 = 0.1
    alpha2 = 1.0

    vmax = 2000

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))
    )
    x0, y0, z0 = vlsvobj.get_cell_coordinates(cellid) / r_e

    indir = wrkdir_DNR + "traces/{}/tracking/{}_{}/".format(runid, cellid, tstart)
    infiles = os.listdir(indir)
    numin = len(infiles)

    indir_detailed = wrkdir_DNR + "traces/{}/detailed_tracking/{}_{}/bw/".format(
        runid, cellid, tstart
    )
    infiles_detailed = os.listdir(indir_detailed)
    numin_detailed = len(infiles_detailed)
    state_range_detailed = np.arange(numin_detailed, dtype=int)

    fnr_range = np.arange(tstart - numin + 1, tstart + 1, dtype=int)[::-1]
    state_range = np.arange(numin, dtype=int)
    y_arr = np.linspace(-20, 20, 401)
    z_arr = np.linspace(-20, 20, 401)

    xhist = np.linspace(x0 - 5, x0 + 5, 1001, dtype=float)
    yhist = np.linspace(y0 - 5, y0 + 5, 1001, dtype=float)
    zhist = np.linspace(z0 - 5, z0 + 5, 1001, dtype=float)

    vxhist = np.linspace(-vmax, vmax, 1001, dtype=float)

    weights, means, covs = get_gmm_params(gmm, cellid, tstart)
    for idx in range(gmm):
        means[idx] *= 1e3
        covs[idx] *= 1e6
    mixture = GMM(gmm, weights, means, covs)
    t0arr, x00, y00, z00, vx0, vy0, vz0 = np.loadtxt(
        wrkdir_DNR + "traces/{}/samples/{}_{}.txt".format(runid, cellid, tstart),
        delimiter=",",
    ).T

    varr = np.array([vx0, vy0, vz0]).T
    latent = mixture.component_lottery(varr, deterministic=deterministic)[::plot_every]

    mixture_detailed = GMM(gmm, weights, means, covs)
    t0arr, x00, y00, z00, vx0_detailed, vy0_detailed, vz0_detailed = np.loadtxt(
        wrkdir_DNR
        + "traces/{}/detailed_samples/{}_{}.txt".format(runid, cellid, tstart),
        delimiter=",",
    ).T
    varr_detailed = np.array([vx0_detailed, vy0_detailed, vz0_detailed]).T
    latent_trace = mixture_detailed.component_lottery(
        varr_detailed, deterministic=deterministic
    )[::trace_every]
    latent_plot = mixture_detailed.component_lottery(
        varr_detailed, deterministic=deterministic
    )[::plot_every]

    trace_data = np.zeros((latent_trace.size, numin_detailed, 3), dtype=float)

    for idx in state_range_detailed:
        x, y, z, vx, vy, vz = read_ptr2_file(
            indir_detailed + "state.{}.ptr".format(str(idx).zfill(7))
        )
        trace_data[:, idx, 0] = x[::trace_every]
        trace_data[:, idx, 1] = y[::trace_every]
        trace_data[:, idx, 2] = z[::trace_every]

    idx = state_range_detailed[-1]
    fnr = tstart
    x, y, z, vx, vy, vz = read_ptr2_file(
        indir_detailed + "state.{}.ptr".format(str(idx).zfill(7))
    )
    meanx = np.nanmean(x) / r_e
    meany = np.nanmean(y) / r_e
    meanz = np.nanmean(z) / r_e
    coeff_ms = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr))
    rawpoints_ms = np.loadtxt(
        wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr)
    )
    interpolator_ms = LinearNDInterpolator(rawpoints_ms[:, 1:], rawpoints_ms[:, 0])
    ms_x_of_y = interpolator_ms(y_arr, np.ones_like(z_arr) * coords[2])
    ms_x_of_z = interpolator_ms(np.ones_like(y_arr) * coords[1], z_arr)
    ms_x_of_y_fit = polyval_2d(coeff_ms, y_arr, np.ones_like(z_arr) * coords[2])
    ms_x_of_z_fit = polyval_2d(coeff_ms, np.ones_like(y_arr) * coords[1], z_arr)

    coeff_mp = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr))
    rawpoints_mp = np.loadtxt(
        wrkdir_DNR + extrafix + "raw_mp_coords/{}.coords".format(fnr)
    )
    interpolator_mp = LinearNDInterpolator(rawpoints_mp[:, 1:], rawpoints_mp[:, 0])
    mp_x_of_y = interpolator_mp(y_arr, np.ones_like(z_arr) * coords[2])
    mp_x_of_z = interpolator_mp(np.ones_like(y_arr) * coords[1], z_arr)
    mp_x_of_y_fit = polyval_2d(coeff_mp, y_arr, np.ones_like(z_arr) * coords[2])
    mp_x_of_z_fit = polyval_2d(coeff_mp, np.ones_like(y_arr) * coords[1], z_arr)

    coeff_ms_pre = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.bs.ms".format(fnr - 29))
    rawpoints_ms_pre = np.loadtxt(
        wrkdir_DNR + extrafix + "raw_bs_coords/{}.coords.ms".format(fnr - 29)
    )
    interpolator_ms_pre = LinearNDInterpolator(
        rawpoints_ms_pre[:, 1:], rawpoints_ms_pre[:, 0]
    )
    ms_x_of_y_pre = interpolator_ms_pre(y_arr, np.ones_like(z_arr) * coords[2])
    ms_x_of_z_pre = interpolator_ms_pre(np.ones_like(y_arr) * coords[1], z_arr)
    ms_x_of_y_fit_pre = polyval_2d(coeff_ms_pre, y_arr, np.ones_like(z_arr) * coords[2])
    ms_x_of_z_fit_pre = polyval_2d(coeff_ms_pre, np.ones_like(y_arr) * coords[1], z_arr)

    coeff_mp_pre = np.loadtxt(wrkdir_DNR + extrafix + "bs_mp/{}.mp".format(fnr - 29))
    rawpoints_mp_pre = np.loadtxt(
        wrkdir_DNR + extrafix + "raw_mp_coords/{}.coords".format(fnr - 29)
    )
    interpolator_mp_pre = LinearNDInterpolator(
        rawpoints_mp_pre[:, 1:], rawpoints_mp_pre[:, 0]
    )
    mp_x_of_y_pre = interpolator_mp_pre(y_arr, np.ones_like(z_arr) * coords[2])
    mp_x_of_z_pre = interpolator_mp_pre(np.ones_like(y_arr) * coords[1], z_arr)
    mp_x_of_y_fit_pre = polyval_2d(coeff_mp_pre, y_arr, np.ones_like(z_arr) * coords[2])
    mp_x_of_z_fit_pre = polyval_2d(coeff_mp_pre, np.ones_like(y_arr) * coords[1], z_arr)

    fig, ax_arr = plt.subplots(2, 2, figsize=(15, 16), layout="compressed")
    ax_list = ax_arr[1, :]
    ax_pre = ax_arr[0, :]
    cbax = fig.add_axes((1.01, 0.1, 0.03, 0.8))

    pt.plot.plot_colormap3dslice(
        filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7)),
        axes=ax_list[0],
        var="vg_b_vol",
        operator="z",
        vmin=-5.1,
        vmax=4.9,
        colormap="bam",
        lin=10,
        nocb=True,
        normal="z",
        title="",
        # noxlabels=1,
        # noylabels=1,
        vscale=1e9,
        usesci=False,
        cutpointre=coords[2],
        useimshow=True,
        # streamlines="vg_b_vol",
        # streamlinedensity=10,
    )

    pt.plot.plot_colormap3dslice(
        filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr - 29).zfill(7)),
        axes=ax_pre[0],
        var="vg_b_vol",
        operator="z",
        vmin=-5.1,
        vmax=4.9,
        colormap="bam",
        lin=10,
        nocb=True,
        normal="z",
        title="",
        # noxlabels=1,
        # noylabels=1,
        vscale=1e9,
        usesci=False,
        cutpointre=coords[2],
        useimshow=True,
        # streamlines="vg_b_vol",
        # streamlinedensity=10,
    )

    ax_list[0].plot(ms_x_of_y, y_arr, color="red", zorder=6)
    ax_list[0].plot(ms_x_of_y_fit, y_arr, color="k", zorder=5)

    # ax_list[0].plot(mp_x_of_y, y_arr, color="red", zorder=6)
    # ax_list[0].plot(mp_x_of_y_fit, y_arr, color="k", zorder=5)

    ax_pre[0].plot(ms_x_of_y_pre, y_arr, color="red", zorder=6)
    ax_pre[0].plot(ms_x_of_y_fit_pre, y_arr, color="k", zorder=5)

    # ax_pre[0].plot(mp_x_of_y_pre, y_arr, color="red", zorder=6)
    # ax_pre[0].plot(mp_x_of_y_fit_pre, y_arr, color="k", zorder=5)

    for idx in range(gmm):
        mask = latent_plot == idx
        trace_mask = latent_trace == idx
        trace_num = np.sum(trace_mask.astype(int))
        trace_stride = trace_num // trace_tot + 1
        ax_list[0].scatter(
            x[::plot_every][mask] / r_e,
            y[::plot_every][mask] / r_e,
            marker=".",
            color=CB_color_cycle[idx],
            zorder=3,
            s=1,
            alpha=alpha1,
            rasterized=True,
        )
        ax_pre[0].scatter(
            x[::plot_every][mask] / r_e,
            y[::plot_every][mask] / r_e,
            marker=".",
            color=CB_color_cycle[idx],
            zorder=3,
            s=1,
            alpha=alpha1,
            rasterized=True,
        )
        # ax_list[2].scatter(
        #     vx[::plot_every][mask] / 1e3,
        #     vy[::plot_every][mask] / 1e3,
        #     marker=".",
        #     color=CB_color_cycle[idx],
        #     zorder=3,
        #     label="Component {}".format(idx),
        #     s=1,
        #     alpha=0.5,
        # )
        ax_list[0].plot(
            np.nanmean(x[::plot_every][mask] / r_e),
            np.nanmean(y[::plot_every][mask] / r_e),
            "o",
            color=CB_color_cycle[idx],
            label="G{}".format(idx + 1),
            markeredgecolor="black",
            zorder=5,
        )
        ax_pre[0].plot(
            np.nanmean(x[::plot_every][mask] / r_e),
            np.nanmean(y[::plot_every][mask] / r_e),
            "o",
            color=CB_color_cycle[idx],
            label="G{}".format(idx + 1),
            markeredgecolor="black",
            zorder=5,
        )
        for idx2 in range(latent_trace.size):
            if not trace_mask[idx2] or idx2 % trace_stride != 0:
                continue
            for idx3 in range(int(numin_detailed / al_step)):
                a = alpha2 * (
                    1 - idx3 / int(numin_detailed / al_step)
                ) + alpha1 * idx3 / int(numin_detailed / al_step)
                ax_list[0].plot(
                    trace_data[idx2, :, 0][al_step * idx3 : al_step * (idx3 + 1) + 1]
                    / r_e,
                    trace_data[idx2, :, 1][al_step * idx3 : al_step * (idx3 + 1) + 1]
                    / r_e,
                    color=CB_color_cycle[idx],
                    linewidth=1,
                    zorder=4,
                    alpha=a,
                    solid_capstyle="butt",
                )

    lgnd = ax_list[0].legend(loc="upper right", fontsize=20)

    ax_list[1].plot(ms_x_of_z, z_arr, color="red", zorder=6)
    ax_list[1].plot(ms_x_of_z_fit, z_arr, color="k", zorder=5)

    # ax_list[1].plot(mp_x_of_z, z_arr, color="red", zorder=6)
    # ax_list[1].plot(mp_x_of_z_fit, z_arr, color="k", zorder=5)

    ax_pre[1].plot(ms_x_of_z_pre, z_arr, color="red", zorder=6)
    ax_pre[1].plot(ms_x_of_z_fit_pre, z_arr, color="k", zorder=5)

    # ax_pre[1].plot(mp_x_of_z_pre, z_arr, color="red", zorder=6)
    # ax_pre[1].plot(mp_x_of_z_fit_pre, z_arr, color="k", zorder=5)

    pt.plot.plot_colormap3dslice(
        filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr).zfill(7)),
        axes=ax_list[1],
        var="vg_b_vol",
        operator="z",
        vmin=-5.1,
        vmax=4.9,
        colormap="bam",
        lin=10,
        # nocb=True,
        normal="y",
        title="",
        cbtitle="",
        cbaxes=cbax,
        # noxlabels=1,
        # noylabels=1,
        vscale=1e9,
        usesci=False,
        cutpointre=coords[1],
        useimshow=True,
        # streamlines="vg_b_vol",
        # streamlinedensity=10,
    )

    pt.plot.plot_colormap3dslice(
        filename=bulkpath + "bulk1.{}.vlsv".format(str(fnr - 29).zfill(7)),
        axes=ax_pre[1],
        var="vg_b_vol",
        operator="z",
        vmin=-5.1,
        vmax=4.9,
        colormap="bam",
        lin=10,
        nocb=True,
        normal="y",
        title="",
        # noxlabels=1,
        # noylabels=1,
        vscale=1e9,
        usesci=False,
        cutpointre=coords[1],
        useimshow=True,
        # streamlines="vg_b_vol",
        # streamlinedensity=10,
    )

    for idx in range(gmm):
        mask = latent_plot == idx
        trace_mask = latent_trace == idx
        trace_num = np.sum(trace_mask.astype(int))
        trace_stride = trace_num // trace_tot + 1
        ax_list[1].scatter(
            x[::plot_every][mask] / r_e,
            z[::plot_every][mask] / r_e,
            marker=".",
            color=CB_color_cycle[idx],
            zorder=3,
            s=1,
            alpha=alpha1,
            rasterized=True,
        )
        ax_pre[1].scatter(
            x[::plot_every][mask] / r_e,
            z[::plot_every][mask] / r_e,
            marker=".",
            color=CB_color_cycle[idx],
            zorder=3,
            s=1,
            alpha=alpha1,
            rasterized=True,
        )
        # ax_list[3].scatter(
        #     vx[::plot_every][mask] / 1e3,
        #     vz[::plot_every][mask] / 1e3,
        #     marker=".",
        #     color=CB_color_cycle[idx],
        #     zorder=3,
        #     label="Component {}".format(idx),
        #     s=1,
        #     alpha=0.5,
        # )
        ax_list[1].plot(
            np.nanmean(x[::plot_every][mask] / r_e),
            np.nanmean(z[::plot_every][mask] / r_e),
            "o",
            color=CB_color_cycle[idx],
            label="G{}".format(idx + 1),
            markeredgecolor="black",
            zorder=5,
        )
        ax_pre[1].plot(
            np.nanmean(x[::plot_every][mask] / r_e),
            np.nanmean(z[::plot_every][mask] / r_e),
            "o",
            color=CB_color_cycle[idx],
            label="G{}".format(idx + 1),
            markeredgecolor="black",
            zorder=5,
        )
        for idx2 in range(latent_trace.size):
            if not trace_mask[idx2] or idx2 % trace_stride != 0:
                continue
            for idx3 in range(int(numin_detailed / al_step)):
                a = alpha2 * (
                    1 - idx3 / int(numin_detailed / al_step)
                ) + alpha1 * idx3 / int(numin_detailed / al_step)
                ax_list[1].plot(
                    trace_data[idx2, :, 0][al_step * idx3 : al_step * (idx3 + 1) + 1]
                    / r_e,
                    trace_data[idx2, :, 2][al_step * idx3 : al_step * (idx3 + 1) + 1]
                    / r_e,
                    color=CB_color_cycle[idx],
                    linewidth=1,
                    zorder=4,
                    alpha=a,
                    solid_capstyle="butt",
                )

    for ax in ax_list[:2]:
        ax.grid()
        ax.set_xlabel("$x\\,[R_\\mathrm{E}]$", fontsize=24, labelpad=10)
        ax.set_xlim(x0 - 3, x0 + 3)
        # ax.set_title("t = {}s".format(fnr), fontsize=24)
        ax.tick_params(labelsize=20)
    for ax in ax_pre[:2]:
        ax.grid()
        ax.set_xlabel("")
        ax.set_xlim(x0 - 3, x0 + 3)
        # ax.set_title("t = {}s".format(fnr), fontsize=24)
        ax.tick_params(labelsize=20)
    ax_pre[0].set_title(
        "$z$ = {:.3f}".format(coords[2]) + " $R_\\mathrm{E}$", fontsize=28, pad=10
    )
    ax_pre[1].set_title(
        "$y$ = {:.3f}".format(coords[1]) + " $R_\\mathrm{E}$", fontsize=28, pad=10
    )
    # for ax in ax_list[2:]:
    #     ax.grid()
    #     ax.set_xlabel("vx")
    #     ax.set_xlim(-vmax, vmax)
    #     ax.set_ylim(-vmax, vmax)
    # ax_list[2].set_ylabel("vy")
    # ax_list[3].set_ylabel("vz")
    ax_list[0].set_ylabel("$y\\,[R_\\mathrm{E}]$", fontsize=20, labelpad=10)
    ax_list[1].set_ylabel("$z\\,[R_\\mathrm{E}]$", fontsize=20, labelpad=10)
    ax_list[0].set_ylim(y0 - 3, y0 + 3)
    ax_list[1].set_ylim(z0 - 3, z0 + 3)

    ax_pre[0].set_ylabel("$y\\,[R_\\mathrm{E}]$", fontsize=20, labelpad=10)
    ax_pre[1].set_ylabel("$z\\,[R_\\mathrm{E}]$", fontsize=20, labelpad=10)
    ax_pre[0].set_ylim(y0 - 3, y0 + 3)
    ax_pre[1].set_ylim(z0 - 3, z0 + 3)

    pre_labs = ["$t_\\mathrm{bw}$", "$t_\\mathrm{max}$"]
    for idx, ax in enumerate(ax_arr[:, 0]):
        ax.set_ylabel(
            pre_labs[idx] + "\n\n" + ax.get_ylabel(), fontsize=24, labelpad=10
        )

    lgnd.legend_handles[0]._sizes = [60]
    lgnd.legend_handles[1]._sizes = [60]

    bz_cb = ax_list[1].images[-1].colorbar
    bz_cb.set_label("$B_z\\,[\\mathrm{nT}]$", size=24, loc="center")
    cbax.tick_params(labelsize=20)

    fig.savefig(outdir + "fig4.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir + "fig4.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Plotted fig 4")


def fig4_alt():

    cellid = 159062320
    runid = "FIF"
    tstart = 890
    outdir = wrkdir_DNR + "Figs/"
    gmm = 2
    trace_every = 200
    deterministic = True
    trace_tot = 32

    if runid == "FIF":
        extrafix = ""
        bulkpath = bulkpath_FIF
    elif runid == "FIL":
        extrafix = "/FIL/"
        bulkpath = bulkpath_FIL

    vlsvobj = pt.vlsvfile.VlsvReader(
        bulkpath + "bulk1.{}.vlsv".format(str(tstart).zfill(7))
    )
    x0, y0, z0 = vlsvobj.get_cell_coordinates(cellid) / r_e

    indir = wrkdir_DNR + "traces/{}/tracking/{}_{}/".format(runid, cellid, tstart)
    infiles = os.listdir(indir)
    numin = len(infiles)

    indir_detailed = wrkdir_DNR + "traces/{}/detailed_tracking/{}_{}/bw/".format(
        runid, cellid, tstart
    )
    infiles_detailed = os.listdir(indir_detailed)
    numin_detailed = len(infiles_detailed)
    state_range_detailed = np.arange(numin_detailed, dtype=int)

    fnr_range = np.arange(tstart - numin + 1, tstart + 1, dtype=int)[::-1]
    state_range = np.arange(numin, dtype=int)

    weights, means, covs = get_gmm_params(gmm, cellid, tstart)
    for idx in range(gmm):
        means[idx] *= 1e3
        covs[idx] *= 1e6

    mixture_detailed = GMM(gmm, weights, means, covs)
    t0arr, x00, y00, z00, vx0_detailed, vy0_detailed, vz0_detailed = np.loadtxt(
        wrkdir_DNR
        + "traces/{}/detailed_samples/{}_{}.txt".format(runid, cellid, tstart),
        delimiter=",",
    ).T
    varr_detailed = np.array([vx0_detailed, vy0_detailed, vz0_detailed]).T
    latent_trace = mixture_detailed.component_lottery(
        varr_detailed, deterministic=deterministic
    )[::trace_every]

    trace_data = np.zeros((latent_trace.size, numin_detailed, 3), dtype=float)
    v_trace_data = np.zeros((latent_trace.size, numin_detailed, 3), dtype=float)

    for idx in state_range_detailed:
        x, y, z, vx, vy, vz = read_ptr2_file(
            indir_detailed + "state.{}.ptr".format(str(idx).zfill(7))
        )
        trace_data[:, idx, 0] = x[::trace_every]
        trace_data[:, idx, 1] = y[::trace_every]
        trace_data[:, idx, 2] = z[::trace_every]
        v_trace_data[:, idx, 0] = vx[::trace_every]
        v_trace_data[:, idx, 1] = vy[::trace_every]
        v_trace_data[:, idx, 2] = vz[::trace_every]

    idx = state_range_detailed[-1]
    x, y, z, vx, vy, vz = read_ptr2_file(
        indir_detailed + "state.{}.ptr".format(str(idx).zfill(7))
    )
    fig, ax_list = plt.subplots(7, 1, figsize=(10, 12), layout="compressed")

    ax_list = ax_list.flatten()

    for idx in range(gmm):
        trace_mask = latent_trace == idx
        trace_num = np.sum(trace_mask.astype(int))
        trace_stride = trace_num // trace_tot + 1

        for idx2 in range(latent_trace.size):
            if not trace_mask[idx2] or idx2 % trace_stride != 0:
                continue
            ax_list[0].plot(
                state_range_detailed,
                trace_data[idx2, :, 0][::-1] / r_e,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )
            ax_list[1].plot(
                state_range_detailed,
                trace_data[idx2, :, 1][::-1] / r_e,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )
            ax_list[2].plot(
                state_range_detailed,
                trace_data[idx2, :, 2][::-1] / r_e,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )
            ax_list[3].plot(
                state_range_detailed,
                v_trace_data[idx2, :, 0][::-1] / 1e3,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )
            ax_list[4].plot(
                state_range_detailed,
                v_trace_data[idx2, :, 1][::-1] / 1e3,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )
            ax_list[5].plot(
                state_range_detailed,
                v_trace_data[idx2, :, 2][::-1] / 1e3,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )
            ax_list[6].plot(
                state_range_detailed,
                0.5
                * m_p
                * (
                    v_trace_data[idx2, :, 0][::-1] ** 2
                    + v_trace_data[idx2, :, 1][::-1] ** 2
                    + v_trace_data[idx2, :, 2][::-1] ** 2
                )
                / q_p,
                color=CB_color_cycle[idx],
                linewidth=1,
                zorder=4,
            )

    ax_labs = ["X", "Y", "Z", "VX", "VY", "VZ", "Ekin"]

    for idx, ax in enumerate(ax_list):
        ax.grid()
        ax.set_xlabel("t", fontsize=20)
        ax.set_xlim(state_range_detailed[0], state_range_detailed[-1])
        ax.tick_params(labelsize=20)
        ax.set_ylabel(ax_labs[idx], fontsize=20)
        ax.label_outer()

    fig.savefig(outdir + "fig4_alt.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir + "fig4_alt.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Plotted fig 4 ALT")
