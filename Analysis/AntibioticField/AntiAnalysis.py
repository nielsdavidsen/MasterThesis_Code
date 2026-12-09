"""
AntiAnalysis.py
===============

Analyses CellModeller pickle files from antibiotic_test.py simulations, 
focusing on the antibiotic signal grid. 
The model is a simple 2D cell model with only one cell of type 1 (resistant) 
on a 3D diffusion grid of antibiotics.

Analysis methods
----------------
1. Total antibiotic mass
    For each pickle file find the total amount of antibiotic in the grid by 
    summing the concentration in each voxel and multiplying by the voxel volume.
    Then plot the total antibiotic mass as a function of simulation time.

2. Antibiotic as seen by the cell
    For each pickle file find the antibiotic concentration in the voxel where 
    the cell is located. Then plot the antibiotic concentration as a function 
    of simulation time.


Usage
-----
# Single run, all pickles an a folder:
    python Analysis/AntibioticField/AntiAnalysis.py --runs path/to/run_folder

# Multiple runs for dt comparison, labels ("dt=<value>") are read from the folder names:
    python Analysis/AntibioticField/AntiAnalysis.py --runs path/to/sweep/dt_*

# Custom labels (one per run, in the same order as --runs):
    python Analysis/AntibioticField/AntiAnalysis.py --runs  path/to/run1 path/to/run2 \
                                                    --labels "first" "second"

Dependencies
------------
numpy, scipy, matplotlib, pickle (stdlib) 

"""
import matplotlib.pyplot as plt
import numpy as np

import os
import sys
import pickle
import warnings
import glob
import argparse
import re


def find_pickles(folder):
    pattern = os.path.join(folder, "*.pickle")
    files = sorted(glob.glob(pattern))
    if not files:
        try:
            pattern = os.path.join(folder, "*.pkl")
            files = sorted(glob.glob(pattern))
        except Exception as e:
            print(f"Error while searching for .pkl files: {e}")
    return files

def load_pickle_data(pickle_path, signal=0):
    """
    Load the antibiotic (signal) grid from a CellModeller pickle.

    Returns
    -------
    grid   : (nx, ny, nz) float array, concentration of the chosen signal
    origin : (3,) array, grid origin in um
    size   : (3,) array, grid spacing (voxel edge) in um
    cell_states : dict of CellState objects, keyed by cell id
    step   : int, simulation step the pickle was written at
    """
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)


    # ----- Grid data ----------
    if "sigGrid" not in data:
        raise KeyError(f"{pickle_path} has no 'sigGrid', was the model run with a signalling grid?")

    dim    = tuple(int(n) for n in data["sigGridDim"])        # (nSignals, nx, ny, nz)
    grid   = np.asarray(data["sigGrid"]).reshape(dim)[signal]  # flat -> (nx, ny, nz)
    origin = np.asarray(data["sigGridOrig"], dtype=float)
    size   = np.asarray(data["sigGridSize"], dtype=float)


    # ----- Cell data ----------
    # The pickle is always a dict here (we already indexed it for the grid above)
    cell_states = data["cellStates"]
    step        = int(data["stepNum"])

    return grid, origin, size, cell_states, step

def extract_arrays(cells):
    """
    Pull positions, cell types, growth rates, and intracellular antibiotic
    out of the cellStates dict into plain numpy arrays.

    Returns
    -------
    pos   : (N, 2) float   – x, y positions in µm
    ctype : (N,)   int     – 0 = sensitive, 1 = resistant
    gr    : (N,)   float   – current growth rate
    A_in  : (N,)   float   – intracellular antibiotic concentration
    """
    ids = list(cells.keys())
    pos   = np.array([cells[i].pos[:2]      for i in ids], dtype=float)
    ctype = np.array([cells[i].cellType     for i in ids], dtype=int)
    gr    = np.array([cells[i].growthRate   for i in ids], dtype=float)
    ends  = np.array([
        [cells[i].ends[0][:2], cells[i].ends[1][:2]]
        for i in ids
    ], dtype=float)
    radii = np.array([cells[i].radius for i in ids], dtype=float)

    # species[0] is intracellular antibiotic in our model
    try:
        A_in = np.array([cells[i].species[0] for i in ids], dtype=float)
    except Exception:
        A_in = np.zeros(len(ids))

    return pos, ctype, gr, A_in, ends, radii




# --- Method 1: Total antibiotic mass in the grid --------------------------------
def total_antibiotic(grid, size):
    """
    Calculate the total amount of antibiotic in the grid.

    Parameters
    ----------
    grid : (nx, ny, nz) float array, concentration of the antibiotic
    size : (3,) array, grid spacing (voxel edge) in um

    Returns
    -------
    total : float, total amount of antibiotic in the grid
    """
    voxel_volume = np.prod(size)  # um^3
    total = np.sum(grid) * voxel_volume  # total amount in um^3 * concentration units
    return total



# --- Method 2: Antibiotic as seen by the cell -----------------------------------
def antibiotic_at_cell(grid, origin, size, cell):
    """
    Antibiotic concentration in the voxel containing the cell.

    Uses the same voxel lookup as the gridCells kernel in
    CLCrankNicIntegrator.cl:  i = floor((pos - origin) / size).

    Returns
    -------
    A_voxel  : float, grid value at the voxel's lower corner node (i, j, k)
    A_interp : float, cell.signals[0], the trilinear interpolation of the 8
               surrounding nodes that the integrator hands to the CL kernels
               as signals[0]. NaN if the pickle does not have it.
    """
    pos = np.asarray(cell.pos, dtype=float)
    idx = np.floor((pos - origin) / size).astype(int)

    if np.any(idx < 0) or np.any(idx >= np.array(grid.shape)):
        warnings.warn(f"Cell at {pos} is outside the grid (voxel index {idx})")
        A_voxel = np.nan
    else:
        A_voxel = float(grid[tuple(idx)])

    signals  = getattr(cell, "signals", None)
    A_interp = float(signals[0]) if signals is not None else np.nan
    return A_voxel, A_interp


# --- Run analysis ---------------------------------------------------------------
def step_number(pickle_path):
    """Extract the integer step number from the filename (step-00010.pickle -> 10)."""
    base = os.path.splitext(os.path.basename(pickle_path))[0]
    digits = "".join(c for c in base if c.isdigit())
    return int(digits) if digits else 0


def dt_from_folder(folder):
    """
    Read dt from a run folder name written by Scripts/paramSweep.sh,
    e.g. 'dt_0.05-ANTIBIOTIC_5-SEED_1' -> 0.05. Returns None if there is no dt in the name.
    """
    name = os.path.basename(os.path.normpath(folder))
    match = re.search(r"(?:^|-)dt_(\d*\.?\d+(?:[eE][+-]?\d+)?)(?=-|$)", name)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def default_label(folder):
    """'dt=<value>' when the folder name holds dt, otherwise the folder name itself."""
    dt = dt_from_folder(folder)
    return f"dt={dt:g}" if dt is not None else os.path.basename(os.path.normpath(folder))


def analyse_timepoint(pickle_path):
    """Apply both methods to a single pickle and return a result dict."""
    grid, origin, size, cells, step = load_pickle_data(pickle_path)

    if len(cells) != 1:
        warnings.warn(f"{pickle_path}: expected 1 cell, found {len(cells)}, using the first")
    cell = next(iter(cells.values()))

    A_voxel, A_interp = antibiotic_at_cell(grid, origin, size, cell)

    return {
        "step":     step,
        # Simulator.step() sets state.time = stepNum * dt BEFORE integrating, so this
        # is one dt behind the grid in the pickle. Corrected in analyse_run.
        "cell_time": float(getattr(cell, "time", np.nan)),
        "total":    total_antibiotic(grid, size),
        "A_voxel":  A_voxel,
        "A_interp": A_interp,
    }


def analyse_run(folder, steps_to_load=None, label="run"):
    """
    Analyse all (or selected) pickles in a run folder.

    Returns a dict of numpy arrays (step, time, total, A_voxel, A_interp),
    sorted by step.
    """
    pickles = find_pickles(folder)
    if not pickles:
        raise FileNotFoundError(f"No pickle files found in {folder}")

    if steps_to_load is not None:
        target  = set(steps_to_load)
        pickles = [p for p in pickles if step_number(p) in target]

    print(f"\n-- Analysing run '{label}'  ({len(pickles)} files) --")

    rows = sorted((analyse_timepoint(p) for p in pickles), key=lambda r: r["step"])
    res  = {k: np.array([r[k] for r in rows]) for k in rows[0]}

    # dt is not stored in the pickle, infer it from cell.time = stepNum * dt
    if len(rows) < 2:
        raise ValueError(f"Need at least 2 pickles in {folder} to infer dt")
    dt = (res["cell_time"][-1] - res["cell_time"][0]) / (res["step"][-1] - res["step"][0])

    # Cross-check against the dt in the folder name, catches runs passed with the wrong label/order
    dt_name = dt_from_folder(folder)
    if dt_name is not None and not np.isclose(dt, dt_name, rtol=1e-3):
        warnings.warn(f"{folder}: dt in folder name ({dt_name:g}) differs from dt in the pickles ({dt:g})")

    # The pickle for step n is written after the signal grid has been integrated
    # through step n, so the grid it holds is at time (n + 1) * dt
    res["dt"]   = dt
    res["time"] = (res["step"] + 1) * dt
    print(f"   inferred dt = {dt:g}")
    return res


# --- Plotting -------------------------------------------------------------------
def plot_total_antibiotic(all_results, labels, ax=None):
    """Plot 1: total antibiotic mass in the grid vs. simulated time."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    for res, label in zip(all_results, labels):
        ax.plot(res["time"], res["total"] / res["total"][0], marker="o", ms=3, lw=1.2, label=label)

    ax.set_yscale("log")
    ax.set_xlabel("Simulated time")
    ax.set_ylabel(r"Total antibiotic mass in grid (relative to first pickle $M(t)/M_0$)")
    ax.set_title("Total antibiotic in the grid")
    ax.legend(fontsize=8)
    return ax


def plot_antibiotic_at_cell(all_results, labels, ax=None):
    """
    Plot 2: antibiotic seen by the cell vs. simulated time.
    Solid = value in the cell's voxel, dashed = interpolated cell.signals[0].
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    colours = plt.get_cmap("tab10")(np.arange(len(all_results)) % 10)
    for res, label, col in zip(all_results, labels, colours):
        ax.plot(res["time"], res["A_voxel"], color=col, marker="o", ms=3, lw=1.2,
                label=f"{label} (voxel)")
        if not np.all(np.isnan(res["A_interp"])):
            ax.plot(res["time"], res["A_interp"], color=col, ls="--", lw=1.2,
                    label=f"{label} (interpolated, cell.signals)")

    ax.set_xlabel("Simulated time")
    ax.set_ylabel("Antibiotic concentration at cell")
    ax.set_title("Antibiotic as seen by the cell")
    ax.legend(fontsize=8)
    return ax


def main():
    parser = argparse.ArgumentParser(
        description="Analyze antibiotic conentration in CellModeller simulations."
    )

    parser.add_argument(
        "--runs", nargs="+", required=True,
        help="One or more run folders (output of CellModeller)"
    )
    parser.add_argument(
        "--labels", nargs="+", default=None,
        help="Labels for each run (default: 'dt=<value>' read from the folder name, "
             "or the folder name if it has no dt)"
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, default=None,
        help="Which simulation steps to load (default: all)"
    )
    parser.add_argument(
        "--outdir", default="figures",
        help="Directory to save figures (default: ./figures)"
    )

    args = parser.parse_args()

    # Default labels are read from the run folder names (dt_<value>-...), --labels overrides them
    if args.labels:
        if len(args.labels) != len(args.runs):
            parser.error(f"got {len(args.labels)} labels for {len(args.runs)} runs")
        labels = args.labels
    else:
        labels = [default_label(folder) for folder in args.runs]
    os.makedirs(args.outdir, exist_ok=True)

    # --- Load all runs ----------------------------------------------
    all_results = []
    for folder, label in zip(args.runs, labels):
        all_results.append(analyse_run(folder, steps_to_load=args.steps, label=label))

    # --- Figure 1: Total antibiotic vs. time -------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_total_antibiotic(all_results, labels, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig1_total_antibiotic.png"), dpi=150)
    print("Saved fig1_total_antibiotic.png")

    # --- Figure 2: Antibiotic at the cell vs. time -------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_antibiotic_at_cell(all_results, labels, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig2_antibiotic_at_cell.png"), dpi=150)
    print("Saved fig2_antibiotic_at_cell.png")

    # --- Summary -----------------------------------------------------
    print("\n-- Summary (first -> last pickle) --")
    print(f"  {'Run':<20}  {'Total (rel. change)':>20}  {'A at cell':>20}")
    for res, label in zip(all_results, labels):
        rel = (res["total"][-1] - res["total"][0]) / res["total"][0]
        print(f"  {label:<20}  {rel:>20.3e}  "
              f"{res['A_voxel'][0]:>9.4f} -> {res['A_voxel'][-1]:<9.4f}")

    plt.show()


if __name__ == "__main__":
    main()
