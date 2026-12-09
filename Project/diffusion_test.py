import os
import sys
import math
import json
import argparse

import numpy

from CellModeller.Regulation.ModuleRegulator import ModuleRegulator
from CellModeller.Biophysics.BacterialModels.CLBacterium import CLBacterium
from CellModeller.Signalling.GridDiffusion import GridDiffusion
from CellModeller.Integration.CLCrankNicIntegrator import CLCrankNicIntegrator

# Diffusion test: no cells, only a block of antibiotic in the middle of the grid.
# Used to compare the CellModeller diffusion solver (GridDiffusion + CLCrankNicIntegrator) with the
# analytical solution, see Analysis/Diffusion/diffusion_test.ipynb.
#
# The grid is set up as in the mixed_annulus models:
#   N_LAYERS=4 -> 3D slab as in Project/mixed_annulus_2.py      (grid origin z = -gs, z=0 in layer 1)
#   N_LAYERS=1 -> 2D grid as in Project/mixed_annulus_2dtest.py (grid origin z = 0)
#
# Run directly (fixed number of steps, grid snapshots saved to an .npz file):
#   python Project/diffusion_test.py --layers 4 --block-z all  --steps 2000 --save-every 10 --out out.npz
# Timing benchmark (setup and per-step time of each part, saved to a .json file):
#   python Project/diffusion_test.py --layers 4 --grid 36 --benchmark --steps 200 --out timing.json
# or headless through Scripts/run_sim_server.py with --param N_LAYERS=4 etc. (writes pickles).
# Model parameters are read from env vars, defaults below.

gs = 32                                                          # voxel edge (um), as in mixed_annulus_2.py
N_LAYERS = int(os.environ.get("N_LAYERS", 4))                    # voxel layers in z
N_GRID = int(os.environ.get("N_GRID", 36))                       # voxels in x and y (36 = mixed_annulus_2.py with default parameters)
Diff_A = float(os.environ.get("ANTIBIOTIC_DIFF", 720000.0))      # um^2/h
ANTIBIOTIC = float(os.environ.get("ANTIBIOTIC", 10.0))           # level inside the block
BLOCK = int(os.environ.get("BLOCK", 4))                          # block edge in voxels (x and y), centred on the grid
BLOCK_Z = os.environ.get("BLOCK_Z", "all")                       # 'all' = block spans all z layers, or a layer index, e.g. '1'
BOUNDCOND = os.environ.get("BOUNDCOND", "nearest")               # boundary condition passed to the integrator, as in mixed_annulus_2.py

n_signals = 1
n_species = 1
max_cells = 1000                                                   # no cells, but the integrator allocates per-cell buffers

if N_GRID % 2 != BLOCK % 2:
    raise SystemExit('diffusion_test: N_GRID and BLOCK must both be even or both odd to centre the block')

grid_dim = (N_GRID, N_GRID, N_LAYERS)
grid_size = (gs, gs, gs)
# Same origin convention as the annulus models: grid centred on (0,0) in x,y; z=0 in layer 1 (3D) or layer 0 (2D)
grid_orig = (-N_GRID//2 * gs, -N_GRID//2 * gs, -gs if N_LAYERS > 1 else 0.0)

# Block indices (half-open) in x, y and z
BLOCK_LO = (N_GRID - BLOCK) // 2
BLOCK_HI = BLOCK_LO + BLOCK
if BLOCK_Z == "all":
    BLOCK_ZLO, BLOCK_ZHI = 0, N_LAYERS
else:
    BLOCK_ZLO = int(BLOCK_Z)
    BLOCK_ZHI = BLOCK_ZLO + 1
    if not 0 <= BLOCK_ZLO < N_LAYERS:
        raise SystemExit('diffusion_test: BLOCK_Z=%s is outside the %d layers' % (BLOCK_Z, N_LAYERS))


class NoCellBacterium(CLBacterium):
    # CLBacterium fails on empty cell arrays (pyopencl cannot set zero-length slices), and with no
    # cells there is no mechanics to solve, so skip its step. The integrator still uses its buffers.
    def set_cells(self):
        if self.n_cells > 0:
            super().set_cells()

    def step(self, dt):
        return True if self.n_cells == 0 else super().step(dt)


def initial_grid():
    # Initial antibiotic grid, shape (n_signals, nx, ny, nz)
    u0 = numpy.zeros((n_signals,) + grid_dim, dtype=numpy.float32)
    u0[0, BLOCK_LO:BLOCK_HI, BLOCK_LO:BLOCK_HI, BLOCK_ZLO:BLOCK_ZHI] = ANTIBIOTIC
    return u0


def params():
    return dict(GRID_SIZE=gs, N_LAYERS=N_LAYERS, N_GRID=N_GRID, GRID_DIM=grid_dim, GRID_ORIG=grid_orig,
                ANTIBIOTIC_DIFF=Diff_A, ANTIBIOTIC=ANTIBIOTIC, BLOCK=BLOCK, BLOCK_Z=BLOCK_Z,
                BLOCK_LO=BLOCK_LO, BLOCK_HI=BLOCK_HI, BLOCK_ZLO=BLOCK_ZLO, BLOCK_ZHI=BLOCK_ZHI,
                BOUNDCOND=BOUNDCOND)


def setup(sim):
    biophys = NoCellBacterium(sim,jitter_z=False, gamma=50, max_cells=max_cells)
    # initLevels=None: the grid starts at zero and the block is written in below
    sig = GridDiffusion(sim, n_signals, grid_dim, grid_size, grid_orig, D=[Diff_A], initLevels=None)
    integ = CLCrankNicIntegrator(sim, n_signals, n_species, max_cells, sig, boundcond=BOUNDCOND)
    regul = ModuleRegulator(sim, sim.moduleName)
    sim.init(biophys, regul, sig, integ)

    # signalLevel is a view into integ.levels, write the block in place
    integ.signalLevel.reshape(sig.gridDim)[:] = initial_grid()

    print('diffusion_test parameters: ' + json.dumps(params()))
    if sim.saveOutput:
        with open(os.path.join(sim.outputDirPath, 'params.json'), 'w') as f:
            json.dump(params(), f, indent=2)
    sim.pickleSteps = 10


def init(cell):
    cell.targetVol = 2.5
    cell.growthRate = 0.0
    cell.species[:] = [0.0] * n_species
    cell.signals[:] = [0.0] * n_signals


def specRateCL():
    return '''
        rates[0] = 0;
    '''


def sigRateCL():
    return '''
        rates[0] = 0;
    '''


def update(cells):
    pass


def divide(parent, d1, d2):
    pass


# --- Fixed-step runner and timing benchmark ------------------------------------------------------

def make_simulator(args):
    # The model module is imported by the Simulator, it reads its parameters from env vars
    if args.layers is not None:
        os.environ['N_LAYERS'] = str(args.layers)
    if args.block_z is not None:
        os.environ['BLOCK_Z'] = args.block_z
    if args.grid is not None:
        os.environ['N_GRID'] = str(args.grid)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from CellModeller.Simulator import Simulator
    return Simulator('diffusion_test', args.dt, saveOutput=False,
                     clPlatformNum=args.platform, clDeviceNum=args.device)


def run(args):
    sim = make_simulator(args)
    model = sim.module
    integ = sim.integ
    gdim = sim.sig.gridDim

    times, grids = [], []

    def snapshot():
        times.append(sim.stepNum * args.dt)
        grids.append(integ.signalLevel.reshape(gdim)[0].copy())

    snapshot()
    for _ in range(args.steps):
        sim.step()
        if sim.stepNum % args.save_every == 0:
            snapshot()

    numpy.savez_compressed(
        args.out,
        t=numpy.array(times), grid=numpy.array(grids), dt=args.dt,
        greensFunc=integ.greensFunc[0], greensSumRaw=integ.greensSumRaw,
        params=json.dumps(model.params()))
    print('Saved %d snapshots (t = 0 .. %g h) to %s' % (len(times), times[-1], args.out))


def benchmark(args):
    # Wall-clock time of the setup and of each part of a step, written to a JSON file.
    # The parts are timed by wrapping the functions the Simulator/integrator call, nothing else changes.
    import time
    import CellModeller.Integration.CLCrankNicIntegrator as integ_mod

    acc = {}

    def timed(fn, name):
        def wrapper(*a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                acc[name] = acc.get(name, 0.0) + time.perf_counter() - t0
        return wrapper

    # Green's function (gmres solve of the CN operator) is computed once, in the integrator constructor
    cls = integ_mod.CLCrankNicIntegrator
    cls.computeGreensFunc = timed(cls.computeGreensFunc, 'greens')
    t0 = time.perf_counter()
    sim = make_simulator(args)
    setup = time.perf_counter() - t0
    greens = acc.pop('greens')

    integ = sim.integ
    # Per-step parts (integ.step calls them in this order, see CLCrankNicIntegrator.step)
    integ_mod.convolve = timed(integ_mod.convolve, 'convolve')                 # Green's function convolution
    integ.signalling.transportRates = timed(integ.signalling.transportRates, 'laplace')   # (I + dt/2 T) u
    integ.dydt = timed(integ.dydt, 'cell_kernels')                             # OpenCL cell <-> grid kernels
    integ.diluteSpecies = timed(integ.diluteSpecies, 'cell_kernels')
    integ.step = timed(integ.step, 'integ_total')
    sim.phys.step = timed(sim.phys.step, 'biophysics')

    parts = ['convolve', 'laplace', 'cell_kernels', 'integ_total', 'biophysics']
    per_step = {k: [] for k in parts + ['step_total']}
    for n in range(args.warmup + args.steps):
        acc.clear()
        t0 = time.perf_counter()
        sim.step()
        total = time.perf_counter() - t0
        if n >= args.warmup:
            for k in parts:
                per_step[k].append(acc.get(k, 0.0))
            per_step['step_total'].append(total)

    out = dict(params=sim.module.params(), dt=args.dt, steps=args.steps, warmup=args.warmup,
               setup_total=setup, setup_greens=greens,
               greens_shape=list(integ.greensFunc.shape[1:]), per_step=per_step)
    with open(args.out, 'w') as f:
        json.dump(out, f)
    med = {k: float(numpy.median(v)) * 1e3 for k, v in per_step.items()}
    print('grid %s, kernel %s: setup %.2f s (Green\'s %.2f s), step median %.2f ms (convolve %.2f ms)'
          % (sim.sig.gridDim[1:], out['greens_shape'], setup, greens, med['step_total'], med['convolve']))


def main():
    parser = argparse.ArgumentParser(description='Run the no-cell diffusion test (grid snapshots or timing benchmark)')
    parser.add_argument('--layers', type=int, default=None, help='N_LAYERS (default: env/4)')
    parser.add_argument('--grid', type=int, default=None, help='N_GRID, voxels in x and y (default: env/36)')
    parser.add_argument('--block-z', type=str, default=None, help="'all' or a layer index (default: env/'all')")
    parser.add_argument('--dt', type=float, default=0.0005, help='time step in h (default: 0.0005)')
    parser.add_argument('--steps', type=int, default=2000, help='number of steps (default: 2000)')
    parser.add_argument('--save-every', type=int, default=10, help='save the grid every N steps (default: 10)')
    parser.add_argument('--benchmark', action='store_true',
                        help='time the setup and each part of a step instead, --out is then a .json file')
    parser.add_argument('--warmup', type=int, default=10, help='benchmark: untimed steps first (default: 10)')
    parser.add_argument('--out', type=str, required=True, help='output .npz file (.json with --benchmark)')
    parser.add_argument('--platform', type=int, default=0)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    benchmark(args) if args.benchmark else run(args)


if __name__ == '__main__':
    main()
