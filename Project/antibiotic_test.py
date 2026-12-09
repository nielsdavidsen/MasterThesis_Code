import random
from CellModeller.Regulation.ModuleRegulator import ModuleRegulator
from CellModeller.Biophysics.BacterialModels.CLBacterium import CLBacterium
import numpy
import math
import os
import json

from CellModeller.Signalling.GridDiffusion import GridDiffusion #add
from CellModeller.Integration.CLCrankNicIntegrator import CLCrankNicIntegrator #add


gs = 32                                                         # voxel edge (um) of the diffusion grid
N_LAYERS = 1                                                    # number of voxel layers in z, slab height gs*N_LAYERS = 128 um
max_cells = int(os.environ.get("MAX_CELLS", 500))               # default: 100

N_CELLS = int(os.environ.get("N_CELLS", 1))
CELL_LENGTH = 2.0
CELL_RADIUS = 0.5

AREA_PER_CELL = 2.9
GRID_BUFFER = 40
SEED = os.environ.get("SEED")

n_signals = 1
n_species = 1

lambda_r = 0                                                    # Set to zero to disable growth in this model
ANTIBIOTIC = float(os.environ.get("ANTIBIOTIC", 5.0))
Diff_A = float(os.environ.get("ANTIBIOTIC_DIFF", 720000.0))
k_deg = float(os.environ.get("ANTIBIOTIC_DEG", 7500.0))

H_MEDIUM = 5000.0
k_deg_eff = k_deg / H_MEDIUM


init_pos = (0, 0, 0)
init_dir = (1, 0, 0)
c_type = 1                                                      # resistant degrader, as cellType 1 in MA2

n_grid = 2 * int(math.ceil(max_cells * AREA_PER_CELL / (gs * gs))) + GRID_BUFFER
grid_dim = (n_grid, n_grid, N_LAYERS)
grid_size = (gs, gs, gs)
grid_origin = (-n_grid * gs / 2, -n_grid * gs / 2, )
grid_x = (grid_origin[0], grid_origin[0] + grid_size[0] * grid_dim[0])
grid_y = (grid_origin[1], grid_origin[1] + grid_size[1] * grid_dim[1])



def setup(sim):
    if SEED is not None:
        random.seed(int(SEED))

    biophys = CLBacterium(sim, jitter_z=False, gamma=50, max_cells=max_cells)
    sig = GridDiffusion(
        sim, n_signals, grid_dim, grid_size, grid_origin, 
        D=[Diff_A], initLevels=[ANTIBIOTIC]
    )


    integ = CLCrankNicIntegrator(
        sim, n_signals, n_species, max_cells, sig, boundcond='nearest'
    )


    regul = ModuleRegulator(sim, sim.moduleName)
    sim.init(biophys, regul, sig, integ)

    sim.addCell(cellType=c_type, pos=init_pos, dir=init_dir, length=CELL_LENGTH, rad=CELL_RADIUS)
    
    
    params = dict(
        N_CELLS=N_CELLS,MAX_CELLS=max_cells, SEED=SEED, GRID_DIM=grid_dim, 
        GRID_SIZE=grid_size, GRID_ORIGIN=grid_origin, 
        ANTIBIOTIC=ANTIBIOTIC, ANTIBIOTIC_DIFF=Diff_A, ANTIBIOTIC_DEG=k_deg, k_deg_eff=k_deg_eff
    )

    print("antibiotic_test parameters: " + json.dumps(params))
    if sim.saveOutput:
        with open(os.path.join(sim.outputDirPath, "params.json"), "w") as f:
            json.dump(params, f, indent=2)
    
    # Is overwritten by --pickle-steps when run through Scripts/run_sim_server.py
    sim.pickleSteps = 10



def init(cell):
    cell.targetVol = 2.5 + random.uniform(0.0, 0.5)
    GROWTH_RATE = {0: 0.0, 1: 0.0}
    cell.growthRate = GROWTH_RATE[cell.cellType]
    if cell.cellType == 1:
        cell.color = (0.1, 0.1, 0.6)
    else:
        cell.color = (0.1, 0.6, 0.1)


cl_prefix = \
    '''
    const float k_deg_eff = %rf;

    float A_in = species[0];
    float A = signals[0];

    ''' % k_deg_eff
    
def specRateCL():
    global cl_prefix

    return cl_prefix + \
    '''
    rates[0] = 0;
    '''

def sigRateCL():
    global cl_prefix

    return cl_prefix + \
    '''
    if (cellType == 1) {
        rates[0] = -k_deg_eff * A;
    }
    else {
        rates[0] = 0;
    }
    '''



def antibiotic_gr(A_in, IC_50=2.36):
    if A_in <= 4:
        return 1/ (1 + (A_in / IC_50)**3)
    elif 4 < A_in < 5:
        gs_4 = antibiotic_gr(4, IC_50)
        return gs_4 * (5 - A_in)
    else:
        return 0.0

grid_warned = False
MIN_BRIGHTNESS = 0.4


### ------------------------------------------------- ###
### Removed from this model, as cells are not growing ###
### ------------------------------------------------- ###
  
# def divide(parent, d1, d2):
#     d1.targetVol = 2.5 + random.uniform(0.0, 0.5)
#     d2.targetVol = 2.5 + random.uniform(0.0, 0.5)

def update(cells):
    global grid_warned
    IC_50 = 2.36
    for (id, cell) in cells.items():

        if cell.cellType == 1:
            cell.growthRate = lambda_r

        # Cells off the diffusion grid see no antibiotic, warn once if that happens
        if not grid_warned and not (grid_x[0] <= cell.pos[0] < grid_x[1] and grid_y[0] <= cell.pos[1] < grid_y[1]):
            print('WARNING: cell %d at (%.1f, %.1f) is outside the diffusion grid x = [%g, %g], y = [%g, %g]'
                  % (id, cell.pos[0], cell.pos[1], grid_x[0], grid_x[1], grid_y[0], grid_y[1]), flush=True)
            grid_warned = True