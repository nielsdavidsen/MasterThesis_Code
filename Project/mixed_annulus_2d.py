import random
from CellModeller.Regulation.ModuleRegulator import ModuleRegulator
from CellModeller.Biophysics.BacterialModels.CLBacterium import CLBacterium
import numpy
import math
import os
import json

from CellModeller.Signalling.GridDiffusion import GridDiffusion #add
from CellModeller.Integration.CLCrankNicIntegrator import CLCrankNicIntegrator #add

# Annulus of randomly mixed sensitive (cellType 0) and resistant (cellType 1) cells.
# Headless: run with Scripts/run_sim_server.py, model parameters are passed as env vars, e.g.
#  --->    python Scripts/run_sim_server.py Project/mixed_annulus_2.py --param ANTIBIOTIC=5 --param S_R=10
# If none are specified, defaults are used (see below). 
# These are based on the articel "Pushing for survival: Spatial intermixing and indirect resistance enbale collective growth".
# The initial state is saved in the output folder as params.json.

gs = 32                                                         # voxel edge (um) of the diffusion grid
N_LAYERS = 1                                                    # number of voxel layers in z, slab height gs*N_LAYERS = 128 um
max_cells = int(os.environ.get("MAX_CELLS", 5 * int(1e6)))     # default: 100,000

n_signals = 1
n_species = 1

lambda_s = 1.93                                                     # sensitive cell max growth rate h^-1
lambda_r = 1.93                                                     # resistant cell max growth rate h^-1
ANTIBIOTIC = float(os.environ.get("ANTIBIOTIC", 3.0))              # initial antibiotic per grid cell
Diff_A = float(os.environ.get("ANTIBIOTIC_DIFF", 720000.0))         # default: 720000.0 (um^2)/h
k_deg = float(os.environ.get("ANTIBIOTIC_DEG", 7500.0))             # default: 7500.0 (um^3)/h, reported clearance per cell

# The reported clearance was measured for a cell of area CELL_AREA under a medium column of height H_MEDIUM,
# which it depletes at the rate k_deg_eff. In the model each resistant cell depletes a column of the same area
# through our slab (volume CELL_AREA*SLAB_HEIGHT) at that rate, giving the same depletion per area as in the experiment

CELL_AREA = 1.0                                                     # area of a cell in the experiment (um^2)
H_MEDIUM = 5000.0                                                   # medium height in the experiment (um)
SLAB_HEIGHT = gs * N_LAYERS                                         # height of the diffusion grid (um)
k_deg_eff = k_deg / H_MEDIUM                                        # effective clearance per cell in the model (um^3/h), scaled to the slab height


# Initial colony
S_R = float(os.environ.get("S_R", 1000.0))           # ratio of sensitive to resistant cells S/R, > 0
R_OUTER = float(os.environ.get("R_OUTER", 400.0))  # outer radius of the annulus
R_INNER = float(os.environ.get("R_INNER", 100.0))  # inner radius of the annulus (0 gives a disk)
SEED = os.environ.get("SEED")                      # optional random seed for reproducible layouts

# The initial cell number is given either directly (N_CELLS) or as an inoculation density (OD, measured as OD600).
# For OD, the culture is assumed to be inoculated as a droplet of volume V_DROP. The coffee-ring effect carries
# all its cells to the rim, so the annulus is the droplet's deposit and holds every cell of the droplet:
#     N_CELLS = OD * CELLS_PER_OD * V_DROP
#     sigma   = N_CELLS / (pi * (R_OUTER^2 - R_INNER^2))       (cells/um^2)
OD = float(os.environ.get("OD", 0.1))                            # inoculation OD600, overrides the N_CELLS default if set
CELLS_PER_OD = float(os.environ.get("CELLS_PER_OD", 5e8))       # cells/mL per OD unit (E. coli, ~8e8)
V_DROP = float(os.environ.get("V_DROP", 0.5))                   # inoculation droplet volume (uL)

ANNULUS_AREA = math.pi * (R_OUTER**2 - R_INNER**2)              # um^2
if OD is not None:
    if "N_CELLS" in os.environ:
        raise SystemExit('mixed_annulus: give either N_CELLS or OD, not both')
    OD = float(OD)
    if OD <= 0.0 or V_DROP <= 0.0 or CELLS_PER_OD <= 0.0:
        raise SystemExit('mixed_annulus: OD, CELLS_PER_OD and V_DROP must be positive')
    # cells/mL * mL (1 uL = 1e-3 mL) / um^2
    SIGMA_OD = OD * CELLS_PER_OD * (V_DROP * 1e-3) / (ANNULUS_AREA)
    N_CELLS = int(round(SIGMA_OD * ANNULUS_AREA))
else:
    SIGMA_OD = None
    N_CELLS = int(os.environ.get("N_CELLS", 10000))  # total number of initial cells

# Initial cell geometry. The length is below the smallest targetVol (2.5), so the placed cells
# don't all divide in the first step (sim.addCell defaults to length 3.5)
CELL_LENGTH = 2.0
CELL_RADIUS = 0.5

# Diffusion grid sizing: a square of half-width GRID_FACTOR * R_OUTER centred on the annulus, so the
# grid boundary sits far from the colony and the choice of boundary condition barely affects it.
# For the BC to be truly irrelevant the half-width should also exceed the diffusion length
# sqrt(D*t) over the simulated time (~1900 um after 5 h at D = 720000 um^2/h).
GRID_FACTOR = float(os.environ.get("GRID_FACTOR", 5.0))  # grid half-width / R_OUTER
# The contact-search grid of the physics only has to hold the colony, sized on the largest
# possible colony at max_cells
AREA_PER_CELL = 3.0   # um^2 per cell in a dense colony (measured ~2.5-2.9 in test runs)
GRID_BUFFER = 40.0    # um of free contact grid around the largest possible colony

# Constraints on the initial state
MAX_DENSITY = 0.22    # cells per um^2 (~22% area coverage), random placement jams well above this
MIN_SEP = 0.1         # extra clearance between cells when placing them
MAX_TRIES_PER_CELL = 1000


def random_dir():
            theta = random.uniform(0.0, 2*math.pi)
            return (math.cos(theta), math.sin(theta), 0)


def fail(msg):
    raise SystemExit('mixed_annulus: ' + msg)


def seg_dist(p1, q1, p2, q2):
    # Shortest distance between the 2D line segments p1-q1 and p2-q2 (cell axes)
    d1 = (q1[0]-p1[0], q1[1]-p1[1])
    d2 = (q2[0]-p2[0], q2[1]-p2[1])
    r = (p1[0]-p2[0], p1[1]-p2[1])
    a = d1[0]*d1[0] + d1[1]*d1[1]
    e = d2[0]*d2[0] + d2[1]*d2[1]
    f = d2[0]*r[0] + d2[1]*r[1]
    c = d1[0]*r[0] + d1[1]*r[1]
    b = d1[0]*d2[0] + d1[1]*d2[1]
    denom = a*e - b*b
    s = min(max((b*f - c*e) / denom, 0.0), 1.0) if denom > 1e-12 else 0.0
    t = (b*s + f) / e
    if t < 0.0:
        t = 0.0
        s = min(max(-c / a, 0.0), 1.0)
    elif t > 1.0:
        t = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
    dx = (p1[0] + d1[0]*s) - (p2[0] + d2[0]*t)
    dy = (p1[1] + d1[1]*s) - (p2[1] + d2[1]*t)
    return math.sqrt(dx*dx + dy*dy)


def origin_dist(ends):
    # Shortest distance from the origin to the segment between ends[0] and ends[1]
    (x0, y0), (x1, y1) = ends
    dx, dy = x1 - x0, y1 - y0
    t = min(max(-(x0*dx + y0*dy) / (dx*dx + dy*dy), 0.0), 1.0)
    return math.hypot(x0 + t*dx, y0 + t*dy)


def cell_ends(pos, dir, length=CELL_LENGTH):
    h = 0.5 * length
    return ((pos[0] - dir[0]*h, pos[1] - dir[1]*h), (pos[0] + dir[0]*h, pos[1] + dir[1]*h))


class CellBins:
    # Spatial hash of cell axes, so each overlap test only looks at nearby cells
    def __init__(self, bin_size):
        self.bin_size = bin_size
        self.bins = {}

    def key(self, pos):
        return (int(math.floor(pos[0] / self.bin_size)), int(math.floor(pos[1] / self.bin_size)))

    def add(self, pos, ends):
        self.bins.setdefault(self.key(pos), []).append(ends)

    def min_dist(self, pos, ends):
        kx, ky = self.key(pos)
        dmin = float('inf')
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for other in self.bins.get((kx+i, ky+j), ()):
                    dmin = min(dmin, seg_dist(ends[0], ends[1], other[0], other[1]))
        return dmin


def place_cells(n, sample_pos, fits):
    # Random sequential placement: draw a position and orientation, keep the cell if it lies
    # inside the region and does not overlap any cell already placed
    bins = CellBins(CELL_LENGTH + 2*CELL_RADIUS + MIN_SEP)
    placed = []
    tries = 0
    while len(placed) < n:
        tries += 1
        if tries > MAX_TRIES_PER_CELL * n:
            fail('could only place %d of %d cells without overlaps - lower N_CELLS or enlarge the annulus'
                 % (len(placed), n))
        pos = sample_pos()
        dir = random_dir()
        ends = cell_ends(pos, dir)
        if not fits(ends):
            continue
        if bins.min_dist(pos, ends) < 2*CELL_RADIUS + MIN_SEP:
            continue
        bins.add(pos, ends)
        placed.append((pos, dir))
    return placed


def check_no_overlaps(sim):
    # Independent check on the cells as stored in the simulator: exit if any two cells overlap
    bins = CellBins(CELL_LENGTH + 2*CELL_RADIUS)
    for cs in sim.cellStates.values():
        ends = (tuple(cs.ends[0][:2]), tuple(cs.ends[1][:2]))
        d = bins.min_dist(cs.pos, ends)
        if d < 2*cs.radius:
            fail('initial state has overlapping cells (cell %d at (%.2f, %.2f), axis distance %.3f)'
                 % (cs.id, cs.pos[0], cs.pos[1], d))
        bins.add(cs.pos, ends)


def check_params():
    src = ' (from OD = %g)' % OD if OD is not None else ''
    if N_CELLS < 1:
        fail('N_CELLS%s must be at least 1, got %d - raise OD/N_CELLS or enlarge the annulus' % (src, N_CELLS))
    if N_CELLS >= max_cells:
        fail('N_CELLS%s (%d) must be below MAX_CELLS (%d)' % (src, N_CELLS, max_cells))
    if S_R <= 0.0:
        fail('S_R must be positive, got %g' % S_R)
    if R_INNER < 0.0:
        fail('R_INNER must be non-negative')
    if R_OUTER - R_INNER < CELL_LENGTH + 2*CELL_RADIUS:
        fail('annulus width R_OUTER - R_INNER must be at least one cell length (%.1f)'
             % (CELL_LENGTH + 2*CELL_RADIUS))
    density = N_CELLS / ANNULUS_AREA
    if density > MAX_DENSITY:
        fail('initial density %.4f cells/um^2%s exceeds MAX_DENSITY %.4f - lower N_CELLS/OD or enlarge the annulus'
             % (density, src, MAX_DENSITY))
    # S/R = (N_CELLS - n_res) / n_res, rounded to whole cells
    n_res = int(round(N_CELLS / (1.0 + S_R)))
    if n_res < 1 or n_res == N_CELLS:
        fail('S_R = %g with N_CELLS = %d gives %d resistant cells - raise N_CELLS or change S_R'
             % (S_R, N_CELLS, n_res))
    return density, n_res

# Validate on import, i.e. before the Simulator creates an output folder for this run
DENSITY, N_RES = check_params()

#Specify parameter for solving diffusion dynamics #Add
# Square diffusion grid centred on the annulus, half-width GRID_FACTOR * R_OUTER
if GRID_FACTOR < 1.0:
    fail('GRID_FACTOR must be at least 1 (grid must cover the annulus), got %g' % GRID_FACTOR)
GRID_HALF_WIDTH = GRID_FACTOR * R_OUTER
n_grid = 2 * int(math.ceil(GRID_HALF_WIDTH / gs))
# Largest colony (for the contact grid): all max_cells packed outside the hole,
# i.e. a disk of area pi*R_OUTER^2 + max_cells*AREA_PER_CELL
R_COLONY_MAX = math.sqrt(R_OUTER**2 + max_cells * AREA_PER_CELL / math.pi)
if R_COLONY_MAX + GRID_BUFFER > n_grid // 2 * gs:
    print('mixed_annulus: WARNING the colony may reach %.0f um, beyond the diffusion grid half-width %.0f um'
          ' - cells off the grid see no antibiotic, raise GRID_FACTOR' % (R_COLONY_MAX, n_grid // 2 * gs))
grid_dim = (n_grid, n_grid, N_LAYERS) # dimension of diffusion space, unit = number of grid
grid_size = (gs, gs, gs) # grid size
grid_orig = (-n_grid//2 * gs, -n_grid//2 * gs, 0.0) # where to place the diffusion space onto simulation space, cells (z=0) in layer 1
grid_x = (grid_orig[0], grid_orig[0] + grid_dim[0]*gs)
grid_y = (grid_orig[1], grid_orig[1] + grid_dim[1]*gs)


def setup(sim):
    if SEED is not None:
        random.seed(int(SEED))

    # Set biophysics, signalling, and regulation models
    # The contact-search grid (5 um squares by default) must cover the whole colony;
    # the default max_sqs=192**2 only covers ~960 um, too small for this annulus.
    phys_spacing = 5.0
    n_phys = int(math.ceil(2 * (R_COLONY_MAX + GRID_BUFFER) / phys_spacing)) + 4
    biophys = CLBacterium(sim, jitter_z=False, gamma = 50, max_cells=max_cells,
                          grid_spacing=phys_spacing, max_sqs=n_phys**2)
    sig = GridDiffusion(
        sim, n_signals, grid_dim, grid_size, grid_orig,
        D=[Diff_A], initLevels=[ANTIBIOTIC]
    )

    integ = CLCrankNicIntegrator(
        sim, n_signals, n_species, max_cells, sig, boundcond='nearest'
    )

    # use this file for reg too
    regul = ModuleRegulator(sim, sim.moduleName)
    # Only biophys and regulation
    sim.init(biophys, regul, sig, integ)

    # Cell centres uniform over the annulus area
    def sample_pos():
        r = math.sqrt(random.uniform(R_INNER**2, R_OUTER**2))
        theta = random.uniform(0.0, 2*math.pi)
        return (r*math.cos(theta), r*math.sin(theta))

    # The whole cell (axis +- radius) must lie inside the annulus
    def fits(ends):
        r_max = max(math.hypot(*ends[0]), math.hypot(*ends[1]))
        return r_max <= R_OUTER - CELL_RADIUS and origin_dist(ends) >= R_INNER + CELL_RADIUS

    cells = place_cells(N_CELLS, sample_pos, fits)

    # Exactly N_RES resistant cells, spread at random over the placed cells
    types = [1]*N_RES + [0]*(N_CELLS - N_RES)
    random.shuffle(types)

    for (pos, dir), cellType in zip(cells, types):
        sim.addCell(
            cellType=cellType,
            pos=(pos[0], pos[1], 0),
            dir=dir,
            length=CELL_LENGTH,
            rad=CELL_RADIUS
        )

    check_no_overlaps(sim)

    # The parameters come from env vars and are not in the saved model source, so record them
    params = dict(OD=OD, CELLS_PER_OD=CELLS_PER_OD, V_DROP=V_DROP, SIGMA_OD=SIGMA_OD,
                  N_CELLS=N_CELLS, N_SENSITIVE=N_CELLS - N_RES, N_RESISTANT=N_RES, S_R=S_R,
                  R_OUTER=R_OUTER, R_INNER=R_INNER, DENSITY=DENSITY, ANTIBIOTIC=ANTIBIOTIC,
                  ANTIBIOTIC_DIFF=Diff_A, ANTIBIOTIC_DEG=k_deg, ANTIBIOTIC_DEG_EFF=k_deg_eff,
                  CELL_AREA=CELL_AREA, H_MEDIUM=H_MEDIUM, SLAB_HEIGHT=SLAB_HEIGHT, MAX_CELLS=max_cells, SEED=SEED,
                  GRID_DIM=grid_dim, GRID_ORIG=grid_orig, GRID_SIZE=gs, GRID_FACTOR=GRID_FACTOR, R_COLONY_MAX=R_COLONY_MAX)
    print('mixed_annulus parameters: ' + json.dumps(params))
    if sim.saveOutput:
        with open(os.path.join(sim.outputDirPath, 'params.json'), 'w') as f:
            json.dump(params, f, indent=2)

    # No renderers: this version runs headless on the GPU server (see Scripts/run_sim_server.py)

    # Overridden by --pickle-steps when run through Scripts/run_sim_server.py
    sim.pickleSteps = 2

def init(cell):
    # Specify mean and distribution of initial cell size
    cell.targetVol = 2.5 + random.uniform(0.0,0.5)
    # Specify growth rate of cells
    GROWTH_RATES = {0: 0.1, 1: 1.0}
    cell.growthRate = GROWTH_RATES[cell.cellType]
    # Specify initial concentration of chemical species
    cell.species[:] = [0.0]*n_species
    # Specify initial concentration of signaling molecules
    cell.signals[:] = [0.0]*n_signals

cl_prefix = \
    '''
        const float k_deg_eff = %rf;

        float A_in = species[0];
        float A = signals[0];
        ''' % k_deg_eff


def specRateCL():
    global cl_prefix
    # Remove diffusion in and out of cells

    return cl_prefix + '''

        rates[0] = 0;
    '''

def sigRateCL():
    global cl_prefix
    return cl_prefix + '''

        if (cellType == 1) {
                rates[0] = -k_deg_eff * A;
        }
         
        else { 
                rates[0] = 0;
        }
    '''


MIN_BRIGHTNESS = 0.4

def antibiotic_gr(A_in, IC_50=2.36):
     if A_in <= 4:
          return  1 / ( 1+ (A_in / IC_50)**3)
     elif 4 < A_in < 5:
          gs_4 = antibiotic_gr(4, IC_50)
          return gs_4 * (5-A_in)
     else:
          return 0.0


grid_warned = False

def update(cells):
    #Iterate through each cell and flag cells that reach target size for division
    global grid_warned


    # Antibiotic half-inhibition constant, so if A=IC_50, growth rate = 0.5*v_max
    IC_50 = 2.36

    for (id, cell) in cells.items():

        #Intracellular concentrations
        A_in = cell.signals[0]


        if cell.cellType==0:
            antibiotic_factor = antibiotic_gr(A_in, IC_50=IC_50)
            cell.growthRate = (
                 lambda_s
                 * antibiotic_factor
            )
            cell.color = [0.1, 0.6, 0.1]

        else:
            cell.growthRate = lambda_r
            cell.color = [0.1, 0.1, 0.6]

        if cell.volume > cell.targetVol:
            cell.divideFlag = True

        # Cells off the diffusion grid see no antibiotic, warn once if that happens
        if not grid_warned and not (grid_x[0] <= cell.pos[0] < grid_x[1] and grid_y[0] <= cell.pos[1] < grid_y[1]):
            print('WARNING: cell %d at (%.1f, %.1f) is outside the diffusion grid x = [%g, %g], y = [%g, %g]'
                  % (id, cell.pos[0], cell.pos[1], grid_x[0], grid_x[1], grid_y[0], grid_y[1]), flush=True)
            grid_warned = True

def divide(parent, d1, d2):
    # Specify target cell size that triggers cell division
    d1.targetVol = 2.5 + random.uniform(0.0,0.5)
    d2.targetVol = 2.5 + random.uniform(0.0,0.5)
