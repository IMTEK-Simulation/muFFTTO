import time
import os
import sys
import argparse

import numpy as np
from mpi4py import MPI
from NuMPI.IO import save_npy

# Add the project root to sys.path relatively
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from muGrid import Solvers
from muFFTTO import domain
from muFFTTO import solvers
from muFFTTO import microstructure_library
from muFFTTO import visualization_utils
from muFFTTO import direct_solvers, solvers_nonlinear, sparse_assembly

# Numerical settings ============================
NX = 32                    # Arbitrary number of pixels (default of -n; NY follows from the cell)
N_inc = 20                  # number of load steps (nominal; a failed trust-region solve halves the step)
NEWTON_TOL = 5e-7           # only for the small-strain probe of NU_LAT / E_eff below (|r| / |r0| of its Newton solve)
E_LOAD = 1                  # scales the total macro load below (finite strain: response is NOT linear in E_LOAD)
SAVE_PER_IT = False         # save the .npy fields of every load step (False on the laptop: OpenMPI crashes on the long OneDrive path)
plot_load_cases = True     # plot the deformed cell after every load step
plot_fig4 = True           # plot nominal stress vs nominal strain at the end (comparison with paper Fig. 4)
MATERIAL = 'paper'     # 'paper' = Li & Rudykh (2019): contrast 1000, Lambda/mu 1000
                            # 'simplified' = contrast 10, Lambda/mu 100 (Martin's report: -3.5 % before buckling,
                            #               <= 1 % after, at 128 px; much cheaper CG). NOT the paper's material!
INTEGRATION = 'full'        # 'sri'  = selective reduced integration (Martin --sri): mu part at the 4 Gauss points,
                            #          lambda part once per pixel (J0 = det of the pixel-mean F) -> no volumetric locking
                            # 'full' = the same code with J0 -> J at every Gauss point = standard NeoHookean (bilinear
                            #          LOCKS for Lambda/mu = 1000) (Always use
SRI_TANGENT = 'exact'       # 'exact' = consistent tangent (Martin, lines 258-263); indefinite under compression, which
                            #           the trust region handles (Steihaug CG stops at negative curvature)
                            # 'spd'   = without the initial-stress part of the lam term (same solution, other path)
VOID        = 'tmc'       # 'hole' = true hole: mu = lam = 0 and F = I inside (as Martin and the paper)
                            # 'soft' = stand-in mu = 1e-3 mu_m, lam = 0 (SOLVER = 'direct' needs stiffness everywhere:
                            #          with 'hole' it switches to 'soft' automatically)
                            # 'tmc'  = third-medium contact: the voids are a soft compressible neo-Hookean (TM_* below)
                            #          with the HuHu-LuLu regularization inside the voids (Frederiksen et al. 2025,
                            #          Martin --third_medium): void faces can come into contact. Command line: --void tmc
TM_MU         = 1e-6        # 'tmc': shear modulus of the third medium / mu_m (Frederiksen: gamma_0 = 1e-7 ... 1e-6)
TM_LAM_OVER_MU = 1.5        # 'tmc': lambda / mu of the third medium (1.5: nu = 0.3, Martin --tm_lam_over_mu)
REG_ALPHA     = 2e-8        # 'tmc': regularization k_r = alpha L^2 mu_m (Frederiksen Table 3: alpha = 1e-6)
REG_MODULUS   = 'K'        # 'tmc': modulus in k_r = alpha L^2 (...): 'mu' = mu_m (as before); 'K' = 3D bulk modulus of
                            #   the matrix lam + 2 mu / 3 (Frederiksen Eq. 3: k_r = alpha L^2 K, ~1000 x stronger)\nabla\nabla\nabla\nabla\nabla\nabla\nabla\nabla
LATERAL     = 'exact'       # 'exact'  = F_ll is an unknown of the energy minimization -> <P_ll> = 0 (as Martin)
                            # 'simple' = F_ll = 1 + NU_LAT eps prescribed (lateral stress up to ~1.6 % of axial)
# Trust-region Newton: which solver for the subproblems ===============================================================
SOLVER        = 'direct'        # 'direct' = sparse direct solver, each subproblem solved exactly (Martin, commit c41abc7):
                            #            few iterations, prints the negative eigenvalues (buckling); serial CPU only
                            # 'cg'     = Newton-CG with the Green preconditioner (NuMPI branch feat/tr_precond):
                            #            MPI and GPU (--device gpu), for large grids. Command line: --solver cg
GTOL          = 1e-3        # Martin --gtol: stop when max|gradient| < GTOL mu_m h d_eps (nodal force of one load step)
TR_DELTA0     = 0.05        # Martin --delta0: initial trust-region radius ('cg': M-norm; 'direct': norm scaled by
                            #   the Hessian diagonal)
TR_DELTA_MAX  = 0.5         # Martin --delta_max
TR_MAXITER    = 300         # Martin --tr_maxiter: trust-region iterations per load step (then: halve the step)
TR_INNER_TOL  = 1e-6        # 'cg' only. Martin --inner_tol: Steihaug CG relative energy-error tolerance
TR_INNER_TAU  = 0.25        # 'cg' only. Martin --inner_tau: adaptive delay of the energy-error estimate (min. delay 10)
DIRECT_SOLVER = 'auto'      # 'direct' only: 'auto' (MUMPS if installed, else SciPy), 'scipy', 'mumps', 'cudss' (GPU
                            #   factorisation; the fields stay on the CPU)
PREDICTOR     = 'default'   # start point of a load step. 'affine' = last u + the new macro F (the same increment
                            #   everywhere, as before); 'solid' = the increment goes into the solid phases and the voids
                            #   keep their F (cell average still = macro F): nearly closed voids are not inverted at the
                            #   start of a step, so no step halving at large compression (Martin); 'auto' = 'affine', and
                            #   'solid' only where the affine start point inverts an element (CG: 'solid' in every step
                            #   costs 3-10 x more CG iterations before contact); 'default' = 'solid' for 'direct', 'auto'
                            #   for 'cg'
PRED_EPS      = 1e-6        # 'solid' predictor: weight of the solids (x mu / mu_m) against 1 in the voids
PRED_TOL      = 1e-4        # 'solid' predictor with 'cg': relative CG tolerance of its solve (only a start point)
PRED_MAXITER  = 5000        # 'solid' predictor with 'cg': CG iterations at most (then the last iterate is used)
MIN_STEP_DIV  = 64          # the run stops when a halved load step falls below (1 / N_inc) / MIN_STEP_DIV
GRID          = 'pixel'     # 'pixel' = regular pixel grid (as before) | 'adapted' = interface-fitted grid (Martin,
                            #   _ml_adapted_grid.py): the nodes are moved so that element edges follow the circles (no
                            #   stair-step corners, exact ligament widths). 'adapted': n x n elements per primitive cell
                            #   (so Ny = 2n for the 1 x 2 cells, not 1.73 n), only with SOLVER = 'direct'. Command line: --grid
ADAPT_MIN_CORNER_J = 0.02   # 'adapted' + Gauss-Lobatto only: smallest det F_g / h^2 at the element corners (Lobatto
                            #   points are the corners; Gauss Q2 / Q1 keep Martin's grid exactly). Command line:
                            #   --adapt_min_corner_j
CELLS         = (1, 1)      # (1, 1) = primitive cell; (1, 2) = 1 x 2 supercell
IMPERFECTION  = 1e-3        # Martin --imperfection, in pixel sizes (e.g. 1e-3); 0 = perfect cell
GEOMETRY      = 'hertz'     # 'composite' = Li & Rudykh (2019) Composite A (Fig. 4, as before)
                            # 'hertz'     = Hertz contact test of the TMC (Martin, hertz_contact_2D_TMC_ml.py): periodic
                            #   L x L cell, substrate | third medium | indenter, mean compression in y (lateral side free),
                            #   pressure on the substrate compared with the analytical Hertz solution
                            #   (hertz_contact_2D_analytical_ml.py, next to this script). Uses the same material, SRI,
                            #   HuHu-LuLu regularization, trust region and predictor as the composite. Sets VOID 'tmc',
                            #   LATERAL 'exact', direction Y, cells 1 x 1, imperfection 0. --grid adapted = Martin's mapped
                            #   grid (element rows follow the indenter surface), --grid pixel = staircase surface.
                            #   -inc = load steps in the contact range (Martin: 40). Command line: --geometry hertz
# Hertz test (GEOMETRY = 'hertz' only): lengths in units of the cell L, moduli in units of mu of the substrate =========
HZ_SHAPE       = 'arc'     # 'arc' = one circular arc over the whole cell width (R > L/2) | 'ball' = circle near the
                           #   tip, then a smooth blend to a flat surface (R <= L/2)
HZ_R           = None      # indenter radius / L (None: 1 for 'arc', 0.25 for 'ball')
HZ_GAP         = 1 / 16    # initial gap at the tip / L (rounded to whole element rows, >= 1 row)
HZ_NU          = 0.3       # Poisson ratio of substrate and indenter (0.4995 = Lambda/mu 1000 of the composite)
HZ_INDENTER_MU = 1.0       # indenter shear modulus / substrate (1 = soft on soft, as the void faces of the composite;
                           #   1000 = Martin's default, nearly rigid indenter)
HZ_A_MAX       = 1 / 16    # stop when the Hertz half-width a(P) > HZ_A_MAX L
# Device (as Martin --device) =========================================================================================
DEVICE        = 'cpu'       # 'cpu' = numpy (as before) | 'gpu' = CuPy, needs muGrid built with CUDA, CuPy and a muFFTTO
                            #   whose Discretization has the device option; only with SOLVER = 'cg'. Command line:
                            #   --device gpu
# Load case: Li & Rudykh (2019) Fig. 4 = uniaxial COMPRESSION, lateral side free =============
LOAD_MODE = 'fig4'                              # 'fig4' = uniaxial compression below, 'manual' = your own load_pattern
LOAD_DIRECTION = 'Y'                            # 'X' = Fig. 4(a), 'Y' = Fig. 4(b)
EPS_MAX = {'X': 0.35, 'Y': 0.05}              # final nominal strain = critical strains eps_cr (paper Sec. 3; Martin's
                                                # docstring) = Martin's --eps_max (also sets gtol via d_eps)
Y_MAX_MPA = {'X': 0.015, 'Y': 0.020}            # y-axis top of the Fig. 4 plot [MPa] (same in the small-strain script)
# Small-strain probe: nu = small-strain Poisson ratio of the cell (used by LATERAL = 'simple') and E_eff (printed).
# NU_MODE = 'auto': computed in this script at F = I (2 linear solves) for exactly this NX, element, MATERIAL and
# INTEGRATION. 'table': the values below (small-strain script: bilinear, full integration only)
NU_MODE = 'auto'
NU_LAT_TABLE = {('paper',      64):  {'X': 0.2575, 'Y': 0.2797},
                ('paper',      128): {'X': 0.2990, 'Y': 0.3479},
                ('simplified', 64):  {'X': 0.3269, 'Y': 0.3933},
                ('simplified', 128): {'X': 0.3383, 'Y': 0.4217}}
PAPER_SLOPE_MPA = {'X': {'Exp.': 0.31, 'Sim. periodic': 0.32},   # initial slopes of Fig. 4 (least-squares fit through 0
                   'Y': {'Exp.': 0.48, 'Sim. periodic': 0.46}}   # for eps <= 0.6 eps_cr of the digitised curves), +-5-10 %
# Paper curves in the Fig. 4 plot (full range 0 - 0.2, also after the critical point) =====================
EPS_CR       = {'X': 0.016, 'Y': 0.026}         # critical strains of the infinite periodic composite (paper Sec. 3)
PAPER_CURVES = ('experiment', 'periodic')       # digitised curves to plot: 'experiment', 'periodic', 'finite size'
PAPER_CSV    = 'paper_fig4_compositeA_digitised.csv'   # in exp_data/ next to this script (digitised from the PDF)
PLOT_PAPER_SLOPES = False                       # also plot the initial-slope lines of PAPER_SLOPE_MPA
RUN_TAG      = ''                               # extra text appended to the output folder names ('' = none)
# ====================================================================================================================================================
problem_type        = 'elasticity'
discretization_type = 'finite_element'
element_type        = 'biquadratic_rectangle'  # 'biquadratic_rectangle' = Q2 (9 nodes, 3x3 Gauss) | 'bilinear_rectangle' = Q1
                    # (4 nodes, 2x2 Gauss; use with INTEGRATION = 'sri', Q1 locks for Lambda/mu = 1000) |
                    # 'biquadratic_rectangle_lobatto' = Q2 with 3x3 Gauss-Lobatto (Frederiksen; muFFTTO >= 15936cf).
                    # Command line: --element
formulation         = 'finite_strain'
preconditioner_type = 'Green'
# ============================================================================
# argument parsing: every setting above can be changed on the command line; the default of each option is the value
# at the top of this script. "python TR_SRI_....py --help" lists all options with their defaults.
# ============================================================================
def cells_type(s):
    """'1x2' -> (1, 2)"""
    try:
        cells = tuple(int(c) for c in s.lower().split('x'))
        if len(cells) != 2 or min(cells) < 1:
            raise ValueError
        return cells
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected e.g. 1x1 or 1x2, got '{s}'")


parser = argparse.ArgumentParser(
    prog='TR_SRI_2D_homogenization_finite_strain_elasticity_NeoHookean.py',
    description='Finite strain NeoHookean homogenization in 2D (Li & Rudykh 2019, Composite A, Fig. 4)',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)
parser.add_argument('-n',   '--nb_pixel',       default=str(NX),    help='pixels in x per cell (NY follows from the cell)')
parser.add_argument('-inc', '--nb_increments',  default=str(N_inc), help='number of load steps (nominal)')
parser.add_argument(
    '--save_per_it',
    action='store_const', const=False, default=SAVE_PER_IT,
    help='saves the fields of every converged load step if SAVE_PER_IT = True at the top; this flag switches it off'
)
parser.add_argument('--eps_max', type=float, default=None,
                    help='final nominal strain in the loaded direction (None: EPS_MAX at the top)')
parser.add_argument('--y_max', type=float, default=None,
                    help='top of the Fig. 4 y-axis in MPa (None: Y_MAX_MPA at the top)')
SETTINGS = [   # (option, variable at the top, type or list of choices, help); bool: --option / --no-option
    # model
    ('--material',          'MATERIAL',          ['paper', 'simplified'],   'material set'),
    ('--integration',       'INTEGRATION',       ['full', 'sri'],           'full or selective reduced integration'),
    ('--sri_tangent',       'SRI_TANGENT',       ['exact', 'spd'],          'tangent of the volumetric part'),
    ('--element',           'element_type',      ['biquadratic_rectangle', 'bilinear_rectangle',
                                                  'biquadratic_rectangle_lobatto'],
                                                                            'finite element: Q2 (Gauss), Q1, Q2 (Gauss-Lobatto)'),
    ('--void',              'VOID',              ['hole', 'soft', 'tmc'],   "void model ('tmc': third-medium contact)"),
    ('--tm_mu',             'TM_MU',             float,                     "'tmc': third-medium shear modulus / mu_m"),
    ('--tm_lam_over_mu',    'TM_LAM_OVER_MU',    float,                     "'tmc': lambda / mu of the third medium"),
    ('--reg_alpha',         'REG_ALPHA',         float,                     "'tmc': alpha in k_r = alpha L^2 (modulus)"),
    ('--reg_modulus',       'REG_MODULUS',       ['mu', 'K'],               "'tmc': modulus in k_r (mu_m or bulk K)"),
    ('--lateral',           'LATERAL',           ['exact', 'simple'],       "lateral side free ('exact') or prescribed nu"),
    # solver
    ('--solver',            'SOLVER',            ['direct', 'cg'],          "'direct' (serial CPU) or 'cg' (MPI / GPU)"),
    ('--device',            'DEVICE',            ['cpu', 'gpu'],            "'gpu' only with --solver cg"),
    ('--direct_solver',     'DIRECT_SOLVER',     ['auto', 'scipy', 'mumps', 'cudss'], "'direct' only: backend"),
    ('--predictor',         'PREDICTOR',         ['default', 'solid', 'auto', 'affine'],
                                                                            'start point of a load step'),
    ('--pred_eps',          'PRED_EPS',          float,                     "'solid' predictor: weight of the solids"),
    ('--pred_tol',          'PRED_TOL',          float,                     "'solid' predictor, 'cg': CG tolerance"),
    ('--pred_maxiter',      'PRED_MAXITER',      int,                       "'solid' predictor, 'cg': CG iterations at most"),
    ('--gtol',              'GTOL',              float,                     'gradient tolerance (x mu_m h d_eps)'),
    ('--delta0',            'TR_DELTA0',         float,                     'initial trust-region radius'),
    ('--delta_max',         'TR_DELTA_MAX',      float,                     'largest trust-region radius'),
    ('--tr_maxiter',        'TR_MAXITER',        int,                       'trust-region iterations per load step'),
    ('--inner_tol',         'TR_INNER_TOL',      float,                     "'cg' only: Steihaug CG energy-error tolerance"),
    ('--inner_tau',         'TR_INNER_TAU',      float,                     "'cg' only: delay of the energy-error estimate"),
    ('--min_step_div',      'MIN_STEP_DIV',      int,                       'stop below a load step of (1 / inc) / this'),
    ('--newton_tol',        'NEWTON_TOL',        float,                     'small-strain probe: Newton tolerance'),
    ('--nu_mode',           'NU_MODE',           ['auto', 'table'],         'small-strain probe: computed or from the table'),
    # geometry and load
    ('--grid',              'GRID',              ['pixel', 'adapted'],      "'pixel' grid or interface-fitted 'adapted' grid (hertz: mapped)"),
    ('--adapt_min_corner_j', 'ADAPT_MIN_CORNER_J', float,                   "'adapted' + Lobatto: min corner det F_g / h^2"),
    ('--cells',           'CELLS',             cells_type,                "'1x1' primitive cell, '1x2' supercell"),
    ('--imperfection',      'IMPERFECTION',      float,                     'imperfection in pixel sizes (0 = perfect)'),
    ('--geometry',          'GEOMETRY',          ['composite', 'hertz'],    "'composite' (Fig. 4) or the 'hertz' contact test"),
    ('--hz_shape',          'HZ_SHAPE',          ['arc', 'ball'],           "'hertz': indenter surface"),
    ('--hz_R',              'HZ_R',              float,                     "'hertz': indenter radius / L (None: 1 arc, 0.25 ball)"),
    ('--hz_gap',            'HZ_GAP',            float,                     "'hertz': initial gap at the tip / L"),
    ('--hz_nu',             'HZ_NU',             float,                     "'hertz': Poisson ratio of substrate and indenter"),
    ('--hz_indenter_mu',    'HZ_INDENTER_MU',    float,                     "'hertz': indenter mu / substrate mu"),
    ('--hz_a_max',          'HZ_A_MAX',          float,                     "'hertz': stop when a_Hertz > this (x L)"),
    ('--load_mode',         'LOAD_MODE',         ['fig4', 'manual'],        "'fig4' uniaxial compression or 'manual'"),
    ('--direction',         'LOAD_DIRECTION',    ['X', 'Y'],                "'X' = Fig. 4(a), 'Y' = Fig. 4(b)"),
    ('--e_load',            'E_LOAD',            float,                     'scales the total macro load'),
    # output
    ('--plot_load_cases',   'plot_load_cases',   bool,                      'deformed cell after every step (serial CPU)'),
    ('--plot_fig4',         'plot_fig4',         bool,                      'Fig. 4 plot at the end (hertz: Hertz comparison)'),
    ('--plot_paper_slopes', 'PLOT_PAPER_SLOPES', bool,                      'also plot the paper initial slopes'),
    ('--tag',               'RUN_TAG',           str,                       'extra text appended to the output folder names'),
]
for flag_, name_, kind_, help_ in SETTINGS:
    if kind_ is bool:
        parser.add_argument(flag_, dest=name_, action=argparse.BooleanOptionalAction, default=globals()[name_],
                            help=help_)
    elif isinstance(kind_, list):
        parser.add_argument(flag_, dest=name_, choices=kind_, default=globals()[name_], help=help_)
    else:
        parser.add_argument(flag_, dest=name_, type=kind_, default=globals()[name_], help=help_)


script_name = os.path.splitext(os.path.basename(__file__))[0]
args        = parser.parse_args()
for _, name_, _, _ in SETTINGS:               # command line -> the settings at the top (unchanged if not given)
    globals()[name_] = getattr(args, name_)
nnn         = int(args.nb_pixel)
ninc        = int(args.nb_increments)
save_per_it =  args.save_per_it
HERTZ       = GEOMETRY == 'hertz'
if HERTZ:                                     # Hertz contact test (Martin, hertz_contact_2D_TMC_ml.py)
    if SOLVER != 'direct':
        raise RuntimeError("--geometry hertz: only with --solver direct (as Martin's hertz_contact_2D_TMC_ml.py)")
    if element_type == 'bilinear_rectangle':
        raise RuntimeError('--geometry hertz: Q2 elements only (the pressure is read at the top row of the 3 x 3 '
                           'quadrature points)')
    for name_, val_ in (('VOID', 'tmc'), ('LATERAL', 'exact'), ('LOAD_MODE', 'fig4'), ('LOAD_DIRECTION', 'Y'),
                        ('CELLS', (1, 1)), ('IMPERFECTION', 0.0), ('E_LOAD', 1.0), ('NU_MODE', 'skip')):
        if globals()[name_] != val_ and name_ != 'NU_MODE' and MPI.COMM_WORLD.rank == 0:
            print(f'--geometry hertz: {name_} = {globals()[name_]} -> {val_}', flush=True)
        globals()[name_] = val_
if PREDICTOR == 'default':                    # Martin's 'solid' for the direct solver, 'auto' for CG
    PREDICTOR = 'solid' if SOLVER == 'direct' else 'auto'
if element_type == 'bilinear_rectangle' and INTEGRATION == 'full' and MPI.COMM_WORLD.rank == 0:
    # Q1 + full integration locks volumetrically for both materials (Lambda/mu = 100 or 1000)
    print('WARNING: --element bilinear_rectangle with --integration full LOCKS for this material; use --integration sri',
          flush=True)
if args.eps_max is not None:
    EPS_MAX[LOAD_DIRECTION] = args.eps_max
if args.y_max is not None:
    Y_MAX_MPA[LOAD_DIRECTION] = args.y_max
if GRID == 'adapted' and SOLVER != 'direct':
    raise RuntimeError("--grid adapted: only with --solver direct (the CG path has no grid map yet)")
if SOLVER == 'direct':
    if DEVICE == 'gpu' or MPI.COMM_WORLD.size > 1:
        raise RuntimeError("--solver direct: serial on the CPU only (no mpirun, no --device gpu); "
                           "for MPI or GPU use --solver cg")
    if VOID == 'hole':                        # a true hole (mu = lam = 0) makes the assembled Hessian singular
        VOID = 'soft'
        print("--solver direct: VOID 'hole' -> 'soft' (mu_void = 1e-3 mu_m)")
if DEVICE == 'gpu':
    import muGrid
    if not (muGrid.has_gpu and muGrid.is_gpu_available()):
        raise RuntimeError('--device gpu: this muGrid has no GPU support (build it with MUGRID_ENABLE_CUDA=ON) '
                           'or no GPU is visible (request one: sbatch --gres=gpu:1)')
    import cupy as xp                         # fields live on the GPU (Martin l. 107-110)
else:
    xp = np                                   # fields live on the CPU: exactly the numpy code as before


def to_host(a_):
    """numpy array of a CuPy array (copy to the host); numpy arrays pass through unchanged (Martin l. 113-114)"""
    return a_.get() if hasattr(a_, 'get') else np.asarray(a_)
# ============================================================================
# problem setup
# ============================================================================

if HERTZ:
    # Hertz test (Martin, hertz_contact_2D_TMC_ml.py): periodic L x L cell, from bottom to top: substrate (phase 0) |
    # gap of third medium (phase 1, HZ_GAP at the tip) | indenter (phase 2), 0.3 L thick at the tip and bonded to the
    # substrate of the cell above (periodicity). Lengths in units of L, stresses in units of mu of the substrate.
    import hertz_contact_2D_analytical_ml as hz   # Martin's analytical Hertz solution (in the folder of this script)
    L_REF, S_REF = 1.0, 1.0                       # nondimensional: the CSV / print values are in units of mu, not MPa
    LAM_OVER_MU  = 2 * HZ_NU / (1 - 2 * HZ_NU)    # plane strain: nu = lambda / (2 (lambda + mu)), substrate and indenter
    CONTRAST     = HZ_INDENTER_MU                 # indenter mu / substrate mu (phase 2 = the 'inclusion' below)
    MU_VOID      = TM_MU                          # third medium (phase 1 = the 'void' below)
    hz_L = 1.0
    hz_R = HZ_R if HZ_R is not None else (1.0 if HZ_SHAPE == 'arc' else 0.25)
    h_hz = hz_L / nnn
    hz_gap_rows = max(1, round(HZ_GAP / h_hz))
    hz_G0       = hz_gap_rows * h_hz              # initial gap at the tip (whole rows)
    hz_Y_TIP    = round(0.7 * hz_L / h_hz) * h_hz  # tip of the indenter (a grid row): 0.3 L of indenter above it
    hz_H        = hz_Y_TIP - hz_G0                # substrate thickness
    if nnn % 4:
        raise ValueError('--geometry hertz: -n must be a multiple of 4')
    if HZ_SHAPE == 'arc' and hz_R <= 0.5 * hz_L:
        raise ValueError('--hz_shape arc needs --hz_R > 0.5 (the arc spans the whole cell width)')
    if HZ_SHAPE == 'ball':
        if hz_R > 0.5 * hz_L:
            raise ValueError('--hz_shape ball needs --hz_R <= 0.5 (circle up to R/2 from the tip, flat beyond R)')
        _X1, _X2 = 0.5 * hz_R, 1.0 * hz_R         # circle for |x - L/2| <= X1, flat for >= X2
        _S1, _D1 = hz_R - np.sqrt(hz_R ** 2 - _X1 ** 2), _X1 / np.sqrt(hz_R ** 2 - _X1 ** 2)
        _S2 = _S1 + 0.5 * _D1 * (_X2 - _X1)

    def hz_surface_height(x):
        """height s(x) of the indenter surface above its tip (periodic in x)"""
        u_ = np.abs(np.mod(x, hz_L) - hz_L / 2)
        circle_ = hz_R - np.sqrt(np.clip(hz_R ** 2 - u_ ** 2, 0, None))
        if HZ_SHAPE == 'arc':
            return circle_
        blend_ = _S1 + _D1 * (u_ - _X1) - 0.5 * _D1 * (u_ - _X1) ** 2 / (_X2 - _X1)   # slope D1 -> 0, C1 at X1 and X2
        return np.where(u_ <= _X1, circle_, np.where(u_ <= _X2, blend_, _S2))

    def hz_psi(y):
        """0 in the substrate, 0 -> 1 across the gap, 1 -> 0 from the tip to the top of the cell"""
        return np.where(y <= hz_H, 0.0, np.where(y <= hz_Y_TIP, (y - hz_H) / hz_G0, (hz_L - y) / (hz_L - hz_Y_TIP)))

    cell_size        = [hz_L, hz_L]
    domain_size      = [hz_L, hz_L]
    number_of_pixels = (nnn, nnn)
    dim              = len(domain_size)
    h_x, h_y = domain_size[0] / number_of_pixels[0], domain_size[1] / number_of_pixels[1]
    if MPI.COMM_WORLD.rank == 0:
        print(f'Hertz test: cell L x L, {HZ_SHAPE} R = {hz_R:g} L, n = {nnn} (h = L/{nnn}), '
              f'{"mapped" if GRID == "adapted" else "pixel"} grid, {element_type}, {INTEGRATION} | gap {hz_gap_rows} rows = '
              f'{hz_G0:.4f} L, substrate H = {hz_H:.3f} L | nu {HZ_NU:g}, indenter mu {HZ_INDENTER_MU:g} | third medium mu '
              f'{TM_MU:g}, lambda/mu {TM_LAM_OVER_MU:g}, alpha {REG_ALPHA:g} (k_r with {REG_MODULUS})')
else:
    # Unit Cells input: -- PHYSICAL units ===================
    R_MM         = 3.0              # void & inclusion radius r                      [mm]
    MU_M_MPA     = 0.6              # matrix shear modulus mu^(m) (FLX9860)           [MPa]
    # MU_I_MPA     = 600.0            # stiff inclusion shear modulus mu^(i) (VeroWhite) [MPa]
    # LAM_OVER_MU  = 1e3              # Lambda / mu, matrix and inclusion (Sec. 3, after Eq. 1) [-]
    MU_I_MPA     = {'paper': 600.0, 'simplified': 6.0}[MATERIAL]     # inclusion shear modulus mu^(i) [MPa] (paper: 600)
    LAM_OVER_MU  = {'paper': 1e3,   'simplified': 100.0}[MATERIAL]   # Lambda / mu, matrix and inclusion [-] (paper: 1000)
    C_MATRIX     = 0.25             # target matrix volume fraction c^(m) ratio            [-]
    SPECIMEN_MM  = (92.37, 91.42)   # specimen width x height (finite sample, check only) [mm]
    THICKNESS_MM = 10.0             # out-of-plane thickness -> plane strain, not used in 2D [mm]
    MU_V_MPA     = {'soft': 1e-3, 'tmc': TM_MU}.get(VOID, 0.0) * MU_M_MPA   # void: stand-in / third medium [MPa], 0: hole

    # Reference scales (nondimensionalisation) ====================================================
    L_REF = R_MM        # length scale  [mm]  -> lengths in units of r
    S_REF = MU_M_MPA    # stress scale  [MPa] -> stresses / moduli in units of mu^(m)

    # Nondimensional quantities used by the solver (derived, do not edit) =========================
    c_matrix = C_MATRIX
    r = R_MM / L_REF                        # = 1
    CONTRAST = MU_I_MPA / S_REF             # = 1000
    MU_VOID = MU_V_MPA / S_REF              # 'soft': 1e-3; 'tmc': TM_MU; 'hole': 0 (F = I is set inside the hole)
    incl_vol_frac = 1.0 - c_matrix          # total circle fraction (voids + stiff)

    # Domain: TRIANGULAR lattice (paper Fig. 1a), centre spacing a, periodic cell 2a x sqrt(3)a
    a = r * np.sqrt(2 * np.pi / (np.sqrt(3) * incl_vol_frac))
    ligament = a - 2 * r                                            # thinnest matrix ligament (void-void)

    cell_size        = [2 * a, np.sqrt(3) * a]
    domain_size      = [CELLS[0] * cell_size[0], CELLS[1] * cell_size[1]]
    number_of_pixels = (CELLS[0] * nnn, CELLS[1] * (nnn if GRID == 'adapted'      # adapted: n x n per cell (Martin)
                                                     else int(round(nnn * cell_size[1] / cell_size[0]))))
    dim              = len(domain_size)
    h_x, h_y = domain_size[0] / number_of_pixels[0], domain_size[1] / number_of_pixels[1]   # actual sizes

    if MPI.COMM_WORLD.rank == 0:
        print(f'a = {a * L_REF:.3f} mm | ligament = {ligament * L_REF:.3f} mm | '
              f'pixel = {h_x * L_REF:.4f} x {h_y * L_REF:.4f} mm | '
              f'{ligament / max(h_x, h_y):.1f} px across ligament | grid = {number_of_pixels} | '
              f'cells = {CELLS[0]} x {CELLS[1]} | imperfection = {IMPERFECTION:g} pixel sizes | grid = {GRID}')




_info = {
    'problem_type':        problem_type,
    'discretization_type': discretization_type,
    'element_type':        element_type,
    'formulation':         formulation,
    'preconditioner_type': preconditioner_type,
    'nb_of_pixels':        number_of_pixels,
    'domain_size':         domain_size,
    'ninc':                ninc,
}

# ============================================================================
# discretization
# ============================================================================
my_cell = domain.PeriodicUnitCell(domain_size=domain_size,
                                  problem_type=problem_type)

discretization = domain.Discretization(cell=my_cell,
                                       nb_of_pixels_global=number_of_pixels,
                                       discretization_type=discretization_type,
                                       element_type=element_type,
                                       **({'device': 'gpu'} if DEVICE == 'gpu' else {}))   # cpu: as before

# ============================================================================
# output folders
# ============================================================================
file_folder_path   = os.path.dirname(os.path.realpath(__file__))
run_tag            = ('' if tuple(CELLS) == (1, 1) else f'_cells{CELLS[0]}x{CELLS[1]}') + \
                     ('' if IMPERFECTION == 0 else f'_imp{IMPERFECTION:g}') + ('_gpu' if DEVICE == 'gpu' else '') + \
                     (f'_TM{TM_MU:g}_a{REG_ALPHA:g}' if VOID == 'tmc' else '') + \
                     ('_kK' if VOID == 'tmc' and REG_MODULUS == 'K' else '') + \
                     (('_mapped' if GRID == 'adapted' else '_pixel') if HERTZ else
                      ('_adapted' if GRID == 'adapted' else '')) + \
                     {'biquadratic_rectangle': '', 'bilinear_rectangle': '_Q1',
                      'biquadratic_rectangle_lobatto': '_Q2L'}[element_type] + (f'_{RUN_TAG}' if RUN_TAG else '')
solver_tag         = preconditioner_type if SOLVER == 'cg' else 'direct'     # folder: ..._Green_... or ..._direct_...
case_name          = (f'hertz_{HZ_SHAPE}_R{hz_R:g}_n{nnn}_nu{HZ_NU:g}_ind{HZ_INDENTER_MU:g}_gap{HZ_GAP:g}_{INTEGRATION}'
                      if HERTZ else   # composite: the folder names as before
                      f'Nx={number_of_pixels[0]}Ny={number_of_pixels[1]}_{solver_tag}_{LOAD_DIRECTION}_{MATERIAL}_{INTEGRATION}')
data_folder_path   = file_folder_path + '/exp_data/' + script_name + '/' + case_name + f'{run_tag}/'
figure_folder_path = file_folder_path + '/figures/' + script_name + '/' + case_name + f'{run_tag}/'

if discretization.communicator.rank == 0:
    os.makedirs(data_folder_path,   exist_ok=True)
    os.makedirs(figure_folder_path, exist_ok=True)
    import json                                 # every run folder records its full settings and the command line
    with open(data_folder_path + 'run_settings.json', 'w') as fh_:
        json.dump({'command': ' '.join(sys.argv), 'nb_pixel': nnn, 'nb_increments': ninc,
                   'EPS_MAX': EPS_MAX.get(LOAD_DIRECTION), 'MPI processes': MPI.COMM_WORLD.size,
                   **{name_: globals()[name_] for _, name_, _, _ in SETTINGS}}, fh_, indent=1, default=str)
MPI.COMM_WORLD.Barrier()  # MPI: the other ranks write into these folders (save_npy)

# ============================================================================
# material parameters
# ============================================================================
# matrix: soft neo-Hookean
# nondimensional Lame parameters (plane strain uses the 3D lambda), same as the small-strain script
# matrix: soft neo-Hookean (FLX9860)
mu_matrix  = 1.0
lam_matrix = LAM_OVER_MU * mu_matrix

# inclusion: stiff neo-Hookean (VeroWhite)
mu_inc  = CONTRAST
lam_inc = LAM_OVER_MU * mu_inc

# void stand-in (compressible)
mu_void  = MU_VOID
lam_void = TM_LAM_OVER_MU * mu_void if VOID == 'tmc' else 0.0   # 'tmc': compressible third medium

# reference material for Green preconditioner
i    = np.eye(dim)
II   = np.einsum('ij,kl->ijkl', i, i)
I4rt = np.einsum('ik,jl->ijkl', i, i)
I4s  = 0.5 * (I4rt + np.einsum('il,jk->ijkl', i, i))
I4d  = I4s - II / 2.0       # 2D: divide by dim=2 not 3
ref_mat = lam_matrix * II + 2.0 * mu_matrix * I4s

_info['lam_matrix'] = lam_matrix
_info['mu_matrix']  = mu_matrix
_info['lam_inc']    = lam_inc
_info['mu_inc']     = mu_inc
_info['mu_void']    = mu_void
_info['E_LOAD']     = E_LOAD

# ============================================================================
# geometry — Composite A (0 = matrix, 1 = void, 2 = stiff inclusion), or the Hertz cell (0 = substrate,
#            1 = third medium, 2 = indenter)
# ============================================================================
phase_field = discretization.get_scalar_field(name='phase_field')
if HERTZ:
    # phases of the Hertz cell: 0 = substrate, 1 = third medium, 2 = indenter (the codes of matrix, void, inclusion)
    geometry_ID = 'hertz'
    hz_Xn = to_host(discretization.get_nodal_points_coordinates().s)              # [dim, node, x, y] regular grid
    _rows = np.broadcast_to(np.arange(nnn)[None, :], (nnn, nnn))                  # [x, y]: element row = y index
    if GRID == 'adapted':     # mapped grid: the row above the gap lies exactly on the indenter surface
        phase_host = np.where(_rows < round(hz_H / h_hz), 0,
                              np.where(_rows < round(hz_Y_TIP / h_hz), 1, 2)).astype(float)
    else:                     # pixel grid: the indenter is the pixels whose centre is above its surface (staircase)
        _xc, _yc = (np.arange(nnn)[:, None] + 0.5) * h_hz, (np.arange(nnn)[None, :] + 0.5) * h_hz
        phase_host = np.where(_rows < round(hz_H / h_hz), 0,
                              np.where(_yc >= hz_Y_TIP + hz_surface_height(_xc), 2, 1)).astype(float)
        if MPI.COMM_WORLD.rank == 0:
            print(f'pixel grid: the tip is a flat facet of {int((phase_host[:, round(hz_Y_TIP / h_hz)] == 2).sum())} '
                  f'pixels', flush=True)
else:
    geometry_ID = 'geometry_stefanus'

    coords_all  = to_host(discretization.fft.coords)                          # geometry is built on the host
    coords_prim = np.stack([np.mod(coords_all[0] * CELLS[0], 1.0),
                            np.mod(coords_all[1] * CELLS[1], 1.0)])
    phase_host = microstructure_library.get_geometry(
        nb_voxels=discretization.nb_of_pixels,
        microstructure_name=geometry_ID,
        coordinates=coords_prim,
        vol_frac=incl_vol_frac,
        domain_size=cell_size
    )
# GRID = 'adapted': interface-fitted grid (Martin, _ml_adapted_grid.py, 2026-11-30) ===================================
#   The nodes of the regular grid are moved by d_g so that element edges follow the circles (Zecevic, Lebensohn,
#   Capolungo, Mech. Mater. 212 (2026) 105512: muFFTTO.grid_adaptation.adapt_grid). Unknowns, FFT and the sparse
#   assembly stay on the regular grid; with the grid map x = X + d_g(X), F_g = I + grad_X d_g, J_g = det F_g at the
#   quadrature points (pull / push below):
#       F = F_macro + grad_X u . F_g^-1,   energy sum_q w_q J_g W,   gradient B^T W [J_g P F_g^-T],   Hessian likewise,
#       mean stress sum_q w_q J_g P / V,   'sri': lambda part with the volume mean of F over each element (weights w J_g).
#   The TMC regularization stays in reference coordinates (Martin: its effect is < 0.2 %).
#   GEOMETRY = 'hertz': Martin's mapped grid x' = x, y' = y + s(x) psi(y) (s = height of the indenter surface above its
#   tip, psi: 0 in the substrate, 0 -> 1 across the gap rows, 1 -> 0 from the tip to the top), exact at every Q2 node.
GRID_MAP = GRID == 'adapted'
if GRID_MAP:
    if HERTZ:
        grid_disp = discretization.get_unknown_size_field(name='grid_displacement')
        grid_disp.s[...] = 0.0
        grid_disp.s[1] = xp.asarray(hz_surface_height(hz_Xn[0]) * hz_psi(hz_Xn[1]))
    else:
        # interface-fitted grid of the primitive cell (unit square, circles = ellipses there), stacked to the CELLS
        from muFFTTO import grid_adaptation
        from muFFTTO.geometry import geometry_stefanus

        def _circles(points):                     # 1 in any circle (void or inclusion), 0 in the matrix
            return (geometry_stefanus(np.asarray(points), vol_frac=incl_vol_frac, domain_size=cell_size) > 0).astype(float)

        # Gauss-Lobatto integrates AT the element corners: there det F_g must be > 0 too (Martin's grid allows slightly
        # non-convex elements, det F_g < 0 at a corner, valid only at the interior Gauss points) -> keep the corners valid
        _adapt_opts = {'min_corner_jacobian': ADAPT_MIN_CORNER_J} if element_type == 'biquadratic_rectangle_lobatto' else {}
        d_unit, phase_2, adapt_info = grid_adaptation.adapt_grid((nnn, nnn), _circles, method='zecevic', verbose=False,
                                                                 **_adapt_opts)
        if MPI.COMM_WORLD.rank == 0:
            print(f"adapted grid {nnn} x {nnn} per cell: misassigned area {adapt_info['misassigned_area']:.1e}, circle "
                  f"fraction {adapt_info['solid_fraction']:.4f} (exact {adapt_info['exact_fraction']:.4f}), max node move "
                  f"{adapt_info['max_move']:.2f} h")
        # circle elements: void or inclusion from the nearest circle centre (geometry_stefanus: voids at (0, 0),
        # (1/4, 1/2), (3/4, 1/2), inclusion at (1/2, 0), fractional coordinates of the primitive cell)
        _i, _j = np.meshgrid(np.arange(nnn), np.arange(nnn), indexing='ij')
        _cen = np.zeros((2, nnn, nnn))
        for _di, _dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
            _cen[0] += ((_i + _di) / nnn + d_unit[0][(_i + _di) % nnn, (_j + _dj) % nnn]) / 4
            _cen[1] += ((_j + _dj) / nnn + d_unit[1][(_i + _di) % nnn, (_j + _dj) % nnn]) / 4
        _best, _kind = np.full((nnn, nnn), np.inf), np.zeros((nnn, nnn), dtype=int)
        for (_cx, _cy), _k in (((0.0, 0.0), 1), ((0.25, 0.5), 1), ((0.75, 0.5), 1), ((0.5, 0.0), 2)):
            _dx = _cen[0] - _cx; _dx = (_dx - np.round(_dx)) * cell_size[0]
            _dy = _cen[1] - _cy; _dy = (_dy - np.round(_dy)) * cell_size[1]
            _dist = np.hypot(_dx, _dy)
            _kind = np.where(_dist < _best, _k, _kind); _best = np.minimum(_best, _dist)
        phase_host = np.tile(np.where(phase_2 > 0.5, _kind, 0), tuple(CELLS)).astype(float)
        # grid displacement of the element corners (physical units, periodic), then of all element nodes (bilinear map;
        # Q1, Q2 and Q2 Gauss-Lobatto have their nodes at the same places)
        d_corner = np.tile(d_unit * np.asarray(cell_size)[:, None, None], (1,) + tuple(CELLS))
        _xyz = to_host(discretization.get_nodal_points_coordinates().s)                 # [dim, node, x, y]
        _st = np.round((_xyz[:, :, 0, 0] - _xyz[:, :1, 0, 0]) / np.asarray(discretization.pixel_size)[:, None], 6)
        grid_disp = discretization.get_unknown_size_field(name='grid_displacement')
        _d10, _d01 = np.roll(d_corner, -1, axis=1), np.roll(d_corner, -1, axis=2)
        _d11 = np.roll(_d10, -1, axis=2)
        for _nd in range(_st.shape[1]):
            _s, _t = _st[0, _nd], _st[1, _nd]
            grid_disp.s[:, _nd] = xp.asarray((1 - _s) * (1 - _t) * d_corner + _s * (1 - _t) * _d10
                                             + (1 - _s) * _t * _d01 + _s * _t * _d11)
    _Fg_field = discretization.get_displacement_gradient_sized_field(name='grid_F')
    discretization.fft.communicate_ghosts(grid_disp)
    discretization.apply_gradient_operator_mugrid(u_inxyz=grid_disp, grad_u_ijqxyz=_Fg_field)
    _Fg = to_host(_Fg_field.s).copy() + np.eye(2)[:, :, None, None, None]          # F_g = I + grad_X d_g
    Jg = _Fg[0, 0] * _Fg[1, 1] - _Fg[0, 1] * _Fg[1, 0]                               # [q, x, y]
    if Jg.min() <= 0.0:
        raise RuntimeError(f'adapted grid: det F_g = {Jg.min():.3e} <= 0 at a quadrature point')
    Fg_inv = np.stack([np.stack([_Fg[1, 1], -_Fg[0, 1]]), np.stack([-_Fg[1, 0], _Fg[0, 0]])]) / Jg   # F_g^-1
    Jg, Fg_inv = xp.asarray(Jg), xp.asarray(Fg_inv)
    if MPI.COMM_WORLD.rank == 0:
        print(f'grid map: J_g = det F_g in [{float(Jg.min()):.3f}, {float(Jg.max()):.2f}]'
              f' (sum w J_g = cell area {float((Jg * xp.asarray(to_host(discretization.quadrature_weights))[:, None, None]).sum()):.4f}'
              f' vs {domain_size[0] * domain_size[1]:.4f})')
    _wJ = xp.asarray(to_host(discretization.quadrature_weights))[:, None, None] * Jg   # w_q J_g [q, x, y]


def pull(G):
    """physical gradient of a field from its reference (grid) gradient G [i, j, q, x, y]: G F_g^-1 ('pixel': G)"""
    return xp.einsum('ik...,kj...->ij...', G, Fg_inv) if GRID_MAP else G


def push(P):
    """what B^T W acts on for a physical stress P [i, j, q, x, y]: J_g P F_g^-T ('pixel': P)"""
    return Jg * xp.einsum('ij...,kj...->ik...', P, Fg_inv) if GRID_MAP else P


JW = Jg if GRID_MAP else 1.0                  # volume factor dx = J_g dX at the quadrature points


def element_mean(A):
    """mean of A [i, j, q, x, y] over the quadrature points of each element, kept as [i, j, 1, x, y]: on the adapted
    grid the volume mean sum_q w_q J_g A_q / sum_q w_q J_g, else the plain mean (as before)"""
    if GRID_MAP:
        return (A * _wJ).sum(axis=2, keepdims=True) / _wJ.sum(axis=0)
    return A.mean(axis=2, keepdims=True)


phase_field.s[0, 0] = xp.asarray(phase_host)                             # then copied to the device

matrix_mask = xp.asarray(phase_host == 0)
void_mask   = xp.asarray(phase_host == 1)
inc_mask    = xp.asarray(phase_host == 2)
PHASE_NAMES = {0: 'substrate', 1: 'third medium', 2: 'indenter'} if HERTZ else {0: 'matrix', 1: 'void', 2: 'inclusion'}

# ============================================================================
# material fields
# ============================================================================
lam_field = discretization.get_quad_field_scalar(name='lam_field')
mu_field  = discretization.get_quad_field_scalar(name='mu_field')

lam_field.s[0, 0][:, matrix_mask] = lam_matrix                         # [0, 0][:, mask] as Martin l. 160-161
lam_field.s[0, 0][:, void_mask]   = lam_void
lam_field.s[0, 0][:, inc_mask]    = lam_inc
mu_field.s[0, 0][:,  matrix_mask] = mu_matrix
mu_field.s[0, 0][:,  void_mask]   = mu_void
mu_field.s[0, 0][:,  inc_mask]    = mu_inc

if discretization.communicator.rank == 0:
    print(f'lam min/max : {float(lam_field.s.min()):.4f} / {float(lam_field.s.max()):.4f}')
    print(f'mu  min/max : {float(mu_field.s.min()):.4f}  / {float(mu_field.s.max()):.4f}')
    print(f'material: {MATERIAL} | contrast mu_i/mu_m = {CONTRAST:g} | Lambda/mu = {LAM_OVER_MU:g} | '
          f'integration: {INTEGRATION} | element: {element_type}')
if HERTZ:
    hz_Es = hz.e_star(mu_matrix, lam_matrix, mu_inc, lam_inc)    # Hertz effective modulus of substrate and indenter
    if MPI.COMM_WORLD.rank == 0:
        print(f'Hertz: E* = {hz_Es:.4f} mu (substrate lambda/mu = {LAM_OVER_MU:.4g})', flush=True)

# ============================================================================
# fields
# ============================================================================
macro_gradient_inc_field       = discretization.get_gradient_size_field(name='macro_gradient_inc_field')
displacement_fluctuation_field = discretization.get_unknown_size_field(name='displacement_fluctuation_field')
displacement_increment_field   = discretization.get_unknown_size_field(name='displacement_increment_field')
strain_fluc_field              = discretization.get_displacement_gradient_sized_field(name='strain_fluctuation_field')
total_strain_field             = discretization.get_displacement_gradient_sized_field(name='total_strain_field')
stress_field                   = discretization.get_displacement_gradient_sized_field(name='stress_field')
rhs_field                      = discretization.get_unknown_size_field(name='rhs_field')
energy_field                   = discretization.get_quad_field_scalar(name='energy_field')
u_unit_cell                    = discretization.get_unknown_size_field(name='u_unit_cell')

# ============================================================================
# initialize F = I (reference configuration)
# ============================================================================
total_strain_field.s[...] = 0.0
for d in range(dim):
    total_strain_field.s[d, d] = 1.0

# ============================================================================
# selective reduced integration (SRI) for bilinear pixels  (INTEGRATION = 'sri')
# ============================================================================
#   W = mu/2 (F:F - 2) - mu ln J    at each of the 4 Gauss points    (shear part: full integration)
#     + lam/2 (ln J0)^2             once per pixel, J0 = det F0      (volumetric part: reduced integration)
#   F0 = mean of F over the 4 Gauss points of the pixel (= F at the pixel centre for bilinear pixels)
#   P_q  = mu (F_q - F_q^-T) + lam ln J0 F0^-T                        (lam part identical at the 4 points)
#   dP_q = mu (dF_q + F_q^-T dF_q^T F_q^-T) + lam [(F0^-T : dF0) F0^-T - ln J0 F0^-T dF0^T F0^-T]
dF_field  = discretization.get_displacement_gradient_sized_field(name='dF_field')     # dF = grad(x) in K_fun
dP_field  = discretization.get_displacement_gradient_sized_field(name='dP_field')     # dP in K_fun
sri_state = {}                                                                          # F^-T, F0^-T, ln J0 of the last update


def det2(M):
    """det of 2x2 tensors stored as (2, 2, ...)"""
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]


def inv_T(M):
    """M^-T of 2x2 tensors stored as (2, 2, ...)"""
    return xp.stack([xp.stack([M[1, 1], -M[1, 0]]), xp.stack([-M[0, 1], M[0, 0]])]) / det2(M)


def ddot(A, B):
    """A : B for 2x2 tensors (2, 2, ...)"""
    return xp.einsum('ij...,ij...->...', A, B)


def A_dBT_C(A, dB, C):
    """A dB^T C for 2x2 tensors (2, 2, ...)"""
    return xp.einsum('ik...,lk...,lj...->ij...', A, dB, C)


def sri_update(F_field, P_field, W_field):
    """SRI stress P and energy W at the deformation gradient F_field; keeps what K_fun needs in sri_state"""
    F   = F_field.s                                   # (2, 2, q, x, y)
    F0  = xp.broadcast_to(element_mean(F), F.shape) if INTEGRATION == 'sri' else F   # 'sri': element mean of F
    J, J0 = det2(F), det2(F0)
    J_min = MPI.COMM_WORLD.allreduce(min(float(J.min()), float(J0.min())), op=MPI.MIN)
    if J_min <= 0.0:
        J_pix = to_host(xp.minimum(J, J0).min(axis=0))  # smallest det F per pixel (this rank)
        where = np.unravel_index(int(np.argmin(J_pix)), J_pix.shape)
        where_phase = PHASE_NAMES[int(phase_host[where])]
        raise RuntimeError(f'SRI: inverted element (min det F = {J_min:.3e}, in the {where_phase} at pixel '
                           f'{tuple(int(i) for i in where)}): use smaller load increments')
    lam, mu = lam_field.s[0, 0], mu_field.s[0, 0]     # (q, x, y), constant within a pixel
    FiT, F0iT, lnJ0 = inv_T(F), inv_T(F0), xp.log(J0)
    P_field.s[...]   = mu * (F - FiT) + lam * lnJ0 * F0iT
    W_field.s[0, 0]  = 0.5 * mu * (ddot(F, F) - dim) - mu * xp.log(J) + 0.5 * lam * lnJ0 ** 2
    sri_state.update(FiT=FiT, F0iT=F0iT, lnJ0=lnJ0, lam=lam, mu=mu)


def sri_dP(dF, st):
    """linearised SRI stress dP for the gradient increment dF (2, 2, q, x, y) at the state st"""
    dF0 = xp.broadcast_to(element_mean(dF), dF.shape) if INTEGRATION == 'sri' else dF
    return (st['mu'] * (dF + A_dBT_C(st['FiT'], dF, st['FiT']))
            + st['lam'] * (ddot(st['F0iT'], dF0) * st['F0iT']
                           - (st['lnJ0'] * A_dBT_C(st['F0iT'], dF0, st['F0iT']) if SRI_TANGENT == 'exact' else 0.0)))


def sri_reference_operator(input_field_inxyz, output_field_inxyz):
    """SRI system matrix at F = I for the matrix material (homogeneous): what the Green preconditioner inverts"""
    discretization.fft.communicate_ghosts(input_field_inxyz)
    discretization.apply_gradient_operator_mugrid(u_inxyz=input_field_inxyz, grad_u_ijqxyz=dF_field)
    dF  = dF_field.s
    dF0 = dF.mean(axis=2, keepdims=True) if INTEGRATION == 'sri' else dF
    dP_field.s[...] = (mu_matrix * (dF + xp.swapaxes(dF, 0, 1))
                       + lam_matrix * xp.einsum('ii...->...', dF0) * xp.eye(dim)[:, :, None, None, None])
    discretization.fft.communicate_ghosts(dP_field)
    discretization.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=dP_field,
                                                             div_u_fnxyz=output_field_inxyz, apply_weights=True)


def constitutive_update():
    """stress, energy and the state for the Hessian at the current total_strain_field"""
    if VOID == 'hole':                              # true hole: F = I inside keeps ln J finite; mu = lam = 0 there,
        total_strain_field.s[..., void_mask] = xp.eye(dim)[:, :, None, None]   # so P = 0, W = 0, tangent = 0
    sri_update(total_strain_field, stress_field, energy_field)


def K_fun(x, Ax):
    """Hessian of the energy at the last constitutive_update applied to x (used by the small-strain probe)"""
    discretization.fft.communicate_ghosts(x)
    discretization.apply_gradient_operator_mugrid(u_inxyz=x, grad_u_ijqxyz=dF_field)
    dP_field.s[...] = sri_dP(dF_field.s, sri_state)
    discretization.fft.communicate_ghosts(dP_field)
    discretization.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=dP_field,
                                                             div_u_fnxyz=Ax, apply_weights=True)
    discretization.fft.communicate_ghosts(Ax)


# ============================================================================
# preconditioner
# ============================================================================
preconditioner = discretization.get_preconditioner_Green_mugrid(
    reference_material_data_ijkl=ref_mat,
    operator=sri_reference_operator    # Green of the operator actually used (SRI or full), Martin l. 406-442
)

def M_fun_Green(x, Px):
    discretization.fft.communicate_ghosts(x)
    discretization.apply_preconditioner_mugrid(
        preconditioner_Fourier_fnfnqks=preconditioner,
        input_nodal_field_fnxyz=x,
        output_nodal_field_fnxyz=Px
    )
P_weighted = discretization.get_displacement_gradient_sized_field(name='P_weighted')
push_field = discretization.get_displacement_gradient_sized_field(name='push_field')   # J_g P F_g^-T (adapted grid)


def pushed(P_field_):
    """the field B^T W acts on: P_field_ itself on the pixel grid (as before), J_g P F_g^-T in push_field if adapted"""
    if not GRID_MAP:
        return P_field_
    push_field.s[...] = push(P_field_.s)
    return push_field


def average_P():
    """volume average of the 1st Piola-Kirchhoff stress P (same averaging as get_homogenized_stress_mugrid)"""
    P_weighted.s[...] = stress_field.s * JW if GRID_MAP else stress_field.s[...]   # adapted grid: dx = J_g dX
    discretization.apply_quadrature_weights_on_gradient_field_mugrid(grad_field=P_weighted)
    local_sum = to_host(P_weighted.s.sum(axis=tuple(range(-dim - 1, 0))))   # summed on the device, 2 x 2 to host
    return MPI.COMM_WORLD.allreduce(local_sum, op=MPI.SUM) / discretization.cell.domain_volume


def set_F_identity():
    total_strain_field.s[...] = 0.0
    for d in range(dim):
        total_strain_field.s[d, d] = 1.0


# SOLVER = 'direct': the Hessian as a sparse matrix instead of tr_hessp + Green (Martin, commit c41abc7)
if SOLVER == 'direct':
    assembly = sparse_assembly.SparseAssembly(discretization)   # element-by-element assembly of the Hessian
    direct   = direct_solvers.symmetric_solver(DIRECT_SOLVER)
    # no rigid translation: pin node 0 of a pixel deep inside a stiff inclusion. Pixel (0, 0) is a void centre: with a
    # very soft void (TMC) the stiff skeleton could slide almost freely against a node pinned there (Martin)
    from scipy.ndimage import distance_transform_edt
    if HERTZ:   # Martin: a node in the middle of the substrate on the symmetry line x = L/2 (keeps the contact there)
        fix_px = (nnn // 2, round(hz_H / h_hz) // 2)
    else:
        fix_px   = np.unravel_index(np.argmax(distance_transform_edt(np.asarray(phase_host) == 2)), phase_host.shape)
    fixed    = np.ravel_multi_index(([0, 1], [0, 0], [fix_px[0]] * 2, [fix_px[1]] * 2), rhs_field.s.shape)
    free     = np.setdiff1d(np.arange(assembly.nb_unknowns), fixed)                       # (small-strain probe)


def linear_response(E_macro, h=1e-6):
    """d<P>/dE for the macro strain direction E_macro at F = I: the small-strain response of THIS discretization
    (element, integration, material), units of mu_m. Newton-converged solve at h E; leaves the fields at F = I."""
    set_F_identity()
    total_strain_field.s[...] += xp.asarray(h * E_macro)[:, :, None, None, None]
    constitutive_update()
    its = []
    for newton_it in range(10):                     # Newton to convergence: ONE step is not enough, because the
        P_rhs = pushed(stress_field)                                  # first residual is dominated by the stiff
        discretization.fft.communicate_ghosts(P_rhs)                  # inclusion (<P> was 23 % off after 1 step)
        discretization.apply_gradient_transposed_operator_mugrid(
            gradient_field_ijqxyz=P_rhs, div_u_fnxyz=rhs_field, apply_weights=True)
        rhs_field.s[...] *= -1
        norm_r = np.sqrt(discretization.communicator.sum(float(xp.dot(rhs_field.s.ravel(), rhs_field.s.ravel()))))
        if newton_it == 0:
            norm_r0 = norm_r
        elif norm_r / norm_r0 < NEWTON_TOL:
            break
        displacement_increment_field.s.fill(0)
        if SOLVER == 'direct':                      # sparse direct: tangent factorised once (it hardly changes)
            if newton_it == 0:
                direct.factorise(assembly.assemble(lambda dG: push(sri_dP(pull(dG), sri_state)))[free][:, free])
            du = np.zeros(assembly.nb_unknowns)
            du[free] = direct.solve(to_host(rhs_field.s).ravel()[free])
            displacement_increment_field.s[...] = xp.asarray(du.reshape(displacement_increment_field.s.shape))
            its.append(1)
        else:
            Solvers.conjugate_gradients(comm=discretization.communicator, fc=discretization.field_collection,
                                        hessp=K_fun, b=rhs_field, x=displacement_increment_field, prec=M_fun_Green,
                                        rtol=1e-6, atol=0.0, maxiter=50000, callback=lambda it, fields: its.append(it))
        discretization.apply_gradient_operator_mugrid(u_inxyz=displacement_increment_field,
                                                      grad_u_ijqxyz=strain_fluc_field)
        total_strain_field.s[...] += pull(strain_fluc_field.s[...])
        constitutive_update()
    response = average_P() / h
    set_F_identity()
    displacement_increment_field.s.fill(0)
    return response, len(its)


# ============================================================================
# lateral Poisson ratio of the cell (free lateral side, simple version)
# ============================================================================
if NU_MODE == 'auto':
    C_dir = {}                                      # C_dir[d][i, j] = d<P_ij> / dE_dd  (small strain, units mu_m)
    for d in range(dim):
        E_unit = np.zeros((dim, dim))
        E_unit[d, d] = 1.0
        C_dir[d], its_lin = linear_response(E_unit)
        if MPI.COMM_WORLD.rank == 0:
            print(f'linear response for E_{d}{d} = 1: {its_lin} ' + ('CG its' if SOLVER == 'cg' else 'direct solves'))
    NU_LAT, E_EFF_MPA = {}, {}
    for name, (kk, ll) in {'X': (0, 1), 'Y': (1, 0)}.items():
        NU_LAT[name]    = C_dir[kk][ll, ll] / C_dir[ll][ll, ll]       # = C[k,k,l,l] / C[l,l,l,l] of the small-strain script
        E_EFF_MPA[name] = (C_dir[kk][kk, kk] - C_dir[kk][ll, ll] * C_dir[ll][kk, kk] / C_dir[ll][ll, ll]) * S_REF
elif NU_MODE == 'skip':                        # --geometry hertz: no probe (the lateral stretch is an unknown)
    NU_LAT, E_EFF_MPA = {'X': 0.0, 'Y': 0.0}, {'X': float('nan'), 'Y': float('nan')}
else:
    if INTEGRATION != 'full' or (MATERIAL, nnn) not in NU_LAT_TABLE:
        raise ValueError(f'no table NU_LAT for {MATERIAL}, NX = {nnn}, {INTEGRATION}: use NU_MODE = "auto"')
    NU_LAT, E_EFF_MPA = NU_LAT_TABLE[(MATERIAL, nnn)], {'X': float('nan'), 'Y': float('nan')}
if MPI.COMM_WORLD.rank == 0 and NU_MODE != 'skip':
    print(f'NU_LAT ({NU_MODE}) = X {NU_LAT["X"]:.4f}, Y {NU_LAT["Y"]:.4f} | small-strain E_eff = '
          f'X {E_EFF_MPA["X"]:.4f}, Y {E_EFF_MPA["Y"]:.4f} MPa (= expected initial slope)')
# ============================================================================
# macroscopic loading
# # ============================================================================
if HERTZ:
    # Martin: big steps until just before the gap closes (eps = G0 / L), then steps d_contact until a_Hertz > HZ_A_MAX.
    # Mean strain after contact needed for a_max: 0.008 for a = L/16, R = L (P ~ a^2 E* / R, eps ~ P / E*)
    hz_EPS_C      = hz_G0 / hz_L
    _eps_range    = 0.008 * (16 * HZ_A_MAX) ** 2 * (hz_L / hz_R)
    EPS_MAX['Y']  = args.eps_max if args.eps_max else hz_EPS_C + 3 * _eps_range + 0.02   # end of the load path
    hz_d_contact  = (0.1 * hz_EPS_C + _eps_range) / ninc        # -inc = steps in the contact range (Martin: 40)

    def hz_nominal_step(e):
        """nominal load step (in strain) at the mean strain e"""
        return 0.3 * hz_EPS_C if e < 0.9 * hz_EPS_C - 1e-12 else hz_d_contact
k, l = (0, 1) if LOAD_DIRECTION == 'X' else (1, 0)   # k = loaded axis, l = free lateral axis
load_pattern       = np.zeros((dim, dim))       # total macro gradient F - I
if LOAD_MODE == 'fig4':
    load_pattern[k, k] = -EPS_MAX[LOAD_DIRECTION]                           # uniaxial compression
    load_pattern[l, l] = +NU_LAT[LOAD_DIRECTION] * EPS_MAX[LOAD_DIRECTION]  # lateral expansion (free side, simple)
    # load_pattern[l, k] = 0.01   # introduce shear for imperfection
else:                                           # 'manual': set any components here (index [i, j] = du_i/dx_j)
    load_pattern[0, 1] = 0.01                   # shear
    load_pattern[0, 0] = 0.04                   # stretch in x
    # load_pattern[1, 1] = 0.05                 # stretch in y
macro_gradient_inc = E_LOAD * load_pattern / float(ninc)
GTOL_ABS = GTOL * 1.0 * h_x * np.abs(macro_gradient_inc).max()   # Martin: gtol mu_m h d_eps (mu_m = 1)
if HERTZ:
    GTOL_ABS = GTOL * h_x * hz_d_contact     # Martin (Hertz): gtol 1e-3 h d_contact

if MPI.COMM_WORLD.rank == 0:
    if HERTZ:
        print(f"Hertz load path: the gap closes at eps = G0/L = {hz_EPS_C:.4f}; contact steps {hz_d_contact:.2e}; stop at "
              f"a_Hertz > {HZ_A_MAX:g} L, at the latest at eps = {EPS_MAX['Y']:.4f}", flush=True)
    elif LOAD_MODE == 'fig4':
        print(f'load: compression in {LOAD_DIRECTION} up to eps = {E_LOAD * EPS_MAX[LOAD_DIRECTION]} in {ninc} increments '
              f'({E_LOAD * EPS_MAX[LOAD_DIRECTION] / ninc:.2e} per increment), lateral nu = {NU_LAT[LOAD_DIRECTION]}')
    else:
        print(f'load (manual): total F - I =\n{E_LOAD * load_pattern}\nin {ninc} increments, '
              f'largest component per increment = {np.abs(macro_gradient_inc).max():.2e}')

discretization.get_macro_gradient_field_mugrid(
    macro_gradient_ij=macro_gradient_inc,
    macro_gradient_field_ijqxyz=macro_gradient_inc_field
)

_info['macro_gradient_inc']     = macro_gradient_inc
_info['norm_strain_fluc_field'] = []

# initial constitutive evaluation
constitutive_update()


# ============================================================================
# incremental loading — trust-region Newton-CG
# ============================================================================
sum_CG_its      = 0
sum_Newton_its  = 0
iteration_total = 0
start_time      = time.time()

# ====================================================================================================================================================










# history per increment (index 0 = undeformed state)
hist = {'eps_nominal': [0.0], 'P_load': [0.0], 'P_lat': [0.0], 'lateral_stretch': [1.0],
        'H': [np.zeros((dim, dim))], 'P': [np.zeros((dim, dim))]}   # full macro F - I and average P# ====================================================================================================================================================

# ============================================================================
# trust-region Newton: SOLVER = 'cg' as Martin's stefanus_2D_finite_strain_NeoHookean_TR.py (lines 189-623),
#                      SOLVER = 'direct' with a sparse direct solver (Martin, commit c41abc7)
# ============================================================================
#   unknowns x = (u, f): u = periodic fluctuation (all nodes), f = F_ll - 1 (only if LATERAL = 'exact', stored on
#   rank 0, scaled by 1 / F_SCALE). The trust region minimizes the total energy; stationarity in f is <P_ll> = 0.
#   load parameter t in [0, 1]: F_macro = I + t E_LOAD load_pattern (F_ll replaced by 1 + f if it is an unknown);
#   a failed trust-region solve halves the step, a success lets it grow back (x 2) up to 1 / ninc (Martin l. 586-624)
from NuMPI.Optimization import tr_newton_bounded      # NuMPI branch feat/tr_precond (precond, inner_stop)
comm        = discretization.communicator
rank0       = MPI.COMM_WORLD.rank == 0
LAT_UNKNOWN = LATERAL == 'exact' and LOAD_MODE == 'fig4'
u_work      = discretization.get_unknown_size_field(name='tr_u_work')
tr_in       = discretization.get_unknown_size_field(name='tr_in')
tr_out      = discretization.get_unknown_size_field(name='tr_out')
w_q         = xp.asarray(to_host(discretization.quadrature_weights))
nb_u        = u_work.s.size
V_total     = float(np.prod(discretization.nb_of_pixels_global) * float(w_q.sum()))
F_SCALE     = 1.0 / np.prod(discretization.nb_of_pixels_global)   # f = F_SCALE x_f (Martin l. 185)
INADMISSIBLE_ENERGY = 1e30                                       # finite: inf would give a nan TR ratio
tr_F_macro  = np.eye(dim)                                         # prescribed macro F of the current load step
tr_state    = {'hess_at': None, 'F_macro': np.eye(dim), 'cg': 0,    # hess_at: x of the last Hessian state (Martin's hess_at)
               'inadmissible': 0, 'last_inadmissible': ''}        # inverted trial points of the current load step

# third-medium regularization R = k_r (H^T W H - L^T W L / dim) in the voids only (HuHu-LuLu, Frederiksen et al. 2025)
USE_REG = VOID == 'tmc'
if USE_REG:
    k_r     = REG_ALPHA * cell_size[0] ** 2 * ((lam_matrix + 2.0 * mu_matrix / 3.0) if REG_MODULUS == 'K' else mu_matrix)
    hess_u  = discretization.get_displacement_hessian_size_field(name='reg_hess_u')
    HtH     = discretization.get_unknown_size_field(name='reg_HtH')
    lap_u   = discretization.get_displacement_laplacian_at_quad_field(name='reg_lap_u')
    LtL     = discretization.get_displacement_sized_field(name='reg_LtL')
    reg_x   = discretization.get_unknown_size_field(name='reg_x')
    not_gap = ~void_mask                                              # regularize only the third medium


def regularization(u_part):
    """R u for the flat fluctuation u_part (matrix-free, Martin l. 226-239)"""
    reg_x.s[...] = u_part.reshape(reg_x.s.shape)
    discretization.fft.communicate_ghosts(reg_x)
    discretization.apply_hessian_operator_to_vector_field_mugrid(u_inxyz=reg_x, hess_u_ijkqxyz=hess_u)
    hess_u.s[..., not_gap] = 0.0
    discretization.fft.communicate_ghosts(hess_u)
    discretization.apply_hessian_operator_transposed_to_vector_field_mugrid(hess_u_ijkqxyz=hess_u,
                                                                         nodal_field_inxyz=HtH, apply_weights=True)
    discretization.laplacian.apply(nodal_field=reg_x, quadrature_point_field=lap_u)
    lap_u.s[..., not_gap] = 0.0
    discretization.fft.communicate_ghosts(lap_u)
    discretization.laplacian.transpose(quadrature_point_field=lap_u, nodal_field=LtL,
                                       weights=discretization.quadrature_weights)
    return (k_r * (HtH.s - LtL.s.reshape(HtH.s.shape) / dim)).ravel()

def tr_split(x):
    if not LAT_UNKNOWN:
        return x, 0.0
    f = MPI.COMM_WORLD.bcast(float(x[nb_u]) if rank0 else None, root=0)
    return x[:nb_u], F_SCALE * f

def tr_join(u_part, f_part):                  # x, v: f in physical units (stretch)
    if LAT_UNKNOWN and rank0:
        return xp.concatenate([u_part, xp.asarray([f_part / F_SCALE])])
    return u_part.copy()

def tr_join_dual(u_part, g_f):                # gradient, H v: f component in dual units
    if LAT_UNKNOWN and rank0:
        return xp.concatenate([u_part, xp.asarray([g_f * F_SCALE])])
    return u_part.copy()

def sum_ll(field):
    """sum over the cell of w_q field_ll (global) = V <field_ll>"""
    return comm.sum(float(xp.einsum('q...,q->...', field.s[l, l] * JW if GRID_MAP else field.s[l, l], w_q).sum()))

def tr_evaluate(x):
    """F = F_macro + grad u at every quadrature point, then stress, energy and the SRI state"""
    u_part, f = tr_split(x)
    F_mac = tr_F_macro.copy()
    if LAT_UNKNOWN:
        F_mac[l, l] = 1.0 + f
    tr_state['F_macro'] = F_mac
    u_work.s[...] = u_part.reshape(u_work.s.shape)
    discretization.fft.communicate_ghosts(u_work)
    discretization.apply_gradient_operator_mugrid(u_inxyz=u_work, grad_u_ijqxyz=strain_fluc_field)
    total_strain_field.s[...] = pull(strain_fluc_field.s) + xp.asarray(F_mac)[:, :, None, None, None]
    constitutive_update()                     # raises RuntimeError for an inverted element

def tr_fun(x):
    """total energy and its gradient (B^T w P, sum w P_ll) -- Martin l. 340-358"""
    try:
        tr_evaluate(x)
    except RuntimeError as err:               # inverted element: inadmissible, the trust region shrinks
        tr_state['inadmissible'] += 1         # diagnostics: how often and where (printed per load step)
        tr_state['last_inadmissible'] = str(err).split(': use smaller')[0]
        set_F_identity()                      # Martin l. 294-297: the state of an inadmissible point is F = I
        constitutive_update()
        return INADMISSIBLE_ENERGY, xp.zeros_like(x)
    energy = comm.sum(float(xp.einsum('q...,q->...', energy_field.s[0, 0] * JW if GRID_MAP else energy_field.s[0, 0],
                                      w_q).sum()))
    if not np.isfinite(energy):
        return INADMISSIBLE_ENERGY, xp.zeros_like(x)
    P_grad = pushed(stress_field)             # adapted grid: B^T W [J_g P F_g^-T]
    discretization.fft.communicate_ghosts(P_grad)
    discretization.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=P_grad,
                                                             div_u_fnxyz=tr_out, apply_weights=True)
    g_u = tr_out.s.ravel().copy()
    if USE_REG:  # + 1/2 u.R u in the energy, R u in the gradient
        u_part, _ = tr_split(x)
        Ru = regularization(u_part)
        energy += 0.5 * comm.sum(float(xp.dot(u_part, Ru)))
        g_u += Ru
    return energy, tr_join_dual(g_u, sum_ll(stress_field))

def tr_hessp(x, v):
    """Hessian of the energy in (u, f) applied to v: dF = grad v_u + v_f e_ll -- Martin l. 364-385"""
    same_x = tr_state['hess_at'] is not None and bool(xp.array_equal(tr_state['hess_at'], x))
    if not MPI.COMM_WORLD.allreduce(same_x, op=MPI.LAND):                    # MPI: all ranks must agree
        tr_evaluate(x)
        tr_state['hess_at'] = x.copy()
    tr_state['cg'] += 1
    v_u, v_f = tr_split(v)
    tr_in.s[...] = v_u.reshape(tr_in.s.shape)
    discretization.fft.communicate_ghosts(tr_in)
    discretization.apply_gradient_operator_mugrid(u_inxyz=tr_in, grad_u_ijqxyz=dF_field)
    if GRID_MAP:
        dF_field.s[...] = pull(dF_field.s)
    if LAT_UNKNOWN:
        dF_field.s[l, l] += v_f
    dP_field.s[...] = sri_dP(dF_field.s, sri_state)
    dP_grad = pushed(dP_field)
    discretization.fft.communicate_ghosts(dP_grad)
    discretization.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=dP_grad,
                                                             div_u_fnxyz=tr_out, apply_weights=True)
    Hv = tr_out.s.ravel().copy()
    if USE_REG:
        Hv += regularization(v_u)
    return tr_join_dual(Hv, sum_ll(dP_field))

def tr_precond(r):
    """Green on u; the macro unknown scaled by 1 / (V mu_m) -- Martin l. 465-485"""
    tr_in.s[...] = r[:nb_u].reshape(tr_in.s.shape)
    M_fun_Green(tr_in, tr_out)
    if LAT_UNKNOWN and rank0:
        return xp.concatenate([tr_out.s.ravel().copy(), xp.asarray([float(r[nb_u]) / (V_total * F_SCALE ** 2)])])
    return tr_out.s.ravel().copy()


# NuMPI's trust region works on host (numpy) vectors: the fields are filled on the device inside tr_fun / tr_hessp /
# tr_precond, only the vectors cross (Martin l. 518-531). On the CPU xp.asarray and to_host do not copy.
def tr_fun_host(x_h):
    e_, g_ = tr_fun(xp.asarray(x_h))
    return e_, to_host(g_)


def tr_hessp_host(x_h, v_h):
    return to_host(tr_hessp(xp.asarray(x_h), xp.asarray(v_h)))


def tr_precond_host(r_h):
    return to_host(tr_precond(xp.asarray(r_h)))



def assemble_regularization():
    """R as a sparse matrix for the direct solver, element by element with the sparsity pattern of `assembly`"""
    H_a, L_a = [], []
    for c_, node_, offset_ in assembly.element_unknowns:
        reg_x.s[...] = 0.0
        reg_x.s[(c_, node_) + offset_] = 1.0
        discretization.fft.communicate_ghosts(reg_x)
        discretization.apply_hessian_operator_to_vector_field_mugrid(u_inxyz=reg_x, hess_u_ijkqxyz=hess_u)
        H_a.append(np.array(hess_u.s[(Ellipsis,) + (0,) * dim]))      # [i, j, k, q] in pixel 0
        discretization.laplacian.apply(nodal_field=reg_x, quadrature_point_field=lap_u)
        L_a.append(np.array(lap_u.s[(Ellipsis,) + (0,) * dim]))       # [i, 1, q]
    H_a, L_a = np.array(H_a), np.array(L_a)
    w_ = np.asarray(discretization.quadrature_weights)
    R_e = k_r * (np.einsum('bijkq,aijkq,q->ba', H_a, H_a, w_) - np.einsum('bilq,ailq,q->ba', L_a, L_a, w_) / dim)
    K_e = R_e[(slice(None), slice(None)) + (None,) * dim] * (phase_host == 1)   # [b, a, x, y]: voids only
    R = assembly.pattern.copy()
    R.data = np.bincount(assembly.position, weights=K_e.ravel(), minlength=assembly.pattern.nnz)
    return R

R_sparse = assemble_regularization() if (SOLVER == 'direct' and USE_REG) else None   # constant: assembled once

# start point of a load step with PREDICTOR = 'solid' (Martin) ==========================================================
# PRED_EPS: weight of the solids (x mu / mu_m) against 1 in the voids (setting at the top, --pred_eps)
# 'direct': the predictor matrix B^T W c B is factorised once; 'cg': the same system is solved matrix-free with CG and
#           the Green preconditioner of B^T W B (c = 1), on the CPU / GPU / with MPI like the trust-region CG
if PREDICTOR in ('solid', 'auto'):
    c_pred = np.choose(np.asarray(phase_host).astype(int), [PRED_EPS * mu_matrix, 1.0, PRED_EPS * CONTRAST])  # [x, y]
    c_pred_x = xp.asarray(c_pred)                                     # on the device of the fields
    pred_cdF = discretization.get_displacement_gradient_sized_field(name='pred_cdF')
    pred_rhs = discretization.get_unknown_size_field(name='pred_rhs')
    if SOLVER == 'direct':
        pred_solver = direct_solvers.symmetric_solver(DIRECT_SOLVER)
        pred_solver.factorise(assembly.assemble(lambda dG: push(pull(dG) * c_pred))[free][:, free])   # constant: once
    else:
        pred_du   = discretization.get_unknown_size_field(name='pred_du')
        pred_grad = discretization.get_displacement_gradient_sized_field(name='pred_grad')

        def pred_apply(x, Ax, c):
            """Ax = B^T W (c grad x): the predictor system matrix (c = c_pred_x) or its Green reference (c = 1)"""
            discretization.fft.communicate_ghosts(x)
            discretization.apply_gradient_operator_mugrid(u_inxyz=x, grad_u_ijqxyz=pred_grad)
            pred_grad.s[...] *= c
            discretization.fft.communicate_ghosts(pred_grad)
            discretization.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=pred_grad, div_u_fnxyz=Ax,
                                                                     apply_weights=True)
            discretization.fft.communicate_ghosts(Ax)

        def pred_reference_operator(input_field_inxyz, output_field_inxyz):
            """B^T W B (c = 1): what the Green preconditioner of the predictor inverts"""
            pred_apply(input_field_inxyz, output_field_inxyz, 1.0)

        pred_green = discretization.get_preconditioner_Green_mugrid(reference_material_data_ijkl=I4rt,
                                                                    operator=pred_reference_operator,
                                                                    name='pred_green')   # own field name: the
        # default name would overwrite the Green preconditioner of the trust-region CG

        def pred_prec(x, Px):
            discretization.fft.communicate_ghosts(x)
            discretization.apply_preconditioner_mugrid(preconditioner_Fourier_fnfnqks=pred_green,
                                                       input_nodal_field_fnxyz=x, output_nodal_field_fnxyz=Px)


def solid_predictor(dF_mac):
    """u increment du with dF_mac + grad du ~ 0 in the voids: min sum_q w_q c |dF_mac + grad du|^2 with c = 1 in the
    voids and PRED_EPS mu / mu_m in the solids. The cell average of grad du is 0, so the cell average of F is still
    the macro F: the solids take about dF_mac / (solid volume fraction)."""
    if GRID_MAP:                              # adapted grid: B^T W [J_g (c dF_mac) F_g^-T]
        pred_cdF.s[...] = push(xp.broadcast_to(xp.asarray(dF_mac)[:, :, None, None, None] * c_pred_x, pred_cdF.s.shape))
    else:
        pred_cdF.s[...] = xp.asarray(dF_mac)[:, :, None, None, None] * c_pred_x
    discretization.fft.communicate_ghosts(pred_cdF)
    discretization.apply_gradient_transposed_operator_mugrid(gradient_field_ijqxyz=pred_cdF, div_u_fnxyz=pred_rhs,
                                                             apply_weights=True)
    if SOLVER == 'direct':
        du = np.zeros(assembly.nb_unknowns)
        du[free] = pred_solver.solve(-to_host(pred_rhs.s).ravel()[free])
        return du
    pred_rhs.s[...] *= -1                     # 'cg': B^T W c B du = -B^T W c dF_mac (du: up to a constant, irrelevant)
    pred_du.s.fill(0)
    its = []
    try:
        Solvers.conjugate_gradients(comm=discretization.communicator, fc=discretization.field_collection,
                                    hessp=lambda x, Ax: pred_apply(x, Ax, c_pred_x), b=pred_rhs, x=pred_du,
                                    prec=pred_prec, rtol=PRED_TOL, atol=0.0, maxiter=PRED_MAXITER,
                                    callback=lambda it, fields: its.append(it))
    except Solvers.ConvergenceError:          # only a start point: the last iterate is good enough (the start-point
        pass                                  # check below halves the step if it inverts an element)
    tr_state['pred_its'] = len(its)
    return to_host(pred_du.s).ravel().copy()

def tr_hess(x):
    """Hessian of the energy in (u, f) as a sparse matrix: the u-u block assembled element by element from sri_dP,
    the lateral unknown f as one extra (bordered) row and column, H e_f from tr_hessp"""
    e_f = np.zeros_like(x)
    if LAT_UNKNOWN:
        e_f[nb_u] = 1.0
    column_f = tr_hessp(x, e_f)               # (also brings the SRI state to x)
    H = assembly.assemble(lambda dG: push(sri_dP(pull(dG), sri_state)))   # 'pixel': push, pull = identity
    if R_sparse is not None:
        H = H + R_sparse  # third-medium regularization (u-u block) TMC
    return sparse_assembly.bordered(H, column_f) if LAT_UNKNOWN else H

if HERTZ:
    # Martin: -sigma_yy (Cauchy) at the top row of quadrature points of the top substrate elements (Gauss: 0.11 h below
    # the surface, Lobatto: on it), at the current x of these points; compared with Hertz at the same load P = |<P_yy>| L
    hz_j_top  = round(hz_H / h_hz) - 1                                         # top row of substrate elements
    hz_q_top  = slice(6, 9)                                                    # top row of the 3 x 3 quadrature points
    _xi       = (np.asarray(to_host(discretization.quad_points_coord_parametric))[0, hz_q_top] + 1) / 2   # 0..1
    hz_N_edge = np.stack([2 * (_xi - 0.5) * (_xi - 1), 4 * _xi * (1 - _xi), 2 * _xi * (_xi - 0.5)])     # top edge
    hz_Xref   = hz_Xn + (to_host(grid_disp.s) if GRID_MAP else 0.0)            # reference positions of the nodes
    hz_hist, hz_status = [], 'reached the end of the load path before a_max'

    def hz_surface_pressure(u_flat, Fm, F, P):
        """current x and pressure -sigma_yy at the top quadrature points of the top substrate row, sorted by x"""
        pos = np.einsum('ij,jnxy->inxy', Fm, hz_Xref) + u_flat.reshape(hz_Xref.shape)   # current node positions
        xe = np.stack([pos[0, 0, :, hz_j_top + 1], pos[0, 1, :, hz_j_top + 1], np.roll(pos[0, 0, :, hz_j_top + 1], -1)])
        xe[2, -1] += Fm[0, 0] * hz_L                                           # periodic neighbour
        xs = np.einsum('ae,ai->ie', hz_N_edge, xe).ravel()                     # [element, xi] -> flat
        Fq, Pq = F[:, :, hz_q_top, :, hz_j_top], P[:, :, hz_q_top, :, hz_j_top]   # [i, j, 3, x]
        Jq = Fq[0, 0] * Fq[1, 1] - Fq[0, 1] * Fq[1, 0]
        p = -(np.einsum('jqx,jqx->qx', Pq[1], Fq[1]) / Jq).T.ravel()           # -(P F^T)_yy / J
        o = np.argsort(xs)
        return xs[o], p[o], pos

    def hz_compare(xs, p, xc, load):
        """Martin's comparison with Hertz at the same load, plus the force check int p dx / P (1 = the pressure read
        at the quadrature points carries exactly the applied load; > 1: stress oscillation, e.g. volumetric locking)"""
        a_H, p0_H = hz.hertz(load, hz_R, hz_Es) if load > 0 else (0.0, 0.0)
        near = np.abs(xs - xc) < 0.4 * hz_L                                    # around the indenter tip
        pc = np.clip(p, 0, None) * near
        r_ = dict(a_H=a_H, p0_H=p0_H, p_max=p.max(), a_mom=0.0, e_prof=np.nan, p_out=np.nan,
                  f_ratio=np.trapezoid(pc, xs) / load if load > 0 else np.nan)
        if pc.max() > 0:
            r_['a_mom'] = hz.halfwidth_from_profile(xs, pc)
        if a_H > 0:
            pH = hz.pressure(xs - xc, a_H, p0_H)
            r_['e_prof'] = np.sqrt(np.trapezoid((p - pH) ** 2 * near, xs) / np.trapezoid(pH ** 2, xs))
            outside = near & (np.abs(xs - xc) > 1.25 * a_H)
            r_['p_out'] = np.abs(p[outside]).max() / p0_H if outside.any() else 0.0
        return r_

    def hz_save():
        """all steps (hertz_tmc.npz, hertz_comparison.csv) and the comparison at the last step (summary.json)"""
        import json
        keys = [k_ for k_ in hz_hist[0] if k_ not in ('xs', 'p', 'pos', 'Fm')]
        data = {k_: np.array([hh[k_] for hh in hz_hist]) for k_ in keys}
        np.savez(data_folder_path + 'hertz_tmc.npz', **data,
                 xs=np.array([hh['xs'] for hh in hz_hist]), p=np.array([hh['p'] for hh in hz_hist]),
                 pos=np.array([hh['pos'] for hh in hz_hist]), Fm=np.array([hh['Fm'] for hh in hz_hist]),
                 phase=np.asarray(phase_host), Xref=hz_Xref[:, 0], R=hz_R, L=hz_L, h=h_hz, H=hz_H, G0=hz_G0, Es=hz_Es,
                 n=nnn, grid='mapped' if GRID_MAP else 'pixel', element=element_type, integration=INTEGRATION)
        cols = ['eps', 'load', 'a_H', 'a_mom', 'p0_H', 'p_max', 'e_prof', 'p_out', 'f_ratio', 'J_tm', 'its']
        np.savetxt(data_folder_path + 'hertz_comparison.csv', np.column_stack([data[c_] for c_ in cols]), delimiter=',',
                   fmt='%.8g', comments='', header='eps [-],P [mu L],a_Hertz [L],a_sim [L],p0_Hertz [mu],p_max [mu],'
                   'profile error [-],pressure outside [p0],int p dx / P [-],min J third medium [-],TR its')
        last = hz_hist[-1]
        ok_ = last['a_H'] > 0
        summary = dict(parameters={name_: globals()[name_] for _, name_, _, _ in SETTINGS} | dict(n=nnn, inc=ninc, R=hz_R),
                       derived=dict(h=h_hz, gap_rows=hz_gap_rows, G0=hz_G0, H=hz_H, E_star=hz_Es, k_r=k_r,
                                    eps_end=EPS_MAX['Y']),
                       status=hz_status, steps=len(hz_hist), tr_iterations=int(data['its'].sum()),
                       time_s=round(time.time() - start_time, 1),
                       last_step=dict(eps=last['eps'], P=last['load'], a_Hertz=last['a_H'], a_Hertz_over_h=last['a_H'] / h_hz,
                                      a_ratio=last['a_mom'] / last['a_H'] if ok_ else np.nan,
                                      p0_ratio=last['p_max'] / last['p0_H'] if ok_ else np.nan,
                                      profile_error=last['e_prof'], p_outside=last['p_out'], force_ratio=last['f_ratio'],
                                      min_J_third_medium=last['J_tm']))
        with open(data_folder_path + 'summary.json', 'w') as fh_:
            json.dump(summary, fh_, indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o))
        return summary, data

    def hz_figure(data):
        """Martin's 4-panel figure: contact zone, pressure profiles, a and p0 against P, errors against a / h"""
        from matplotlib import pyplot as plt
        from matplotlib.colors import ListedColormap
        CM = ListedColormap(['#b9c9dd', '#f4f4f4', '#b03a2e'])       # substrate, third medium, indenter
        n_, L_, h_, last = nnn, hz_L, h_hz, hz_hist[-1]
        phase_ = np.asarray(phase_host)
        fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
        pc_ = last['pos']                                            # 1. deformed contact zone at the last step
        q = np.empty((2, n_ + 1, n_ + 1)); a1, a2 = last['Fm'] @ [L_, 0], last['Fm'] @ [0, L_]
        q[:, :n_, :n_] = pc_; q[:, n_, :n_] = pc_[:, 0] + a1[:, None]; q[:, :n_, n_] = pc_[:, :, 0] + a2[:, None]
        q[:, n_, n_] = pc_[:, 0, 0] + a1 + a2
        ax = axs[0, 0]
        half = min(0.45 * L_, max(3 * last['a_H'], 1.3 * last['a_mom']))
        xc = last['Fm'][0, 0] * L_ / 2
        yt = np.interp(xc, q[0][:, round(hz_H / h_)], q[1][:, round(hz_H / h_)])
        ax.pcolormesh(q[0], q[1], phase_, cmap=CM, vmin=-0.5, vmax=2.5, edgecolors='0.35', lw=0.15)
        ax.set(xlim=(xc - half, xc + half), ylim=(yt - 0.4 * half, yt + 0.4 * half), xticks=[], yticks=[], aspect='equal',
               title=f'1. contact zone at the last step, P = {last["load"]:.4f} mu L\n'
                     'blue: substrate, grey: third medium, red: indenter')
        ins = ax.inset_axes([0.72, 0.6, 0.28, 0.4])
        ins.pcolormesh(q[0], q[1], phase_, cmap=CM, vmin=-0.5, vmax=2.5, edgecolors=(0, 0, 0, 0.15), lw=0.05)
        ins.add_patch(plt.Rectangle((xc - half, yt - 0.4 * half), 2 * half, 0.8 * half, fill=False, ec='k', lw=1))
        ins.set(xticks=[], yticks=[], aspect='equal')
        ax = axs[0, 1]                                               # 2. pressure profiles against Hertz
        ks = [k_ for k_ in range(len(hz_hist)) if hz_hist[k_]['a_H'] > h_]
        ks = sorted(set(ks[int(i_)] for i_ in np.linspace(0, len(ks) - 1, 4))) if ks else [len(hz_hist) - 1]
        for j_, k_ in enumerate(ks):
            col = plt.cm.viridis(j_ / max(1, len(ks) - 1))
            hh = hz_hist[k_]
            xx = np.linspace(-2 * half, 2 * half, 600)
            ax.plot(hh['xs'] - hh['Fm'][0, 0] * L_ / 2, hh['p'], '.-', ms=3, lw=1, color=col,
                    label=f'TMC, P = {hh["load"]:.4f} (a_Hertz = {hh["a_H"] / h_:.1f} h)')
            ax.plot(xx, hz.pressure(xx, hh['a_H'], hh['p0_H']), '--', color=col, lw=1.5)
        ax.set(xlim=(-half, half), xlabel='x / L (from the indenter tip)', ylabel='contact pressure / mu',
               title='2. pressure on the substrate (dots: TMC, dashed: Hertz at the same P)')
        ax.legend(fontsize=8)
        ax = axs[1, 0]                                               # 3. a and p0 against the load
        m = data['a_H'] > 0.5 * h_
        if m.any():
            Pg = np.logspace(np.log10(data['load'][m].min()), np.log10(data['load'].max()), 100)
            aH_, p0H_ = hz.hertz(Pg, hz_R, hz_Es)
            ax.loglog(Pg, aH_, 'k-', lw=2, label='Hertz a')
            ax.loglog(Pg, p0H_, 'k--', lw=2, label='Hertz p0')
            ax.loglog(data['load'][m], data['a_mom'][m], 'o', color='#0072B2', mfc='none', ms=4, label='TMC a (moments)')
            ax.loglog(data['load'][m], data['p_max'][m], 's', color='#D55E00', mfc='none', ms=4, label='TMC peak pressure')
            ax.axhline(h_, color='0.5', ls=':', lw=1, label='element size h')
        ax.set(xlabel='load per unit length P / (mu L)', ylabel='a / L   and   p0 / mu', title='3. half-width and peak pressure')
        ax.legend(fontsize=8)
        ax = axs[1, 1]                                               # 4. errors against the contact size in elements
        x_ = data['a_H'][m] / h_
        ax.axhspan(-5, 5, color='#d9f0d3', alpha=0.6, label='within 5 %')
        ax.plot(x_, 100 * (data['a_mom'][m] / data['a_H'][m] - 1), 'o-', ms=3, label='a / a_Hertz - 1')
        ax.plot(x_, 100 * (data['p_max'][m] / data['p0_H'][m] - 1), 's-', ms=3, label='p0 / p0_Hertz - 1')
        ax.plot(x_, 100 * data['e_prof'][m], '^-', ms=3, label='profile error ||p - p_Hertz|| / ||p_Hertz||')
        ax.plot(x_, 100 * data['p_out'][m], 'v-', ms=3, label='pressure outside 1.25 a_Hertz / p0_Hertz')
        ax.plot(x_, 100 * (data['f_ratio'][m] - 1), 'd-', ms=3, label='int p dx / P - 1 (force check)')
        ax.axhline(0, color='k', lw=1)
        vals = 100 * np.concatenate([data['a_mom'][m] / data['a_H'][m] - 1, data['p_max'][m] / data['p0_H'][m] - 1,
                                     data['e_prof'][m], data['p_out'][m], data['f_ratio'][m] - 1]) if m.any() else [0.0]
        ax.set(xlabel='a_Hertz / h (elements in the contact half-width)', ylabel='%',
               ylim=(max(-100, min(-20, 1.1 * np.nanmin(vals))), min(500, max(40, 1.1 * np.nanmax(vals)))),
               title='4. TMC against Hertz')
        ax.legend(fontsize=8)
        for a_ in axs.ravel()[1:]:
            a_.grid(alpha=0.3, which='both')
        fig.suptitle(f'Hertz contact with the third medium: {HZ_SHAPE} R = {hz_R:g} L, n = {n_}, '
                     f'{"mapped" if GRID_MAP else "pixel"} grid, {element_type}, {INTEGRATION}, nu = {HZ_NU:g}, indenter mu '
                     f'= {HZ_INDENTER_MU:g}, third medium mu = {TM_MU:g}, alpha = {REG_ALPHA:g} ({REG_MODULUS}), gap '
                     f'{hz_gap_rows} rows', fontsize=11)
        fig.tight_layout()
        fig.savefig(figure_folder_path + 'hertz_tmc.png', dpi=110)
        print(f'figure {figure_folder_path}hertz_tmc.png')
        plt.show()


def save_csv():
    """the stress-strain history so far -> CSV files (rank 0); called after every converged load step, so a run that is
    stopped (time limit, crash) keeps all converged steps"""
    H_all = np.array(hist['H']).reshape(-1, dim * dim)
    P_all = np.array(hist['P']).reshape(-1, dim * dim) * S_REF
    np.savetxt(data_folder_path + f'stress_strain_{LOAD_MODE}.csv', np.column_stack([np.arange(len(H_all)), H_all, P_all]),
               delimiter=',', fmt='%.8f', comments='',
               header='increment,H00,H01,H10,H11,P00 [MPa],P01 [MPa],P10 [MPa],P11 [MPa]')
    if LOAD_MODE == 'fig4':
        eps_ = np.array(hist['eps_nominal'])
        str_ = np.array(hist['lateral_stretch'])
        nu_ = np.zeros_like(eps_)
        nu_[1:] = (str_[1:] - 1.0) / eps_[1:]
        np.savetxt(data_folder_path + f'Fig4_finite_strain_{LOAD_DIRECTION}.csv',
                   np.column_stack([eps_, -np.array(hist['P_load']) * S_REF, np.array(hist['P_lat']) * S_REF, str_, nu_]),
                   delimiter=',', fmt='%.8f', comments='',
                   header=f'nominal strain eps_{LOAD_DIRECTION} [-],nominal stress [MPa],lateral stress [MPa],'
                          f'lateral stretch [-],nominal Poisson ratio [-]')


max_step, t_load, inc = 1.0 / ninc, 0.0, 0
min_step = max_step / MIN_STEP_DIV
if HERTZ:                                     # Martin: the step size comes from hz_nominal_step (in strain)
    max_step, min_step = 1.0, hz_d_contact / EPS_MAX['Y'] / MIN_STEP_DIV
d_t      = max_step
loc_x, loc_y = discretization.fft.subdomain_locations                     # MPI: offset of this rank's part of the grid
n_x, n_y     = u_work.s.shape[-2:]
u_noise  = np.random.default_rng(1).standard_normal(u_work.s.shape[:2] + tuple(discretization.nb_of_pixels_global))
x_cur    = to_host(tr_join(xp.asarray(IMPERFECTION * h_x * u_noise[:, :, loc_x:loc_x + n_x, loc_y:loc_y + n_y].ravel()),
                           0.0))                                            # host vector (NuMPI)
imperfection_used = IMPERFECTION              # an imperfection that inverts an element at F = I (adapted grid +
for _ in range(6):                            # Gauss-Lobatto, large n) is scaled down by 10 until the start is admissible
    try:
        tr_evaluate(xp.asarray(x_cur))
        break
    except RuntimeError as err:
        x_cur = x_cur * 0.1
        imperfection_used *= 0.1
        if rank0:
            print(f'imperfection {imperfection_used * 10:g} pixel sizes inverts an element at F = I '
                  f'({str(err).split(": use smaller")[0]}) -> scaled down to {imperfection_used:g}', flush=True)
while t_load < 1.0 - 1e-12:
    d_t = min(d_t, 1.0 - t_load)
    if HERTZ:                                 # Martin's load path: nominal step at this strain, and stop just before
        eps_now_ = t_load * EPS_MAX['Y']      # the gap closes (0.9 G0 / L) once
        d_t = min(d_t, hz_nominal_step(eps_now_) / EPS_MAX['Y'])
        if eps_now_ < 0.9 * hz_EPS_C - 1e-12:
            d_t = min(d_t, (0.9 * hz_EPS_C - eps_now_) / EPS_MAX['Y'])
    tr_F_macro[...] = np.eye(dim) + (t_load + d_t) * E_LOAD * load_pattern
    tr_state['hess_at'], tr_state['cg'] = None, 0
    tr_state['pred_its'], pred_used = 0, False
    tr_state['inadmissible'], tr_state['last_inadmissible'] = 0, ''

    def solid_start():                        # start point with the 'solid' predictor (host vector)
        dF_mac = d_t * E_LOAD * load_pattern
        if LAT_UNKNOWN:
            dF_mac[l, l] = 0.0                # the lateral stretch is an unknown: it starts at its last value
        u_old, f_old = tr_split(x_cur)
        return to_host(tr_join(xp.asarray(u_old + solid_predictor(dF_mac)), f_old))

    x_start = x_cur                           # 'affine' / 'auto': last converged u with the new macro F
    if PREDICTOR == 'solid':
        x_start, pred_used = solid_start(), True
    try:                                      # start point inverted?
        tr_evaluate(xp.asarray(x_start))      # (then the solvers would see gradient 0 and report 'converged')
    except RuntimeError as err:
        start_err = err
        if PREDICTOR == 'auto':               # 'auto': the affine start point inverts an element -> 'solid' predictor
            x_start, pred_used = solid_start(), True
            try:
                tr_evaluate(xp.asarray(x_start))
                start_err = None
            except RuntimeError as err2:
                start_err = err2
        if start_err is not None:
            d_t *= 0.5
            if rank0:
                print(f'  t = {t_load + 2 * d_t:.4f}: start point inadmissible ({start_err}) -> halve the step to '
                      f'{d_t * E_LOAD * EPS_MAX.get(LOAD_DIRECTION, 1.0):.2e}', flush=True)
            if d_t < min_step:
                if rank0:
                    print('  step below min_step: stopping', flush=True)
                break
            continue
    if SOLVER == 'cg':
        res = tr_newton_bounded(tr_fun_host, x_start, tr_hessp_host, precond=tr_precond_host, gtol=GTOL_ABS,
                                maxiter=TR_MAXITER, delta0=TR_DELTA0, delta_max=TR_DELTA_MAX, inner_stop='energy',
                                inner_delay=10, inner_tol=TR_INNER_TOL, inner_tau=TR_INNER_TAU, comm=MPI.COMM_WORLD,
                                disp=rank0)
        sum_CG_its += tr_state['cg']
        solver_info = f'CG its {tr_state["cg"]}' + (f', predictor CG its {tr_state["pred_its"]}' if pred_used else '')
    else:
        res = solvers_nonlinear.trust_region_exact(tr_fun, x_start, tr_hess, gtol=GTOL_ABS, maxiter=TR_MAXITER,
                                                   delta0=TR_DELTA0, delta_max=TR_DELTA_MAX, fixed=fixed,
                                                   solver=direct, disp=rank0)
        sum_CG_its += res.nfactorisations    # (direct solver: factorisations instead of CG iterations)
        solver_info = (f'factorisations {res.nfactorisations}, negative eigenvalues {res.negative_eigenvalues}'
                       + (', solid predictor' if pred_used and PREDICTOR == 'auto' else ''))
    if tr_state['inadmissible']:              # (both solvers) inverted trial points that the trust region rejected
        solver_info += f', inverted trial points {tr_state["inadmissible"]}'
    sum_Newton_its += res.nit
    ok = bool(res.success) and res.fun < 0.5 * INADMISSIBLE_ENERGY
    if not ok:                                # keep x_cur (last converged state), halve the step
        d_t *= 0.5
        if rank0:
            print(f'  t = {t_load + 2 * d_t:.4f}: trust region failed ({res.message}) -> halve the step to '
                  f'{d_t * E_LOAD * EPS_MAX.get(LOAD_DIRECTION, 1.0):.2e} | inverted trial points: '
                  f'{tr_state["inadmissible"]}' + (f', last: {tr_state["last_inadmissible"]}'
                                                   if tr_state['inadmissible'] else ''), flush=True)
        if d_t < min_step:
            if rank0:
                print('  step below min_step: stopping', flush=True)
            break
        continue
    t_load += d_t
    x_cur   = np.asarray(res.x).copy()
    x_dev   = xp.asarray(x_cur)
    tr_fun(x_dev)                             # fields (stress, F) at the converged state
    u_part, _ = tr_split(x_dev)
    displacement_fluctuation_field.s[...] = u_part.reshape(displacement_fluctuation_field.s.shape)
    iteration_total += 1
    if save_per_it:                            # fields of every converged load step
        for name_, arr_ in (('displacement_fluctuation_field', to_host(displacement_fluctuation_field.s.mean(axis=1))),
                            ('energy_field', to_host(energy_field.s[0, 0].mean(axis=0))),
                            ('stress_field', to_host(stress_field.s.mean(axis=2)))):       # saved from the host
            save_npy(data_folder_path + f'{name_}_inc{inc}.npy', arr_,
                     tuple(discretization.fft.subdomain_locations),  # MPI: true offsets (..._no_buffers is +1)
                     tuple(discretization.nb_of_pixels_global), MPI.COMM_WORLD)
    total_macro_gradient = tr_state['F_macro'] - np.eye(dim)
    P_avg = average_P()
    hist['eps_nominal'].append(-total_macro_gradient[k, k])
    hist['P_load'].append(P_avg[k, k])
    hist['P_lat'].append(P_avg[l, l])
    hist['lateral_stretch'].append(1.0 + total_macro_gradient[l, l])
    hist['H'].append(total_macro_gradient.copy())
    hist['P'].append(P_avg.copy())
    if HERTZ:                                 # pressure on the substrate surface against Hertz at the same load
        F_h, P_h = to_host(total_strain_field.s), to_host(stress_field.s)
        hz_load  = -P_avg[1, 1] * hz_L                                       # load per unit length P = |<P_yy>| L
        hz_xs, hz_p, hz_pos = hz_surface_pressure(to_host(u_part), tr_state['F_macro'], F_h, P_h)
        hz_c     = hz_compare(hz_xs, hz_p, tr_state['F_macro'][0, 0] * hz_L / 2, hz_load)
        hz_J_tm  = float((F_h[0, 0] * F_h[1, 1] - F_h[0, 1] * F_h[1, 0])[:, np.asarray(phase_host) == 1].min())
        hz_hist.append(dict(eps=hist['eps_nominal'][-1], load=hz_load, P_xx=P_avg[0, 0], J_tm=hz_J_tm, its=res.nit, **hz_c,
                            xs=hz_xs, p=hz_p, pos=hz_pos[:, 0].copy(), Fm=tr_state['F_macro'].copy()))
    if rank0:
        if HERTZ:
            print(f'inc {inc:3d} eps {hist["eps_nominal"][-1]:.5f} | P = {hz_load:.3e} | a: Hertz {hz_c["a_H"]:.4f}, sim '
                  f'{hz_c["a_mom"]:.4f} | p0: Hertz {hz_c["p0_H"]:.4f}, sim {hz_c["p_max"]:.4f} | profile error '
                  f'{hz_c["e_prof"]:.3f} | int p dx / P {hz_c["f_ratio"]:.3f} | min J third medium {hz_J_tm:.1e} | '
                  f'TR its {res.nit}, {solver_info} | {time.time() - start_time:.0f} s', flush=True)
        elif LOAD_MODE == 'fig4':
            print(f'inc {inc:3d}  eps = {hist["eps_nominal"][-1]:.5f} (step {d_t * E_LOAD * EPS_MAX[LOAD_DIRECTION]:.4f}) | '
                  f'nominal stress = {-P_avg[k, k] * S_REF:.6f} MPa | lateral stress = {P_avg[l, l] * S_REF:+.2e} MPa '
                  f'({abs(P_avg[l, l] / P_avg[k, k]):.2%} of axial) | TR its {res.nit}, {solver_info}',
                  flush=True)
        else:
            print(f'inc {inc:3d}  t = {t_load:.4f} | F - I = {np.array2string(total_macro_gradient.ravel(), precision=5)} | '
                  f'P [MPa] = {np.array2string(P_avg.ravel() * S_REF, precision=6)} | TR its {res.nit}, '
                  f'{solver_info}', flush=True)
        save_csv()                            # CSV after every converged step (survives a time limit)
        if HERTZ:
            hz_save()

    if plot_load_cases and discretization.communicator.size == 1 and DEVICE == 'cpu':
        from matplotlib import pyplot as plt
        L_cell = np.diag(domain_size)
        u_unit_cell.s[0] = displacement_fluctuation_field.s[0] / domain_size[0]
        u_unit_cell.s[1] = displacement_fluctuation_field.s[1] / domain_size[1]
        if GRID_MAP:                          # grid nodes moved by d_g (normalised like the fluctuation)
            grid_unit = discretization.get_unknown_size_field(name='grid_displacement_unit')
            grid_unit.s[0] = grid_disp.s[0] / domain_size[0]
            grid_unit.s[1] = grid_disp.s[1] / domain_size[1]
        x_plot_ixyz = visualization_utils.get_deformed_grid_coords_two_dim(
            discretization, macro_gradient_ij=np.linalg.inv(L_cell) @ total_macro_gradient @ L_cell,
            displacement_fluctuation=u_unit_cell, grid_nodes_displacement_inxyz=grid_unit if GRID_MAP else None)
        visualization_utils.plot_field_on_grid(coordinates_for_plot=x_plot_ixyz, field_to_plot=phase_field.s[0, 0],
                                               name=f'TR, increment {inc + 1}, eps = {hist["eps_nominal"][-1]:.4f}')
        plt.gcf().savefig(figure_folder_path + f'deformed_inc{inc:03d}.png', dpi=150)   # save the deformed cell
        plt.close('all')

    inc += 1
    d_t = min(2.0 * d_t, max_step)
    if HERTZ and hz_hist[-1]['a_H'] > HZ_A_MAX * hz_L:
        hz_status = 'reached a_max'
        break
if HERTZ and hz_status != 'reached a_max' and t_load < 1.0 - 1e-12:
    hz_status = 'stopped: load step too small'
# ============================================================================
# timing and summary
# ============================================================================
end_time     = time.time()
elapsed_time = end_time - start_time

_info['sum_Newton_its']  = sum_Newton_its
_info['sum_CG_its']      = sum_CG_its
_info['iteration_total'] = iteration_total
_info['elapsed_time']    = elapsed_time

if discretization.communicator.rank == 0:
    print('=' * 70)
    print(f'element_type     : {element_type} | integration: {INTEGRATION} | tangent: {SRI_TANGENT} | material: {MATERIAL}')
    print(f'number_of_pixels : {number_of_pixels}  (cells {CELLS[0]} x {CELLS[1]}, imperfection {IMPERFECTION:g}, '
          f'grid {GRID})')
    print(f'solver           : {SOLVER}' + (f' (direct solver: {direct.name}, void: {VOID})' if SOLVER == 'direct'
                                             else f' (preconditioner: {preconditioner_type}, void: {VOID})'))
    print(f'MPI processes    : {MPI.COMM_WORLD.size}')
    print(f'device           : {DEVICE}')
    print(f'Total CG its     : {sum_CG_its}' if SOLVER == 'cg' else f'Total factorisations: {sum_CG_its}')
    print(f'Total TR its     : {sum_Newton_its}  (trust-region Newton iterations)')
    print(f'Elapsed time     : {elapsed_time:.2f} s  ({elapsed_time / 60:.2f} min)')
    np.savez(data_folder_path + 'info_log_final.npz', **_info)

    # ------------------------------------------------------------------------
    # all load modes: full macro F - I and average P per increment -> CSV
    # ------------------------------------------------------------------------
    save_csv()                                # (also written after every step; here once more for runs without steps)
    print(f'saved {data_folder_path}stress_strain_{LOAD_MODE}.csv   (H = F - I macro, P = 1st Piola-Kirchhoff average)')

if HERTZ and discretization.communicator.rank == 0:
    if not hz_hist:
        print(f'{hz_status}: no converged load step')
    else:
        hz_summary, hz_data = hz_save()
        ls_ = hz_summary['last_step']
        print(f'{hz_status} | last step: a/a_Hertz {ls_["a_ratio"]:.3f}, p0/p0_Hertz {ls_["p0_ratio"]:.3f}, profile error '
              f'{ls_["profile_error"]:.3f}, pressure outside {ls_["p_outside"]:.3f} p0, int p dx / P '
              f'{ls_["force_ratio"]:.3f} (a_Hertz = {ls_["a_Hertz_over_h"]:.1f} h) | saved {data_folder_path}')
        if plot_fig4:
            hz_figure(hz_data)

if discretization.communicator.rank == 0 and LOAD_MODE == 'fig4' and not HERTZ:
    # ------------------------------------------------------------------------
    # Fig. 4 data: nominal strain / nominal stress (compression > 0) -> CSV
    # ------------------------------------------------------------------------
    eps_nom    = np.array(hist['eps_nominal'])
    stress_MPa = -np.array(hist['P_load']) * S_REF               # nominal stress = -P_kk (1st Piola-Kirchhoff)
    lat_MPa    = np.array(hist['P_lat']) * S_REF                 # should be ~0 (free lateral side)
    stretch    = np.array(hist['lateral_stretch'])
    nu_nom     = np.zeros_like(eps_nom)
    nu_nom[1:] = (stretch[1:] - 1.0) / eps_nom[1:]               # nominal Poisson ratio ('exact': computed; 'simple': = NU_LAT)
    print(f'saved {data_folder_path}Fig4_finite_strain_{LOAD_DIRECTION}.csv')   # (written by save_csv)
    if len(eps_nom) > 1:
        print(f'initial slope = {stress_MPa[1] / eps_nom[1]:.4f} MPa | secant slope at eps = {eps_nom[-1]:.4f}: '
              f'{stress_MPa[-1] / eps_nom[-1]:.4f} MPa | max |lateral / axial stress| = '
              f'{np.max(np.abs(lat_MPa[1:] / stress_MPa[1:])):.2%}')
    else:
        print('no converged load step')

    if plot_fig4:
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4.2))
        x_top = max(EPS_MAX[LOAD_DIRECTION], eps_nom.max())
        y_seen = [stress_MPa.max()]
        # digitised paper curves (whole range, also after the critical point), line styles as in the paper
        paper_file = os.path.join(file_folder_path, 'exp_data', PAPER_CSV)
        paper_styles = {'experiment': ('k-', 'paper Exp.'),
                        'periodic': ('r-.', 'paper Sim. periodic'),
                        'finite size': ('b--', 'paper Sim. finite size')}
        if os.path.isfile(paper_file):
            import csv

            with open(paper_file, encoding='utf-8') as fh:  # columns: direction, curve, eps, stress_MPa
                paper_rows = list(csv.reader(line for line in fh if not line.startswith('#')))[1:]
            for curve in PAPER_CURVES:
                e_p, s_p = np.array([(float(r[2]), float(r[3])) for r in paper_rows
                                     if r[0] == LOAD_DIRECTION and r[1] == curve]).T
                ax.plot(e_p, s_p, paper_styles[curve][0], lw=1.2, label=paper_styles[curve][1] + ' (digitised)')
                y_seen.append(s_p[e_p <= x_top].max())
        else:
            print(f'paper curves not plotted: {paper_file} not found')
        if PLOT_PAPER_SLOPES:
            for (name, slope), style in zip(PAPER_SLOPE_MPA[LOAD_DIRECTION].items(), ['k:', 'r:']):
                ax.plot(eps_nom, slope * eps_nom, style, lw=1, label=f'paper {name} (initial slope, digitised)')
        ax.plot(eps_nom, stress_MPa, 'o-', color='tab:green', ms=3,
                label=f'muFFTTO finite strain ({number_of_pixels[0]}x{number_of_pixels[1]}, {CELLS[0]}x{CELLS[1]} cells, '
                      f'{element_type}, {INTEGRATION}, {MATERIAL}' + (', adapted grid)' if GRID_MAP else ')'))
        ax.axvline(EPS_CR[LOAD_DIRECTION], color='k', ls=':', lw=1)  # eps_cr, dotted as in the paper
        ax.set_xlim(0, x_top)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.002))  # y ticks every 0.002 MPa (as small strain)
        ax.set_ylim(0, max(Y_MAX_MPA[LOAD_DIRECTION], 1.05 * max(y_seen)))  # fixed top, grows if a curve is higher
        ax.set_xlabel(rf'Nominal strain, $\varepsilon_{LOAD_DIRECTION}$')
        ax.set_ylabel('Nominal stress (MPa)')
        ax.set_title(f'Fig. 4{"a" if LOAD_DIRECTION == "X" else "b"}: uniaxial compression in {LOAD_DIRECTION} '
                     f'(dotted: eps_cr = {EPS_CR[LOAD_DIRECTION]})', fontsize=10)
        ax.legend(fontsize=7, loc='upper left')
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figure_folder_path + f'Fig4_finite_strain_{LOAD_DIRECTION}.png', dpi=200)
        plt.show()