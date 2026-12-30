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
overlap_check   = True     # after every load step: do solid parts overlap across a closed void (contact not transmitted)? Geometric
                           #   check on the deformed node positions, independent of det F at the quadrature points. Writes
                           #   overlap.csv, state_last.npz, state_first_overlap.npz (deformed nodes); serial runs only.
                           #   It only measures, the solution is not changed. Command line: --no-overlap_check
plot_fig4 = True           # plot nominal stress vs nominal strain at the end (comparison with paper Fig. 4)
MATERIAL = 'paper'     # 'paper' = Li & Rudykh (2019): contrast 1000, Lambda/mu 1000
                            # 'simplified' = contrast 10, Lambda/mu 100 (Martin's report: -3.5 % before buckling,
                            #               <= 1 % after, at 128 px; much cheaper CG). NOT the paper's material!
MATERIAL_LAW = 'neo_hooke'  # 'neo_hooke'     = Li & Rudykh (2019) Eq. 1: mu/2 (F:F - 2) - mu ln J + lam/2 (ln J)^2 (as before)
                            # 'neo_hooke_iso' = Bluhm et al. (2021) Eq. 3 = Frederiksen et al. (2025) Eq. 1, plane strain:
                            #                   K/2 (ln J)^2 + mu/2 (J^(-2/3) (F:F + 1) - 3), K = lam + 2 mu / 3
                            #                   (same small-strain stiffness). Command line: --material_law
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
REG_EXP_J     = False       # 'tmc': True = regularization times exp(-5 det F) at every quadrature point (Bluhm Eq. 9, Frederiksen
                            #   Eq. 6): full strength only where the third medium is compressed. The factor is iterated in every load
                            #   step until the equilibrium with its own factor is reached (REG_EXP_ITS times at most).
                            #   False = constant k_r (as before). Command line: --reg_exp_j; only with SOLVER = 'direct'
REG_EXP_ITS   = 30          # REG_EXP_J: updates of the factor per load step at most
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
# PREDICTOR = 'extrapolate' (command line: --predictor extrapolate): the last load step is continued linearly, u + (u - u_prev) d_t /
#   d_prev, if this inverts no element ('solid' otherwise). The first step is 1 / 64 of the nominal one ('solid' start point).
#   Same equations and tolerance as the others, but far fewer iterations (composite, adapted grid: ~5 instead of ~200 per step)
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
                            # 'cshape'    = C-shape contact benchmark (Frederiksen et al. 2025, Table 4): settings CS_... below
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
# C-shape test (GEOMETRY = 'cshape' only): benchmark of Frederiksen et al. (2025), CMAME 436, 117595, Sec. 2.3.1 ========
#   Two cantilever arms (length L, thickness 0.1 L, height L/2) fixed at the left edge; the mean u_y on the last 0.05 L of
#   the upper edge is prescribed. The arm tip touches the lower arm at about -0.3 L, bends it and slides on it. Compared:
#   u_y of point A (lower right corner) with Table 4 = Lagrange-multiplier contact and the TMC of the paper.
#   -n = elements along L (paper: 40, multiple of 20), -inc = nominal load steps. Lengths in units of L, moduli in mu.
CS_SETTINGS    = 'paper'   # 'paper' = everything as in the paper (Table 3): alpha 1e-6 with K, REG_EXP_J, third medium
                           #   1e-7 with the same nu, Gauss-Lobatto, full integration, MATERIAL_LAW 'neo_hooke_iso', nu 0.4
                           # 'own'   = only the geometry; material law, regularization, third medium, element and
                           #   integration as set above / on the command line
CS_UD          = -0.6      # final prescribed displacement / L (paper: -0.6 = closing, 0.5 = opening)
CS_NU          = 0.4       # Poisson ratio of the arms (paper: 0.4)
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
    ('--material_law',      'MATERIAL_LAW',      ['neo_hooke', 'neo_hooke_iso'], 'strain energy (iso: J^(-2/3) split, 2021/2025 papers)'),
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
    ('--reg_exp_j',         'REG_EXP_J',         bool,                      "'tmc': regularization times exp(-5 det F)"),
    ('--reg_exp_its',       'REG_EXP_ITS',       int,                       "'tmc': updates of exp(-5 det F) per step at most"),
    ('--lateral',           'LATERAL',           ['exact', 'simple'],       "lateral side free ('exact') or prescribed nu"),
    # solver
    ('--solver',            'SOLVER',            ['direct', 'cg'],          "'direct' (serial CPU) or 'cg' (MPI / GPU)"),
    ('--device',            'DEVICE',            ['cpu', 'gpu'],            "'gpu' only with --solver cg"),
    ('--direct_solver',     'DIRECT_SOLVER',     ['auto', 'scipy', 'mumps', 'cudss'], "'direct' only: backend"),
    ('--predictor',         'PREDICTOR',         ['default', 'solid', 'auto', 'affine', 'extrapolate'],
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
    ('--geometry',          'GEOMETRY',          ['composite', 'hertz', 'cshape'],
                                                                            "'composite' (Fig. 4), 'hertz' or 'cshape' contact test"),
    ('--hz_shape',          'HZ_SHAPE',          ['arc', 'ball'],           "'hertz': indenter surface"),
    ('--hz_R',              'HZ_R',              float,                     "'hertz': indenter radius / L (None: 1 arc, 0.25 ball)"),
    ('--hz_gap',            'HZ_GAP',            float,                     "'hertz': initial gap at the tip / L"),
    ('--hz_nu',             'HZ_NU',             float,                     "'hertz': Poisson ratio of substrate and indenter"),
    ('--hz_indenter_mu',    'HZ_INDENTER_MU',    float,                     "'hertz': indenter mu / substrate mu"),
    ('--hz_a_max',          'HZ_A_MAX',          float,                     "'hertz': stop when a_Hertz > this (x L)"),
    ('--cs_settings',       'CS_SETTINGS',       ['paper', 'own'],          "'cshape': all settings of the paper, or your own"),
    ('--cs_uD',             'CS_UD',             float,                     "'cshape': final prescribed displacement / L"),
    ('--cs_nu',             'CS_NU',             float,                     "'cshape': Poisson ratio of the arms"),
    ('--load_mode',         'LOAD_MODE',         ['fig4', 'manual'],        "'fig4' uniaxial compression or 'manual'"),
    ('--direction',         'LOAD_DIRECTION',    ['X', 'Y'],                "'X' = Fig. 4(a), 'Y' = Fig. 4(b)"),
    ('--e_load',            'E_LOAD',            float,                     'scales the total macro load'),
    # output
    ('--plot_load_cases',   'plot_load_cases',   bool,                      'deformed cell after every step (serial CPU)'),
    ('--overlap_check',     'overlap_check',     bool,                      'check after every step if solid parts overlap'),
    ('--plot_fig4',         'plot_fig4',         bool,                      'Fig. 4 plot at the end (hertz, cshape: comparison)'),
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
CSHAPE      = GEOMETRY == 'cshape'
if CSHAPE:                                    # C-shape benchmark (Frederiksen et al. 2025)
    if SOLVER != 'direct':
        raise RuntimeError('--geometry cshape: only with --solver direct')
    cs_forced = [('VOID', 'tmc'), ('LATERAL', 'simple'), ('LOAD_MODE', 'manual'), ('LOAD_DIRECTION', 'Y'), ('CELLS', (1, 1)),
                 ('IMPERFECTION', 0.0), ('E_LOAD', 1.0), ('GRID', 'pixel'), ('PREDICTOR', 'affine'), ('NU_MODE', 'skip')]
    if CS_SETTINGS == 'paper':                # Table 3 and Sec. 2.3.1; lam / mu = 2 nu / (1 - 2 nu) in both phases
        cs_forced += [('REG_ALPHA', 1e-6), ('REG_MODULUS', 'K'), ('REG_EXP_J', True), ('TM_MU', 1e-7), ('CS_NU', 0.4),
                      ('TM_LAM_OVER_MU', 2 * 0.4 / (1 - 2 * 0.4)), ('element_type', 'biquadratic_rectangle_lobatto'),
                      ('INTEGRATION', 'full'), ('MATERIAL_LAW', 'neo_hooke_iso')]
    for name_, val_ in cs_forced:
        if globals()[name_] != val_ and name_ not in ('NU_MODE', 'PREDICTOR') and MPI.COMM_WORLD.rank == 0:
            print(f'--geometry cshape: {name_} = {globals()[name_]} -> {val_}', flush=True)
        globals()[name_] = val_
    if element_type == 'bilinear_rectangle':
        raise RuntimeError('--geometry cshape: Q2 elements only')
    if nnn % 20:
        raise ValueError('--geometry cshape: -n must be a multiple of 20 (arm thickness 0.1 L, loaded edge 0.05 L)')
if REG_EXP_J and SOLVER != 'direct':
    raise RuntimeError('--reg_exp_j: only with --solver direct')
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
elif CSHAPE:
    # C-shape: nnn x nnn/2 elements + nnn/40 columns of third medium at the open right side (as Fig. 4 / 5 of the paper) +
    # one empty column and row without any material: they cut the periodicity (nothing touches the periodic copies)
    L_REF, S_REF     = 1.0, 1.0                   # lengths in units of L, stresses in units of mu of the arms
    CS_L_MM          = 4.0                        # paper: L = 4 mm (only for the comparison with Table 4)
    LAM_OVER_MU      = 2 * CS_NU / (1 - 2 * CS_NU)
    CONTRAST         = 1.0
    MU_VOID          = TM_MU
    cs_nv            = max(1, round(nnn / 40))
    cell_size        = [1.0, 1.0]                 # characteristic length of k_r = alpha L^2 (...)
    number_of_pixels = (nnn + cs_nv + 1, nnn // 2 + 1)
    h_x = h_y        = 1.0 / nnn
    domain_size      = [number_of_pixels[0] * h_x, number_of_pixels[1] * h_y]
    dim              = len(domain_size)
    if MPI.COMM_WORLD.rank == 0:
        print(f'C-shape test (Frederiksen et al. 2025): {nnn} x {nnn // 2} elements, settings: {CS_SETTINGS} | {element_type}, '
              f'{INTEGRATION}, {MATERIAL_LAW}, nu {CS_NU:g} | third medium mu {TM_MU:g}, lambda/mu {TM_LAM_OVER_MU:g}, alpha '
              f'{REG_ALPHA:g} (k_r with {REG_MODULUS}{", times exp(-5 det F)" if REG_EXP_J else ""}) | u_D = {CS_UD:g} L in '
              f'{ninc} steps', flush=True)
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
                     ('_kK' if VOID == 'tmc' and REG_MODULUS == 'K' else '') + ('_expJ' if REG_EXP_J else '') + \
                     ('_iso' if MATERIAL_LAW == 'neo_hooke_iso' else '') + \
                     (('_mapped' if GRID == 'adapted' else '_pixel') if HERTZ else
                      ('_adapted' if GRID == 'adapted' else '')) + \
                     {'biquadratic_rectangle': '', 'bilinear_rectangle': '_Q1',
                      'biquadratic_rectangle_lobatto': '_Q2L'}[element_type] + (f'_{RUN_TAG}' if RUN_TAG else '')
solver_tag         = preconditioner_type if SOLVER == 'cg' else 'direct'     # folder: ..._Green_... or ..._direct_...
case_name          = (f'hertz_{HZ_SHAPE}_R{hz_R:g}_n{nnn}_nu{HZ_NU:g}_ind{HZ_INDENTER_MU:g}_gap{HZ_GAP:g}_{INTEGRATION}'
                      if HERTZ else f'cshape_n{nnn}_nu{CS_NU:g}_uD{CS_UD:g}_{INTEGRATION}'
                      if CSHAPE else   # composite: the folder names as before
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
elif CSHAPE:
    # 0 = arms, 1 = third medium, 3 = empty (no material)
    geometry_ID = 'cshape'
    cs_Xn   = to_host(discretization.get_nodal_points_coordinates().s)              # [dim, node, x, y]
    _i, _j  = np.meshgrid(np.arange(number_of_pixels[0]), np.arange(number_of_pixels[1]), indexing='ij')
    _t      = nnn // 10                                                             # arm thickness 0.1 L
    phase_host = np.ones(number_of_pixels)
    phase_host[(_i < nnn) & ((_i < _t) | (_j < _t) | (_j >= nnn // 2 - _t))] = 0
    phase_host[(_i >= nnn + cs_nv) | (_j >= nnn // 2)] = 3
    cs_empty = xp.asarray(phase_host == 3)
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
    if CSHAPE:                                # Q2: the 3x3 points have different weights, the energy needs the same ones
        w_ = xp.asarray(to_host(discretization.quadrature_weights))[:, None, None]
        return (A * w_).sum(axis=2, keepdims=True) / w_.sum()
    return A.mean(axis=2, keepdims=True)


if INTEGRATION == 'sri' and element_type != 'bilinear_rectangle' and not GRID_MAP and not CSHAPE and MPI.COMM_WORLD.rank == 0:
    print('WARNING: sri with Q2 on the pixel grid: the plain element mean ignores the quadrature weights, so the gradient is not '
          'the derivative of the energy (7 % off in a test). Use --grid adapted, --integration full or Q1.', flush=True)


phase_field.s[0, 0] = xp.asarray(phase_host)                             # then copied to the device

matrix_mask = xp.asarray(phase_host == 0)
void_mask   = xp.asarray(phase_host == 1)
inc_mask    = xp.asarray(phase_host == 2)
PHASE_NAMES = ({0: 'substrate', 1: 'third medium', 2: 'indenter'} if HERTZ else {0: 'arms', 1: 'third medium', 3: 'empty'}
               if CSHAPE else {0: 'matrix', 1: 'void', 2: 'inclusion'})

# ============================================================================
# material fields
# ============================================================================
lam_field = discretization.get_quad_field_scalar(name='lam_field')
mu_field  = discretization.get_quad_field_scalar(name='mu_field')

if CSHAPE:                                    # the empty elements have no material
    lam_field.s[...] = 0.0
    mu_field.s[...]  = 0.0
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
    if MATERIAL_LAW == 'neo_hooke_iso':               # K/2 (ln J0)^2 + mu/2 (J^(-2/3) I1 - 3), I1 = F:F + 1 (plane strain)
        K_, I1, Jm = lam + 2.0 * mu / 3.0, ddot(F, F) + 1.0, J ** (-2.0 / 3.0)
        P_field.s[...]  = mu * Jm * (F - I1 / 3.0 * FiT) + K_ * lnJ0 * F0iT
        W_field.s[0, 0] = 0.5 * mu * (Jm * I1 - 3.0) + 0.5 * K_ * lnJ0 ** 2
        sri_state.update(FiT=FiT, F0iT=F0iT, lnJ0=lnJ0, lam=lam, mu=mu, K=K_, I1=I1, Jm=Jm, F=F.copy())
        return
    P_field.s[...]   = mu * (F - FiT) + lam * lnJ0 * F0iT
    W_field.s[0, 0]  = 0.5 * mu * (ddot(F, F) - dim) - mu * xp.log(J) + 0.5 * lam * lnJ0 ** 2
    sri_state.update(FiT=FiT, F0iT=F0iT, lnJ0=lnJ0, lam=lam, mu=mu)


def sri_dP(dF, st):
    """linearised SRI stress dP for the gradient increment dF (2, 2, q, x, y) at the state st"""
    dF0 = xp.broadcast_to(element_mean(dF), dF.shape) if INTEGRATION == 'sri' else dF
    if MATERIAL_LAW == 'neo_hooke_iso':
        tr_ = ddot(st['FiT'], dF)                     # d ln J
        return (st['mu'] * st['Jm'] * (dF - 2.0 / 3.0 * tr_ * (st['F'] - st['I1'] / 3.0 * st['FiT'])
                                       - 2.0 / 3.0 * ddot(st['F'], dF) * st['FiT']
                                       + st['I1'] / 3.0 * A_dBT_C(st['FiT'], dF, st['FiT']))
                + st['K'] * (ddot(st['F0iT'], dF0) * st['F0iT']
                             - (st['lnJ0'] * A_dBT_C(st['F0iT'], dF0, st['F0iT']) if SRI_TANGENT == 'exact' else 0.0)))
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
    if CSHAPE:                                      # empty elements: F = I, no material -> P = 0, W = 0, tangent = 0
        total_strain_field.s[..., cs_empty] = xp.eye(dim)[:, :, None, None]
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
    if CSHAPE:
        # fixed: left edge (u = 0) and the nodes that belong only to empty elements
        _tol    = 1e-6
        _used   = (cs_Xn[0] < 1 + cs_nv * h_x + _tol) & (cs_Xn[1] < 0.5 + _tol)
        _fix    = np.broadcast_to((~_used | (cs_Xn[0] < _tol))[None], rhs_field.s.shape)
        fixed   = np.flatnonzero(_fix.ravel())
        free    = np.setdiff1d(np.arange(assembly.nb_unknowns), fixed)
        # mean u_y on Gamma_D = [0.95 L, L] at y = L/2: cs_b . u (Simpson on every Q2 edge)
        cs_b, _nD = np.zeros(rhs_field.s.shape), nnn // 20
        for _e in range(_nD):
            for _x, _w in ((0.0, 1 / 6), (0.5, 4 / 6), (1.0, 1 / 6)):
                _q = (np.abs(cs_Xn[0] - (1 - (_e + 1 - _x) * h_x)) < _tol) & (np.abs(cs_Xn[1] - 0.5) < _tol)
                assert _q.sum() == 1
                cs_b[1][_q] += _w / _nD
        cs_b = cs_b.ravel()
        # prescribed by the energy CS_KP/2 (cs_b.u - u_D)^2: the reaction force CS_KP (u_D - cs_b.u) is the Lagrange
        # multiplier of the paper; the error of u_D is force / CS_KP (~ 1e-6 L)
        from scipy import sparse
        CS_KP  = 1e3
        cs_BB  = CS_KP * (sparse.csr_matrix(cs_b).T @ sparse.csr_matrix(cs_b))
        cs_uD  = 0.0                                                                      # u_D / L of the current load step
        _q     = (np.abs(cs_Xn[0] - 1) < _tol) & (np.abs(cs_Xn[1]) < _tol)
        cs_A   = np.ravel_multi_index((1,) + tuple(int(v_[0]) for v_ in np.where(_q)), rhs_field.s.shape)   # u_y of point A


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
elif not CSHAPE:                                # 'manual': set any components here (index [i, j] = du_i/dx_j)
    load_pattern[0, 1] = 0.01                   # shear
    load_pattern[0, 0] = 0.04                   # stretch in x
    # load_pattern[1, 1] = 0.05                 # stretch in y
macro_gradient_inc = E_LOAD * load_pattern / float(ninc)
GTOL_ABS = GTOL * 1.0 * h_x * np.abs(macro_gradient_inc).max()   # Martin: gtol mu_m h d_eps (mu_m = 1)
if HERTZ:
    GTOL_ABS = GTOL * h_x * hz_d_contact     # Martin (Hertz): gtol 1e-3 h d_contact
if CSHAPE:                                      # (the force before contact is only ~1e-4 mu L: stricter than the rule above)
    GTOL_ABS = 1e-2 * GTOL * h_x * abs(CS_UD) / ninc

if MPI.COMM_WORLD.rank == 0:
    if HERTZ:
        print(f"Hertz load path: the gap closes at eps = G0/L = {hz_EPS_C:.4f}; contact steps {hz_d_contact:.2e}; stop at "
              f"a_Hertz > {HZ_A_MAX:g} L, at the latest at eps = {EPS_MAX['Y']:.4f}", flush=True)
    elif CSHAPE:
        print(f'C-shape load path: mean u_y of the loaded edge from 0 to {CS_UD:g} L in {ninc} steps, gtol {GTOL_ABS:.1e}',
              flush=True)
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
reg_fac = None                                                        # REG_EXP_J: exp(-5 det F) [q, x, y], see update_reg_exp


def regularization(u_part):
    """R u for the flat fluctuation u_part (matrix-free, Martin l. 226-239)"""
    reg_x.s[...] = u_part.reshape(reg_x.s.shape)
    discretization.fft.communicate_ghosts(reg_x)
    discretization.apply_hessian_operator_to_vector_field_mugrid(u_inxyz=reg_x, hess_u_ijkqxyz=hess_u)
    hess_u.s[..., not_gap] = 0.0
    if reg_fac is not None:
        hess_u.s[...] *= reg_fac
    discretization.fft.communicate_ghosts(hess_u)
    discretization.apply_hessian_operator_transposed_to_vector_field_mugrid(hess_u_ijkqxyz=hess_u,
                                                                         nodal_field_inxyz=HtH, apply_weights=True)
    discretization.laplacian.apply(nodal_field=reg_x, quadrature_point_field=lap_u)
    lap_u.s[..., not_gap] = 0.0
    if reg_fac is not None:
        lap_u.s[...] *= reg_fac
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
    tr_state['hess_at'] = None                # the stress state now belongs to THIS x: after a rejected trial point
                                              # tr_hessp must evaluate its own x again (matters for SOLVER = 'cg')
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
    if CSHAPE:                                # prescribed mean displacement of the loaded edge
        gap_ = float(cs_b @ x) - cs_uD
        energy += 0.5 * CS_KP * gap_ ** 2
        g_u += CS_KP * gap_ * cs_b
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
    if CSHAPE:
        Hv += cs_BB @ v_u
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



def assemble_regularization(fac=None):
    """R as a sparse matrix for the direct solver, element by element with the sparsity pattern of `assembly`; fac: optional
    factor [q, x, y] at the quadrature points (REG_EXP_J)"""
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
    if fac is None:
        R_e = k_r * (np.einsum('bijkq,aijkq,q->ba', H_a, H_a, w_) - np.einsum('bilq,ailq,q->ba', L_a, L_a, w_) / dim)
        K_e = R_e[(slice(None), slice(None)) + (None,) * dim] * (phase_host == 1)   # [b, a, x, y]: voids only
    else:
        R_q = k_r * (np.einsum('bijkq,aijkq,q->baq', H_a, H_a, w_) - np.einsum('bilq,ailq,q->baq', L_a, L_a, w_) / dim)
        K_e = np.einsum('baq,qxy->baxy', R_q, to_host(fac) * (phase_host == 1))
    R = assembly.pattern.copy()
    R.data = np.bincount(assembly.position, weights=K_e.ravel(), minlength=assembly.pattern.nnz)
    return R

R_sparse = assemble_regularization() if (SOLVER == 'direct' and USE_REG) else None   # constant: assembled once


def update_reg_exp():
    """REG_EXP_J: factor exp(-5 det F) of the regularization from the F in total_strain_field (kept constant during a
    trust-region solve, so that the problem stays an energy minimization with a symmetric Hessian)"""
    global reg_fac, R_sparse
    reg_fac  = xp.exp(-5.0 * det2(total_strain_field.s))
    R_sparse = assemble_regularization(reg_fac)


def solve_direct(x_start_):
    """trust-region solve of one load step. REG_EXP_J: repeated with the factor exp(-5 det F) of its own solution until
    that solution is in equilibrium (then it solves the non-symmetric weak form of the papers, Frederiksen Eq. 6)"""
    global reg_fac, R_sparse
    kw_ = dict(gtol=GTOL_ABS, maxiter=TR_MAXITER, delta0=TR_DELTA0, delta_max=TR_DELTA_MAX, fixed=fixed, solver=direct,
               disp=rank0 and TR_DISP)
    old_ = reg_fac, R_sparse
    res_ = solvers_nonlinear.trust_region_exact(tr_fun, x_start_, tr_hess, **kw_)
    if not (USE_REG and REG_EXP_J):
        return res_
    nit_, nfact_ = res_.nit, res_.nfactorisations
    for k_ in range(REG_EXP_ITS):
        if not res_.success or res_.fun > 0.5 * INADMISSIBLE_ENERGY:
            break
        tr_fun(res_.x)
        update_reg_exp()
        g_max = np.abs(tr_fun(res_.x)[1][free]).max()
        if g_max <= GTOL_ABS:
            break
        res_ = solvers_nonlinear.trust_region_exact(tr_fun, res_.x, tr_hess, **kw_)
        nit_, nfact_ = nit_ + res_.nit, nfact_ + res_.nfactorisations
    else:
        res_.success, res_.message = False, f'factor exp(-5 det F) not converged (max|g| {g_max:.1e})'
    if not res_.success:                      # back to the factor of the last converged load step
        reg_fac, R_sparse = old_
    res_.nit, res_.nfactorisations = nit_, nfact_
    return res_


TR_DISP = not CSHAPE                          # (the C-shape prints one line per load step only)
if USE_REG and REG_EXP_J:
    set_F_identity()
    update_reg_exp()                          # start: det F = 1

# start point of a load step with PREDICTOR = 'solid' (Martin) ==========================================================
# PRED_EPS: weight of the solids (x mu / mu_m) against 1 in the voids (setting at the top, --pred_eps)
# 'direct': the predictor matrix B^T W c B is factorised once; 'cg': the same system is solved matrix-free with CG and
#           the Green preconditioner of B^T W B (c = 1), on the CPU / GPU / with MPI like the trust-region CG
if PREDICTOR in ('solid', 'auto', 'extrapolate'):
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
    if CSHAPE:
        H = H + cs_BB     # prescribed mean displacement of the loaded edge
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
                  f_ratio=np.trapezoid(pc, xs) / load if load > 0 else np.nan, a_fit=np.nan, p0_fit=np.nan)
        if pc.max() > 0:
            r_['a_mom'] = hz.halfwidth_from_profile(xs, pc)
        if a_H > 0:
            pH = hz.pressure(xs - xc, a_H, p0_H)
            r_['e_prof'] = np.sqrt(np.trapezoid((p - pH) ** 2 * near, xs) / np.trapezoid(pH ** 2, xs))
            outside = near & (np.abs(xs - xc) > 1.25 * a_H)
            r_['p_out'] = np.abs(p[outside]).max() / p0_H if outside.any() else 0.0
            # Hertz profile p0 sqrt(1 - (x/a)^2) fitted to the TMC pressure (a and p0 free, least squares; p0 is linear, a from
            # a scan). a_mom weighs the small pressure outside the contact with x^2 and does not converge to a_H; a_fit does
            for a_ in (a_H * np.linspace(0.3, 3.0, 541), None):
                if a_ is None:
                    a_ = np.linspace(r_['a_fit'] - 0.005 * a_H, r_['a_fit'] + 0.005 * a_H, 41)
                s_  = np.sqrt(np.clip(1 - ((xs - xc)[None] / a_[:, None]) ** 2, 0, None))
                p0_ = np.trapezoid(p * s_, xs, axis=1) / np.maximum(np.trapezoid(s_ ** 2, xs, axis=1), 1e-300)
                m_  = int(np.argmin(np.trapezoid((p - p0_[:, None] * s_) ** 2 * near, xs, axis=1)))
                r_['a_fit'], r_['p0_fit'] = float(a_[m_]), float(p0_[m_])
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
        cols = ['eps', 'load', 'a_H', 'a_mom', 'p0_H', 'p_max', 'e_prof', 'p_out', 'f_ratio', 'J_tm', 'its', 'a_fit', 'p0_fit']
        np.savetxt(data_folder_path + 'hertz_comparison.csv', np.column_stack([data[c_] for c_ in cols]), delimiter=',',
                   fmt='%.8g', comments='', header='eps [-],P [mu L],a_Hertz [L],a_sim [L],p0_Hertz [mu],p_max [mu],'
                   'profile error [-],pressure outside [p0],int p dx / P [-],min J third medium [-],TR its,'
                   'a_fit [L],p0_fit [mu]')
        last = hz_hist[-1]
        ok_ = last['a_H'] > 0
        summary = dict(parameters={name_: globals()[name_] for _, name_, _, _ in SETTINGS} | dict(n=nnn, inc=ninc, R=hz_R),
                       derived=dict(h=h_hz, gap_rows=hz_gap_rows, G0=hz_G0, H=hz_H, E_star=hz_Es, k_r=k_r,
                                    eps_end=EPS_MAX['Y']),
                       status=hz_status, steps=len(hz_hist), tr_iterations=int(data['its'].sum()),
                       time_s=round(time.time() - start_time, 1),
                       last_step=dict(eps=last['eps'], P=last['load'], a_Hertz=last['a_H'], a_Hertz_over_h=last['a_H'] / h_hz,
                                      a_ratio=last['a_mom'] / last['a_H'] if ok_ else np.nan,
                                      a_fit_ratio=last['a_fit'] / last['a_H'] if ok_ else np.nan,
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
        ax.plot(x_, 100 * (data['a_fit'][m] / data['a_H'][m] - 1), '*-', ms=5, label='a / a_Hertz - 1 (fitted profile)')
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


if CSHAPE:
    # Frederiksen et al. (2025), Table 4: u_y of point A [mm] for u_D / L: Lagrange-multiplier contact, their TMC (HuHu-LuLu)
    CS_TABLE4 = {0.5: (0.0, 0.00353), -0.3: (-0.00136, -0.03487), -0.35: (-0.22258, -0.23033), -0.6: (-1.58447, -1.59430)}
    cs_points = sorted((u_ for u_ in CS_TABLE4 if u_ * CS_UD > 0 and abs(u_) <= abs(CS_UD) + 1e-9), key=abs)
    cs_hist, cs_shots, cs_status = [], {}, 'reached u_D'

    def cs_table():
        """comparison with Table 4 at the comparison points reached so far"""
        rows = []
        for u_ in cs_points:
            hit = [hh for hh in cs_hist if abs(hh['uD'] - u_) < 1e-9]
            if hit:
                lm, tmc = CS_TABLE4[u_]
                rows.append(dict(uD=u_, A_mm=hit[0]['A_mm'], paper_LM_mm=lm, paper_TMC_mm=tmc, diff_LM_mm=hit[0]['A_mm'] - lm,
                                 diff_TMC_mm=hit[0]['A_mm'] - tmc, force=hit[0]['force'], J_tm=hit[0]['J_tm']))
        return rows

    def cs_save():
        """all load steps (cshape.csv), shapes at the comparison points (cshape.npz), comparison (summary.json)"""
        import json
        cols = ['uD', 'A_mm', 'force', 'J_tm', 'its', 'time']
        np.savetxt(data_folder_path + 'cshape.csv', [[hh[c_] for c_ in cols] for hh in cs_hist], delimiter=',', fmt='%.8g',
                   comments='', header='u_D [L],u_y of point A [mm] (L = 4 mm),force [mu L],min J third medium [-],TR its,time [s]')
        np.savez(data_folder_path + 'cshape.npz', phase=np.asarray(phase_host), X=cs_Xn[:, 0], n=nnn,
                 uD=np.array(sorted(cs_shots, key=abs)), pos=np.array([cs_shots[u_] for u_ in sorted(cs_shots, key=abs)]))
        with open(data_folder_path + 'summary.json', 'w') as fh_:
            json.dump(dict(parameters={name_: globals()[name_] for _, name_, _, _ in SETTINGS} | dict(n=nnn, inc=ninc),
                           k_r=k_r, status=cs_status, steps=len(cs_hist), u_D_reached=cs_hist[-1]['uD'], table4=cs_table(),
                           time_s=round(time.time() - start_time, 1)), fh_, indent=2, default=float)

    def cs_draw(ax, pos, title):
        """deformed mesh (corner nodes): arms dark, third medium as red lines"""
        from matplotlib.collections import PolyCollection
        ii, jj = np.nonzero(np.asarray(phase_host) != 3)
        quads = np.stack([pos[:, ii, jj], pos[:, ii + 1, jj], pos[:, ii + 1, jj + 1], pos[:, ii, jj + 1]]).transpose(2, 0, 1)
        arm = np.asarray(phase_host)[ii, jj] == 0
        ax.add_collection(PolyCollection(quads[~arm], facecolors='none', edgecolors='#d9534f', lw=0.3))
        ax.add_collection(PolyCollection(quads[arm], facecolors='#33475b', edgecolors='#8aa0b5', lw=0.3))
        ax.set(xlim=(-0.03, 1.15), ylim=(min(-0.05, quads[..., 1].min() - 0.03), max(0.53, quads[..., 1].max() + 0.03)),
               aspect='equal', xticks=[], yticks=[], title=title)

    def cs_figure():
        """shapes at the comparison points and u_y of point A against u_D with Table 4"""
        from matplotlib import pyplot as plt
        shots = sorted(cs_shots, key=abs)
        fig, axs = plt.subplots(1, len(shots) + 1, figsize=(4 * len(shots) + 6, 4.6),
                                gridspec_kw=dict(width_ratios=[1] * len(shots) + [1.5]), squeeze=False)
        for ax, u_ in zip(axs[0], shots):
            cs_draw(ax, cs_shots[u_], f'u_D = {u_:g} L')
        ax = axs[0, -1]
        ax.plot([0] + [hh['uD'] for hh in cs_hist], [0] + [hh['A_mm'] for hh in cs_hist], '-', color='#2a78d6', lw=2,
                label=f'this code ({CS_SETTINGS} settings)')
        pts = [u_ for u_ in CS_TABLE4 if u_ * CS_UD > 0]
        ax.plot(pts, [CS_TABLE4[u_][0] for u_ in pts], 'ks', mfc='none', ms=10, label='paper: Lagrange multiplier')
        ax.plot(pts, [CS_TABLE4[u_][1] for u_ in pts], 'x', color='#c0392b', ms=8, mew=2, label='paper: TMC HuHu-LuLu')
        ax.set(xlabel='prescribed displacement u_D / L', ylabel='u_y of point A [mm]',
               title='Frederiksen et al. (2025), Table 4')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.suptitle(f'C-shape: {nnn} x {nnn // 2} elements, {element_type}, {INTEGRATION}, {MATERIAL_LAW}, third medium {TM_MU:g}, '
                     f'alpha = {REG_ALPHA:g} ({REG_MODULUS}{", exp(-5 det F)" if REG_EXP_J else ""})', fontsize=10)
        fig.tight_layout()
        fig.savefig(figure_folder_path + 'cshape.png', dpi=130)
        print(f'figure {figure_folder_path}cshape.png')
        plt.show()


OVERLAP_CHECK = overlap_check and MPI.COMM_WORLD.size == 1
if overlap_check and not OVERLAP_CHECK and MPI.COMM_WORLD.rank == 0:
    print('overlap check: off (only in serial runs)', flush=True)
OV_TOL = 0.1               # reported as overlap: penetration > OV_TOL h (h = element size; below: resolution of the check)
if OVERLAP_CHECK:
    # All nodes as one lattice (Q2: element corners, edge midpoints and centres = 2 x 2 straight-sided quads per element, Q1: 1).
    # A surface node of the solid that lies inside a solid quad (its own ones excluded, periodic images included) has penetrated.
    from scipy import ndimage
    from scipy.spatial import cKDTree
    ov_X  = to_host(discretization.get_nodal_points_coordinates().s)                            # [dim, node, x, y]
    ov_m  = 2 if ov_X.shape[1] == 4 else 1                                                      # sub-quads per element edge
    _off  = np.round((ov_X[:, :, 0, 0] - ov_X[:, :1, 0, 0]) / np.array([h_x, h_y])[:, None] * ov_m).astype(int)
    ov_nx, ov_ny = ov_m * number_of_pixels[0], ov_m * number_of_pixels[1]

    def ov_lattice(field):
        """periodic nodal field [2, node, x, y] on the lattice [2, ov_nx + 1, ov_ny + 1]"""
        lat = np.empty((2, ov_nx, ov_ny))
        for nd_ in range(field.shape[1]):
            lat[:, _off[0, nd_]::ov_m, _off[1, nd_]::ov_m] = field[:, nd_]
        return np.pad(lat, ((0, 0), (0, 1), (0, 1)), mode='wrap')

    ov_X0 = np.stack(np.meshgrid(np.arange(ov_nx + 1) * h_x / ov_m, np.arange(ov_ny + 1) * h_y / ov_m, indexing='ij'))
    if GRID_MAP:
        ov_X0 = ov_X0 + ov_lattice(to_host(grid_disp.s))
    _ph      = np.repeat(np.repeat(np.asarray(phase_host), ov_m, 0), ov_m, 1)                   # phase of every sub-quad
    ov_solid = (_ph != 1) & (_ph != 3)
    # connected voids (periodic): only the two sides of the SAME void can touch
    _lab, _n = ndimage.label(~ov_solid)
    _root = np.arange(_n + 1)
    for _a, _b in [*zip(_lab[0], _lab[-1]), *zip(_lab[:, 0], _lab[:, -1])]:
        if _a and _b and _root[_a] != _root[_b]:
            _root[_root == _root[_a]] = _root[_b]
    _lab = _root[_lab]
    # surface segments (lattice nodes p, q), sign that makes sign * (t_y, -t_x) the normal out of the solid, void number
    _seg = []
    for _ax in (0, 1):
        _I, _J = np.nonzero(ov_solid != np.roll(ov_solid, 1, axis=_ax))                         # edge at the lower side of (I, J)
        _low   = np.roll(ov_solid, 1, axis=_ax)[_I, _J]                                         # solid on the lower side
        _v     = np.where(_low, _lab[_I, _J], np.roll(_lab, 1, axis=_ax)[_I, _J])
        _seg.append(np.stack([_I, _J, _I + (_ax == 1), _J + (_ax == 0), np.where(_low, 1, -1) * (1 if _ax == 0 else -1), _v]))
    ov_seg  = np.concatenate(_seg, axis=1)
    _nid    = lambda i_, j_: (i_ % ov_nx) * ov_ny + j_ % ov_ny                                  # periodic node number
    _ends   = np.concatenate([_nid(ov_seg[0], ov_seg[1]), _nid(ov_seg[2], ov_seg[3])])
    ov_node, ov_inv = np.unique(_ends, return_inverse=True)                                     # surface nodes
    ov_void = np.zeros(len(ov_node), dtype=int)
    ov_void[ov_inv] = np.tile(ov_seg[5], 2)
    _I, _J  = np.nonzero(ov_solid)                                                              # solid quads: corners 0-3
    ov_quad = np.stack([[_I, _J], [_I + 1, _J], [_I + 1, _J + 1], [_I, _J + 1]])                 # [corner, (i, j), quad]
    # split into two triangles along either diagonal; per load step the one with the larger smallest triangle is used (the
    # adapted grid has slightly non-convex elements: the other diagonal would leave the element there)
    ov_split = np.array([[[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]])                       # [diagonal, triangle, corner]
    # C-shape: nothing touches the periodic copies (empty row / column)
    ov_images = [(0, 0)] if CSHAPE else [(a_, b_) for a_ in (-1, 0, 1) for b_ in (-1, 0, 1)]
    ov_hist, ov_first = [], None

    def ov_corner_det(pos):
        """smallest det F at the nodes (corners, edge midpoints, centre) of the third-medium elements: <= 0 means that the element
        has inverted there although det F > 0 at the Gauss points"""
        def jac(P):
            E = np.stack([[P[:, a_:ov_nx + a_ - ov_m + 1:ov_m, b_:ov_ny + b_ - ov_m + 1:ov_m] for b_ in range(ov_m + 1)]
                          for a_ in range(ov_m + 1)])                                           # [a, b, dim, x, y]
            D = np.array([[-3, 4, -1], [-1, 0, 1], [1, -4, 3]]) if ov_m == 2 else np.array([[-1, 1], [-1, 1]])
            r_, s_ = np.einsum('pa,ab...->pb...', D, E), np.einsum('qb,ab...->aq...', D, E)
            return r_[:, :, 0] * s_[:, :, 1] - r_[:, :, 1] * s_[:, :, 0]
        J0 = jac(ov_X0)                       # adapted grid: corners that are (nearly) non-convex without load say nothing -> skipped
        J_ = np.divide(jac(pos), J0, out=np.ones_like(J0), where=J0 > 0.05 * np.median(J0))[:, :, np.asarray(phase_host) == 1]
        return float(J_.min()), int((J_.min(axis=(0, 1)) <= 0).sum())

    def overlap(pos, F_mac):
        """deepest penetration and smallest open gap between facing surfaces of the same void, in units of h_x"""
        lat  = lambda i_, j_: pos[:, i_, j_].T
        p_, q_ = lat(ov_seg[0], ov_seg[1]), lat(ov_seg[2], ov_seg[3])
        t_   = q_ - p_
        n_   = ov_seg[4][:, None] * np.stack([t_[:, 1], -t_[:, 0]], 1) / np.maximum(np.linalg.norm(t_, axis=1), 1e-300)[:, None]
        P    = lat(ov_node // ov_ny, ov_node % ov_ny)
        nP   = np.zeros_like(P)
        np.add.at(nP, ov_inv, np.tile(n_, (2, 1)))
        Q    = np.stack([lat(ov_quad[c_, 0], ov_quad[c_, 1]) for c_ in range(4)])               # [corner, quad, dim]
        e1, e2 = (Q[ov_split[:, :, c_]] - Q[ov_split[:, :, 0]] for c_ in (1, 2))                # [diagonal, triangle, quad, dim]
        diag = (e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]).min(axis=1).argmax(axis=0)
        cn   = np.concatenate([ov_split[diag, 0], ov_split[diag, 1]]).T                         # corners [3, triangle]
        iq   = np.tile(np.arange(len(diag)), 2)
        T    = Q[cn, iq]                                                                        # [corner, triangle, dim]
        tid  = _nid(ov_quad[cn, 0, iq], ov_quad[cn, 1, iq])
        cen  = T.mean(axis=0)
        rad  = np.linalg.norm(T - cen, axis=2).max(axis=0)
        tree, inside = cKDTree(cen), np.zeros(len(P), dtype=bool)
        X_in = np.zeros_like(P)                                                                 # undeformed place of that material
        shifts = [F_mac @ (np.array(s_) * domain_size) for s_ in ov_images]
        for s_ in shifts:
            cand = tree.query_ball_point(P + s_, rad.max())
            ip = np.repeat(np.arange(len(P)), [len(c_) for c_ in cand])
            if not len(ip):
                continue
            it = np.concatenate([np.asarray(c_, dtype=int) for c_ in cand])
            ok = (tid[:, it] != ov_node[ip]).all(axis=0)                                     # not a corner of the triangle
            ip, it = ip[ok], it[ok]
            A, d1, d2, w_ = T[0, it], T[1, it] - T[0, it], T[2, it] - T[0, it], (P + s_)[ip] - T[0, it]
            det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            b1  = (w_[:, 0] * d2[:, 1] - w_[:, 1] * d2[:, 0]) / det
            b2  = (d1[:, 0] * w_[:, 1] - d1[:, 1] * w_[:, 0]) / det
            ok = (b1 > -1e-9) & (b2 > -1e-9) & (b1 + b2 < 1 + 1e-9)                             # edges included: a node may lie on one
            inside[ip[ok]], X_in[ip[ok]] = True, ov_X0[:, ov_quad[0, 0], ov_quad[0, 1]].T[iq[it[ok]]]
        # distance to the other surface of the same void. Open: facing (n . n_node < 0) and in front of the node. Penetrated: the
        # surface that in the UNDEFORMED cell was nearer to the material the node is now in than to the node itself (= not its own),
        # and that is not ahead of the node (r . n_node <= 0.2 |r|: else the far side of a thin wall would count)
        nP /= np.maximum(np.linalg.norm(nP, axis=1), 1e-300)[:, None]
        X_node, X_seg = ov_X0[:, ov_node // ov_ny, ov_node % ov_ny].T, ov_X0[:, ov_seg[0], ov_seg[1]].T

        def ref_dist(a_, b_):                                                                   # periodic distance [a, b]
            w_ = a_[:, None] - b_[None]
            return np.linalg.norm(w_ - np.round(w_ / domain_size) * domain_size, axis=2)
        dist = np.full(len(P), np.inf)
        for v_ in np.unique(ov_void):
            i_, g_ = np.nonzero(ov_void == v_)[0], ov_seg[5] == v_
            cos_, in_ = nP[i_] @ n_[g_].T, inside[i_][:, None]
            other = ref_dist(X_in[i_], X_seg[g_]) < ref_dist(X_node[i_], X_seg[g_])
            for s_ in shifts:
                w_ = (P[i_] + s_)[:, None] - p_[g_][None]
                c_ = np.clip((w_ * t_[g_]).sum(2) / np.maximum((t_[g_] ** 2).sum(1), 1e-300), 0, 1)
                r_ = c_[..., None] * t_[g_] - w_                                                # node -> nearest point
                d_, h_ = np.linalg.norm(r_, axis=2), (r_ * nP[i_][:, None]).sum(2)
                d_ = np.where(np.where(in_, other & (h_ <= 0.2 * d_), (cos_ < 0) & (h_ > 0)), d_, np.inf)
                dist[i_] = np.minimum(dist[i_], d_.min(axis=1))
        pen  = dist[inside]
        pen  = pen[np.isfinite(pen)]
        gap  = 0.0 if inside.any() else float(dist.min())
        return dict(depth=float(pen.max()) / h_x if len(pen) else 0.0, nodes=int(inside.sum()), gap=gap / h_x)

    def overlap_step(load_):
        """check of the converged load step (fields = its state); returns the text for the log line"""
        global ov_first
        t0_  = time.time()
        pos  = np.einsum('ij,jxy->ixy', tr_state['F_macro'], ov_X0) + ov_lattice(
            to_host(tr_split(xp.asarray(x_cur))[0]).reshape(ov_X.shape))
        r_   = overlap(pos, tr_state['F_macro'])
        r_['J_node'], r_['inverted'] = ov_corner_det(pos)
        F_   = to_host(total_strain_field.s)
        r_['J_quad'] = float((F_[0, 0] * F_[1, 1] - F_[0, 1] * F_[1, 0])[:, np.asarray(phase_host) == 1].min())
        r_['load'] = load_
        ov_hist.append(r_)
        cols = ['load', 'depth', 'nodes', 'gap', 'J_quad', 'J_node', 'inverted']
        np.savetxt(data_folder_path + 'overlap.csv', [[hh[c_] for c_ in cols] for hh in ov_hist], delimiter=',', fmt='%.8g',
                   comments='', header=f'{"u_D [L]" if CSHAPE else "eps_nominal [-]"},max penetration [h],penetrated surface nodes [-],'
                   'min open gap [h],min det F quadrature points of the voids [-],min det F nodes of the voids [-],inverted void elements [-]')
        state = dict(pos=pos.astype(np.float32), X=ov_X0, phase=np.asarray(phase_host), F_macro=tr_state['F_macro'], load=load_,
                     sub=ov_m, h=h_x, L=cell_size[0])
        np.savez_compressed(data_folder_path + 'state_last.npz', **state)
        if r_['depth'] > OV_TOL and ov_first is None:
            ov_first = load_
            np.savez_compressed(data_folder_path + 'state_first_overlap.npz', **state)
        text = f'gap {r_["gap"]:.2f} h' if r_['depth'] == 0 else f'penetration {r_["depth"]:.2f} h'
        return ('OVERLAP: ' if r_['depth'] > OV_TOL else 'no overlap: ') + text + f', {r_["inverted"]} inverted void elements' \
            + (f' ({time.time() - t0_:.1f} s)' if time.time() - t0_ > 5 else '')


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
x_prev, d_prev = None, None                   # C-shape: the state before the last load step (start point by extrapolation)
d_t      = max_step
if PREDICTOR == 'extrapolate':
    d_t = max_step / 64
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
    if CSHAPE:                                # hit the comparison points of Table 4 exactly
        for u_ in cs_points:
            if t_load < u_ / CS_UD - 1e-9:
                d_t = min(d_t, u_ / CS_UD - t_load)
                break
        cs_uD = (t_load + d_t) * CS_UD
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
    if PREDICTOR in ('solid', 'extrapolate'):
        x_start, pred_used = solid_start(), True
    if (CSHAPE or PREDICTOR == 'extrapolate') and x_prev is not None:   # linear extrapolation of the last load step, if it inverts nothing
        x_ext = x_cur + (x_cur - x_prev) * d_t / d_prev
        if tr_fun(x_ext)[0] < 0.5 * INADMISSIBLE_ENERGY:
            x_start = x_ext                   # else: keep the 'solid' start point (C-shape: the last converged state)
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
        res = solve_direct(x_start)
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
    if CSHAPE:                                # displacement of point A, force, smallest det F of the third medium
        x_prev, d_prev, x_cur = x_cur, d_t, np.asarray(res.x).copy()
        tr_fun(x_cur)
        F_c = to_host(total_strain_field.s)
        J_c = float((F_c[0, 0] * F_c[1, 1] - F_c[0, 1] * F_c[1, 0])[:, np.asarray(phase_host) == 1].min())
        cs_hist.append(dict(uD=cs_uD, A_mm=CS_L_MM * x_cur[cs_A], force=CS_KP * (cs_uD - cs_b @ x_cur), J_tm=J_c, its=res.nit,
                            time=time.time() - start_time))
        cs_now = cs_Xn[:, 0] + x_cur.reshape(cs_Xn.shape)[:, 0]
        if any(abs(cs_uD - u_) < 1e-9 for u_ in cs_points) or t_load > 1.0 - 1e-12:
            cs_shots[round(cs_uD, 9)] = cs_now
        print(f'inc {inc:3d} u_D {cs_uD:+.5f} L | u_y(A) = {cs_hist[-1]["A_mm"]:+.5f} mm | force {cs_hist[-1]["force"]:+.4e} mu L | '
              f'min J third medium {J_c:.1e} | TR its {res.nit}, {solver_info} | {cs_hist[-1]["time"]:.0f} s', flush=True)
        if OVERLAP_CHECK:
            print(f'        {overlap_step(cs_uD)}', flush=True)
        cs_save()
        if plot_load_cases:
            from matplotlib import pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            cs_draw(ax, cs_now, f'increment {inc}, u_D = {cs_uD:.4f} L')
            fig.savefig(figure_folder_path + f'deformed_inc{inc:03d}.png', dpi=150)
            plt.close(fig)
        iteration_total += 1
        inc += 1
        d_t = min(1.5 * d_t, max_step)
        continue
    x_prev, d_prev = x_cur, d_t               # (used by PREDICTOR = 'extrapolate')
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
        if OVERLAP_CHECK:
            print(f'        {overlap_step(hist["eps_nominal"][-1] if LOAD_MODE == "fig4" else t_load)}', flush=True)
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
if CSHAPE and t_load < 1.0 - 1e-12:
    cs_status = 'stopped: load step too small'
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

    if OVERLAP_CHECK and ov_hist:
        w_ = max(ov_hist, key=lambda hh: hh['depth'])
        print('Solid overlap    : ' + (f'NONE above {OV_TOL:g} h up to load {ov_hist[-1]["load"]:.4f}' if ov_first is None else
              f'YES, from load {ov_first:.4f} on: do not use the results beyond it as contact') +
              f' (deepest penetration {w_["depth"]:.2f} h = {w_["depth"] * h_x / cell_size[0]:.1e} L at {w_["load"]:.4f})')
    # ------------------------------------------------------------------------
    # all load modes: full macro F - I and average P per increment -> CSV
    # ------------------------------------------------------------------------
    if not CSHAPE:
        save_csv()                            # (also written after every step; here once more for runs without steps)
        print(f'saved {data_folder_path}stress_strain_{LOAD_MODE}.csv   (H = F - I macro, P = 1st Piola-Kirchhoff average)')
    elif not cs_hist:
        print(f'{cs_status}: no converged load step')
    else:
        cs_save()
        print(f'{cs_status} (u_D = {cs_hist[-1]["uD"]:.4f} L) | u_y of point A [mm], Frederiksen et al. (2025) Table 4:')
        print('   u_D / L   this code   paper TMC   paper Lagrange mult.   this - TMC   this - Lagrange')
        for r_ in cs_table():
            print(f'  {r_["uD"]:+7.2f}   {r_["A_mm"]:+9.5f}   {r_["paper_TMC_mm"]:+9.5f}   {r_["paper_LM_mm"]:+20.5f}   '
                  f'{r_["diff_TMC_mm"]:+10.5f}   {r_["diff_LM_mm"]:+15.5f}')
        print(f'saved {data_folder_path}')
        if plot_fig4:
            cs_figure()

if HERTZ and discretization.communicator.rank == 0:
    if not hz_hist:
        print(f'{hz_status}: no converged load step')
    else:
        hz_summary, hz_data = hz_save()
        ls_ = hz_summary['last_step']
        print(f'{hz_status} | last step: a/a_Hertz {ls_["a_ratio"]:.3f} (fitted {ls_["a_fit_ratio"]:.3f}), p0/p0_Hertz {ls_["p0_ratio"]:.3f}, profile error '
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