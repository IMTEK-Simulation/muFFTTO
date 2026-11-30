#!/bin/bash
# ---- Martin's fix (ml_fix_and_suggestions): same as bwuc3_build_gpu_env.sh, except step 4 builds muGrid 1.6.1 WITH the fix of
# ---- muSpectre/muGrid PR #267 (biquadratic Q2 elements gave wrong operators and a NaN Green preconditioner on the
# ---- GPU), and the smoke test (step 6) checks 'Q2 gradient GPU = CPU ...: True'. Once a muGrid release contains the
# ---- fix, a plain 'pip install --no-binary muGrid muGrid==<that version>' in bwuc3_build_gpu_env.sh is enough.
# One-time build of a GPU (A100) Python environment for the TR_SRI finite-strain script on bwUniCluster 3.0.
# Run it ON a GPU node (the CUDA build needs nvcc and is compiled for the A100, CUDA architecture 80):
#     sbatch bwuc3_build_gpu_env_ml_fix_and_suggestions.sh
# Result: the venv $VENV with numpy, scipy, matplotlib, jax (CPU), mpi4py (built against the cluster's OpenMPI),
#         CuPy (CUDA 12), muGrid 1.6.1 + Q2 GPU fix (CUDA + MPI), NuMPI feat/tr_precond and muFFTTO (editable).
# Adapted from muFFTTO/experiments/dual_preconditioner/topology_optimization/nemo_build_gpu_env.sh (NEMO2).
#SBATCH --job-name=build_muffto_gpu
#SBATCH --partition=gpu_a100_il
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=build_muffto_gpu_%j.out
set -eo pipefail   # no -u: the Lmod module scripts use unset variables

# ---- CHECK THESE THREE NAMES ON THE CLUSTER FIRST (module avail devel/python mpi/openmpi devel/cuda) ----------------
PY_MODULE=devel/python/3.13.1-gnu-14.2     # a Python 3.11-3.13 module
MPI_MODULE=mpi/openmpi/5.0-gnu-14.2        # an OpenMPI built with the same GNU compiler as Python
CUDA_MODULE=devel/cuda/12.8
# ---- paths ----------------------------------------------------------------------------------------------------------
VENV=$HOME/venv-muffto-gpu
MUFFTTO_DIR=$HOME/muFFTTO                  # your muFFTTO checkout (tested: branch StefanusMichael_Dev_rebased, b0b7768)

if [ "$CUDA_MODULE" = CHANGE_ME ]; then echo "set CUDA_MODULE first (module avail devel/cuda)"; exit 1; fi
module purge
module load "$PY_MODULE" "$MPI_MODULE" "$CUDA_MODULE"
module list 2>&1
nvidia-smi -L
which nvcc mpicc python
export CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-16}

# 1. venv and plain dependencies
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip wheel
pip install numpy scipy matplotlib jax

# 2. mpi4py against the cluster's OpenMPI (same MPI as muGrid below)
pip install --no-binary mpi4py --no-cache-dir mpi4py

# 3. CuPy for CUDA 12
pip install cupy-cuda12x

# 4. muGrid 1.6.1 from source with CUDA (A100 = architecture 80) and MPI + the GPU fix for several nodes per pixel:
#    in 1.6.1 the GPU operators of biquadratic (Q2) elements are wrong (B u, B^T W P off by O(1) -> Green NaN).
#    The fix is muGrid PR #267 (https://github.com/muSpectre/muGrid/pull/267), 2 lines; once a muGrid release
#    contains it, go back to 'pip install --no-binary muGrid muGrid==<that version>'.
SRC=$VENV/src/muGrid
rm -rf "$SRC"
git clone --quiet --branch 1.6.1 https://github.com/muSpectre/muGrid.git "$SRC"
git -C "$SRC" fetch --quiet origin pull/267/head
git -C "$SRC" cherry-pick -n 0a5ba343             # only the fix commit, applied without committing
CC=mpicc CXX=mpicxx pip install -v --no-deps --no-cache-dir "$SRC" \
    -Ccmake.define.MUGRID_ENABLE_CUDA=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80 \
    > "$VENV/mugrid_build.log" 2>&1 || { tail -40 "$VENV/mugrid_build.log"; exit 1; }

# 5. NuMPI with the preconditioned trust region, and muFFTTO (editable, no dependency changes)
pip install --no-deps "NuMPI @ git+https://github.com/muSpectre/NuMPI@feat/tr_precond"
pip install --no-deps -e "$MUFFTTO_DIR"

# 6. smoke test: every line must end in True
python - << 'PY'
import inspect, cupy, muGrid, NuMPI
from NuMPI.Optimization import tr_newton_bounded
from muFFTTO import domain
print('muGrid', muGrid.__version__, '| MPI', muGrid.has_mpi, '| CUDA', muGrid.has_cuda, '| GPU visible', muGrid.is_gpu_available())
print('CuPy sees', cupy.cuda.runtime.getDeviceCount(), 'GPU(s):', cupy.cuda.runtime.getDeviceCount() > 0)
print('NuMPI', NuMPI.__version__, '| precond option:', 'precond' in inspect.signature(tr_newton_bounded).parameters)
print('muFFTTO Discretization has device option:', 'device' in inspect.signature(domain.Discretization.__init__).parameters)
import numpy as np
def q2_gradient(dev):   # B u for biquadratic (Q2) elements on the CPU or the GPU, same random u
    d = domain.Discretization(cell=domain.PeriodicUnitCell(domain_size=[1.0, 0.8], problem_type='elasticity'),
                              nb_of_pixels_global=(16, 12), discretization_type='finite_element',
                              element_type='biquadratic_rectangle', **({'device': 'gpu'} if dev == 'gpu' else {}))
    u, g = d.get_unknown_size_field(name='u'), d.get_displacement_gradient_sized_field(name='g')
    xp = cupy if dev == 'gpu' else np
    u.s[...] = xp.asarray(np.random.default_rng(0).standard_normal(u.s.shape))
    d.fft.communicate_ghosts(u)
    d.apply_gradient_operator_mugrid(u_inxyz=u, grad_u_ijqxyz=g)
    return cupy.asnumpy(g.s) if dev == 'gpu' else np.array(g.s)
g_cpu, g_gpu = q2_gradient('cpu'), q2_gradient('gpu')
print('Q2 gradient GPU = CPU (False: muGrid without the fix of step 4):',
      bool(np.abs(g_gpu - g_cpu).max() < 1e-12 * np.abs(g_cpu).max()))
PY
echo "done: source $VENV/bin/activate"
