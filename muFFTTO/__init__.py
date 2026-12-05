#
# Copyright 2023 Martin Ladecky
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""
The entry point for the code

muFFTTO -- FFT-accelerated finite-element homogenization and topology
optimization of periodic microstructures.

The package discretizes a periodic unit cell on a regular (optionally
adapted/deformed) grid, solves the cell problem of linear conductivity or
(small/finite strain) elasticity matrix-free with preconditioned conjugate
gradients (FFT-based preconditioners via muFFT, fields stored in muGrid), and
computes objective functions and adjoint-based sensitivities for
phase-field topology optimization. Parallel execution uses MPI (mpi4py, NuMPI).

Submodules
----------
domain
    The physical problem: ``PeriodicUnitCell`` and ``Domain`` (a body with
    periodic, free, clamped or sliding faces).
discretization
    ``Discretization``: the pixel grid of a cell, its fields and operators
    (interpolation, gradient, Hessian, Laplacian, system matrix), right-hand
    sides and homogenized quantities.
elements
    Reference finite elements: shape functions, quadrature and the operator
    stencils (interpolation, gradient, Hessian, Laplacian) of the supported
    element types.
hourglass_control
    Hourglass control for the one-point hexahedron.
constraints
    Prescribed dofs, and the clamps and forces on the faces of a ``Domain``.
solvers, solvers_nonlinear
    Matrix-free (preconditioned) conjugate-gradient solvers and a Newton-CG
    solver for finite-strain hyperelasticity.
preconditioners, multigrid
    Preconditioners for CG: Green, Jacobi, Green-Jacobi, Dual, CorrectedGreen,
    and a geometric multigrid V-cycle.
sparse_assembly, direct_solvers
    The sparse system matrix, assembled element by element, and sparse direct
    solvers that also return the inertia.
error_bounds
    Error bounds and stopping rules for PCG in homogenization.
material_data
    ``ScaledMaterial``: scalar fields times constant tensors.
material_models, phase_field_fracture
    Constitutive models (stress and algorithmic tangent) for elasticity, and
    the AT1/AT2 phase-field fracture models.
tensor_operations
    Pointwise tensor algebra (contractions, inverse, determinant, trace) on
    muGrid fields with layout ``[i, j, q, x, y, z]``.
geometry
    Periodic microstructure geometries: composable shapes (box, ball, set
    operations), phase fields from shapes, and a registry of named geometries.
    Works point-wise on local pixel coordinates, so it is MPI-parallel.
microstructure_library
    Backward-compatible ``get_geometry`` wrapper around :mod:`geometry`.
topology_optimization
    Objectives, phase-field (double-well + gradient) regularization and
    adjoint sensitivities for elasticity topology optimization.
topology_optimization_conductivity
    Flux-matching objective and adjoint sensitivities for conductivity
    topology optimization.
density_filter
    Density filter and Heaviside projection (density-based topology
    optimization).
grids
    Regular and adapted grids: ``Discretization(..., grid='adapted')``,
    ``grid.set_grid_deformation(x)`` moves the vertices.
grid_adaptation
    Adaptation methods that return the vertex coordinates of the local pixels
    (every MPI rank computes its part): interface-fitted (``zecevic``,
    ``snap``), ``graded``, graded + fitted, geometries from images (Otsu's
    threshold).
visualization_utils
    Matplotlib helpers for plotting fields on (deformed) 2D grids.
io_utils
    Save and load muGrid fields (MPI-parallel NetCDF via muGrid.FileIONetCDF):
    snapshots, time series with per-frame values, and a numpy reader.
"""

__version__ = '0.0.1'
