"""Adaptation methods of :mod:`muFFTTO.grid_adaptation`: graded grids, graded + fitted, image geometries, the cache,
the quality of the interface-fitted grid (Zecevic et al.), and the same grid on any number of MPI ranks."""
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from mpi4py import MPI

from muFFTTO import domain, geometry, grid_adaptation


def periodic_disc(nb_pixels=(32, 32), size=(1.0, 1.0)):
    cell = domain.PeriodicUnitCell(domain_size=list(size), problem_type='elasticity')
    element = 'bilinear_rectangle' if len(size) == 2 else 'trilinear_hexahedron'
    return domain.Discretization(cell, nb_of_pixels_global=nb_pixels, element_type=element, grid='adapted')


def body_disc(nb_pixels=(32, 32)):
    body = domain.Domain([1.0, 1.0], 'elasticity', void_thickness=1 / 16,
                         boundaries={'bottom': 'clamped', 'top': 'sliding', 'left': 'free', 'right': 'free'})
    return domain.Discretization(body, nb_of_pixels_global=nb_pixels, element_type='bilinear_rectangle',
                                 grid='adapted')


def circle(points, centre=(0.5, 0.5), radius=0.2):
    """1 outside a disk, 0 inside (as 'circle_inclusion')."""
    return (np.hypot(points[0] - centre[0], points[1] - centre[1]) > radius).astype(float)


# ---------------------------------------------------------------------------
# graded grids
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('focus, periodic', [(0.3, True), (0.0, True), (0.5, False), (0.2, False), (0.0, False),
                                             (1.0, False)])
def test_graded_axis(focus, periodic):
    """The focus stays, g(focus) = focus; monotone, spacing 1 - strength at the focus and at most 1 + strength;
    the faces stay (g(0) = 0, g(1) = 1), or periodic."""
    strength = 0.7
    s = np.linspace(0, 1, 20001)
    g = grid_adaptation.graded_axis(s, focus, strength, periodic)
    assert grid_adaptation.graded_axis(focus, focus, strength, periodic) == pytest.approx(focus, abs=1e-15)
    if not periodic:
        assert abs(g[0]) < 1e-15 and abs(g[-1] - 1) < 1e-15
    spacing = np.gradient(g, s)
    assert spacing.min() == pytest.approx(1 - strength, abs=1e-6)
    assert spacing.max() <= 1 + strength + 1e-6
    assert s[np.argmin(spacing)] == pytest.approx(focus, abs=1e-3)
    if periodic:                                     # g(s + 1) = g(s) + 1
        np.testing.assert_allclose(grid_adaptation.graded_axis(s + 1, focus, strength), g + 1, atol=1e-14)


def test_graded_on_a_periodic_cell():
    """A rectangular cell graded towards x = 0.25 L_x: the spacing (1 - a) h there, (1 + a) h half a period away,
    y regular; a valid grid with J = (1 - a) at the focus."""
    disc = periodic_disc((64, 32), (2.0, 1.0))
    x = grid_adaptation.graded(disc, focus=(0.25, None), strength=0.75)
    disc.grid.set_grid_deformation(x)
    X = disc.grid.regular_vertex_coordinates()
    np.testing.assert_array_equal(x[1], X[1])
    spacing = np.diff(np.concatenate([x[0, :, 0], [x[0, 0, 0] + 2.0]])) / (2.0 / 64)    # the periodic image
    assert spacing.min() == pytest.approx(0.25, abs=0.01) and spacing.max() == pytest.approx(1.75, abs=0.01)
    assert x[0, np.argmin(spacing), 0] == pytest.approx(0.5, abs=2.0 / 64)
    assert disc.grid.min_J == pytest.approx(spacing.min(), rel=1e-12)       # separable: J = product of spacings


def test_graded_on_a_body_keeps_faces_and_frame():
    """Graded towards the middle of the upper face of a body: the faces stay where they are and planar, the frame
    beyond a graded face does not move, the boundary constraints accept the sliding face; the map of the notched
    plate example (towards y = 1/2) is graded_axis."""
    disc = body_disc()
    X = disc.grid.regular_vertex_coordinates()
    x = grid_adaptation.graded(disc, focus=(0.5, 1.0), strength=(0.5, 0.8))
    disc.grid.set_grid_deformation(x)
    (i0, j0), n = disc.body_pixel_offset, 32
    for j in (j0, j0 + n):                                         # bottom and top face: planar, in place
        np.testing.assert_array_equal(x[1, :, j], X[1, :, j])
    for i in (i0, i0 + n):                                         # left and right face
        np.testing.assert_array_equal(x[0, i, :], X[0, i, :])
    np.testing.assert_array_equal(x[1, :, :j0], X[1, :, :j0])      # the frame beyond the faces
    np.testing.assert_array_equal(x[0, :i0], X[0, :i0])
    top_spacing = np.diff(x[1, i0 + n // 2, j0:j0 + n + 1]) * 32
    assert top_spacing[-1] == pytest.approx(0.2, abs=0.01) and top_spacing[0] == pytest.approx(1.8, abs=0.01)
    assert disc.grid.min_J > 0
    disc.boundary_constraints()                                    # the sliding top face is planar

    s = (X[1] - disc.body_origin[1])                               # the notched-plate map
    expected = np.where((s >= 0) & (s <= 1), disc.body_origin[1] + s - 0.75 / (2 * np.pi)
                        * np.sin(2 * np.pi * (s - 0.5)), X[1])
    np.testing.assert_allclose(grid_adaptation.graded(disc, focus=(None, 0.5), strength=0.75)[1], expected,
                               atol=1e-15)


def test_graded_in_3D():
    disc = periodic_disc((8, 8, 8), (1.0, 1.0, 1.0))
    x = grid_adaptation.graded(disc, focus=(0.5, 0.5, None), strength=0.5)
    disc.grid.set_grid_deformation(x)
    spacing = np.diff(np.concatenate([x[0, :, 0, 0], [x[0, 0, 0, 0] + 1.0]])) * 8
    np.testing.assert_allclose(x[1, 0, :, 0], x[0, :, 0, 0])                     # the same map along y
    np.testing.assert_array_equal(x[2], disc.grid.regular_vertex_coordinates()[2])
    assert disc.grid.min_J == pytest.approx(spacing.min() ** 2, rel=1e-12)


def test_graded_rejects_bad_input():
    disc = periodic_disc()
    with pytest.raises(ValueError):
        grid_adaptation.graded(disc, focus=(0.5,), strength=0.5)
    with pytest.raises(ValueError):
        grid_adaptation.graded(disc, focus=(0.5, None), strength=1.0)


def test_pixel_phase():
    """On the regular grid: the geometry at the pixel centres; on a graded grid: at the centres of the moved
    pixels (more pixels inside a disk around the focus)."""
    disc = periodic_disc()
    X = disc.grid.regular_vertex_coordinates()
    centres = X + 0.5 / 32
    np.testing.assert_array_equal(grid_adaptation.pixel_phase(disc, 'circle_inclusion'),
                                  geometry.get('circle_inclusion', centres))
    x = grid_adaptation.graded(disc, focus=(0.5, 0.5), strength=0.6)
    regular = grid_adaptation.pixel_phase(disc, circle)
    graded = grid_adaptation.pixel_phase(disc, circle, x=x)
    assert np.sum(graded == 0) > 2 * np.sum(regular == 0)
    disc.grid.set_grid_deformation(x)                                  # default: the grid of the discretization
    np.testing.assert_array_equal(grid_adaptation.pixel_phase(disc, circle), graded)


# ---------------------------------------------------------------------------
# interface-fitted grids
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('n', [32, 64])
def test_zecevic_puts_every_boundary_node_on_the_interface(n):
    """Circle: every node of the staircase boundary ends on the circle, no element is cut, the grid is far from
    degenerate and the misassigned area is far below the staircase's (the springs of the interior act on the
    displacement: the regular grid is their equilibrium)."""
    d_g, phase, info = grid_adaptation.adapt_grid((n, n), 'circle_inclusion', verbose=False)
    regular = grid_adaptation.grid_quality(np.zeros_like(d_g), phase, 'circle_inclusion')
    assert info['nb_on_interface'] == info['nb_boundary_nodes']
    assert info['nb_cut'] < 0.25 * regular['nb_cut']
    assert info['min_gauss_J'] > 0.1
    assert info['max_move'] < 1.0
    assert info['misassigned_area'] < 0.02 * regular['misassigned_area']


def test_graded_and_fitted():
    """Fitted in the graded coordinates, then graded: the interface nodes on the physical circle, the grid graded
    (finer at the focus than the fitted grid alone)."""
    disc = periodic_disc()
    grading = {'focus': (0.5, 0.5), 'strength': 0.5}
    x, phase = grid_adaptation.zecevic(disc, circle, grading=grading, verbose=False)
    disc.grid.set_grid_deformation(x, phase=phase)
    assert disc.grid.min_J > 0
    radius = np.hypot(x[0] - 0.5, x[1] - 0.5)
    assert np.sum(np.abs(radius - 0.2) < 1e-6) > 40                # on the circle
    x_fitted, _ = grid_adaptation.zecevic(disc, circle, verbose=False)
    inside = radius < 0.2 - 1e-6
    assert inside.sum() > 1.5 * (np.hypot(x_fitted[0] - 0.5, x_fitted[1] - 0.5) < 0.2 - 1e-6).sum()


def test_cache(tmp_path, monkeypatch):
    """The second call reads the stored grid; another geometry gets another file."""
    disc = periodic_disc((16, 16))
    x, phase = grid_adaptation.snap(disc, circle, cache=str(tmp_path), verbose=False)
    files = os.listdir(tmp_path)
    assert len(files) == 1
    with monkeypatch.context() as patch:                           # the stored grid is read, not computed
        patch.setattr(grid_adaptation, '_adapt_part', lambda *args: pytest.fail('the grid was computed again'))
        x_again, phase_again = grid_adaptation.snap(disc, circle, cache=str(tmp_path), verbose=False)
    np.testing.assert_array_equal(x_again, x)
    np.testing.assert_array_equal(phase_again, phase)
    grid_adaptation.snap(disc, lambda p: circle(p, radius=0.25), cache=str(tmp_path), verbose=False)
    grid_adaptation.snap(disc, circle, cache=str(tmp_path), min_jacobian=0.1, verbose=False)
    assert len(os.listdir(tmp_path)) == 3


# ---------------------------------------------------------------------------
# geometry from an image
# ---------------------------------------------------------------------------
def test_otsu_threshold():
    rng = np.random.default_rng(0)
    image = rng.normal(0.2, 0.05, (200, 100))
    image[50:150, 20:80] = rng.normal(0.8, 0.05, (100, 60))
    assert 0.4 < grid_adaptation.otsu_threshold(image) < 0.6
    assert grid_adaptation.otsu_threshold(np.array([[0.0, 1.0], [1.0, 0.0]])) == pytest.approx(0.5)


@pytest.mark.parametrize('periodic', [True, False])
def test_image_geometry(periodic):
    """A gray image of a disk at 8 x the grid resolution: Otsu's threshold, the interface its contour line; the
    fitted grid puts its nodes on the circle to the pixel size of the image."""
    m = 256
    centres = (np.arange(m) + 0.5) / m
    px, py = np.meshgrid(centres, centres, indexing='ij')
    image = 1.0 / (1.0 + np.exp(-(np.hypot(px - 0.5, py - 0.5) - 0.2) * m))         # dark disk, bright matrix
    disk = grid_adaptation.image_geometry(image, periodic=periodic)
    assert disk.threshold == pytest.approx(0.5, abs=0.05)
    points = np.array([[0.5, 0.5 + 0.19, 0.5 + 0.21, 0.01], [0.5, 0.5, 0.5, 0.01]])
    np.testing.assert_array_equal(disk(points), [0, 0, 1, 1])
    disc = periodic_disc()
    x, phase = grid_adaptation.zecevic(disc, disk, verbose=False)
    disc.grid.set_grid_deformation(x, phase=phase)
    radius = np.hypot(x[0] - 0.5, x[1] - 0.5)
    near = np.abs(radius - 0.2) < 0.5 / 32
    assert np.abs(radius[near] - 0.2).max() < 1.0 / m


# ---------------------------------------------------------------------------
# MPI: every rank computes the part of its pixels, the grid does not depend on the number of ranks
# ---------------------------------------------------------------------------
def two_rectangles(points):
    """Two rectangles: corners, and interfaces that cross the boundaries between the parts of the ranks."""
    a = (np.abs(points[0] - 0.3) < 0.17) & (np.abs(points[1] - 0.35) < 0.22)
    b = (np.abs(points[0] - 0.72) < 0.12) & (np.abs(points[1] - 0.75) < 0.12)
    return (a | b).astype(float)


def compute_grids(cache, stored):
    """The grids of the adaptation methods, every rank its part, gathered on rank 0 (entry point of
    test_serial_and_mpi_give_the_same_grids). ``stored``: the cache folder holds the grid already (read, not
    computed)."""
    grids = {}

    def keep(name, disc, *arrays):
        for k, array in enumerate(arrays):
            grids[f'{name}_{k}'] = grid_adaptation.gather(disc, array)

    grading = {'focus': (0.5, 0.2), 'strength': 0.5}
    for name, nb_pixels, size, method, shape, options in [
            ('zecevic', (32, 32), (1.0, 1.0), 'zecevic', 'circle_inclusion', {}),
            ('snap', (32, 32), (1.0, 1.0), 'snap', 'circle_inclusion', {}),
            ('zecevic_corners', (24, 21), (1.0, 0.875), 'zecevic', two_rectangles, {}),      # 2 ranks: 11 + 10 rows
            ('snap_corners', (24, 21), (1.0, 0.875), 'snap', two_rectangles, {}),
            ('graded_fitted', (32, 32), (1.0, 1.0), 'zecevic', circle, {'grading': grading})]:
        disc = periodic_disc(nb_pixels, size)
        x, phase = getattr(grid_adaptation, method)(disc, shape, verbose=False, **options)
        disc.grid.set_grid_deformation(x, phase=phase)
        keep(name, disc, x, phase, disc.grid.J.s)
    disc = body_disc()
    x, phase = grid_adaptation.zecevic(disc, lambda p: circle(p, radius=0.25), verbose=False)
    keep('body', disc, x, phase)
    # 3D: graded, and the phase at the centres of the moved pixels
    disc = periodic_disc((8, 8, 8), (1.0, 1.0, 1.0))
    x = grid_adaptation.graded(disc, focus=(0.3, None, 0.6), strength=0.5)
    disc.grid.set_grid_deformation(x)
    keep('graded_3D', disc, x, grid_adaptation.pixel_phase(disc, 'circle_inclusion'), disc.grid.J.s)
    # biquadratic elements: the mid-side and centre nodes from the vertices of the next pixels (ghost layer)
    cell = domain.PeriodicUnitCell(domain_size=[1.0, 1.0], problem_type='elasticity')
    disc = domain.Discretization(cell, nb_of_pixels_global=(16, 16), element_type='biquadratic_rectangle',
                                 grid='adapted')
    disc.grid.set_grid_deformation(grid_adaptation.graded(disc, focus=(0.4, 0.7), strength=0.5))
    keep('biquadratic', disc, disc.grid.displacement.s, disc.grid.J.s)
    # the cache: written by one number of ranks, read by another
    disc = periodic_disc((32, 32))
    adapt = grid_adaptation._adapt_part
    if stored:
        grid_adaptation._adapt_part = None                          # computing would fail
    x, phase = grid_adaptation.zecevic(disc, circle, cache=cache, verbose=False)
    grid_adaptation._adapt_part = adapt
    keep('cache', disc, x, phase)
    return grids


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason='driver test: it spawns its own mpirun, run it without mpirun')
def test_serial_and_mpi_give_the_same_grids(tmp_path):
    """zecevic, snap (corners on the boundary between two parts, an uneven split), graded + fitted, a body with
    faces, 3D, the biquadratic element and the cache (stored by 1 rank, read by 2): the same grid, bit for bit."""
    if not any(os.access(os.path.join(path, 'mpirun'), os.X_OK)
               for path in os.environ.get('PATH', '').split(os.pathsep)):
        pytest.skip('mpirun not found')
    import muGrid
    if not muGrid.has_mpi:
        pytest.skip('muGrid built without MPI (e.g. the PyPI wheel)')
    # importing mpi4py initialised MPI in this process; its environment variables make a nested mpirun fail
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(('OMPI_', 'PMIX_', 'PMI_'))}
    cache = tmp_path / 'cache'
    results = {}
    for nb_ranks in (1, 2):
        output = tmp_path / f'grids_{nb_ranks}.npz'
        run = subprocess.run(['mpirun', '-n', str(nb_ranks), sys.executable, '-m', 'mpi4py', __file__, str(output),
                              str(cache), str(nb_ranks > 1)], env=environment, capture_output=True, text=True)
        assert run.returncode == 0, f'mpirun -n {nb_ranks} failed:\n{run.stdout}\n{run.stderr}'
        results[nb_ranks] = dict(np.load(output))
    assert len(os.listdir(cache)) == 1
    assert sorted(results[2]) == sorted(results[1])
    for name in results[1]:
        np.testing.assert_array_equal(results[2][name], results[1][name], err_msg=name)


if __name__ == '__main__':
    # entry point of test_serial_and_mpi_give_the_same_grids: mpirun -n <n> python test_grid_adaptation.py <out.npz>
    # <cache folder> <stored>
    warnings.simplefilter('ignore')
    values = compute_grids(sys.argv[2], sys.argv[3] == 'True')
    if MPI.COMM_WORLD.rank == 0:
        np.savez(sys.argv[1], **values)
