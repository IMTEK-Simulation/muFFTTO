"""
Plotting helpers for muFFTTO results.

Functions
---------
plot_field_on_grid
    Plot a pixel-wise constant field on a (possibly deformed) quadrilateral grid
    using ``matplotlib.pyplot.pcolormesh``.
plot_deformed_solid_two_dim
    Plot the deformed solid of a 2D cell, leaving out zero-stiffness pixels
    (voids, a cut domain boundary) and their undefined nodes.
get_grid_coords_two_dim
    The node coordinates of a 2D periodic grid (including the periodic boundary
    nodes): the regular grid, or the moved nodes of an adapted grid.
get_deformed_grid_coords_two_dim
    Compute the node coordinates of a deformed 2D periodic grid (including the
    periodic boundary nodes) from a macroscopic gradient, a displacement
    fluctuation and the grid (regular or adapted).
visualize_voxels
    3D voxel plot of a phase field.
"""
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

import numpy as np

from .tensor_operations import to_host


def plot_field_on_grid(
        coordinates_for_plot: np.ndarray,
        field_to_plot: np.ndarray,
        name='field',
        plot_grid: bool = True,
        pixel_mask=None,
        axis_labels=('x  / L', 'y  / L'),
        clim=None):
    """
    Function that generates 2D plot with grid lines. Pixel wise constant data
    works with numpy files
    x_plot has shape (number_of_pixels[0]+1, number_of_pixels[1]+1) # also periodic nodes
    field_to_plot has shape (number_of_pixels[0], number_of_pixels[1])

    Parameters
    ----------
    coordinates_for_plot : numpy.ndarray
        Node coordinates of shape ``(2, Nx+1, Ny+1)``; ``coordinates_for_plot[0]``
        are the x- and ``coordinates_for_plot[1]`` the y-coordinates of all grid
        nodes, including the periodic copies on the right/top boundary (e.g. the
        output of :func:`get_deformed_grid_coords_two_dim`).
    field_to_plot : numpy.ndarray
        Pixel-wise constant values of shape ``(Nx, Ny)``; one colour per cell
        (``shading='flat'``).
    name : str, optional
        Title of the plot. Default ``'field'``.
    plot_grid : bool, optional
        If ``True`` (default), cell edges are drawn as thin black lines
        (line width 0.3); otherwise line width 0 (no visible grid).
    pixel_mask : numpy.ndarray of bool, optional
        Shape ``(Nx, Ny)``. If given, only pixels where it is ``True`` are drawn,
        each as its own (deformed) quadrilateral. Use it to hide pixels whose
        corner nodes are not meaningful, e.g. zero-stiffness pixels (void, a cut
        domain boundary) whose nodes have undefined displacements, or pixels
        closed by the periodic copy nodes when the cell is not periodic.
        Default ``None`` draws all pixels.
    axis_labels : tuple of str, optional
        Labels of the x- and y-axis. Default ``('x  / L', 'y  / L')`` for
        coordinates normalised by the cell size ``L``.
    clim : tuple of float, optional
        Colour range ``(vmin, vmax)``. Default ``None``: the range of the whole field.

    Returns
    -------
    None

    Notes
    -----
    Side effect: creates a new figure and calls ``plt.show()`` (blocking in
    interactive back-ends).
    """

    # plot def_F in grid
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    if plot_grid:
        grid_lines_width=0.3
    else:
        grid_lines_width=0
    # matplotlib works with numpy arrays -> copy GPU data to the host
    coordinates_for_plot = to_host(coordinates_for_plot)
    field_to_plot = to_host(field_to_plot)
    # 'flat' shading: field_to_plot[i, j] colours the quadrilateral spanned by
    # nodes (i, j), (i+1, j), (i+1, j+1), (i, j+1) -> needs one more node per axis
    if pixel_mask is None:
        pcm = ax.pcolormesh(coordinates_for_plot[0], coordinates_for_plot[1],
                            field_to_plot, shading='flat', edgecolors='k',
                            cmap='coolwarm', lw=grid_lines_width)
    else:
        # draw only the selected pixels; pcolormesh would still draw edges of masked cells
        pixels = np.argwhere(to_host(pixel_mask))
        i, j = pixels[:, 0], pixels[:, 1]
        corners = np.stack([coordinates_for_plot[:, i, j], coordinates_for_plot[:, i + 1, j],
                            coordinates_for_plot[:, i + 1, j + 1], coordinates_for_plot[:, i, j + 1]])  # [corner, dim, pixel]
        pcm = PolyCollection(np.transpose(corners, (2, 0, 1)), array=np.asarray(field_to_plot, dtype=float)[i, j],
                             cmap='coolwarm', edgecolors='k', linewidths=grid_lines_width)
        # colour scale of the whole field, as without mask (the drawn pixels alone may be constant)
        pcm.set_clim(np.min(field_to_plot), np.max(field_to_plot))
    if clim is not None:
        pcm.set_clim(*clim)
        ax.add_collection(pcm)
        ax.autoscale_view()
    plt.colorbar(pcm, ax=ax)
    plt.xlabel(axis_labels[0])
    plt.ylabel(axis_labels[1])
    ax.set_aspect('equal')
    ax.set_title(name)
    plt.tight_layout()
    plt.show()


def get_grid_coords_two_dim(discretization, grid_nodes_displacement_inxyz=None, physical_coordinates=False):
    """
    The node coordinates of the (undeformed) grid with the periodic copies, ``(2, Nx+1, Ny+1)``: the regular grid
    plus the grid displacement -- by default that of the discretization's adapted grid (``grid='adapted'``), none
    on the regular grid. The periodic copies (last row and column) get the displacement of the first row and column.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    grid_nodes_displacement_inxyz : muGrid.Field, optional
        Grid displacement ``(2, n, Nx, Ny)`` to use instead of that of the discretization's grid.
    physical_coordinates : bool, optional
        Scale the regular coordinates by ``discretization.domain_size`` (default ``False``: normalised to
        ``[0, 1]``; the grid displacement is physical, so then only a unit cell is consistent).

    Notes
    -----
    Serial only (the whole grid on one MPI rank).
    """
    x_ixy = to_host(discretization.get_nodal_points_coordinates_with_periodic_nodes())[:, 0]
    if physical_coordinates:
        x_ixy *= np.asarray(discretization.domain_size)[:, None, None]
    if grid_nodes_displacement_inxyz is None and discretization.grid.is_adapted:
        grid_nodes_displacement_inxyz = discretization.grid.displacement
    if grid_nodes_displacement_inxyz is not None:
        d_ixy = to_host(grid_nodes_displacement_inxyz.s)[:, 0]
        x_ixy[:, :-1, :-1] += d_ixy
        x_ixy[:, -1, :-1] += d_ixy[:, 0, :]               # periodic copies: d is periodic
        x_ixy[:, :-1, -1] += d_ixy[:, :, 0]
        x_ixy[:, -1, -1] += d_ixy[:, 0, 0]
    return x_ixy


def get_deformed_grid_coords_two_dim(discretization,
                                     macro_gradient_ij,
                                     displacement_fluctuation,
                                     grid_nodes_displacement_inxyz=None,
                                     physical_coordinates=False):
    """
    This function calculates deformed grid coordinates.
    It uses original coordinates with periodic extension for plotting.

     linear macroscopic deformation from macro gradient
    and a displacement fluctuation (displacement_fluctuation),
    Add grid-conforming deformation (grid_nodes_displacement_inxyz),
    '

    The deformed position of node ``p`` is assembled in three steps::

        x_p  = x_ref_p + d_grid(x_ref_p)            # adapted grid (get_grid_coords_two_dim)
        x_p += E . x_p                              # macroscopic deformation
        x_p += u_fluct(x_p)                         # periodic fluctuation

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
        Discretization object; only
        ``get_nodal_points_coordinates_with_periodic_nodes()`` is used, which
        returns reference coordinates of shape ``(2, n, Nx+1, Ny+1)`` on the
        unit square ``[0, 1]^2`` (normalised coordinates).
    macro_gradient_ij : numpy.ndarray
        Macroscopic displacement gradient ``E`` of shape ``(2, 2)``.
    displacement_fluctuation : muGrid.Field
        Periodic displacement fluctuation; ``.s`` of shape ``(2, n, Nx, Ny)``.
        Only nodal point ``n = 0`` is used.
    grid_nodes_displacement_inxyz : muGrid.Field, optional
        Displacement of grid nodes from a grid-adaptation step, ``.s`` of shape
        ``(2, n, Nx, Ny)``. If ``None`` (default), the grid of the
        discretization: the moved nodes of an adapted grid, else the regular
        grid.
    physical_coordinates : bool, optional
        If ``True``, the reference coordinates are scaled by
        ``discretization.domain_size`` (physical units, consistent with the
        displacements for any cell size and aspect ratio). Default ``False``:
        coordinates normalised to ``[0, 1]``.

    Returns
    -------
    x_plot_ixyz : numpy.ndarray
        x_plot_ixyz positions of deformed grid nodes, shape ``(2, Nx+1, Ny+1)``,
        including the periodic boundary nodes; suitable as
        ``coordinates_for_plot`` in :func:`plot_field_on_grid`.

    Notes
    -----
    Serial only: the periodic-node copies are taken from local index 0 of the
    fluctuation field, which assumes the whole grid is on one MPI rank.

    Units: the reference coordinates are normalised by the cell size (in
    ``[0, 1]``), while the fluctuation and the grid displacement are in
    physical units, so the result is only consistent for a unit cell
    (``domain_size = [1, 1]``), unless ``physical_coordinates=True``.
    """

    # plotting works with numpy arrays -> copy (possibly GPU) field data to the host once
    u_fluctuation_inxyz = to_host(displacement_fluctuation.s)

    # the grid with periodic extension for plotting, moved by the grid displacement: x_p = x~_p + d(x~_p)
    # (first nodal point per pixel) -> shape (2, Nx+1, Ny+1)
    x_plot_ixyz = get_grid_coords_two_dim(discretization, grid_nodes_displacement_inxyz=grid_nodes_displacement_inxyz,
                                          physical_coordinates=physical_coordinates)
    # macroscopic displacement of a deformed grid Ex_p = E * x_p
    macro_disp_of_a_deformed_grid = np.einsum('ij...,j...->i...', macro_gradient_ij, x_plot_ixyz)
    # add macroscopic displacement
    # u = x_p +  Ex_p
    x_plot_ixyz += macro_disp_of_a_deformed_grid
    # add  displacement fluctuation # u=Ex_p + ũ(x_p)
    x_plot_ixyz[..., :-1, :-1] += u_fluctuation_inxyz[:, 0, ...]

    # add displacement fluctuation at periodic nodes
    # periodicity: u(x = L) = u(x = 0), so the last row/column/corner copy the
    # fluctuation of the first row/column/corner (component 0 = u_x)
    x_plot_ixyz[0, -1, :-1] += u_fluctuation_inxyz[0, 0, 0, :]
    x_plot_ixyz[0, :-1, -1] += u_fluctuation_inxyz[0, 0, :, 0]
    x_plot_ixyz[0, -1, -1] += u_fluctuation_inxyz[0, 0, 0, 0]
    # same for component 1 = u_y
    x_plot_ixyz[1, -1, :-1] += u_fluctuation_inxyz[1, 0, 0, :]
    x_plot_ixyz[1, :-1, -1] += u_fluctuation_inxyz[1, 0, :, 0]
    x_plot_ixyz[1, -1, -1] += u_fluctuation_inxyz[1, 0, 0, 0]

    return x_plot_ixyz


def plot_deformed_solid_two_dim(discretization,
                                macro_gradient_ij,
                                displacement_fluctuation,
                                stiffness_field,
                                field_to_plot=None,
                                name='deformed solid',
                                deformation_scale=1.0,
                                plot_grid: bool = True):
    """
    Plot the deformed solid of a 2D cell; pixels with zero stiffness are not drawn.

    Nodes that touch only zero-stiffness pixels (inside a void, on a domain boundary
    cut by zero-stiffness pixels) have undefined displacements, and the periodic copy
    nodes used to close the grid repeat the displacement of the first row/column. Both
    are only corners of zero-stiffness pixels here, so the picture is not distorted.

    Parameters
    ----------
    discretization : muFFTTO.discretization.Discretization
    macro_gradient_ij : numpy.ndarray
        Macroscopic displacement gradient ``E`` of shape ``(2, 2)``.
    displacement_fluctuation : muGrid.Field
        Periodic displacement fluctuation; ``.s`` of shape ``(2, n, Nx, Ny)``.
    stiffness_field : muGrid.Field
        Scalar quadrature field of a stiffness parameter (e.g. the shear modulus),
        ``.s`` of shape ``(1, 1, q, Nx, Ny)``. A pixel is drawn if its stiffness is
        nonzero at any quadrature point.
    field_to_plot : numpy.ndarray, optional
        Pixel-wise values ``(Nx, Ny)`` used as colours. Default: the pixel-averaged stiffness.
    name : str, optional
        Title of the plot.
    deformation_scale : float, optional
        Magnification of the displacement ``E.x + u`` (default 1, true scale).
    plot_grid : bool, optional
        Draw pixel edges (default ``True``).

    Returns
    -------
    None

    Notes
    -----
    Serial only (as :func:`get_deformed_grid_coords_two_dim`). Calls ``plt.show()``.
    Coordinates are physical (scaled by ``discretization.domain_size``), so cells of any
    size and aspect ratio are drawn to scale.
    """
    stiffness_qxy = to_host(stiffness_field.s)[0, 0]
    solid_pixel_mask = np.any(stiffness_qxy != 0, axis=0)
    if field_to_plot is None:
        field_to_plot = stiffness_qxy.mean(axis=0)
    # colour range of the drawn (solid) pixels only; widened if the field is constant there
    solid_values = np.asarray(to_host(field_to_plot), dtype=float)[solid_pixel_mask]
    clim = (solid_values.min(), solid_values.max())
    if clim[0] == clim[1]:
        clim = (clim[0] - 0.5 * abs(clim[0]) - 1e-30, clim[1] + 0.5 * abs(clim[1]) + 1e-30)

    # x = x_ref + s (E.x_ref + u), x_ref the grid (on an adapted grid its moved nodes)
    x_ref_ixy = get_grid_coords_two_dim(discretization, physical_coordinates=True)
    x_deformed_ixy = get_deformed_grid_coords_two_dim(discretization,
                                                      macro_gradient_ij=macro_gradient_ij,
                                                      displacement_fluctuation=displacement_fluctuation,
                                                      physical_coordinates=True)
    x_plot_ixy = x_ref_ixy + deformation_scale * (x_deformed_ixy - x_ref_ixy)

    if deformation_scale != 1:
        name = f'{name} (displacement x{deformation_scale:g})'
    plot_field_on_grid(coordinates_for_plot=x_plot_ixy,
                       field_to_plot=field_to_plot,
                       name=name,
                       plot_grid=plot_grid,
                       pixel_mask=solid_pixel_mask,
                       axis_labels=('x', 'y'),
                       clim=clim)


def visualize_voxels(phase_field_xyz, figure=None, ax=None):
    """
    Plot a 3D phase field as coloured, semi-transparent voxels.

    Voxels with ``|value| / max|value| >= 0.1`` are drawn. Positive values
    are blue, negative values red, and the opacity of each voxel is
    ``|value| / max|value|``.

    Parameters
    ----------
    phase_field_xyz : np.ndarray, shape (Nx, Ny, Nz)
        Field to plot (e.g. the output of :func:`muFFTTO.geometry.get`).
    figure : matplotlib.figure.Figure, optional
        Existing figure. If None, a new figure is created.
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D, optional
        Existing 3D axes. If None, a 3D subplot is added to the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D

    Notes
    -----
    If ``ax`` is given, its figure is used and ``figure`` is ignored.
    """
    magnitude = np.abs(phase_field_xyz) / np.abs(phase_field_xyz).max()
    # draw only voxels with at least 10 % of the maximal magnitude
    visible = magnitude >= 0.1

    # RGBA colour per voxel (last axis): blue for positive, red for negative,
    # opacity proportional to the magnitude
    face_colors = np.zeros(list(phase_field_xyz.shape) + [4], dtype=np.float32)
    face_colors[phase_field_xyz > 0] = [0, 0, 1, 0]
    face_colors[phase_field_xyz < 0] = [1, 0, 0, 0]
    face_colors[..., -1] = magnitude

    if ax is not None:
        fig = ax.figure
    else:
        fig = plt.figure() if figure is None else figure
        ax = fig.add_subplot(projection='3d')
    ax.voxels(visible, facecolors=face_colors, edgecolor='k', linewidth=0.01)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    return fig, ax
