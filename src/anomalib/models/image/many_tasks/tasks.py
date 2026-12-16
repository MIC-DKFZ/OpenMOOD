# Copyright (c) 2022 Matthew Baugh
# SPDX-License-Identifier: MIT
# ruff: noqa - vendored code kept as in the original: its global np.random calls define the task distributions

"""Self-supervised tasks and training data of Many-Tasks-Make-Light-Work (Baugh et al., MICCAI 2023).

Vendored from https://github.com/matt-baugh/many-tasks-make-light-work (commit 686b2c9: ``multitask_method/tasks``,
``training/train_setup.py`` and ``training/training_dataset.py``) and the DST Poisson solver of
https://github.com/matt-baugh/pytorch-poisson-image-editing (pie-torch 0.0.1, ``blend_dst_numpy``). Only what the five
brain-MRI tasks use is kept, and lambdas became ``functools.partial`` so the tasks pickle into data-loader workers;
the logic is unchanged.

MIT License

Copyright (c) 2022 Matthew Baugh

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import functools
import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import scipy.fft
import torch
from numpy.linalg import norm
from scipy import ndimage
from skimage import morphology
from torch.utils.data import Dataset

from .torch_model import z_normalise

# ---------------------------------------------------------------- tasks/utils.py


def accumulate_rotation(init_matrix: npt.NDArray, angle: float, axes: tuple[int, int]) -> npt.NDArray:
    """Multiply the rotation by ``angle`` (radians) within ``axes`` onto the current transformation matrix."""
    cos_ang = np.cos(angle)
    sin_ang = np.sin(angle)

    rot_mat = np.identity(len(init_matrix))

    # Note: as the axes are always in ascending order, that does mean that for N>2, some rotations may be backwards
    # (due to the sine/-sine always being in wrong places)
    # BUT because we're sampling it symmetrically around 0 the distribution doesn't change.
    a1, a2 = axes
    rot_mat[a1, a1] = rot_mat[a2, a2] = cos_ang
    rot_mat[a1, a2] = -sin_ang
    rot_mat[a2, a1] = sin_ang
    return rot_mat @ init_matrix


def accumulate_scaling(init_matrix: npt.NDArray, scale: float) -> npt.NDArray:
    """Multiply a scaling by ``scale`` onto the current (cartesian) transformation matrix."""
    scale_mat = np.identity(len(init_matrix)) * scale

    return scale_mat @ init_matrix


def get_patch_slices(patch_corner: np.ndarray, patch_shape: tuple[int, ...]) -> tuple[slice, ...]:
    return tuple([slice(c, c + d) for (c, d) in zip(patch_corner, patch_shape, strict=False)])


# Same as above, but with additional slice at beginning to include all image channels.
def get_patch_image_slices(patch_corner: np.ndarray, patch_shape: tuple[int, ...]) -> tuple[slice, ...]:
    return tuple([slice(None)] + list(get_patch_slices(patch_corner, patch_shape)))


def nsa_sample_dimension(lb: int, ub: int, img_d: int) -> int:
    gamma_lb = 0.03
    gamma_shape = 2
    gamma_scale = 0.1

    gamma_sample = (gamma_lb + np.random.gamma(gamma_shape, gamma_scale)) * img_d

    return int(np.clip(gamma_sample, lb, ub))


# ---------------------------------------------------------------- tasks/labelling.py


class FlippedGaussianLabeller:
    """Label = 1 - exp(-d^2 / (2 std^2)) of the mean absolute intensity change d, closed and reconstructed per region."""

    def __init__(self, std: float) -> None:
        self.std = std
        self.binary_structures = {}

    def label_fn(self, x: npt.NDArray[float] | float) -> npt.NDArray[float] | float:
        return 1 - np.exp(-(x**2) / (2 * self.std**2))

    def __call__(self, aug_img: npt.NDArray[float], orig_img: npt.NDArray[float], mask: npt.NDArray[bool]) \
            -> npt.NDArray[float]:
        """Label map of where ``aug_img`` (anomalies applied within ``mask``) differs from ``orig_img``."""
        avg_diff = np.mean(mask * np.abs(aug_img - orig_img), axis=0)
        scaled_diff = self.label_fn(avg_diff)

        assert np.all(scaled_diff >= 0)

        num_dims = len(mask.shape)
        if num_dims not in self.binary_structures:
            self.binary_structures[num_dims] = ndimage.generate_binary_structure(num_dims, 2)

        bin_structure = self.binary_structures[num_dims]

        for anom_slice in ndimage.find_objects(ndimage.label(mask)[0]):
            anom_region_label = ndimage.grey_closing(scaled_diff[anom_slice], footprint=bin_structure)

            recon_seed = np.copy(anom_region_label)
            recon_seed[num_dims * (slice(1, -1),)] = anom_region_label.max()
            scaled_diff[anom_slice] = morphology.reconstruction(recon_seed, anom_region_label,
                                                                method="erosion",
                                                                footprint=bin_structure)
        return scaled_diff


# ---------------------------------------------------------------- tasks/task_shape.py


class DeformedHypershapePatchMaker(ABC):

    def __init__(self, aligned_distance_to_edge_fn: Callable[[npt.NDArray[int], npt.NDArray[float],
                                                              npt.NDArray[float]], npt.NDArray[float]],
                 sample_dist: Callable[[int, int, int], int]) -> None:
        # Instead of mask function, need inclusion test function
        # takes shape + point as parameters
        self.aligned_distance_to_edge_fn = aligned_distance_to_edge_fn
        self.sample_dist = sample_dist
        self.rng = np.random.default_rng()

    @abstractmethod
    def within_aligned_shape(self, array_of_coords: npt.NDArray[float], shape_size: npt.NDArray[int]) \
            -> npt.NDArray[bool]:
        """Calculates whether a point is within an aligned shape with dimensions shape_size."""

    def make_shape_intersect_function(self, inv_trans_matrix: npt.NDArray[float], trans_matrix: npt.NDArray[float],
                                      shape_size: npt.NDArray[int]) \
            -> Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]:
        return lambda orig, direction: trans_matrix @ self.aligned_distance_to_edge_fn(shape_size,
                                                                                       inv_trans_matrix @ orig,
                                                                                       inv_trans_matrix @ direction)

    def get_patch_mask_and_intersect_fn(self, dim_bounds: list[tuple[int, int]], img_dims: np.ndarray) \
            -> tuple[npt.NDArray[bool], Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]]:

        shape = np.array([self.sample_dist(lb, ub, d) for ((lb, ub), d) in zip(dim_bounds, img_dims, strict=False)])
        num_dims = len(dim_bounds)

        trans_matrix = np.identity(num_dims)

        # Instead of transforming mask, accumulate transformation matrix
        for d in range(num_dims):
            other_dim = self.rng.choice([i for i in range(num_dims) if i != d])
            shear_factor = self.rng.normal(scale=0.2)
            trans_matrix[d, other_dim] = shear_factor

        # Rotate mask, using all possible access combinations
        trans_matrix = functools.reduce(lambda m, ds: accumulate_rotation(m,
                                                                          self.rng.uniform(-np.pi / 2, np.pi / 2),
                                                                          ds),
                                        itertools.combinations(range(num_dims), 2),
                                        trans_matrix)

        # Using corner points, calculate size of resulting shape
        shape_width = (shape - 1) / 2
        corner_coord_grid = np.array(np.meshgrid(*np.stack([shape_width, -shape_width], axis=-1), indexing="ij"))
        corner_coords = corner_coord_grid.reshape(num_dims, 2 ** num_dims)

        trans_corner_coords = trans_matrix @ corner_coords
        min_trans_coords = np.floor(np.min(trans_corner_coords, axis=1))
        max_trans_coords = np.ceil(np.max(trans_corner_coords, axis=1))
        final_grid_shape = max_trans_coords + 1 - min_trans_coords

        # Check if transformations have made patch too big
        ub_shape = np.array([ub for _, ub in dim_bounds])
        if np.any(final_grid_shape > ub_shape):
            # If so, scale down to be within limits.
            max_scale_diff = np.max(final_grid_shape / ub_shape)
            trans_matrix = accumulate_scaling(trans_matrix, 1 / max_scale_diff)

            # Repeat calculations with new transformation matrix
            trans_corner_coords = trans_matrix @ corner_coords
            min_trans_coords = np.floor(np.min(trans_corner_coords, axis=1))
            max_trans_coords = np.ceil(np.max(trans_corner_coords, axis=1))
            final_grid_shape = max_trans_coords + 1 - min_trans_coords

        # Create meshgrid of coords of resulting shape
        coord_ranges = [np.arange(lb, ub + 1) for lb, ub in zip(min_trans_coords, max_trans_coords, strict=False)]
        coord_grid = np.array(np.meshgrid(*coord_ranges, indexing="ij"))

        # Apply inverse transformation matrix, to compute sampling points
        inv_trans_matrix = np.linalg.inv(trans_matrix)
        inv_coord_grid_f = inv_trans_matrix @ np.reshape(coord_grid, (num_dims, -1))

        # Apply inclusion test function, giving an array containing a boolean for each coordinate.
        inv_result_grid_f = self.within_aligned_shape(inv_coord_grid_f, shape)

        return np.reshape(inv_result_grid_f, final_grid_shape.astype(int)), \
            self.make_shape_intersect_function(inv_trans_matrix, trans_matrix, shape)


def intersect_to_aligned_hyperrectangle_edge(hyperrectangle_shape: npt.NDArray[int],
                                             origin: npt.NDArray[float],
                                             direction: npt.NDArray[float]) -> npt.NDArray[float]:
    """Edge points of an axis-aligned hyperrectangle hit by lines from ``origin`` (D, N) along ``direction`` (D, N)."""
    rect_width = np.reshape(hyperrectangle_shape / 2, (-1, 1))
    # Normalise direction magnitudes
    direction = direction / np.linalg.norm(direction, axis=0)

    max_dir = rect_width - origin
    min_dir = - rect_width - origin

    # Shape (2D, N)
    all_edge_distances = np.concatenate([max_dir / direction,
                                         min_dir / direction])

    # Set any behind distances to inf, so we don't choose them
    all_edge_distances[all_edge_distances < 0] = np.inf

    # Shape (N,)
    min_distances = np.min(all_edge_distances, axis=0)

    min_is_inf = min_distances == np.inf
    assert not np.any(min_is_inf), f"Some lines are outside bounding box:\n" \
                                   f"rectangle shape: {hyperrectangle_shape}," \
                                   f"origins - {origin[min_is_inf]},\n" \
                                   f"directions -  {direction[min_is_inf]}"

    return origin + direction * min_distances


class DeformedHyperrectanglePatchMaker(DeformedHypershapePatchMaker):

    def __init__(self, sample_dist: Callable[[int, int, int], int]) -> None:
        super().__init__(intersect_to_aligned_hyperrectangle_edge, sample_dist)

    def within_aligned_shape(self, array_of_coords: npt.NDArray[float], shape_size: npt.NDArray[int]) \
            -> npt.NDArray[bool]:
        rect_width = np.reshape(shape_size / 2, (-1, 1))
        return np.all(-rect_width <= array_of_coords, axis=0) & np.all(array_of_coords <= rect_width, axis=0)


def intersect_aligned_hyperellipse_edge(hyperellipse_shape: npt.NDArray[int],
                                        origin: npt.NDArray[float],
                                        direction: npt.NDArray[float]) -> npt.NDArray[float]:
    """Edge points of an axis-aligned hyperellipse hit by lines from ``origin`` (D, N) along ``direction`` (D, N)."""
    ellipse_radii_sq = np.reshape((hyperellipse_shape / 2) ** 2, (-1, 1))
    # Normalise direction magnitudes
    direction = direction / np.linalg.norm(direction, axis=0)

    # Compute quadratic coefficients, all shape (N)
    a = np.sum(direction ** 2 / ellipse_radii_sq, axis=0)
    b = np.sum(2 * origin * direction / ellipse_radii_sq, axis=0)
    c = np.sum(origin ** 2 / ellipse_radii_sq, axis=0) - 1

    # Solve quadratic, (N)
    det = b ** 2 - 4 * a * c

    det_is_negative = det < 0
    assert not np.any(det_is_negative), f"Some lines never intersect ellipse:\n" \
                                        f"Ellipse shape: {hyperellipse_shape}\n" \
                                        f"origins: {origin[det_is_negative]}" \
                                        f"directions: {direction[det_is_negative]}"

    solutions = (-b + np.array([[1], [-1]]) * np.sqrt(det)) / (2 * a)

    # Make any negative solutions (behind origin) infinity so we don't choose them
    solutions[solutions < 0] = np.inf

    min_solutions = np.min(solutions, axis=0)
    min_is_inf = min_solutions == np.inf
    assert not np.any(min_is_inf), f"Some lines are outside ellipse:\n" \
                                   f"ellipse shape: {hyperellipse_shape}," \
                                   f"origins - {origin[min_is_inf]},\n" \
                                   f"directions -  {direction[min_is_inf]}"
    return origin + direction * min_solutions


class DeformedHyperellipsePatchMaker(DeformedHypershapePatchMaker):

    def __init__(self, sample_dist: Callable[[int, int, int], int]) -> None:
        super().__init__(intersect_aligned_hyperellipse_edge, sample_dist)

    def within_aligned_shape(self, array_of_coords: npt.NDArray[float], shape_size: npt.NDArray[int]) \
            -> npt.NDArray[bool]:
        ellipse_radii = np.reshape(shape_size / 2, (-1, 1))
        return np.sum(array_of_coords ** 2 / ellipse_radii ** 2, axis=0) <= 1


class EitherDeformedHypershapePatchMaker:

    def __init__(self, sample_dist: Callable[[int, int, int], int]) -> None:
        self.rect_maker = DeformedHyperrectanglePatchMaker(sample_dist)
        self.ellip_maker = DeformedHyperellipsePatchMaker(sample_dist)

    def get_patch_mask_and_intersect_fn(self, dim_bounds: list[tuple[int, int]], img_dims: np.ndarray) \
            -> tuple[npt.NDArray[bool], Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]]:
        chosen_task = np.random.choice([self.rect_maker, self.ellip_maker])
        return chosen_task.get_patch_mask_and_intersect_fn(dim_bounds, img_dims)


# ---------------------------------------------------------------- tasks/base_task.py


class BaseTask(ABC):

    def __init__(self, sample_labeller: FlippedGaussianLabeller | None = None, **all_kwargs) -> None:
        self.sample_labeller = sample_labeller
        self.rng = np.random.default_rng()
        self.anomaly_shape_maker = EitherDeformedHypershapePatchMaker(nsa_sample_dimension)
        self.all_kwargs = all_kwargs

    def __call__(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None) \
            -> tuple[npt.NDArray[float], npt.NDArray[float]]:
        """Apply the task to one sample (C, *spatial) with object mask (*spatial); returns it and its label map."""
        aug_sample = sample.copy()
        sample_shape = np.array(sample.shape[1:])
        anomaly_mask = np.zeros(sample_shape, dtype=bool)

        min_anom_prop = self.all_kwargs.get("min_anom_prop", 0.06)
        max_anom_prop = self.all_kwargs.get("max_anom_prop", 0.8)
        min_dim_lens = (min_anom_prop * sample_shape).round().astype(int)
        max_dim_lens = (max_anom_prop * sample_shape).round().astype(int)
        dim_bounds = list(zip(min_dim_lens, max_dim_lens, strict=False))

        # For random number of times
        for _ in range(4):

            # Compute anomaly mask
            curr_anomaly_mask, intersect_fn = self.anomaly_shape_maker.get_patch_mask_and_intersect_fn(dim_bounds,
                                                                                                       sample_shape)
            # Choose anomaly location
            anomaly_corner = self.find_valid_anomaly_location(curr_anomaly_mask, sample_mask, sample_shape)

            # Apply self-supervised task
            aug_sample = self.augment_sample(aug_sample, sample_mask, anomaly_corner, curr_anomaly_mask, intersect_fn)
            anomaly_mask[get_patch_slices(anomaly_corner, curr_anomaly_mask.shape)] |= curr_anomaly_mask

            # Randomly brake at end of loop, ensuring we get at least 1 anomaly
            if self.rng.random() > 0.5:
                break

        if self.sample_labeller is not None:
            return aug_sample, self.sample_labeller(aug_sample, sample, anomaly_mask)
        # If no labeller is provided, we are probably in a calibration process
        return aug_sample, np.expand_dims(anomaly_mask, 0)

    def find_valid_anomaly_location(self, curr_anomaly_mask: npt.NDArray[bool],
                                    sample_mask: npt.NDArray[bool] | None,
                                    sample_shape: npt.NDArray[int]) -> npt.NDArray[int]:
        curr_anomaly_shape = np.array(curr_anomaly_mask.shape)
        min_corner = np.zeros(len(sample_shape))
        max_corner = sample_shape - curr_anomaly_shape
        # - Apply anomaly at location
        while True:
            anomaly_corner = self.rng.integers(min_corner, max_corner, endpoint=True)

            # If the sample mask is None, any location within the bounds is valid
            if sample_mask is None:
                break

            # Otherwise, we need to check that the intersection of the anomaly mask and the sample mask is at least 50%
            target_patch_obj_mask = sample_mask[get_patch_slices(anomaly_corner, curr_anomaly_mask.shape)]
            if (np.sum(target_patch_obj_mask & curr_anomaly_mask) / np.sum(curr_anomaly_mask)) >= 0.5:
                break
        return anomaly_corner

    @abstractmethod
    def augment_sample(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None,
                       anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                       anomaly_intersect_fn: Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]) \
            -> npt.NDArray[float]:
        """Apply the task to the region at ``anomaly_corner`` covered by ``anomaly_mask``.

        ``anomaly_intersect_fn`` finds, for a line's origin and direction, its intersection with the mask's edge.
        """


# ---------------------------------------------------------------- tasks/blending_methods.py + pie-torch


def blend_dst_numpy(target: np.ndarray, source: np.ndarray, mask: np.ndarray, corner_coord: np.ndarray,
                    mix_gradients: bool, channels_dim: int | None = None) -> np.ndarray:
    """Poisson image editing solved with a discrete sine transform (pie-torch; after OpenCV's seamlessClone)."""
    num_dims = len(target.shape)
    if channels_dim is not None:
        channels_dim %= num_dims    # Determine dimensions to operate on
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    corner_dict = dict(zip(chosen_dimensions, corner_coord, strict=False))

    result = target.copy()
    target = target[tuple([slice(corner_dict[i], corner_dict[i] + s_s) if i in chosen_dimensions else slice(None)
                           for i, s_s in enumerate(source.shape)])]

    # Zero edges of mask, to avoid artefacts
    for d in range(len(mask.shape)):
        mask[tuple([[0, -1] if i == d else slice(s) for i, s in enumerate(mask.shape)])] = 0

    # Compute gradients
    grad_kernel_1 = np.array([0, -1, 1])
    target_grads = [ndimage.correlate1d(target, grad_kernel_1, axis=d, mode="mirror") for d in chosen_dimensions]
    source_grads = [ndimage.correlate1d(source, grad_kernel_1, axis=d, mode="mirror") for d in chosen_dimensions]

    # Blend gradients, MIXING IS DONE AT INDIVIDUAL DIMENSION LEVEL!
    if mix_gradients:
        source_grads = [np.where(np.abs(t_g) >= np.abs(s_g), t_g, s_g)
                        for t_g, s_g in zip(target_grads, source_grads, strict=False)]

    if channels_dim is not None:
        mask = np.expand_dims(mask, channels_dim)

    blended_grads = [t_g * (1 - mask) + s_g * mask for t_g, s_g in zip(target_grads, source_grads, strict=False)]

    # Compute laplacian
    grad_kernel_2 = np.array([-1, 1, 0])
    laplacian = sum([ndimage.correlate1d(grad, grad_kernel_2, axis=grad_dim, mode="mirror")
                     for grad, grad_dim in zip(blended_grads, chosen_dimensions, strict=False)])

    boundary_points = target.copy()
    # Zero all pixels except boundaries
    boundary_points[tuple([slice(1, s - 1) if i in chosen_dimensions else slice(None)
                           for i, s in enumerate(boundary_points.shape)])] = 0
    # Compute laplacian for boundaries
    lap_kernel = np.zeros([3 if i in chosen_dimensions else 1 for i in range(num_dims)])
    k_centre = [1 if i in chosen_dimensions else 0 for i in range(num_dims)]
    lap_kernel[tuple(k_centre)] = -2 * len(chosen_dimensions)
    for c_d in chosen_dimensions:
        for c_c in [0, 2]:
            lap_kernel[tuple([c_c if i == c_d else k for i, k in enumerate(k_centre)])] = 1

    boundary_points = ndimage.correlate(boundary_points, lap_kernel, mode="mirror")

    # Subtract boundary's influence from laplacian
    mod_diff = laplacian - boundary_points
    mod_diff = mod_diff[tuple([slice(1, -1) if i in chosen_dimensions else slice(None)
                               for i, s in enumerate(mod_diff.shape)])]

    # I identified the dst type as both reference implementations implement the DST via a DFFT, and the matlab code
    # implementation of the inverse also matches the inverse formulation for type 1.
    transformed = scipy.fft.dstn(mod_diff, type=1, axes=chosen_dimensions)

    eigenvalues = [2 * np.cos(np.pi * (np.arange(mod_diff.shape[i]) + 1) / (target.shape[i] - 1)) - 2
                   for i in chosen_dimensions]

    denorm = sum([e.reshape(tuple([-1 if j == i else 1 for j in range(num_dims)]))
                  for i, e in zip(chosen_dimensions, eigenvalues, strict=False)])
    transformed /= denorm

    blended = scipy.fft.idstn(transformed, type=1, axes=chosen_dimensions)

    res_indices = tuple([slice(corner_dict[i] + 1, corner_dict[i] + 1 + s_s) if i in chosen_dimensions else slice(None)
                         for i, s_s in enumerate(blended.shape)])
    result[res_indices] = blended
    return result


def poisson_image_editing(sample: npt.NDArray[float], source_to_blend: npt.NDArray[float],
                          anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool], mix_gradients: bool) \
        -> npt.NDArray[float]:
    raw_blended = blend_dst_numpy(sample, source_to_blend, anomaly_mask, anomaly_corner, mix_gradients, channels_dim=0)
    spatial_axis = tuple(range(1, len(sample.shape)))
    return np.clip(raw_blended, sample.min(axis=spatial_axis, keepdims=True),
                   sample.max(axis=spatial_axis, keepdims=True))


# ---------------------------------------------------------------- tasks/patch_blending_task.py


class BasePatchBlendingTask(BaseTask):

    def __init__(self, sample_labeller: FlippedGaussianLabeller | None,
                 get_source_sample_and_mask: Callable[[], tuple[npt.NDArray[float], npt.NDArray[bool] | None]],
                 blend_images: Callable[[npt.NDArray[float], npt.NDArray[float], npt.NDArray[int], npt.NDArray[bool]],
                                        npt.NDArray[float]],
                 **all_kwargs) -> None:
        super().__init__(sample_labeller, **all_kwargs)
        self.get_source_sample_and_mask = get_source_sample_and_mask
        self.blend_images = blend_images

    def augment_sample(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None,
                       anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                       anomaly_intersect_fn: Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]) \
            -> npt.NDArray[float]:

        num_channels = sample.shape[0]
        num_dims = len(sample.shape[1:])

        # Sample source to blend into current sample
        source_sample, source_sample_mask = self.get_source_sample_and_mask()
        source_sample_shape = np.array(source_sample.shape[1:])
        assert len(source_sample_shape) == num_dims, "Source and target have different number of spatial dimensions: " \
                                                     f"s-{len(source_sample_shape)}, t-{num_dims}"
        assert source_sample.shape[0] == num_channels, \
            f"Source and target have different number of channels: s-{source_sample.shape[0]}, t-{num_channels}"

        # Compute INVERSE transformation matrix for parameters (rotation, resizing)
        # This is the backwards operation (final source region -> initial source region).

        trans_matrix = functools.reduce(lambda m, ds: accumulate_rotation(m,
                                                                          self.rng.uniform(-np.pi / 4, np.pi / 4),
                                                                          ds),
                                        itertools.combinations(range(num_dims), 2),
                                        np.identity(num_dims))

        # Compute effect on corner coords
        target_anomaly_shape = np.array(anomaly_mask.shape)
        corner_coords = np.array(np.meshgrid(*np.stack([np.zeros(num_dims), target_anomaly_shape], axis=-1),
                                             indexing="ij")).reshape(num_dims, 2 ** num_dims)

        trans_corner_coords = trans_matrix @ corner_coords
        min_trans_coords = np.floor(np.min(trans_corner_coords, axis=1))
        max_trans_coords = np.ceil(np.max(trans_corner_coords, axis=1))
        init_grid_shape = max_trans_coords - min_trans_coords

        # Sample scale and clip so that source region isn't too big
        max_scale = np.min(0.8 * source_sample_shape / init_grid_shape)

        # Compute final transformation matrix
        scale_change = 1 + self.rng.exponential(scale=0.1)
        scale_raw = self.rng.choice([scale_change, 1 / scale_change])
        scale = np.minimum(scale_raw, max_scale)

        trans_matrix = accumulate_scaling(trans_matrix, scale)

        # Recompute effect on corner coord
        trans_corner_coords = trans_matrix @ corner_coords
        min_trans_coords = np.floor(np.min(trans_corner_coords, axis=1))
        max_trans_coords = np.ceil(np.max(trans_corner_coords, axis=1))
        final_init_grid_shape = max_trans_coords - min_trans_coords

        # Choose anomaly source location
        final_init_grid_shape = final_init_grid_shape.astype(int)
        min_corner = np.zeros(len(source_sample_shape))
        max_corner = source_sample_shape - final_init_grid_shape

        while True:
            source_corner = self.rng.integers(min_corner, max_corner, endpoint=True)

            # Don't want to actually calculate mask overlap, as would need to apply all transformations to mask in
            # reverse, which would take time. Better use heuristic that, if middle of patch is in mask, then probably
            # a good amount (>50%) of patch is covered by object
            if source_sample_mask is None or source_sample_mask[tuple(source_corner + final_init_grid_shape // 2)]:
                break

        # Extract source
        source_orig = source_sample[get_patch_image_slices(source_corner, tuple(final_init_grid_shape))]

        # Because we computed the backwards transformation we don't need to inverse the matrix
        source_to_blend = np.stack([ndimage.affine_transform(chan, trans_matrix, offset=-min_trans_coords,
                                                             output_shape=tuple(target_anomaly_shape))
                                    for chan in source_orig])

        spatial_axis = tuple(range(1, len(source_sample.shape)))
        # Spline interpolation can make values fall outside domain, so clip to the original range
        source_to_blend = np.clip(source_to_blend,
                                  source_sample.min(axis=spatial_axis, keepdims=True),
                                  source_sample.max(axis=spatial_axis, keepdims=True))

        # As the blending can alter areas outside the mask, update the mask with any effected areas
        aug_sample = self.blend_images(sample, source_to_blend, anomaly_corner, anomaly_mask)
        sample_slices = get_patch_image_slices(anomaly_corner, tuple(anomaly_mask.shape))
        sample_diff = np.mean(np.abs(sample[sample_slices] - aug_sample[sample_slices]), axis=0)
        anomaly_mask[sample_diff > 0.001] = True

        # Return sample with source blended into it
        return aug_sample


# ---------------------------------------------------------------- tasks/deformation_task.py


class BaseDeformationTask(BaseTask):

    @abstractmethod
    def compute_mapping(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None,
                        anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                        anomaly_intersect_fn: Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]) \
            -> npt.NDArray[float]:
        """Returns array of size (*anomaly_mask.shape, len(anomaly_mask.shape))."""

    def augment_sample(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None,
                       anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                       anomaly_intersect_fn: Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]) \
            -> npt.NDArray[float]:
        num_channels = sample.shape[0]
        mapping = self.compute_mapping(sample, sample_mask, anomaly_corner, anomaly_mask, anomaly_intersect_fn)
        sample_slices = get_patch_slices(anomaly_corner, tuple(anomaly_mask.shape))

        for chan in range(num_channels):
            sample[chan][sample_slices] = ndimage.map_coordinates(sample[chan][sample_slices],
                                                                  mapping,
                                                                  mode="nearest")

        return sample


class RadialDeformationTask(BaseDeformationTask):

    def __init__(self, sample_labeller: FlippedGaussianLabeller | None, deform_factor: float | None = None,
                 deform_centre: npt.NDArray | None = None, **kwargs) -> None:
        super().__init__(sample_labeller, **kwargs)
        self.deform_factor = deform_factor
        self.deform_centre = deform_centre

    def get_deform_factor(self, def_centre: npt.NDArray[int], anomaly_mask: npt.NDArray[bool]) -> float:
        return self.deform_factor if self.deform_factor is not None else 2 ** self.rng.uniform(0.5, 2)

    @abstractmethod
    def compute_new_distance(self, curr_distance: float, max_distance: float, factor: float) -> float:
        """Compute new distance for point to be sampled from."""

    def compute_mapping(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None,
                        anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                        anomaly_intersect_fn: Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]) \
            -> npt.NDArray[float]:
        # NOTE: This assumes that the shape is convex, will make discontinuities if it's not.

        anomaly_shape = np.array(anomaly_mask.shape)
        num_dims = len(anomaly_shape)

        # Expand so can later be broadcast with (D, N)
        mask_centre = (anomaly_shape - 1) / 2
        exp_mask_centre = np.reshape(mask_centre, (-1, 1))
        # Shape (D, N)
        poss_centre_coords = np.stack(np.nonzero(anomaly_mask))
        def_centre = self.deform_centre if self.deform_centre is not None else \
            poss_centre_coords[:, np.random.randint(poss_centre_coords.shape[1])]

        assert anomaly_mask[tuple(def_centre.round().astype(int))], f"Centre is not within anomaly: {def_centre}"

        # exp_ = expanded
        exp_def_centre = np.reshape(def_centre, (-1, 1))

        # (D, *anomaly_shape)
        mapping = np.stack(np.meshgrid(*[np.arange(s, dtype=float) for s in anomaly_shape], indexing="ij"), axis=0)

        # Ignore pixels on edge of bounding box
        mask_inner_slice = tuple([slice(1, -1)] * num_dims)
        map_inner_slice = tuple([slice(None)] + list(mask_inner_slice))
        # Get all coords and transpose so coord index is last dimension (D, N)
        anomaly_coords = mapping[map_inner_slice][(slice(None), anomaly_mask[mask_inner_slice])]

        all_coords_to_centre = anomaly_coords - exp_def_centre
        all_coords_distance = norm(all_coords_to_centre, axis=0)
        # Ignore zero divided by zero, as we correct it before mapping is returned
        with np.errstate(invalid="ignore"):
            all_coords_norm_dirs = all_coords_to_centre / all_coords_distance
        mask_edge_intersections = anomaly_intersect_fn(exp_def_centre - exp_mask_centre, all_coords_norm_dirs) + \
            exp_mask_centre
        mask_edge_distances = norm(mask_edge_intersections - exp_def_centre, axis=0)

        # Get factor once, so is same for all pixels
        def_factor = self.get_deform_factor(def_centre, anomaly_mask)
        new_coord_distances = self.compute_new_distance(all_coords_distance, mask_edge_distances, def_factor)
        # (D, N)
        new_coords = exp_def_centre + new_coord_distances * all_coords_norm_dirs

        mapping[map_inner_slice][(slice(None), anomaly_mask[mask_inner_slice])] = new_coords

        # Revert centre coordinate, as it will be nan due to the zero magnitude direction vector
        mapping[(slice(None), *def_centre)] = def_centre

        return mapping


def calc_perpendicular_deformation_dist(def_centre: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                                        **kwargs) -> tuple[float, float]:
    inner_edge = np.logical_xor(anomaly_mask, ndimage.binary_erosion(anomaly_mask))
    inner_edge_coords = np.stack(np.nonzero(inner_edge))
    inner_edge_distances = norm(inner_edge_coords - np.reshape(def_centre, (-1, 1)), axis=0)
    avg_edge_dist = np.mean(inner_edge_distances)

    max_push_dist = np.sqrt(avg_edge_dist ** 2 / 2)
    curr_min_push_dist = max_push_dist * 0.1
    curr_max_push_dist = max_push_dist * 0.9

    if "test_push_dist" in kwargs:
        push_dist = min(kwargs["test_push_dist"], curr_max_push_dist)
    else:

        glob_min_push_dist = kwargs["min_push_dist"]
        glob_max_push_dist = kwargs["max_push_dist"]

        if glob_min_push_dist >= curr_max_push_dist:
            push_dist = curr_max_push_dist
        elif glob_max_push_dist <= curr_min_push_dist:
            # This should be very unlikely, if a sensible global max push is chosen
            push_dist = curr_min_push_dist
        else:
            push_dist = np.random.uniform(max(curr_min_push_dist, glob_min_push_dist),
                                          min(curr_max_push_dist, glob_max_push_dist))

    return push_dist, avg_edge_dist


class BendSourceDeformationTask(RadialDeformationTask):
    """Radial deformation pushing tissue away from a centre (the original's SourceDeformationTask distance map)."""

    def compute_new_distance(self, curr_distance: float | npt.NDArray[float],
                             max_distance: float | npt.NDArray[float],
                             factor: float | npt.NDArray[float]) -> float | npt.NDArray[float]:
        # y = x^3 (between 0 and 1)
        # -> y = max_d * (curr / max) ^ factor
        # -> y = curr ^ factor / max_d ^ (factor - 1)   to avoid FP errors
        return curr_distance ** factor / max_distance ** (factor - 1)

    def get_deform_factor(self, def_centre: npt.NDArray[int], anomaly_mask: npt.NDArray[bool]) -> float:

        push_dist, max_push_dist = calc_perpendicular_deformation_dist(def_centre, anomaly_mask, **self.all_kwargs)

        mid_x = max_push_dist / 2 + np.sqrt(push_dist ** 2 / 2)
        mid_y = max_push_dist / 2 - np.sqrt(push_dist ** 2 / 2)

        # Equation is y = max_push_dist * (x / max_push_dist) ^ factor
        # Rearrange to get factor
        return np.log(mid_y / max_push_dist) / np.log(mid_x / max_push_dist)


class BendSinkDeformationTask(RadialDeformationTask):
    """Radial deformation pulling tissue towards a centre (the original's SinkDeformationTask distance map)."""

    # y = 1 - (1 - x)^3 (between 0 and 1)
    # -> y = max_d (1 - (1 - curr / max_d) ^ factor)
    # -> y = max_d - (max_d - curr) ^ factor / max_d ^ (factor - 1)
    def compute_new_distance(self, curr_distance: float | npt.NDArray[float],
                             max_distance: float | npt.NDArray[float],
                             factor: float | npt.NDArray[float]) -> float | npt.NDArray[float]:
        return max_distance - (max_distance - curr_distance) ** factor / max_distance ** (factor - 1)

    def get_deform_factor(self, def_centre: npt.NDArray[int], anomaly_mask: npt.NDArray[bool]) -> float:
        push_dist, max_push_dist = calc_perpendicular_deformation_dist(def_centre, anomaly_mask, **self.all_kwargs)

        mid_x = max_push_dist / 2 - np.sqrt(push_dist ** 2 / 2)
        mid_y = max_push_dist / 2 + np.sqrt(push_dist ** 2 / 2)

        # Equation is y = max_push_dist (1 - (1 - x/max_push_dist) ^ factor)
        # Rearrange to get factor
        return np.log(1 - mid_y / max_push_dist) / np.log(1 - mid_x / max_push_dist)


# ---------------------------------------------------------------- tasks/intensity_tasks.py


class SmoothIntensityChangeTask(BaseTask):

    def __init__(self, sample_labeller: FlippedGaussianLabeller | None, intensity_task_scale: float,
                 **all_kwargs) -> None:
        super().__init__(sample_labeller, **all_kwargs)
        self.intensity_task_scale = intensity_task_scale

    def augment_sample(self, sample: npt.NDArray[float], sample_mask: npt.NDArray[bool] | None,
                       anomaly_corner: npt.NDArray[int], anomaly_mask: npt.NDArray[bool],
                       anomaly_intersect_fn: Callable[[npt.NDArray[float], npt.NDArray[float]], npt.NDArray[float]]) \
            -> npt.NDArray[float]:
        num_chans = sample.shape[0]
        sample_shape = sample.shape[1:]
        num_dims = len(sample_shape)

        dist_map = ndimage.distance_transform_edt(anomaly_mask)
        min_shape_dim = np.min(sample_shape)

        smooth_dist = np.minimum(min_shape_dim * (0.02 + np.random.gamma(3, 0.01)), np.max(dist_map))
        smooth_dist_map = dist_map / smooth_dist
        smooth_dist_map[smooth_dist_map > 1] = 1

        anomaly_patch_slices = get_patch_image_slices(anomaly_corner, anomaly_mask.shape)

        # Randomly negate, so some intensity changes are subtractions
        intensity_changes = (self.intensity_task_scale / 2 + np.random.gamma(3, self.intensity_task_scale)) \
            * np.random.choice([1, -1], size=num_chans)

        intensity_change_map = smooth_dist_map * np.reshape(intensity_changes, [-1] + [1] * num_dims)
        new_patch = sample[anomaly_patch_slices] + intensity_change_map
        spatial_axis = tuple(range(1, len(sample.shape)))
        sample[anomaly_patch_slices] = np.clip(new_patch,
                                               sample.min(axis=spatial_axis, keepdims=True),
                                               sample.max(axis=spatial_axis, keepdims=True))

        return sample


# ---------------------------------------------------------------- training/train_setup.py, training_dataset.py

NUM_TASKS = 5
BRAIN_TASK_KWARGS = {"intensity_task_scale": 0.2, "min_push_dist": 0.5, "max_push_dist": 5}  # the paper's brain config


class _Volumes:
    """Z-normalised ``(volume, foreground mask)`` of a subset of ``dataset`` (the original's DatasetContainer)."""

    def __init__(self, dataset: Sequence, indices: Sequence[int]) -> None:
        self.dataset, self.indices = dataset, [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[npt.NDArray[float], npt.NDArray[bool]]:
        return z_normalise(np.asarray(self.dataset[self.indices[i]].image, dtype=np.float32))

    def get_random_sample(self) -> tuple[npt.NDArray[float], npt.NDArray[bool]]:
        return self[np.random.randint(len(self))]


def seed_manytasks_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn giving each forked worker independent RNG state."""
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)
    import random

    random.seed(seed)
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "tasks"):
        for idx, t in enumerate(info.dataset.tasks):
            t.rng = np.random.default_rng(seed + idx * 17)
            if hasattr(t, "anomaly_shape_maker"):
                if hasattr(t.anomaly_shape_maker, "rect_maker"):
                    t.anomaly_shape_maker.rect_maker.rng = np.random.default_rng(seed + idx * 17 + 1)
                if hasattr(t.anomaly_shape_maker, "ellip_maker"):
                    t.anomaly_shape_maker.ellip_maker.rng = np.random.default_rng(seed + idx * 17 + 2)


class ManyTasksDataset(Dataset):
    """Items ``(normal, augmented, label)``: one random task applied to a randomly flipped volume."""

    def __init__(self, volumes: _Volumes, tasks: list[BaseTask]) -> None:
        self.volumes, self.tasks = volumes, tasks

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample, mask = self.volumes[index]
        # Flip the anatomical left-right axis (X = dim 1 of (C, X, Y, Z)) instead of Z (superior-inferior)
        if np.random.rand() >= 0.5:
            sample, mask = sample[:, ::-1, :, :].copy(), mask[::-1, :, :].copy()
        aug_sample, pixel_label = np.random.choice(self.tasks)(sample, mask)
        if len(pixel_label.shape) != len(aug_sample.shape):
            pixel_label = np.expand_dims(pixel_label, 0)
        return (
            torch.from_numpy(np.ascontiguousarray(sample)),
            torch.from_numpy(np.ascontiguousarray(aug_sample)),
            torch.from_numpy(np.ascontiguousarray(pixel_label)),
        )


def fold_datasets(dataset: Sequence, fold: int, other_dataset: Sequence | None = None, num_train_tasks: int = 4,
                  labeller_std: float = 0.2, task_kwargs: dict | None = None) -> tuple[ManyTasksDataset,
                                                                                      ManyTasksDataset]:
    """Training and validation data of one fold (the original's ``construct_datasets``).

    Fold ``fold`` trains on the ``fold``-th combination of ``num_train_tasks`` of the 5 tasks and validates on the
    others. The volumes are split into 5 consecutive parts, one per task: the parts of the training tasks train, the
    held-out task's part validates.

    Args:
        dataset: Normal volumes; ``dataset[i].image`` is a ``(1, D, H, W)`` volume with an exactly-zero background.
        fold: Index into ``itertools.combinations(range(5), num_train_tasks)`` (0-4 for 4 training tasks).
        other_dataset: Source of the inter-dataset blending task (MOOD Abdomen in the paper). A random half of it is
            used. Defaults to ``dataset``.
        num_train_tasks: Number of training tasks per fold.
        labeller_std: Standard deviation of the label function, in z-normalised intensity units.
        task_kwargs: Task parameters. Defaults to the paper's brain configuration.
    """
    task_kwargs = BRAIN_TASK_KWARGS if task_kwargs is None else task_kwargs
    labeller = FlippedGaussianLabeller(labeller_std)

    # Select train/val task id's according to the current fold number
    all_task_ids = list(range(NUM_TASKS))
    train_task_ids = list(itertools.combinations(all_task_ids, num_train_tasks))[fold]
    val_task_ids = [t_id for t_id in all_task_ids if t_id not in train_task_ids]

    # Divide dataset samples into NUM_TASKS groups
    sample_partitions = np.array_split(np.arange(len(dataset)), NUM_TASKS)
    train_sample_inds = [s_ind for i in train_task_ids for s_ind in sample_partitions[i]]
    val_sample_inds = [s_ind for i in val_task_ids for s_ind in sample_partitions[i]]

    # Always train on larger portion
    if len(val_sample_inds) > len(train_sample_inds):
        train_sample_inds, val_sample_inds = val_sample_inds, train_sample_inds

    train_volumes, val_volumes = _Volumes(dataset, train_sample_inds), _Volumes(dataset, val_sample_inds)
    if other_dataset is not None:
        other_volumes = _Volumes(other_dataset, np.random.choice(len(other_dataset), len(other_dataset) // 2, replace=False))
        def get_other_sample() -> tuple[np.ndarray, np.ndarray]:
            return other_volumes.get_random_sample()
    else:
        # Draw strictly from the same split indices (no fold-val leakage!) with contrast/gamma shift so Task 1 != Task 0
        def get_other_sample() -> tuple[np.ndarray, np.ndarray]:
            x_s, m_s = train_volumes.get_random_sample()
            shift = np.random.uniform(0.7, 1.35)
            bias = np.random.uniform(-0.3, 0.3)
            return np.where(m_s[None], x_s * shift + bias, x_s).astype(np.float32), m_s

    def construct_task(t_id: int, volumes: _Volumes) -> BaseTask:
        blend = functools.partial(poisson_image_editing, mix_gradients=True)
        if t_id == 0:  # Poisson blending within the same dataset
            return BasePatchBlendingTask(labeller, volumes.get_random_sample, blend, **task_kwargs)
        if t_id == 1:  # Poisson blending from distinct intensity/external distribution
            return BasePatchBlendingTask(labeller, get_other_sample, blend, **task_kwargs)
        if t_id == 2:
            return BendSinkDeformationTask(labeller, **task_kwargs)
        if t_id == 3:
            return BendSourceDeformationTask(labeller, **task_kwargs)
        return SmoothIntensityChangeTask(labeller, **task_kwargs)

    return (ManyTasksDataset(train_volumes, [construct_task(t, train_volumes) for t in train_task_ids]),
            ManyTasksDataset(val_volumes, [construct_task(t, val_volumes) for t in val_task_ids]))
