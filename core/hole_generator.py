"""
Core hole generation module for Holio
No UI dependencies - pure hole generation logic
"""
import numpy as np
from scipy.spatial import Voronoi  # pyright: ignore[reportMissingImports]
from PIL import Image
import math

class HoleGenerator:
    """Handles all hole generation operations"""

    def __init__(self):
        self.defaults = {
            'grid_type': 'Square',
            'min_d': 0.1,
            'max_d': 0.5,
            'mapping_type': 'Linear',
            'power_exponent': 2.0,
            'num_rings': 20,
            'angular_steps': 36,
            'polar_center_x': 0.5,
            'polar_center_y': 0.5,
            'voronoi_seeds': 2500,
            'voronoi_min_scale': 0.3,
            'voronoi_max_scale': 0.8,
            'moire_frequency1': 50,
            'moire_frequency2': 52,
            'moire_angle1': 0.0,
            'moire_angle2': 5.0,
            'moire_blend_mode': 'Multiply',
        }

    def generate_holes_data(self, gray, num_cols, num_rows, physical_width, physical_height,
                           horizontal_spacing, vertical_spacing, grid_type, min_d, max_d,
                           mapping_type, invert_mapping, dark_percent, light_percent,
                           threshold_grayscale, border_distance, include_partial,
                           shape_type, num_sides, rotation_angle,
                           num_rings, angular_steps, polar_center_x, polar_center_y,
                           voronoi_seeds, voronoi_min_scale=0.3, voronoi_max_scale=0.8,
                           power_exponent=2.0, cellsize=None, selected_custom_shape=None,
                           min_gap=0.08,
                           moire_frequency1=None, moire_frequency2=None,
                           moire_angle1=None, moire_angle2=None,
                           moire_blend_mode=None,
                           grid_rotation_degrees: float = 0.0):
        """Generate hole positions and sizes from processed image"""
        # Precompute grid rotation in radians and panel center
        grid_rotation_rad = np.deg2rad(grid_rotation_degrees)
        panel_center_x = physical_width / 2.0
        panel_center_y = physical_height / 2.0

        # Coverage threshold for fill percentage (default 100% -> no exclusion)
        gray_np_full = np.array(gray)
        # Guard empty
        if gray_np_full.size == 0:
            gray_np_full = np.zeros((1, 1), dtype=np.uint8)

        def compute_coverage_threshold(fill_percent_value: float):
            if fill_percent_value >= 100.0:
                return None, False  # no gating
            if fill_percent_value <= 0.0:
                # gate everything by setting extreme threshold
                return (255 if not invert_mapping else 0), invert_mapping
            if invert_mapping:
                # Keep brighter fraction: drop darkest (100 - fill%)
                thr = np.percentile(gray_np_full, 100.0 - fill_percent_value)
                return thr, True
            else:
                # Keep darker fraction: drop brightest (100 - fill%)
                thr = np.percentile(gray_np_full, fill_percent_value)
                return thr, False

        try:
            # Resize to grid size - for polar, we'll sample differently
            if grid_type in ['Square', 'Hexagonal']:
                small_gray = gray.resize((num_cols, num_rows), resample=Image.BOX)
                small_np = np.array(small_gray).astype(float)
            elif grid_type == 'Polar':
                small_np = np.array(gray).astype(float)
            elif grid_type == 'Voronoi':
                small_np = np.array(gray.resize((num_cols, num_rows), resample=Image.BOX)).astype(float)
            elif grid_type == 'Moiré':
                small_np = np.array(gray).astype(float)
            else:
                small_np = np.array(gray.resize((num_cols, num_rows), resample=Image.BOX)).astype(float)

            # Percentile clipping
            if dark_percent > 0:
                p_dark = np.percentile(small_np, dark_percent)
                small_np = np.maximum(small_np, p_dark)
            if light_percent > 0:
                p_light = np.percentile(small_np, 100 - light_percent)
                small_np = np.minimum(small_np, p_light)

            # Normalize
            min_g = small_np.min()
            max_g = small_np.max()
            if max_g > min_g:
                norm = (small_np - min_g) / (max_g - min_g)
            else:
                norm = np.zeros_like(small_np)

            if invert_mapping:
                norm = 1 - norm

            # Apply custom mapping
            norm = self._apply_mapping(norm, mapping_type, power_exponent)

            # Map to diameters
            diameters = min_d + (max_d - min_d) * (1 - norm)

            holes_data = []
            if grid_type == 'Square':
                holes_data = self._generate_square_grid(
                    gray, num_rows, num_cols,
                    vertical_spacing, horizontal_spacing,
                    physical_width, physical_height, border_distance,
                    include_partial, threshold_grayscale, min_d, max_d,
                    mapping_type, invert_mapping, power_exponent,
                    shape_type, num_sides, rotation_angle, selected_custom_shape,
                    grid_rotation_rad, panel_center_x, panel_center_y
                )
            elif grid_type == 'Hexagonal':
                holes_data = self._generate_hexagonal_grid(
                    gray, num_rows, num_cols,
                    vertical_spacing, horizontal_spacing,
                    physical_width, physical_height, border_distance,
                    include_partial, threshold_grayscale, min_d, max_d,
                    mapping_type, invert_mapping, power_exponent,
                    shape_type, num_sides, rotation_angle, selected_custom_shape,
                    grid_rotation_rad, panel_center_x, panel_center_y
                )
            elif grid_type == 'Polar':
                holes_data = self._generate_polar_grid(
                    gray, physical_width, physical_height, num_rings, angular_steps,
                    polar_center_x, polar_center_y, min_d, max_d,
                    mapping_type, invert_mapping, dark_percent, light_percent,
                    threshold_grayscale, border_distance, include_partial,
                    shape_type, num_sides, rotation_angle, power_exponent,
                    min_gap, grid_rotation_rad
                )
            elif grid_type == 'Voronoi':
                holes_data = self._generate_voronoi_grid(
                    physical_width, physical_height, voronoi_seeds,
                    voronoi_min_scale, voronoi_max_scale, gray,
                    threshold_grayscale, invert_mapping, mapping_type,
                    min_d, max_d, border_distance, include_partial,
                    shape_type, num_sides, rotation_angle, power_exponent,
                    min_gap=min_gap, grid_rotation_rad=grid_rotation_rad,
                    panel_center_x=panel_center_x, panel_center_y=panel_center_y
                )
            elif grid_type == 'Moiré':
                # Fallback to defaults if UI values not provided
                mf1 = moire_frequency1 if moire_frequency1 is not None else self.defaults['moire_frequency1']
                mf2 = moire_frequency2 if moire_frequency2 is not None else self.defaults['moire_frequency2']
                ma1 = moire_angle1 if moire_angle1 is not None else self.defaults['moire_angle1']
                ma2 = moire_angle2 if moire_angle2 is not None else self.defaults['moire_angle2']
                mbm = moire_blend_mode if moire_blend_mode is not None else self.defaults['moire_blend_mode']

                holes_data = self._generate_moire_grid(
                    physical_width, physical_height, cellsize, gray,
                    threshold_grayscale, invert_mapping, mapping_type,
                    min_d, max_d, border_distance, include_partial,
                    shape_type, num_sides, rotation_angle, power_exponent,
                    mf1, mf2, ma1, ma2, mbm,
                    grid_rotation_rad, panel_center_x, panel_center_y
                )

            # Apply fill percentage gating
            fill_percent_value = getattr(self, 'fill_percent_value', None)
            if fill_percent_value is None:
                fill_percent_value = 100.0
            thr, keep_brighter = compute_coverage_threshold(fill_percent_value)
            if thr is None:
                return holes_data

            gated = []
            for h in holes_data:
                px = int((h['x'] / physical_width) * (gray.width - 1))
                py = int((h['y'] / physical_height) * (gray.height - 1))
                px = max(0, min(px, gray.width - 1))
                py = max(0, min(py, gray.height - 1))
                pval = gray.getpixel((px, py))
                if keep_brighter:
                    if pval >= thr:
                        gated.append(h)
                else:
                    if pval <= thr:
                        gated.append(h)
            return gated
        except Exception as e:
            raise Exception(f"Error generating holes data: {str(e)}")

    def _apply_mapping(self, norm, mapping_type, power_exponent):
        """Apply the selected mapping function"""
        if mapping_type == 'Quadratic':
            norm = norm ** 2
        elif mapping_type == 'Cubic':
            norm = norm ** 3
        elif mapping_type == 'Square Root':
            norm = np.sqrt(norm)
        elif mapping_type == 'Exponential':
            norm = np.exp(norm) - 1
            norm /= (np.exp(1) - 1)
        elif mapping_type == 'Logarithmic':
            norm = np.log1p(norm * 9) / np.log1p(9)
        elif mapping_type == 'Power Law':
            norm = norm ** power_exponent
        return norm

    def _generate_square_grid(self, gray, num_rows, num_cols,
                             vertical_spacing, horizontal_spacing,
                             physical_width, physical_height, border_distance,
                             include_partial, threshold_grayscale, min_d, max_d,
                             mapping_type, invert_mapping, power_exponent,
                             shape_type, num_sides, rotation_angle, selected_custom_shape,
                             grid_rotation_rad, center_x, center_y):
        """Generate holes in a square grid pattern oriented at grid angle.
        Sample image intensity at each rotated grid position without rotating the image.
        """
        holes_data = []
        cos_theta = np.cos(grid_rotation_rad)
        sin_theta = np.sin(grid_rotation_rad)

        # Use the same spacing for both directions (square grid)
        spacing = min(horizontal_spacing, vertical_spacing)

        width_px, height_px = gray.width, gray.height

        # Ensure full coverage at any angle by expanding index ranges
        diagonal = math.hypot(physical_width, physical_height)
        pad = int(math.ceil(diagonal / max(spacing, 1e-6)))
        i_min = -pad
        i_max = int(math.ceil(physical_width / max(spacing, 1e-6))) + pad
        j_min = -pad
        j_max = int(math.ceil(physical_height / max(spacing, 1e-6))) + pad

        for j in range(j_min, j_max + 1):
            for i in range(i_min, i_max + 1):
                # Generate rotated grid coordinates in physical units
                x = i * spacing * cos_theta + j * spacing * (-sin_theta)
                y = i * spacing * sin_theta + j * spacing * cos_theta

                if not (0 <= x <= physical_width and 0 <= y <= physical_height):
                    continue

                # Sample source image at physical position (no image rotation)
                img_x = int((x / physical_width) * (width_px - 1))
                img_y = int((y / physical_height) * (height_px - 1))
                img_x = max(0, min(img_x, width_px - 1))
                img_y = max(0, min(img_y, height_px - 1))

                pixel_value = gray.getpixel((img_x, img_y))
                if pixel_value < threshold_grayscale:
                    continue

                # Map intensity -> diameter at this point
                norm_value = 1.0 - (pixel_value / 255.0) if invert_mapping else (pixel_value / 255.0)
                norm_value = self._apply_single_mapping(norm_value, mapping_type, power_exponent)
                d = min_d + (max_d - min_d) * (1 - norm_value)

                if d >= min_d:
                    r = d / 2
                    if self._is_within_bounds(x, y, r, physical_width, physical_height,
                                            border_distance, include_partial):
                        hole_data = self._create_hole_data(
                            x, y, r, shape_type, num_sides, rotation_angle, selected_custom_shape
                        )
                        if hole_data:
                            holes_data.append(hole_data)
        return holes_data

    def _generate_hexagonal_grid(self, gray, num_rows, num_cols,
                                vertical_spacing, horizontal_spacing,
                                physical_width, physical_height, border_distance,
                                include_partial, threshold_grayscale, min_d, max_d,
                                mapping_type, invert_mapping, power_exponent,
                                shape_type, num_sides, rotation_angle, selected_custom_shape,
                                grid_rotation_rad, center_x, center_y):
        """Generate holes in a hexagonal grid pattern oriented at grid angle.
        Sample image intensity at each rotated grid position.
        """
        holes_data = []
        cos_theta = np.cos(grid_rotation_rad)
        sin_theta = np.sin(grid_rotation_rad)

        hex_spacing = horizontal_spacing
        width_px, height_px = gray.width, gray.height

        # Determine vertical spacing for hex grid
        vy = hex_spacing * np.sqrt(3) / 2

        # Expand index ranges to cover panel at any angle
        diagonal = math.hypot(physical_width, physical_height)
        pad_i = int(math.ceil(diagonal / max(hex_spacing, 1e-6)))
        pad_j = int(math.ceil(diagonal / max(vy, 1e-6)))
        i_min = -pad_i
        i_max = int(math.ceil(physical_width / max(hex_spacing, 1e-6))) + pad_i
        j_min = -pad_j
        j_max = int(math.ceil(physical_height / max(vy, 1e-6))) + pad_j

        for j in range(j_min, j_max + 1):
            for i in range(i_min, i_max + 1):
                # Offset every other row by half a column
                offset = 0.5 if j % 2 == 0 else 0.0
                grid_i = i + offset
                grid_j = j

                # Vertical spacing for hex grid is √3/2 * spacing
                vx = hex_spacing

                # Rotated basis application
                x = grid_i * vx * cos_theta + grid_j * vy * (-sin_theta)
                y = grid_i * vx * sin_theta + grid_j * vy * cos_theta

                if not (0 <= x <= physical_width and 0 <= y <= physical_height):
                    continue

                # Sample source image at physical position
                img_x = int((x / physical_width) * (width_px - 1))
                img_y = int((y / physical_height) * (height_px - 1))
                img_x = max(0, min(img_x, width_px - 1))
                img_y = max(0, min(img_y, height_px - 1))
                pixel_value = gray.getpixel((img_x, img_y))
                if pixel_value < threshold_grayscale:
                    continue

                norm_value = 1.0 - (pixel_value / 255.0) if invert_mapping else (pixel_value / 255.0)
                norm_value = self._apply_single_mapping(norm_value, mapping_type, power_exponent)
                d = min_d + (max_d - min_d) * (1 - norm_value)

                if d >= min_d:
                    r = d / 2
                    if self._is_within_bounds(x, y, r, physical_width, physical_height,
                                            border_distance, include_partial):
                        hole_data = self._create_hole_data(
                            x, y, r, shape_type, num_sides, rotation_angle, selected_custom_shape
                        )
                        if hole_data:
                            holes_data.append(hole_data)
        return holes_data

    def _generate_polar_grid(self, gray, physical_width, physical_height, num_rings, angular_steps,
                            polar_center_x, polar_center_y, min_d, max_d,
                            mapping_type, invert_mapping, dark_percent, light_percent,
                            threshold_grayscale, border_distance, include_partial,
                            shape_type, num_sides, rotation_angle, power_exponent,
                            min_gap, grid_rotation_rad):
        """Generate holes in a polar grid pattern"""
        holes_data = []
        center_x = physical_width * polar_center_x
        center_y = physical_height * polar_center_y

        # Calculate maximum radius
        corners = [(0, 0), (physical_width, 0), (physical_width, physical_height), (0, physical_height)]
        corner_distances = [np.sqrt((corner_x - center_x)**2 + (corner_y - center_y)**2)
                           for corner_x, corner_y in corners]
        max_radius = max(corner_distances)

        min_ring_spacing = max_d + min_gap
        ring_spacing = max(max_radius / num_rings, min_ring_spacing) if num_rings > 0 else min_ring_spacing
        actual_rings = min(num_rings, int(max_radius / ring_spacing))

        for ring in range(1, actual_rings + 1):
            ring_radius = ring * ring_spacing
            circumference = 2 * np.pi * ring_radius
            min_angular_spacing = max_d + min_gap
            max_points_at_radius = max(3, int(circumference / min_angular_spacing))
            actual_angular_steps = min(angular_steps, max_points_at_radius)

            for step in range(actual_angular_steps):
                theta = 2 * np.pi * step / actual_angular_steps + grid_rotation_rad
                x = center_x + ring_radius * np.cos(theta)
                y = center_y + ring_radius * np.sin(theta)

                if not (0 <= x <= physical_width and 0 <= y <= physical_height):
                    continue

                # Sample image
                img_x = int((x / physical_width) * gray.width)
                img_y = int((y / physical_height) * gray.height)
                img_x = max(0, min(img_x, gray.width - 1))
                img_y = max(0, min(img_y, gray.height - 1))

                pixel_value = gray.getpixel((img_x, img_y))
                if pixel_value < threshold_grayscale:
                    continue

                # Apply mapping
                if invert_mapping:
                    norm_value = 1.0 - (pixel_value / 255.0)
                else:
                    norm_value = pixel_value / 255.0

                norm_value = self._apply_single_mapping(norm_value, mapping_type, power_exponent)
                d = min_d + (max_d - min_d) * (1 - norm_value)

                if d >= min_d:
                    r = d / 2
                    if self._is_within_bounds(x, y, r, physical_width, physical_height,
                                            border_distance, include_partial):
                        holes_data.append({
                            'x': x, 'y': y, 'radius': r,
                            'shape_type': shape_type,
                            'num_sides': num_sides if shape_type == 'Polygon' else None,
                            'rotation_angle': rotation_angle
                        })
        return holes_data

    def _generate_voronoi_grid(self, physical_width, physical_height, voronoi_seeds,
                              voronoi_min_scale, voronoi_max_scale, gray,
                              threshold_grayscale, invert_mapping, mapping_type,
                              min_d, max_d, border_distance, include_partial,
                              shape_type, num_sides, rotation_angle, power_exponent,
                              min_gap=0.08, grid_rotation_rad: float = 0.0,
                              panel_center_x: float = 0.0, panel_center_y: float = 0.0):
        """Generate holes using Voronoi diagram"""
        holes_data = []
        np.random.seed(42)
        # Seed points only within the allowed fill area (respecting border_distance)
        left = border_distance
        top = border_distance
        right = max(border_distance, physical_width - border_distance)
        bottom = max(border_distance, physical_height - border_distance)
        allowed_w = max(0.0, right - left)
        allowed_h = max(0.0, bottom - top)
        if allowed_w <= 0 or allowed_h <= 0:
            return holes_data
        points = np.random.rand(voronoi_seeds, 2) * np.array([allowed_w, allowed_h]) + np.array([left, top])

        try:
            vor = Voronoi(points)
            for point_idx, region_idx in enumerate(vor.point_region):
                if region_idx == -1:
                    continue

                region = vor.regions[region_idx]
                if not region or -1 in region:
                    continue

                vertices = []
                for vertex_idx in region:
                    vertex = vor.vertices[vertex_idx]
                    # Clip vertices to allowed fill rectangle to maintain edge clearance
                    clipped_x = max(left, min(vertex[0], right))
                    clipped_y = max(top, min(vertex[1], bottom))
                    vertices.append([clipped_x, clipped_y])

                if len(vertices) < 3:
                    continue

                vertices = np.array(vertices)
                center_x = np.mean(vertices[:, 0])
                center_y = np.mean(vertices[:, 1])

                # Apply global grid angle to Voronoi centers
                if grid_rotation_rad != 0.0:
                    rcx, rcy = self._rotate_point(center_x, center_y, panel_center_x, panel_center_y, grid_rotation_rad)
                else:
                    rcx, rcy = center_x, center_y

                # Ensure rotated centroid lies within allowed rectangle with full border distance
                if not (left <= rcx <= right and top <= rcy <= bottom):
                    continue

                img_x = int((rcx / physical_width) * gray.width)
                img_y = int((rcy / physical_height) * gray.height)
                img_x = max(0, min(img_x, gray.width - 1))
                img_y = max(0, min(img_y, gray.height - 1))

                pixel_value = gray.getpixel((img_x, img_y))
                if pixel_value < threshold_grayscale:
                    continue

                if invert_mapping:
                    norm_value = 1.0 - (pixel_value / 255.0)
                else:
                    norm_value = pixel_value / 255.0

                norm_value = self._apply_single_mapping(norm_value, mapping_type, power_exponent)
                scale_factor = voronoi_min_scale + (voronoi_max_scale - voronoi_min_scale) * (1 - norm_value)

                # Compute distances from centroid to vertices for scale (pre-rotation)
                orig_cx = np.mean(vertices[:, 0])
                orig_cy = np.mean(vertices[:, 1])
                distances = np.sqrt(np.sum((vertices - [orig_cx, orig_cy])**2, axis=1))
                cell_radius = np.mean(distances)
                actual_radius = cell_radius * scale_factor
                # Enforce diameter <= edge length - min_gap approx by limiting radius
                max_allowed_radius = max(0.0, 0.5 * (np.min(distances) - min_gap))
                if max_allowed_radius > 0:
                    actual_radius = min(actual_radius, max_allowed_radius)
                actual_radius = max(min_d / 2, min(actual_radius, max_d / 2))

                # Also ensure circle equivalent stays within allowed rectangle
                clearance_left = rcx - left
                clearance_right = right - rcx
                clearance_top = rcy - top
                clearance_bottom = bottom - rcy
                edge_clearance = max(0.0, min(clearance_left, clearance_right, clearance_top, clearance_bottom))
                if actual_radius > edge_clearance:
                    actual_radius = edge_clearance

                if actual_radius >= min_d / 2:
                    scaled_vertices = []
                    for vertex in vertices:
                        # scale around centroid then rotate globally by grid angle
                        dx = vertex[0] - orig_cx
                        dy = vertex[1] - orig_cy
                        scaled_dx = dx * scale_factor
                        scaled_dy = dy * scale_factor
                        vx = orig_cx + scaled_dx
                        vy = orig_cy + scaled_dy
                        if grid_rotation_rad != 0.0:
                            vx, vy = self._rotate_point(vx, vy, panel_center_x, panel_center_y, grid_rotation_rad)
                        # Clip scaled vertices to allowed rectangle
                        vx = max(left, min(vx, right))
                        vy = max(top, min(vy, bottom))
                        scaled_vertices.append([vx, vy])

                    holes_data.append({
                        'x': rcx, 'y': rcy, 'radius': actual_radius,
                        'shape_type': 'VoronoiCell',
                        'vertices': scaled_vertices,
                        'num_sides': len(scaled_vertices),
                        'rotation_angle': 0.0
                    })
        except Exception as e:
            # Fallback to random distribution
            for i in range(voronoi_seeds):
                x = np.random.uniform(left, right)
                y = np.random.uniform(top, bottom)

                img_x = int((x / physical_width) * gray.width)
                img_y = int((y / physical_height) * gray.height)
                img_x = max(0, min(img_x, gray.width - 1))
                img_y = max(0, min(img_y, gray.height - 1))
                pixel_value = gray.getpixel((img_x, img_y))

                if pixel_value >= threshold_grayscale:
                    if invert_mapping:
                        norm_value = 1.0 - (pixel_value / 255.0)
                    else:
                        norm_value = pixel_value / 255.0

                    norm_value = self._apply_single_mapping(norm_value, mapping_type, power_exponent)
                    d = min_d + (max_d - min_d) * (1 - norm_value)

                    if d >= min_d:
                        r = d / 2
                        holes_data.append({
                            'x': x, 'y': y, 'radius': r,
                            'shape_type': shape_type,
                            'num_sides': num_sides if shape_type == 'Polygon' else None,
                            'rotation_angle': rotation_angle
                        })
        return holes_data

    def _generate_moire_grid(self, physical_width, physical_height, cellsize, gray,
                            threshold_grayscale, invert_mapping, mapping_type,
                            min_d, max_d, border_distance, include_partial,
                            shape_type, num_sides, rotation_angle, power_exponent,
                            moire_frequency1, moire_frequency2, moire_angle1, moire_angle2, moire_blend_mode,
                            grid_rotation_rad, center_x, center_y):
        """Generate holes with Moiré interference pattern"""
        holes_data = []
        resolution = max(200, min(1000, int(max(physical_width, physical_height) * 20)))
        x_coords = np.linspace(0, physical_width, resolution)
        y_coords = np.linspace(0, physical_height, resolution)
        X, Y = np.meshgrid(x_coords, y_coords)

        moire_angle1 = np.deg2rad(moire_angle1)
        moire_angle2 = np.deg2rad(moire_angle2)

        X1_rot = X * np.cos(moire_angle1) + Y * np.sin(moire_angle1)
        Y1_rot = -X * np.sin(moire_angle1) + Y * np.cos(moire_angle1)
        pattern1 = np.sin(2 * np.pi * moire_frequency1 * X1_rot / physical_width) * \
                  np.sin(2 * np.pi * moire_frequency1 * Y1_rot / physical_height)

        X2_rot = X * np.cos(moire_angle2) + Y * np.sin(moire_angle2)
        Y2_rot = -X * np.sin(moire_angle2) + Y * np.cos(moire_angle2)
        pattern2 = np.sin(2 * np.pi * moire_frequency2 * X2_rot / physical_width) * \
                  np.sin(2 * np.pi * moire_frequency2 * Y2_rot / physical_height)

        if moire_blend_mode == 'Multiply':
            moire_pattern = pattern1 * pattern2
        elif moire_blend_mode == 'Add':
            moire_pattern = (pattern1 + pattern2) / 2
        elif moire_blend_mode == 'Minimum':
            moire_pattern = np.minimum(pattern1, pattern2)
        elif moire_blend_mode == 'Maximum':
            moire_pattern = np.maximum(pattern1, pattern2)

        moire_pattern = (moire_pattern - moire_pattern.min()) / (moire_pattern.max() - moire_pattern.min())

        # Determine grid spacing; if not provided, derive from physical sizes
        grid_spacing = cellsize if cellsize and cellsize > 0 else max(max_d + 0.08, 0.1)
        num_cols_moire = int(physical_width / grid_spacing) + 1
        num_rows_moire = int(physical_height / grid_spacing) + 1

        cos_theta = np.cos(grid_rotation_rad)
        sin_theta = np.sin(grid_rotation_rad)

        for j in range(num_rows_moire):
            for i in range(num_cols_moire):
                # Generate grid using rotated basis vectors
                x = i * grid_spacing * cos_theta + j * grid_spacing * (-sin_theta)
                y = i * grid_spacing * sin_theta + j * grid_spacing * cos_theta

                # Check bounds on rotated position
                if not (border_distance <= x <= physical_width - border_distance and
                       border_distance <= y <= physical_height - border_distance):
                    continue

                pattern_x_idx = int((x / physical_width) * (resolution - 1))
                pattern_y_idx = int((y / physical_height) * (resolution - 1))
                moire_value = moire_pattern[pattern_y_idx, pattern_x_idx]

                img_x = int((x / physical_width) * gray.width)
                img_y = int((y / physical_height) * gray.height)
                img_x = max(0, min(img_x, gray.width - 1))
                img_y = max(0, min(img_y, gray.height - 1))
                pixel_value = gray.getpixel((img_x, img_y))

                if pixel_value < threshold_grayscale:
                    continue

                image_norm = pixel_value / 255.0
                if invert_mapping:
                    image_norm = 1.0 - image_norm

                image_norm = self._apply_single_mapping(image_norm, mapping_type, power_exponent)
                combined_intensity = image_norm * moire_value
                d = min_d + (max_d - min_d) * (1 - combined_intensity)

                if d >= min_d:
                    r = d / 2
                    holes_data.append({
                        'x': x, 'y': y, 'radius': r,
                        'shape_type': shape_type,
                        'num_sides': num_sides if shape_type == 'Polygon' else None,
                        'rotation_angle': rotation_angle
                    })
        return holes_data

    def _rotate_point(self, x, y, cx, cy, angle_rad):
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        dx = x - cx
        dy = y - cy
        rx = cx + dx * cos_a - dy * sin_a
        ry = cy + dx * sin_a + dy * cos_a
        return rx, ry

    def _is_within_bounds(self, x, y, r, width, height, border_distance, include_partial):
        """Check if hole is within bounds"""
        if include_partial:
            return x + r > 0 and x - r < width and y + r > 0 and y - r < height
        else:
            return (x - r >= border_distance and x + r <= width - border_distance and
                   y - r >= border_distance and y + r <= height - border_distance)

    def _create_hole_data(self, x, y, r, shape_type, num_sides, rotation_angle, selected_custom_shape):
        """Create hole data dictionary"""
        if shape_type == 'Custom' and selected_custom_shape:
            return self._create_custom_hole(x, y, r / 0.1, selected_custom_shape, rotation_angle)
        else:
            return {
                'x': x, 'y': y, 'radius': r,
                'shape_type': shape_type,
                'num_sides': num_sides if shape_type == 'Polygon' else None,
                'rotation_angle': rotation_angle
            }

    def _create_custom_hole(self, x, y, scale_factor, custom_shape, rotation_angle):
        """Create a custom shape hole"""
        if not custom_shape:
            return None

        shape_data = custom_shape.copy()

        if shape_data['type'] == 'path':
            return {
                'x': x, 'y': y, 'radius': scale_factor,
                'shape_type': 'CustomPath',
                'custom_shape_data': shape_data,
                'scale_factor': scale_factor,
                'rotation_angle': rotation_angle
            }
        elif shape_data['type'] == 'circle':
            original_radius = shape_data['r']
            scaled_radius = original_radius * scale_factor
            return {
                'x': x, 'y': y, 'radius': scaled_radius,
                'shape_type': 'Circle', 'num_sides': None, 'rotation_angle': rotation_angle
            }
        elif shape_data['type'] == 'rect':
            original_width = shape_data['width']
            original_height = shape_data['height']
            original_area = original_width * original_height
            equivalent_radius = np.sqrt(original_area / np.pi) * scale_factor
            return {
                'x': x, 'y': y, 'radius': equivalent_radius,
                'shape_type': 'Circle', 'num_sides': None, 'rotation_angle': rotation_angle
            }
        return None

    def _apply_single_mapping(self, value, mapping_type, power_exponent):
        """Apply mapping to a single value"""
        if mapping_type == 'Quadratic':
            return value ** 2
        elif mapping_type == 'Cubic':
            return value ** 3
        elif mapping_type == 'Square Root':
            return np.sqrt(value)
        elif mapping_type == 'Exponential':
            return (np.exp(value) - 1) / (np.exp(1) - 1)
        elif mapping_type == 'Logarithmic':
            return np.log1p(value * 9) / np.log1p(9)
        elif mapping_type == 'Power Law':
            return value ** power_exponent
        return value
