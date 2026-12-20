#!/usr/bin/env python3
"""Augment the differential-drive lattice with wide arcs and weight curvature."""

import argparse
import json
import math
from pathlib import Path


# Limit branching while offering several radii at each compatible heading.
MIN_RADIUS = 0.30
MAX_RADIUS = 1.00
RADIUS_SPACING = 0.15
EPSILON = 1e-8


def wide_arcs(metadata):
    """Add tangent circular arcs whose endpoints land exactly on grid cells."""
    headings = metadata['heading_angles']
    grid = metadata['grid_resolution']
    for i, start in enumerate(headings):
        for j, end in enumerate(headings):
            sweep = math.remainder(end - start, math.tau)
            if not 0.3 <= abs(sweep) <= math.pi / 2 + EPSILON:
                continue
            # At unit radius, the displacement is the difference of the normals.
            dx = math.sin(end) - math.sin(start)
            dy = math.cos(start) - math.cos(end)
            scale = max(abs(dx), abs(dy))
            previous_radius = 0.0
            for cells in range(1, math.ceil(MAX_RADIUS * scale / grid) + 1):
                radius = cells * grid / scale
                if radius < max(metadata['turning_radius'], MIN_RADIUS) - EPSILON:
                    continue
                if radius > MAX_RADIUS + EPSILON:
                    break
                if radius - previous_radius < RADIUS_SPACING - EPSILON:
                    continue
                minor = min(abs(dx), abs(dy)) * radius / grid
                if abs(minor - round(minor)) > EPSILON:
                    continue
                previous_radius = radius
                length = radius * abs(sweep)
                samples = math.ceil(length / grid)
                signed_radius = math.copysign(radius, sweep)
                poses = []
                for step in range(1, samples + 1):
                    angle = start + sweep * step / samples
                    x = signed_radius * (math.sin(angle) - math.sin(start))
                    y = signed_radius * (math.cos(start) - math.cos(angle))
                    poses.append([round(x, 6), round(y, 6), round(angle % math.tau, 8)])
                yield {
                    'start_angle_index': i, 'end_angle_index': j,
                    'left_turn': sweep > 0, 'trajectory_radius': radius,
                    'trajectory_length': length, 'arc_length': length,
                    'straight_length': 0.0, 'poses': poses,
                }


def weight_lattice(data, curvature_weight, curvature_radius_exponent=2):
    metadata = data['lattice_metadata']
    primitives = data['primitives']
    primitives.extend(wide_arcs(metadata))
    # Smac groups consecutive primitives by start bin while loading the file.
    primitives.sort(key=lambda p: p['start_angle_index'])
    metadata['number_of_trajectories'] = len(primitives)
    for index, primitive in enumerate(primitives):
        primitive['trajectory_id'] = index
        radius = primitive['trajectory_radius']
        # Straight tails contribute nothing, and splitting a circular turn into
        # pieces leaves the integral of the curvature power over distance intact.
        penalty = (
            primitive['arc_length'] / radius**curvature_radius_exponent if radius else 0.0
        )
        primitive['extra_cost'] = round(curvature_weight * penalty, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Input lattice JSON')
    parser.add_argument('output', type=Path, help='Weighted lattice JSON')
    parser.add_argument('--curvature-weight', type=float, default=3.0)
    parser.add_argument(
        '--curvature-radius-exponent', type=float, default=2,
        help='Exponent on the turning radius in the curvature penalty (default: %(default)s)',
    )
    args = parser.parse_args()
    if not math.isfinite(args.curvature_weight) or args.curvature_weight < 0:
        parser.error('--curvature-weight must be finite and nonnegative')
    if not math.isfinite(args.curvature_radius_exponent):
        parser.error('--curvature-radius-exponent must be finite')

    data = json.loads(args.input.read_text())
    weight_lattice(data, args.curvature_weight, args.curvature_radius_exponent)
    args.output.write_text(json.dumps(data, indent='\t', allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
