"""Export synthetic Starlink-like 12x12 ISL distance snapshots (numpy, sgp4).

Geometry/phasing and plus-grid conventions follow Hypatia; this standalone
exporter does not require ns-3 and does not use observed satellite TLEs.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import sgp4
from sgp4.api import Satrec, SatrecArray, WGS72, jday


def connected(adjacency):
    reached = {0}
    frontier = [0]
    while frontier:
        node = frontier.pop()
        for neighbor in np.flatnonzero(adjacency[node]):
            if int(neighbor) not in reached:
                reached.add(int(neighbor))
                frontier.append(int(neighbor))
    return len(reached) == len(adjacency)


def generate(output, interval_s=60, duration_s=86400):
    if interval_s <= 0 or duration_s < 0 or duration_s % interval_s:
        raise ValueError('Duration must be nonnegative and divisible by positive interval')
    output = output.resolve()
    data_dir = output / 'AER_data'
    if data_dir.exists() and any(data_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing data: {data_dir}')
    data_dir.mkdir(parents=True, exist_ok=True)

    planes, per_plane = 12, 12
    count = planes * per_plane
    inclination_deg = 53.0
    earth_radius_m, nominal_altitude_m = 6378135.0, 550000.0
    gravitational_parameter_km3_s2 = 398600.8  # WGS72
    mean_motion = math.sqrt(
        gravitational_parameter_km3_s2 / ((earth_radius_m + nominal_altitude_m) / 1000.0) ** 3
    ) * 86400.0 / (2.0 * math.pi)
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    jd, fraction = jday(2000, 1, 1, 0, 0, 0)
    satellites = []
    node_records = []
    candidate_edges = set()
    for plane in range(planes):
        raan_deg = plane * 360.0 / planes
        phase_deg = (180.0 / per_plane) if plane % 2 else 0.0
        for slot in range(per_plane):
            node = plane * per_plane + slot
            anomaly_deg = slot * 360.0 / per_plane + phase_deg
            sat = Satrec()
            sat.sgp4init(
                WGS72, 'i', node + 1, jd + fraction - 2433281.5,
                0.0, 0.0, 0.0, 1e-7, 0.0,
                math.radians(inclination_deg), math.radians(anomaly_deg),
                mean_motion * 2.0 * math.pi / 1440.0,
                math.radians(raan_deg),
            )
            satellites.append(sat)
            node_records.append([node, plane, slot, raan_deg, anomaly_deg])
            for neighbor in (
                plane * per_plane + (slot + 1) % per_plane,
                ((plane + 1) % planes) * per_plane + slot,
            ):
                candidate_edges.add(tuple(sorted((node, neighbor))))

    offsets = np.arange(0, duration_s + 1, interval_s, dtype=np.int64)
    errors, positions_km, _ = SatrecArray(satellites).sgp4(
        np.full(len(offsets), jd, dtype=float),
        fraction + offsets.astype(float) / 86400.0,
    )
    if np.any(errors) or not np.isfinite(positions_km).all():
        raise RuntimeError(f'SGP4 errors: {np.unique(errors).tolist()}')
    positions_m = positions_km * 1000.0  # TEME; relative Euclidean distances.
    edge_indices = np.array(sorted(candidate_edges), dtype=int)
    left, right = edge_indices.T
    # Require the whole straight ISL segment to remain above the atmosphere.
    minimum_clearance_m = 80000.0
    records = []
    minimum_distance = float('inf')
    maximum_distance = 0.0
    for index, offset in enumerate(offsets, 1):
        positions = positions_m[:, index - 1, :]
        start = positions[left]
        direction = positions[right] - start
        squared_distance = np.einsum('ij,ij->i', direction, direction)
        fraction_along = np.clip(
            -np.einsum('ij,ij->i', start, direction) / squared_distance,
            0.0, 1.0,
        )
        closest = start + fraction_along[:, None] * direction
        allowed = np.linalg.norm(closest, axis=1) >= earth_radius_m + minimum_clearance_m
        distances = np.sqrt(squared_distance)
        matrix = np.zeros((count, count), dtype=float)
        matrix[left[allowed], right[allowed]] = distances[allowed]
        matrix[right[allowed], left[allowed]] = distances[allowed]
        adjacency = matrix > 1.0
        if not connected(adjacency):
            raise RuntimeError(f'Disconnected snapshot at {offset}s')
        positive = matrix[matrix > 0]
        if not np.all(positive > 1.0):
            raise RuntimeError('A valid link does not satisfy existing loader threshold')
        degrees = adjacency.sum(axis=1)
        filename = f'result{index}.csv'
        path = data_dir / filename
        np.savetxt(path, matrix, delimiter=',', fmt='%.6g', newline='\n')
        minimum_distance = min(minimum_distance, float(positive.min()))
        maximum_distance = max(maximum_distance, float(positive.max()))
        records.append([
            filename, int(offset), (epoch + timedelta(seconds=int(offset))).isoformat(),
            int(adjacency.sum() // 2), int(degrees.min()), int(degrees.max()),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ])
        if index == 1 or index % 200 == 0 or index == len(offsets):
            print(f'Generated {index}/{len(offsets)} snapshots', flush=True)

    with (output / 'node_mapping.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['node_id', 'plane_index_0based', 'slot_index_0based', 'raan_deg', 'initial_mean_anomaly_deg'])
        writer.writerows(node_records)
    with (output / 'snapshot_index.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['filename', 'elapsed_seconds', 'synthetic_epoch_time_utc', 'undirected_edges', 'minimum_degree', 'maximum_degree', 'sha256'])
        writer.writerows(records)
    metadata = {
        'dataset': 'Synthetic Starlink-like 12x12 satellite ISL distances',
        'data_kind': 'Simulation from synthetic orbital elements, not observed Starlink satellite data',
        'orbital_planes': planes, 'satellites_per_plane': per_plane, 'satellites': count,
        'nominal_altitude_km': 550, 'inclination_deg': inclination_deg,
        'mean_motion_revolutions_per_day': mean_motion, 'eccentricity': 1e-7,
        'mean_motion_rule': 'Kepler mean motion from nominal 550 km altitude and WGS72 gravitational parameter; SGP4 osculating altitude varies',
        'argument_of_perigee_deg': 0, 'raan_spacing_deg': 30,
        'phasing': 'Odd indexed planes offset by half a slot (15 degrees)',
        'synthetic_epoch_utc': epoch.isoformat(),
        'propagator': 'SGP4', 'gravity_model': 'WGS72', 'coordinate_frame': 'TEME',
        'numpy_version': np.__version__, 'sgp4_version': sgp4.__version__,
        'duration_seconds': duration_s, 'snapshot_interval_seconds': interval_s,
        'snapshots': len(offsets), 'includes_start_and_end': True,
        'file_mapping': 'result{k}.csv corresponds to (k-1)*snapshot_interval_seconds',
        'csv_format': '144x144, comma separated, no header or row labels, %.6g',
        'node_order': 'node_id = plane_index*12 + slot_index, both indices zero based',
        'matrix_value': 'Euclidean ISL distance in meters; 0 for absent links and diagonal',
        'symmetric': True,
        'link_rule': 'Undirected plus-grid: next/previous slot and matching slot in next/previous plane, cyclic boundaries',
        'visibility_rule': 'Minimum Earth-centered radius along link segment >= 6378135+80000 meters',
        'minimum_positive_distance_m_unrounded': minimum_distance,
        'maximum_positive_distance_m_unrounded': maximum_distance,
        'all_snapshots_connected': True,
        'edge_count_range': [min(r[3] for r in records), max(r[3] for r in records)],
        'degree_range': [min(r[4] for r in records), max(r[5] for r in records)],
        'scope': 'Satellite-to-satellite links only; no ground stations, congestion, or packet traffic',
        'integration_note': 'Existing loader accepts values >1 but does not consume distances as delay or advance snapshots automatically',
        'references': [
            'https://github.com/rohitkotanc/satellite-network-simulations/blob/main/starlink/udp-routing-performance/network-generation/main_starlink_custom.py',
            'https://github.com/snkas/hypatia/blob/master/satgenpy/satgen/tles/generate_tles_from_scratch.py',
            'https://github.com/snkas/hypatia/blob/master/satgenpy/satgen/isls/generate_plus_grid_isls.py',
            'https://pypi.org/project/sgp4/',
        ],
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'snapshots': len(offsets), 'degree_range': metadata['degree_range']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--interval-seconds', type=int, default=60)
    parser.add_argument('--duration-seconds', type=int, default=86400)
    args = parser.parse_args()
    generate(args.output, args.interval_seconds, args.duration_seconds)
