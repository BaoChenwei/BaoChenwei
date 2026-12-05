"""Generate geometric ISL candidate snapshots from a supplied 3-line TLE file.

TLE propagation determines positions; visibility/range is a simulation link rule,
not a reconstruction of the operator's active communications links.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import sgp4
from sgp4.api import Satrec, SatrecArray, WGS72, jday
from sgp4.conveniences import sat_epoch_datetime
from sgp4.earth_gravity import wgs72
from sgp4.io import twoline2rv


def read_tles(path):
    lines = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not lines or len(lines) % 3:
        raise ValueError('Expected name, line 1, line 2 for each satellite')
    records = []
    for k in range(0, len(lines), 3):
        name, first, second = lines[k:k + 3]
        for number, line in enumerate((first, second), 1):
            checksum = sum(int(c) if c.isdigit() else int(c == '-') for c in line[:68]) % 10
            if len(line) != 69 or not line.startswith(f'{number} ') or line[68] != str(checksum):
                raise ValueError(f'Invalid TLE format/checksum: {name}, line {number}')
        if first[2:7] != second[2:7]:
            raise ValueError(f'Mismatched satellite IDs: {name}')
        twoline2rv(first, second, wgs72)  # Strict fixed-column format check.
        sat = Satrec.twoline2rv(first, second, WGS72)
        records.append((name, sat, sat_epoch_datetime(sat)))
    if len({sat.satnum for _, sat, _ in records}) != len(records):
        raise ValueError('Duplicate satellite IDs')
    return records


def components(adjacency):
    remaining = set(range(len(adjacency)))
    count = 0
    while remaining:
        count += 1
        frontier = [remaining.pop()]
        while frontier:
            neighbors = set(np.flatnonzero(adjacency[frontier.pop()])) & remaining
            remaining.difference_update(neighbors)
            frontier.extend(neighbors)
    return count


def generate(tle, output, interval_s=120, duration_s=3600, start_utc=None,
             max_range_km=5000.0, clearance_km=80.0):
    if interval_s <= 0 or duration_s < 0 or duration_s % interval_s:
        raise ValueError('Duration must be nonnegative and divisible by positive interval')
    if not np.isfinite(max_range_km) or max_range_km <= 0:
        raise ValueError('Maximum range must be finite and positive')
    if not np.isfinite(clearance_km) or clearance_km < 0:
        raise ValueError('Clearance must be finite and nonnegative')
    records = read_tles(tle)
    earliest, latest = min(r[2] for r in records), max(r[2] for r in records)
    if start_utc is None:
        start = latest.replace(second=0, microsecond=0)
        if start < latest:
            start += timedelta(minutes=1)
    else:
        start = datetime.fromisoformat(start_utc.replace('Z', '+00:00'))
        if start.tzinfo is None:
            raise ValueError('Start time must include a UTC offset')
        start = start.astimezone(timezone.utc)
    output = output.resolve()
    data_dir = output / 'AER_data'
    if data_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {data_dir}')

    offsets = np.arange(0, duration_s + 1, interval_s, dtype=np.int64)
    jd, fraction = jday(start.year, start.month, start.day, start.hour,
                        start.minute, start.second + start.microsecond / 1e6)
    errors, positions_km, velocities_km_s = SatrecArray([r[1] for r in records]).sgp4(
        np.full(len(offsets), jd), fraction + offsets / 86400.0)
    if np.any(errors) or not np.isfinite(positions_km).all() or not np.isfinite(velocities_km_s).all():
        raise RuntimeError(f'SGP4 failed; error codes: {np.unique(errors).tolist()}')
    positions = positions_km.transpose(1, 0, 2) * 1000.0
    velocities = velocities_km_s.transpose(1, 0, 2) * 1000.0
    n = len(records)
    left, right = np.triu_indices(n, 1)
    earth_radius_m = 6378135.0
    boundary_m = earth_radius_m + clearance_km * 1000.0
    if np.any(np.linalg.norm(positions, axis=2) <= boundary_m):
        raise RuntimeError('A satellite is below the visibility boundary')
    data_dir.mkdir(parents=True)
    shutil.copyfile(tle, output / 'source.tle')
    np.savez_compressed(output / 'states_teme.npz', elapsed_seconds=offsets,
                        positions_m=positions, velocities_m_s=velocities,
                        norad_ids=np.array([r[1].satnum for r in records]),
                        start_utc=np.array(start.isoformat()), coordinate_frame=np.array('TEME'))
    index_rows = []
    for index, offset in enumerate(offsets, 1):
        points = positions[index - 1]
        origin = points[left]
        direction = points[right] - origin
        squared = np.einsum('ij,ij->i', direction, direction)
        if np.any(squared <= 0):
            raise RuntimeError('Coincident satellite positions')
        distance = np.sqrt(squared)
        along = np.clip(-np.einsum('ij,ij->i', origin, direction) / squared, 0, 1)
        closest = origin + along[:, None] * direction
        allowed = ((np.linalg.norm(closest, axis=1) >= boundary_m)
                   & (distance <= max_range_km * 1000.0))
        matrix = np.zeros((n, n))
        matrix[left[allowed], right[allowed]] = distance[allowed]
        matrix += matrix.T
        path = data_dir / f'result{index}.csv'
        np.savetxt(path, matrix, delimiter=',', fmt='%.6f', newline='\n')
        adjacency = matrix > 1
        degree = adjacency.sum(axis=1)
        index_rows.append([path.name, int(offset),
                           (start + timedelta(seconds=int(offset))).isoformat(),
                           int(allowed.sum()), int(degree.min()), int(degree.max()),
                           components(adjacency), hashlib.sha256(path.read_bytes()).hexdigest()])
    with (output / 'snapshot_index.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['filename', 'elapsed_seconds', 'time_utc', 'undirected_edges',
                         'minimum_degree', 'maximum_degree', 'connected_components', 'sha256'])
        writer.writerows(index_rows)
    with (output / 'node_mapping.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['node_id', 'name', 'norad_id', 'tle_epoch_utc'])
        writer.writerows([i, name, sat.satnum, epoch.isoformat()]
                         for i, (name, sat, epoch) in enumerate(records))
    metadata = {
        'dataset': 'Iridium TLE-propagated geometric ISL candidates',
        'source_tle_path': str(tle.resolve()),
        'source_tle_sha256': hashlib.sha256(tle.read_bytes()).hexdigest(),
        'source_provenance': 'User supplied TLE; publisher provenance not independently verified',
        'satellites': n, 'tle_checksums_valid': True,
        'tle_epoch_min_utc': earliest.isoformat(), 'tle_epoch_max_utc': latest.isoformat(),
        'start_utc': start.isoformat(),
        'end_utc': (start + timedelta(seconds=duration_s)).isoformat(),
        'default_start_rule': 'First whole UTC minute at or after the latest TLE epoch',
        'snapshot_interval_seconds': interval_s, 'duration_seconds': duration_s,
        'snapshots': len(offsets), 'includes_start_and_end': True,
        'file_mapping': 'result{k}.csv is start_utc + (k-1)*snapshot_interval_seconds',
        'propagator': 'SGP4', 'gravity_model': 'WGS72', 'coordinate_frame': 'TEME',
        'numpy_version': np.__version__, 'sgp4_version': sgp4.__version__,
        'node_order': 'Original TLE file order; see node_mapping.csv',
        'matrix_value': 'Euclidean link distance in meters, 0 for absent links or diagonal',
        'csv_format': f'{n}x{n}, no headers, comma-separated, 6 decimal places',
        'link_rule': 'All satellite pairs passing range and spherical Earth clearance tests',
        'maximum_link_distance_km': max_range_km,
        'earth_sphere_radius_m': earth_radius_m, 'minimum_clearance_km': clearance_km,
        'visibility_rule': 'Every point on straight link segment has radius >= Earth radius + clearance',
        'limitations': ['Predicted positions from supplied TLE, not measured trajectories',
                        'Candidate visibility graph, not actual active Iridium ISLs',
                        'No four-terminal/degree cap, plane/seam/polar handover constraints, antenna pointing or RF budget',
                        'No ground stations, traffic, delays or automatic simulator integration'],
        'edge_count_range': [min(r[3] for r in index_rows), max(r[3] for r in index_rows)],
        'degree_range': [min(r[4] for r in index_rows), max(r[5] for r in index_rows)],
        'all_snapshots_connected': all(r[6] == 1 for r in index_rows),
        'states_npz_shapes': {'positions_m': list(positions.shape), 'velocities_m_s': list(velocities.shape)},
        'references': ['https://github.com/brandon-rhodes/python-sgp4'],
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps({k: metadata[k] for k in ('satellites', 'snapshots', 'start_utc', 'end_utc',
                                             'edge_count_range', 'degree_range', 'all_snapshots_connected')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tle', type=Path, default=Path(__file__).resolve().parent / 'source.tle')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--interval-seconds', type=int, default=120)
    parser.add_argument('--duration-seconds', type=int, default=3600)
    parser.add_argument('--start-utc')
    parser.add_argument('--max-range-km', type=float, default=5000.0)
    parser.add_argument('--clearance-km', type=float, default=80.0)
    args = parser.parse_args()
    generate(args.tle, args.output, args.interval_seconds, args.duration_seconds,
             args.start_utc, args.max_range_km, args.clearance_km)
