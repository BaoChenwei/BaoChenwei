"""Group filtered Starlink mean orbital-plane directions at one common epoch.

These are explicitly tolerance-defined geometric groups, not operator plane IDs.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sgp4.api import Satrec, WGS72, jday
from sgp4.earth_gravity import wgs72


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(source, output, tolerance_deg=1.0):
    if not 0 < tolerance_deg < 180:
        raise ValueError('Tolerance must lie strictly between 0 and 180 degrees')
    common_epoch = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
    jd, fraction = jday(2026, 11, 30, 12, 0, 0)
    lines = [line.strip() for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    assert len(lines) % 3 == 0
    records, normals, tles = [], [], []
    for k in range(0, len(lines), 3):
        name, first, second = lines[k:k+3]
        sat = Satrec.twoline2rv(first, second, WGS72)
        original_height = (sat.a-1)*wgs72.radiusearthkm
        original_inclination = float(np.degrees(sat.inclo))
        if not (450 <= original_height <= 550 and 48 <= original_inclination <= 58):
            continue
        error, position, velocity = sat.sgp4(jd, fraction)
        if error or not np.isfinite(position).all() or not np.isfinite(velocity).all():
            raise RuntimeError(f'SGP4 failure for {sat.satnum}: {error}')
        # im and Om are SGP4 singly averaged inclination and node after propagation.
        # This avoids mixing epochs and avoids osculating normal short-period wobble.
        inc, node = sat.im, sat.Om
        normal = np.array([np.sin(inc)*np.sin(node),
                           -np.sin(inc)*np.cos(node), np.cos(inc)])
        normals.append(normal/np.linalg.norm(normal))
        records.append({'name':name, 'norad_id':sat.satnum,
                        'height_at_tle_epoch_km':float(original_height),
                        'inclination_at_tle_epoch_deg':original_inclination,
                        'mean_inclination_common_epoch_deg':float(np.degrees(inc)),
                        'mean_raan_common_epoch_deg':float(np.degrees(node) % 360)})
        tles.append(f'{name}\n{first}\n{second}\n')
    if len(records) < 2:
        raise ValueError('Fewer than two satellites meet the filter')
    normals = np.asarray(normals)
    hierarchy = linkage(pdist(normals), method='complete')
    def assign(angle):
        return fcluster(hierarchy, 2*np.sin(np.radians(angle)/2), criterion='distance')
    labels = assign(tolerance_deg)
    groups = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        center = normals[members].mean(axis=0)
        center /= np.linalg.norm(center)
        raan = float(np.degrees(np.arctan2(center[0], -center[1])) % 360)
        diameter = float(pdist(normals[members]).max()) if len(members) > 1 else 0.0
        max_angle = float(np.degrees(2*np.arcsin(np.clip(diameter/2, 0, 1))))
        assert max_angle <= tolerance_deg+1e-7
        heights = [records[i]['height_at_tle_epoch_km'] for i in members]
        raan_offsets = [(records[i]['mean_raan_common_epoch_deg']-raan+180) % 360-180 for i in members]
        summary = {'plane_group_id':'', 'satellite_count':len(members),
                   'center_raan_deg':raan,
                   'center_inclination_deg':float(np.degrees(np.arccos(center[2]))),
                   'raan_span_deg':float(max(raan_offsets)-min(raan_offsets)),
                   'maximum_normal_separation_deg':max_angle,
                   'height_min_km':min(heights), 'height_max_km':max(heights),
                   'height_mean_km':float(np.mean(heights)),
                   'classification':'singleton' if len(members) == 1 else 'approximate_plane_group'}
        groups.append((raan, members, summary))
    summaries, membership = [], []
    for number, (_, members, summary) in enumerate(sorted(groups, key=lambda group:group[0]), 1):
        identifier = f'P{number:03d}'
        summary['plane_group_id'] = identifier
        summaries.append(summary)
        for i in sorted(members, key=lambda i:records[i]['norad_id']):
            membership.append({'plane_group_id':identifier, **records[i]})
    assert sum(row['satellite_count'] for row in summaries) == len(records)
    assert len(membership) == len(records) == len({row['norad_id'] for row in membership})
    output.mkdir(parents=True, exist_ok=True)
    tag = f'{tolerance_deg:g}deg'
    write_csv(output / f'plane_summary_{tag}.csv', summaries)
    write_csv(output / f'satellite_membership_{tag}.csv', membership)
    (output / 'filtered_satellites.tle').write_text(''.join(tles), encoding='ascii', newline='\n')
    sensitivity = []
    for angle in (.1, .25, .5, 1, 1.5, 2):
        counts = Counter(assign(angle))
        sensitivity.append({'maximum_normal_separation_deg':angle,
                            'group_count':len(counts),
                            'singleton_groups':sum(n == 1 for n in counts.values()),
                            'minimum_members':min(counts.values()), 'maximum_members':max(counts.values())})
    write_csv(output / 'tolerance_sensitivity.csv', sensitivity)
    report = {
        'source_file':str(source.resolve()),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_satellites':len(lines)//3, 'filtered_satellites':len(records),
        'height_filter_km':[450,550], 'inclination_filter_deg':[48,58],
        'height_definition':'SGP4 WGS72 recovered mean semimajor axis at each input TLE epoch minus reference Earth radius 6378.135 km',
        'common_epoch_utc':common_epoch.isoformat(),
        'grouping_features':'Unit plane normals from SGP4 singly averaged im and Om at common epoch, TEME',
        'grouping_method':'Complete-linkage hierarchical clustering using Euclidean chord distance between unit normals',
        'tolerance_degrees':tolerance_deg,
        'tolerance_meaning':'Every pair of members in a group has plane-normal angular separation at most this threshold; no independent height clustering',
        'group_count':len(summaries),
        'multi_member_groups':sum(row['satellite_count'] > 1 for row in summaries),
        'singleton_groups':sum(row['satellite_count'] == 1 for row in summaries),
        'members_min':min(row['satellite_count'] for row in summaries),
        'members_max':max(row['satellite_count'] for row in summaries),
        'size_distribution':dict(sorted(Counter(row['satellite_count'] for row in summaries).items())),
        'sensitivity':sensitivity,
        'limitations':['Tolerance-dependent geometric grouping, not official physical plane identification',
                       'Counts include only satellites passing the supplied-file epoch and orbital filters, not complete plane populations',
                       'Different altitude shells with close plane directions may share a group',
                       'No inference of stable operational shell membership from one epoch'],
        'validation':{'every_satellite_assigned_once':True, 'all_pairwise_group_diameters_within_tolerance':True,
                      'sgp4_errors':0, 'member_count_sum':len(membership)},
        'groups':summaries,
    }
    (output / f'plane_analysis_{tag}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('filtered_satellites', 'group_count', 'multi_member_groups',
                                                'singleton_groups', 'members_min', 'members_max', 'validation')}, indent=2))
    print('Largest groups:', json.dumps(sorted(summaries, key=lambda row:-row['satellite_count'])[:10]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent / 'starlink_epoch_2026-11-30.tle')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--tolerance-deg', type=float, default=1.0)
    arguments = parser.parse_args()
    analyze(arguments.source, arguments.output, arguments.tolerance_deg)
