"""Extract unmodified source TLE records for a nearly regular 10 x 7 subset."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from sgp4.api import Satrec, WGS72, jday
from sgp4.earth_gravity import wgs72


OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parent / 'starlink_epoch_2026-11-30.tle'
MEMBERSHIP = OUTPUT.parent / 'planes_450to550km_inc48to58' / 'satellite_membership_1deg.csv'
GROUPS = ['P001', 'P017', 'P036', 'P054', 'P073', 'P093', 'P112', 'P127', 'P141', 'P154']
COMMON_EPOCH = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
PER_PLANE = 7


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def state(record, epoch):
    sat = Satrec.twoline2rv(record['line1'], record['line2'], WGS72)
    jd, fraction = jday(epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute,
                        epoch.second + epoch.microsecond/1e6)
    error, position, velocity = sat.sgp4(jd, fraction)
    if error or not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise RuntimeError(f'SGP4 error {error} for {record["norad_id"]}')
    normal = np.array([np.sin(sat.im)*np.sin(sat.Om),
                       -np.sin(sat.im)*np.cos(sat.Om), np.cos(sat.im)])
    return {'normal':normal, 'raan':float(np.degrees(sat.Om) % 360),
            'inclination':float(np.degrees(sat.im)),
            'height':float((sat.am-1)*wgs72.radiusearthkm),
            'phase':float(np.degrees(sat.om+sat.mm) % 360)}


def center(normals):
    result = np.mean(normals, axis=0)
    result /= np.linalg.norm(result)
    return float(np.degrees(np.arctan2(result[0], -result[1])) % 360), float(np.degrees(np.arccos(result[2])))


def select():
    lines = [line.strip() for line in SOURCE.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    originals = {}
    for k in range(0, len(lines), 3):
        name, first, second = lines[k:k+3]
        sat = Satrec.twoline2rv(first, second, WGS72)
        originals[sat.satnum] = {'name':name, 'line1':first, 'line2':second,
                                'norad_id':sat.satnum,
                                'height_tle_epoch_km':float((sat.a-1)*wgs72.radiusearthkm),
                                'inclination_tle_epoch_deg':float(np.degrees(sat.inclo))}
    with MEMBERSHIP.open(encoding='utf-8-sig') as handle:
        members = list(csv.DictReader(handle))
    selected, summaries = [], []
    for plane_index, group in enumerate(GROUPS):
        eligible = [originals[int(row['norad_id'])].copy() for row in members
                    if row['plane_group_id'] == group
                    and 462 <= originals[int(row['norad_id'])]['height_tle_epoch_km'] <= 464]
        assert len(eligible) >= PER_PLANE
        states = [state(record, COMMON_EPOCH) for record in eligible]
        phases = np.array([item['phase'] for item in states])
        # Favor coverage along the orbit while keeping all real orbital elements.
        # This cannot force uniform orbital phase where the source is sparse.
        best = None
        for phase_offset in np.linspace(0, 360/PER_PLANE, 1441, endpoint=False):
            targets = phase_offset + np.arange(PER_PLANE)*360/PER_PLANE
            residual = (phases[None, :]-targets[:, None]+180) % 360-180
            target_ids, candidate_ids = linear_sum_assignment(residual**2)
            errors = residual[target_ids, candidate_ids]
            score = (float(np.max(np.abs(errors))), float(np.sum(errors**2)))
            if best is None or score < best[0]:
                best = score, candidate_ids
        choices = sorted(best[1], key=lambda i:states[i]['phase'])
        plane_records = []
        for slot, candidate in enumerate(choices):
            original = eligible[candidate]
            observed = states[candidate]
            original.update({'node_id':plane_index*PER_PLANE+slot,
                             'plane_id':f'plane{plane_index+1:02d}',
                             'slot_index':slot, 'source_group_id':group,
                             'mean_raan_common_epoch_deg':observed['raan'],
                             'mean_inclination_common_epoch_deg':observed['inclination'],
                             'mean_height_common_epoch_km':observed['height'],
                             'mean_argument_of_latitude_deg':observed['phase']})
            plane_records.append(original)
        normals = np.array([state(record, COMMON_EPOCH)['normal'] for record in plane_records])
        raan, inclination = center(normals)
        diameter = float(np.degrees(2*np.arcsin(np.clip(pdist(normals).max()/2, 0, 1))))
        sorted_phases = np.sort([record['mean_argument_of_latitude_deg'] for record in plane_records])
        phase_gaps = np.diff(np.r_[sorted_phases, sorted_phases[0]+360])
        heights = [record['height_tle_epoch_km'] for record in plane_records]
        summaries.append({'plane_id':f'plane{plane_index+1:02d}', 'source_group_id':group,
                          'satellite_count':PER_PLANE, 'center_raan_deg':raan,
                          'center_inclination_deg':inclination,
                          'maximum_within_plane_normal_separation_deg':diameter,
                          'height_min_km':min(heights), 'height_max_km':max(heights),
                          'height_mean_km':float(np.mean(heights)),
                          'in_plane_phase_gap_min_deg':float(phase_gaps.min()),
                          'in_plane_phase_gap_max_deg':float(phase_gaps.max())})
        selected.extend(plane_records)
    raans = np.array([summary['center_raan_deg'] for summary in summaries])
    gaps = (np.roll(raans, -1)-raans) % 360
    assert abs(gaps.sum()-360) < 1e-6
    assert np.max(np.abs(gaps-36)) <= 1
    assert len(selected) == 70 == len({record['norad_id'] for record in selected})
    assert max(row['maximum_within_plane_normal_separation_deg'] for row in summaries) <= 1
    for summary, gap in zip(summaries, gaps):
        summary['raan_gap_to_next_plane_deg'] = float(gap)
    combined = ''
    per_plane_dir = OUTPUT / 'per_plane'
    per_plane_dir.mkdir(exist_ok=True)
    for summary in summaries:
        subset = [record for record in selected if record['plane_id'] == summary['plane_id']]
        text = ''.join(f'{record["name"]}\n{record["line1"]}\n{record["line2"]}\n' for record in subset)
        (per_plane_dir / f'{summary["plane_id"]}.tle').write_text(text, encoding='ascii', newline='\n')
        combined += text
    output_tle = OUTPUT / 'starlink_70sat_10planes_7each.tle'
    output_tle.write_text(combined, encoding='ascii', newline='\n')
    # Independently verify exported records against the unmodified source triples.
    written = [line.strip() for line in output_tle.read_text().splitlines() if line.strip()]
    assert len(written) == 210
    for k in range(0, len(written), 3):
        sat = Satrec.twoline2rv(written[k+1], written[k+2], WGS72)
        reference = originals[sat.satnum]
        assert written[k:k+3] == [reference['name'], reference['line1'], reference['line2']]
        for line in written[k+1:k+3]:
            checksum = sum(int(c) if c.isdigit() else int(c == '-') for c in line[:68]) % 10
            assert len(line) == 69 and str(checksum) == line[68]
    mappings = [{key:value for key,value in record.items() if key not in ('line1', 'line2')}
                for record in selected]
    write_csv(OUTPUT / 'node_mapping.csv', mappings)
    write_csv(OUTPUT / 'plane_summary.csv', summaries)
    day_checks = []
    for hours in (0, 6, 12, 18, 24):
        epoch = COMMON_EPOCH+timedelta(hours=hours)
        plane_centers, heights = [], []
        for summary in summaries:
            subset = [record for record in selected if record['plane_id'] == summary['plane_id']]
            observed = [state(record, epoch) for record in subset]
            plane_centers.append(center([item['normal'] for item in observed])[0])
            heights.extend(item['height'] for item in observed)
        epoch_gaps = (np.roll(plane_centers, -1)-plane_centers) % 360
        assert np.max(np.abs(epoch_gaps-36)) < 1
        day_checks.append({'time_utc':epoch.isoformat(), 'gap_min_deg':float(min(epoch_gaps)),
                           'gap_max_deg':float(max(epoch_gaps)),
                           'mean_element_height_min_km':min(heights),
                           'mean_element_height_max_km':max(heights)})
    heights = [record['height_tle_epoch_km'] for record in selected]
    report = {'source_tle':str(SOURCE), 'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'output_tle':output_tle.name, 'output_sha256':hashlib.sha256(output_tle.read_bytes()).hexdigest(),
              'satellites':70, 'planes':10, 'satellites_per_plane':7,
              'common_epoch_utc':COMMON_EPOCH.isoformat(),
              'source_filter':{'height_km':[450,550], 'inclination_deg':[48,58]},
              'final_height_filter_km':[462,464],
              'actual_height_at_original_tle_epoch_range_km':[min(heights),max(heights)],
              'height_definition':'WGS72 recovered mean semimajor axis minus 6378.135 km; not instantaneous geodetic altitude',
              'ideal_raan_spacing_deg':36,
              'actual_raan_gap_range_deg':[float(gaps.min()),float(gaps.max())],
              'maximum_raan_gap_error_deg':float(np.max(np.abs(gaps-36))),
              'selection':'Distinct source satellite records; assignment favors spread of mean argument of latitude within each plane',
              'validation':{'all_records_unchanged_from_source':True, 'all_tle_checksums_valid':True,
                            'unique_norad_ids':70, 'every_plane_has_seven_satellites':True,
                            'every_plane_maximum_normal_difference_below_1deg':True,
                            'all_selected_plane_center_gaps_within_1deg_of_36deg':True},
              'sampled_24hour_checks':day_checks,
              'limitations':['Plane IDs are geometric groups, not official operator plane assignments',
                             'All orbital elements are unchanged; no exact Walker geometry was imposed',
                             'Within-plane satellite phases are not necessarily uniform; phase-gap statistics are provided',
                             'No network links, traffic or simulator integration are included'],
              'plane_summaries':summaries}
    (OUTPUT / 'selection_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('satellites','planes','satellites_per_plane',
                                                 'actual_height_at_original_tle_epoch_range_km',
                                                 'actual_raan_gap_range_deg','maximum_raan_gap_error_deg','validation')}, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    select()
