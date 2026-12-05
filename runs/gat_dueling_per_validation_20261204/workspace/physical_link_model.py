"""RF link budget, propagation and packet serialization, all in SI units.

This is an independent physical model. The routing simulator still uses its
original clock until its event scheduling and queue service are migrated.
"""
from dataclasses import asdict, dataclass
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SPEED_OF_LIGHT_M_S = 299_792_458.0


@dataclass(frozen=True)
class LinkConfig:
    packet_bits: int = 10_000
    bandwidth_hz: float = 200_000_000.0
    system_noise_temperature_k: float = 300.0
    boltzmann_dbw_per_k_hz: float = -228.6
    carrier_frequency_hz: float = 20_000_000_000.0
    total_satellite_power_w: float = 120.0
    maximum_beam_power_w: float = 60.0
    satellite_transmit_gain_dbi: float = 40.0
    satellite_receive_gain_dbi: float = 40.0
    user_receive_gain_dbi: float = 50.0
    additional_loss_db: float = 0.0
    rate_efficiency: float = 1.0

    def __post_init__(self):
        for key in ['packet_bits', 'bandwidth_hz', 'system_noise_temperature_k',
                    'carrier_frequency_hz', 'total_satellite_power_w', 'maximum_beam_power_w']:
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not isinstance(self.packet_bits, int):
            raise ValueError('packet_bits must be an integer count of bits')
        for key in ['boltzmann_dbw_per_k_hz', 'satellite_transmit_gain_dbi',
                    'satellite_receive_gain_dbi', 'user_receive_gain_dbi', 'additional_loss_db']:
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f'{key} must be finite')
        if self.additional_loss_db < 0:
            raise ValueError('additional_loss_db must be nonnegative')
        if not math.isfinite(self.rate_efficiency) or not 0 < self.rate_efficiency <= 1:
            raise ValueError('rate_efficiency must be in (0, 1]')

    @property
    def boltzmann_j_per_k(self):
        return 10.0 ** (self.boltzmann_dbw_per_k_hz / 10.0)

    @property
    def noise_power_w(self):
        return self.boltzmann_j_per_k * self.system_noise_temperature_k * self.bandwidth_hz


def beam_power_w(config, reserved_outgoing_links):
    """Static equal reservation across available outgoing links, capped per beam.

    Unused reservations are not redistributed. Thus all reservations together
    respect the satellite power budget even if every available link transmits.
    """
    if not isinstance(reserved_outgoing_links, int) or reserved_outgoing_links < 1:
        raise ValueError('reserved_outgoing_links must be a positive integer')
    return min(config.maximum_beam_power_w,
               config.total_satellite_power_w / reserved_outgoing_links)


def calculate_link(distance_m, reserved_outgoing_links, config=None, receiver='satellite'):
    config = LinkConfig() if config is None else config
    if not math.isfinite(distance_m) or distance_m <= 0:
        raise ValueError('distance_m must be finite and positive')
    if receiver not in ('satellite', 'user'):
        raise ValueError('receiver must be satellite or user')
    power = beam_power_w(config, reserved_outgoing_links)
    receive_gain = (config.satellite_receive_gain_dbi if receiver == 'satellite'
                    else config.user_receive_gain_dbi)
    loss_db = 20 * math.log10(4 * math.pi * distance_m * config.carrier_frequency_hz / SPEED_OF_LIGHT_M_S)
    received_dbw = (10 * math.log10(power) + config.satellite_transmit_gain_dbi
                    + receive_gain - loss_db - config.additional_loss_db)
    noise_dbw = 10 * math.log10(config.noise_power_w)
    snr_db = received_dbw - noise_dbw
    # Stable log(1+exp(x)) for the Shannon expression, including very high SNR.
    x = snr_db * math.log(10) / 10
    log_one_plus_snr = max(x, 0) + math.log1p(math.exp(-abs(x)))
    capacity = config.bandwidth_hz * log_one_plus_snr / math.log(2)
    rate = config.rate_efficiency * capacity
    if not rate > 0 or not math.isfinite(rate):
        raise ValueError('The parameters do not yield a finite positive data rate')
    propagation = distance_m / SPEED_OF_LIGHT_M_S
    transmission = config.packet_bits / rate
    return {
        'distance_m': float(distance_m),
        'reserved_outgoing_links': reserved_outgoing_links,
        'beam_power_w': power,
        'receiver_kind': receiver,
        'receive_gain_dbi': receive_gain,
        'free_space_loss_db': loss_db,
        'received_power_dbw': received_dbw,
        'noise_power_w': config.noise_power_w,
        'noise_power_dbw': noise_dbw,
        'snr_db': snr_db,
        'shannon_capacity_bps': capacity,
        'rate_bps': rate,
        'propagation_delay_s': propagation,
        'transmission_delay_s': transmission,
        # Excludes queueing and node processing. These belong in the scheduler.
        'base_link_delay_s': propagation + transmission,
    }


def transmission_times(start_s, link):
    """The transmitter becomes free before the packet finishes propagation."""
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError('start_s must be finite and nonnegative')
    transmitter_free_s = start_s + link['transmission_delay_s']
    arrival_s = transmitter_free_s + link['propagation_delay_s']
    return {'transmitter_free_s': transmitter_free_s, 'arrival_s': arrival_s}


def throughput_mbps(delivered_packets, elapsed_s, packet_bits=10_000):
    if delivered_packets < 0 or not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError('Counts must be nonnegative and elapsed_s positive')
    return delivered_packets * packet_bits / elapsed_s / 1_000_000


def export_snapshot(matrix_path, output, config=None, expected_nodes=None):
    import numpy as np
    config = LinkConfig() if config is None else config
    matrix_path, output = Path(matrix_path).resolve(), Path(output).resolve()
    matrix = np.loadtxt(matrix_path, delimiter=',')
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('Expected a finite nonnegative square distance matrix in meters')
    nodes = matrix.shape[0]
    if expected_nodes is not None and nodes != expected_nodes:
        raise ValueError(f'Expected {expected_nodes} nodes; got {nodes}')
    available = matrix > 0
    np.fill_diagonal(available, False)
    degrees = available.sum(axis=1)
    results, node_rows = [], []
    fields = ['propagation_delay_s', 'transmission_delay_s', 'base_link_delay_s', 'rate_bps']
    arrays = {key: np.zeros_like(matrix) for key in fields}
    for source in range(nodes):
        degree = int(degrees[source])
        power = beam_power_w(config, degree) if degree else 0.0
        node_rows.append({'node': source, 'reserved_beams': degree,
                         'power_per_beam_w': power, 'reserved_power_w': degree * power,
                         'unused_power_w': config.total_satellite_power_w - degree * power})
        for target in np.flatnonzero(available[source]):
            link = calculate_link(float(matrix[source, target]), degree, config, receiver='satellite')
            results.append({'source': source, 'target': int(target), **link})
            for key in fields:
                arrays[key][source, target] = link[key]
    if not results:
        raise ValueError('No positive off-diagonal distances in the input snapshot')
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in [('directed_links.csv', results), ('node_power_budget.csv', node_rows)]:
        with (output / filename).open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    for key, values in arrays.items():
        np.savetxt(output/f'{key}.csv', values, delimiter=',', fmt='%.15g')
    summary = {
        'distance_input': str(matrix_path),
        'distance_sha256': hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
        'nodes': nodes, 'directed_links': len(results), 'config': asdict(config),
        'noise_power_w': config.noise_power_w,
        'noise_power_dbm': 10 * math.log10(config.noise_power_w) + 30,
        'assumptions': [
            'Input distances are meters; positive off-diagonal entries are links.',
            '40 dBi receiver gain is used for satellite links; 50 dBi is reserved for user links.',
            '200 MHz is per link; interference is ignored; 300 K is total system noise temperature.',
            'Power is reserved equally across all available outgoing links, capped at 60 W per beam.',
            'Unused beam power is not redistributed; this is a feasible static allocation, not a power optimizer.',
            'Additional loss is explicitly configured; zero is an ideal free-space assumption.',
            'Rate efficiency 1 means an ideal Shannon upper bound, not a guaranteed hardware rate.',
            'Base link delay excludes queueing and node processing; durations are continuous seconds.',
            'Directed rates can differ because source satellites have different outgoing degrees.',
            'The routing simulator has not been migrated to this physical clock.',
        ],
    }
    for key in ['distance_m', 'snr_db', *fields]:
        values = [row[key] for row in results]
        summary[f'{key}_range'] = [min(values), max(values)]
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--expected-nodes', type=int)
    args = parser.parse_args()
    config = LinkConfig(**json.loads(args.config.read_text())) if args.config else LinkConfig()
    summary = export_snapshot(args.matrix, args.output, config, args.expected_nodes)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
