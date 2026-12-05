"""Per-load routing test records, distinct from episode training CSVs."""
import csv
import math

TEST_FIELDS = [
    'Algorithm', 'Phase', 'Network_Load', 'Trial', 'Time_Steps',
    'Delivered_Packets', 'Generated_Packets', 'Delivery_Rate',
    'Avg_Delivery_Time', 'Throughput_Packets_Per_Step', 'Delay_Definition',
]


def make_test_record(env, algorithm, load, trial, time_steps):
    if time_steps <= 0:
        raise ValueError('A test trial must run at least one simulation step')
    network = env.dynetwork
    delivered = int(network._deliveries)
    generated = int(env.npackets + network._initializations)
    times = network._delivery_times
    if len(times) != delivered:
        raise ValueError('Delivery counter and recorded delivery times disagree')
    return {
        'Algorithm': algorithm, 'Phase': 'test', 'Network_Load': int(load),
        'Trial': int(trial), 'Time_Steps': int(time_steps),
        'Delivered_Packets': delivered, 'Generated_Packets': generated,
        'Delivery_Rate': delivered/generated if generated else math.nan,
        'Avg_Delivery_Time': sum(times)/len(times) if times else math.nan,
        'Throughput_Packets_Per_Step': delivered/time_steps,
        # Existing packet._time: preserve historical behavior. This is not a
        # calibrated wall-clock latency; link delay may also accrue while waiting.
        'Delay_Definition': 'legacy_packet_time_accumulator',
    }


def initialize_test_csv(path):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        csv.DictWriter(handle, fieldnames=TEST_FIELDS).writeheader()


def append_test_record(path, record):
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        csv.DictWriter(handle, fieldnames=TEST_FIELDS).writerow(record)
