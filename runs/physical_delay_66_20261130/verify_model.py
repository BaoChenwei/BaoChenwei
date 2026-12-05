"""Dimensional, physical and 66-node CSV validation of the independent model."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from physical_link_model import LinkConfig, beam_power_w, calculate_link, export_snapshot, transmission_times, throughput_mbps


def main():
    cfg = LinkConfig(**json.loads((HERE/'model_config.json').read_text()))
    checks=[]
    def check(name, condition):
        assert condition, name
        checks.append(name)
    check('10 kbit is 10000 bits and 1250 bytes', cfg.packet_bits==10000 and cfg.packet_bits/8==1250)
    check('Boltzmann dB conversion and kTB noise', math.isclose(cfg.noise_power_w,8.28230558761732e-13,rel_tol=1e-12))
    check('noise is about -90.82 dBm', abs(10*math.log10(cfg.noise_power_w)+30+90.818487496)<1e-6)
    for degree in range(1,67):
        p=beam_power_w(cfg,degree)
        check(f'degree {degree}: total and per-beam power limits',p<=60 and p*degree<=120+1e-10)
    base=calculate_link(1_000_000.,4,cfg)
    check('1000 km propagation is about 3.335641 ms',math.isclose(base['propagation_delay_s'],.0033356409519815205,rel_tol=1e-12))
    twice_distance=calculate_link(2_000_000.,4,cfg)
    check('doubling distance adds 6.0206 dB path loss',math.isclose(twice_distance['free_space_loss_db']-base['free_space_loss_db'],20*math.log10(2),abs_tol=1e-10))
    check('longer distance increases propagation and serialization times',twice_distance['propagation_delay_s']==2*base['propagation_delay_s'] and twice_distance['transmission_delay_s']>base['transmission_delay_s'])
    twice_packet=calculate_link(1_000_000.,4,replace(cfg,packet_bits=20000))
    check('larger packets double serialization but not propagation/rate',twice_packet['transmission_delay_s']==2*base['transmission_delay_s'] and twice_packet['rate_bps']==base['rate_bps'] and twice_packet['propagation_delay_s']==base['propagation_delay_s'])
    user=calculate_link(1_000_000.,4,cfg,receiver='user')
    check('user 50 dBi is separate from satellite 40 dBi',math.isclose(user['snr_db']-base['snr_db'],10,abs_tol=1e-10))
    check('more reserved beams reduce per-link rate',calculate_link(1_000_000.,6,cfg)['rate_bps']<base['rate_bps'])
    wider=calculate_link(1_000_000.,4,replace(cfg,bandwidth_hz=400e6))
    check('doubling bandwidth doubles noise but does not simply double capacity',wider['noise_power_w']==2*base['noise_power_w'] and base['rate_bps']<wider['rate_bps']<2*base['rate_bps'])
    practical=calculate_link(1_000_000.,4,replace(cfg,rate_efficiency=.7))
    check('efficiency applies to rate rather than propagation',math.isclose(practical['rate_bps'],.7*base['rate_bps']) and practical['propagation_delay_s']==base['propagation_delay_s'])
    timing=transmission_times(1.,base)
    check('propagation does not keep the transmitter busy',timing['transmitter_free_s']<timing['arrival_s'] and math.isclose(timing['arrival_s'],1+base['base_link_delay_s']))
    check('physical-time throughput converts to Mbps',throughput_mbps(100,1.)==1.)
    for args in [(0.,1),(1000.,0),(-1.,1)]:
        try:calculate_link(*args,config=cfg)
        except ValueError:checks.append(f'invalid distance/degree rejected: {args}')
        else:raise AssertionError(args)
    summary=export_snapshot(ROOT/'AER_data/result1.csv',HERE/'result1_physical',cfg,expected_nodes=66)
    import csv
    rows=list(csv.DictReader((HERE/'result1_physical/node_power_budget.csv').open(encoding='utf-8-sig')))
    check('all 66 satellites satisfy power constraints',len(rows)==66 and all(float(row['reserved_power_w'])<=120+1e-9 and float(row['power_per_beam_w'])<=60 for row in rows))
    check('snapshot exports positive link times and rates',summary['base_link_delay_s_range'][0]>0 and summary['rate_bps_range'][0]>0)
    (HERE/'validation.json').write_text(json.dumps({'passed':len(checks),'checks':checks,'example_1000km_degree4':base},indent=2),encoding='utf-8')
    print(json.dumps({'checks_passed':len(checks),'nodes':summary['nodes'],'directed_links':summary['directed_links'],'propagation_ms_range':[v*1e3 for v in summary['propagation_delay_s_range']],'transmission_us_range':[v*1e6 for v in summary['transmission_delay_s_range']],'ideal_rate_gbps_range':[v/1e9 for v in summary['rate_bps_range']]},indent=2))


if __name__=='__main__':main()
