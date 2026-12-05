"""Exercise the unmodified comparison entry point on the real 66-node CSV.

All output/config changes are confined to a new results/smoke_66 directory.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
folder = HERE / 'results' / 'smoke_66_onehop_self'
folder.mkdir(exist_ok=False)
before = hashlib.sha256((ROOT / 'Setting.json').read_bytes()).hexdigest()
for name in ['compare_algorithms.py', 'device_utils.py', 'our_env.py', 'our_agent.py', 'neural_network.py', 'GAT_DQN.py', 'replay_memory.py', 'DQN.py', 'Packet.py', 'dynetwork.py', 'satellite_graphy.py', 'UpdateEdges.py', 'routing_metrics.py']:
    shutil.copy2(ROOT / name, folder / name)
(folder / 'AER_data').mkdir()
shutil.copy2(ROOT / 'AER_data' / 'result1.csv', folder / 'AER_data' / 'result1.csv')
config = json.loads((ROOT / 'Setting.json').read_text())
config['NETWORK'].update({'initial num packets':48, 'max_additional_packets':8})
config['DQN'].update(gat_observation_hops=1,gat_direct_state=0,gat_self_loops=1)
config['Simulation'].update(test_network_load_min=48, test_network_load_max=48, test_network_load_step_size=48, plot_routing_network=0)
(folder / 'Setting.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
runtime = os.environ.copy()
runtime.update(KMP_DUPLICATE_LIB_OK='TRUE', OMP_NUM_THREADS='1', PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='')
code = "import torch,runpy; torch.cuda.is_available=lambda:False; torch.set_num_threads(1); runpy.run_path('compare_algorithms.py',run_name='__main__')"
with (folder / 'smoke.log').open('w', encoding='utf-8') as handle:
    result = subprocess.run([sys.executable, '-u', '-c', code, '--episodes', '1', '--steps', '40', '--trials', '1', '--no-render', '--seed', '11'], cwd=folder, env=runtime, stdout=handle, stderr=subprocess.STDOUT)
assert hashlib.sha256((ROOT / 'Setting.json').read_bytes()).hexdigest() == before
(folder / 'smoke_result.json').write_text(json.dumps(dict(exit_code=result.returncode, root_settings_unchanged=True)), encoding='utf-8')
if result.returncode:
    raise RuntimeError(f'Comparison entry point smoke failed; see {folder / "smoke.log"}')
print(f'66-node comparison entry point smoke passed: {folder}', flush=True)
