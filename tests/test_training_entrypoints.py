"""Run both entry points in temporary workspaces: python -m unittest discover -s tests."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def worker(entry, arguments):
    # Keep the smoke run small and independent of any ongoing GPU training.
    import torch
    from matplotlib.figure import Figure
    import runpy

    torch.cuda.is_available = lambda: False
    original_savefig = Figure.savefig

    def savefig(figure, *args, **kwargs):
        kwargs['dpi'] = 30
        return original_savefig(figure, *args, **kwargs)

    Figure.savefig = savefig
    records, environments = [], []

    def profile(frame, event, arg):
        if not frame.f_code.co_filename.endswith('our_env.py'):
            return
        name = frame.f_code.co_name
        if name not in ('reset', 'updateWhole', 'update_target_weights'):
            return
        env = frame.f_locals['self']
        if not any(env is known for known in environments):
            environments.append(env)
            records.append(dict(loads=[], train_steps=0, test_steps=0, sync_steps=[]))
        record = records[next(i for i, known in enumerate(environments) if known is env)]
        if event == 'call':
            if name == 'reset':
                record['loads'].append(int(frame.f_locals['curLoad']))
            elif name == 'updateWhole':
                key = 'train_steps' if frame.f_locals['learn'] else 'test_steps'
                record[key] += 1
                config = frame.f_locals['agent'].config
                record['replay_modes'] = [bool(config[key]) for key in
                                          ('sample_memory', 'recent_memory', 'priority_memory')]
            else:
                record['sync_steps'].append(record['train_steps'])
        elif event == 'return' and name == 'update_target_weights':
            assert all(torch.equal(policy, target) for model in env.dqn
                       for policy, target in zip(model.policy_net.parameters(),
                                                 model.target_net.parameters()))

    sys.path.insert(0, str(Path.cwd()))
    sys.argv = [entry, *arguments]
    sys.setprofile(profile)
    try:
        runpy.run_path(entry, run_name='__main__')
    finally:
        sys.setprofile(None)
    Path('entrypoint_trace.json').write_text(json.dumps(records), encoding='utf-8')


class TrainingEntrypointsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='routing_entrypoints_')
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        for source in ROOT.glob('*.py'):
            shutil.copy2(source, self.workspace / source.name)
        config = json.loads((ROOT / 'Setting.json').read_text(encoding='utf-8'))
        config['NETWORK'].update({
            'number nodes': 4, 'edge degree': 4, 'network_type': 'gnm_random',
            'initial num packets': 6, 'holding capacity': 10, 'sending capacity': 2,
            'max_additional_packets': 100000, 'max_edge_weight': 2,
            'min_edge_removal': 0, 'max_edge_removal': 0,
        })
        config['DQN'].update(memory_bank_size=8, memory_batch_size=2)
        config['Simulation'].update({
            'training_episodes': 3, 'max_allowed_time_step_per_episode': 40,
            'num_time_step_to_update_target_network': 100,
            'test_network_load_min': 4, 'test_network_load_max': 8,
            'test_network_load_step_size': 4, 'test_trials_per_load': 1,
            'learning_plot': 1, 'test_diff_network_load_plot': 1,
            'plot_routing_network': 0,
        })
        self.settings = json.dumps(config).encode('utf-8')
        (self.workspace / 'Setting.json').write_bytes(self.settings)

    def run_entry(self, entry, *arguments, per=False):
        with (self.workspace / 'smoke.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), '--worker', entry, *arguments],
                cwd=self.workspace, env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONUTF8': '1'},
                stdout=log, stderr=subprocess.STDOUT, timeout=180,
            )
        self.assertEqual(result.returncode, 0,
                         (self.workspace / 'smoke.log').read_text(encoding='utf-8')[-10000:])
        records = json.loads((self.workspace / 'entrypoint_trace.json').read_text())
        for record in records:
            self.assertEqual(record['train_steps'], 120)
            self.assertEqual(record['sync_steps'], [100])
            self.assertEqual(record['loads'], [6, 6, 6, 6, 4, 8])
            self.assertGreater(record['test_steps'], 0)
            self.assertEqual(record['replay_modes'], [not per, False, per])
        self.assertEqual((self.workspace / 'Setting.json').read_bytes(), self.settings)
        return records

    def test_default_five_algorithm_comparison(self):
        records = self.run_entry('compare_algorithms.py', '--seed', '42', '--no-render')
        self.assertEqual(len(records), 5)
        self.assertTrue(list(self.workspace.glob('GAT-Dueling-DDQN_test_*.csv')))

    def test_hybrid_comparison_and_csv_export(self):
        import csv
        records = self.run_entry('compare_algorithms.py', '--algorithms',
                                 'gat-dueling', 'gat', 'dueling', '--seed', '42', '--no-render')
        self.assertEqual(len(records), 3)
        paths = list(self.workspace.glob('GAT-Dueling-DDQN_test_*.csv'))
        self.assertEqual(len(paths), 1)
        with paths[0].open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row['Algorithm'] == 'GAT-Dueling-DDQN' for row in rows))
        self.assertTrue(list((self.workspace / 'plots').glob('gat-dueling-ddqn_test_avg_deliv_*.npy')))

    def test_hybrid_per_comparison(self):
        records = self.run_entry('compare_algorithms.py', '--algorithms',
                                 'gat-dueling', 'dueling', '--per', '--seed', '42', '--no-render', per=True)
        self.assertEqual(len(records), 2)

    def test_per_without_single_algorithm_override(self):
        self.assertEqual(len(self.run_entry('DeepQSimulation.py', '--per', per=True)), 1)

    def test_single_algorithm_results_survive_other_and_repeated_runs(self):
        previous = {}
        for algorithm, prefix in [('dqn', 'dqn'), ('gat-dueling', 'gat-dueling-ddqn'),
                                  ('gat', 'gat-ddqn'), ('dqn', 'dqn')]:
            arguments = ('--per',) if algorithm == 'gat-dueling' else ()
            self.assertEqual(len(self.run_entry('DeepQSimulation.py', '--algorithm', algorithm,
                                                *arguments, per=bool(arguments))), 1)
            for path, digest in previous.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            files = list(self.workspace.glob(f'{prefix}_*_avg_deliv.npy'))
            latest = max(files, key=lambda path: path.name)
            run_prefix = latest.stem.removesuffix('_avg_deliv')
            for metric in ('avg_deliv', 'maxNumPkts', 'avg_capac', 'avg_idle', 'avg_empty'):
                stem = self.workspace / f'{run_prefix}_{metric}'
                self.assertTrue(stem.with_suffix('.npy').is_file())
                self.assertTrue(Path(str(stem) + '_plot.png').is_file())
            plots = self.workspace / 'plots' / run_prefix
            self.assertTrue((plots / 'avg_deliv.png').is_file())
            self.assertTrue((plots / 'learnRes' / 'reward.png').is_file())
            outputs = list(self.workspace.glob('*.npy')) + list(self.workspace.glob('*.png'))
            outputs += list(self.workspace.glob('*.csv')) + list(plots.rglob('*.*'))
            previous.update({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in outputs})
        self.assertEqual(len(list(self.workspace.glob('dqn_*_avg_deliv.npy'))), 2)
        self.assertFalse((self.workspace / 'dqn_avg_deliv.npy').exists())


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(sys.argv[2], sys.argv[3:])
    else:
        unittest.main()
