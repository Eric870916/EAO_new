"""Exercise the real analysis CLI with small deterministic archived observations, without solving CEC."""

import csv
import hashlib
import json
import pickle
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import ranksums

from src.benchmark import main
from src.solver_template.external import external_descriptor
from src.validation.representatives import BASELINES
from src.validation.team_benchmark import task_seed


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def experiment(root, seed, dimensions):
    exp = root / f'team-{seed}'
    exp.mkdir()
    (exp / 'config_dump.yaml').write_text(f'seed: {seed}\ninitial_solver: lshade\n', encoding='utf-8')
    gene = [1] * 11
    source = exp / 'rounds_summary.json'
    write_json(source, [dict(round=r, best_solver_gene=gene) for r in range(1, 8)])
    team = [dict(solver_id=1, round=0, external=external_descriptor('lshade'))]
    team.extend(dict(solver_id=r+1, round=r, gene=gene) for r in range(1, 8))
    write_json(exp / 'solver_team.json', dict(schema_version=1, initial_solver='lshade', members=team))
    for dim in dimensions:
        bench = exp / 'benchmark' / f'cec2014_{dim}D'
        bench.mkdir(parents=True)
        budget = 30000 if dim == 10 else 100000
        ids = list(range(30, 0, -1))
        write_json(bench / 'manifest.json', dict(
            schema_version=1, suite='CEC2014', objective_scale='cec_error_f_minus_100F',
            dimension=dim, runs=30, seed=2026, max_evaluations=budget, function_ids=ids,
            team=team, expected_tasks=7200, source=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
        records = []
        for member in team:
            sid = member['solver_id']
            for fid in ids:
                for trial in range(1, 31):
                    value = 300
                    if sid == 1:
                        value = trial - 1
                        if fid == 1 and seed == 1:
                            value = -20 if trial % 2 else 100
                    if sid == 8 and fid == 1:
                        value = 20
                    if sid == 4 and fid == 2:
                        value = 30 - trial
                    records.append(dict(solver_id=sid, round=sid-1, function_id=fid, run_id=trial,
                                        seed=task_seed(2026, sid, fid, trial, 30), evaluations=budget,
                                        objective=value, seconds=1))
        write_json(bench / 'records.json', records[::-1])
    return exp


@pytest.fixture
def references(tmp_path):
    root = tmp_path / 'references'
    root.mkdir()
    entries = []
    for dim in (10, 30):
        for algorithm, sample in [('cmaes', [200]*30), ('es', list(range(30))),
                                  ('JHSolver', [-300]*30), ('sga', [200]*30)]:
            path = root / f'{algorithm}_{dim}.pickle'
            path.write_bytes(pickle.dumps([sample]*30))
            entries.append(dict(algorithm=algorithm, dimension=dim, file=path.name,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        # The excluded fifth algorithm must never be opened or used in a test.
        entries.append(dict(algorithm='lshade', dimension=dim, file='absent', sha256='unused'))
    write_json(root / 'manifest.json', dict(suite='CEC2014', function_ids=list(range(1, 31)), runs=30,
               objective='error = raw objective - 100 * function_id; lower is better', files=entries))
    return root


def analyze(exp, references):
    return main(['representatives', '--experiment', str(exp), '--reference-dir', str(references)])


def test_per_run_choices_and_full_team_comparisons(tmp_path, references):
    for seed, dims, first in [(1, (10, 30), '7'), (2, (10,), '0')]:
        exp = experiment(tmp_path, seed, dims)
        with patch('scipy.stats.ranksums', wraps=ranksums) as tests:
            assert analyze(exp, references) == (0 if len(dims) == 2 else 1)
        assert tests.call_count == 120 * len(dims)
        # For every baseline and dimension, F2 must pass the full ordered S0
        # vector, even though S3 ties its mean and has the reversed vector.
        for calls in range(0, tests.call_count, 30):
            left, right = tests.call_args_list[calls+1].args
            np.testing.assert_array_equal(left, np.arange(30))
            assert len(right) == 30
        dest = exp / 'benchmark' / 'representatives'
        rows = read_csv(dest / 'per_instance.csv')
        summary = (dest / 'summary.md').read_text(encoding='utf-8')
        assert len(rows) == len(dims)*30 and {r['training_seed'] for r in rows} == {str(seed)}
        assert ('## Both dimensions' in summary) == (len(dims) == 2)
        assert ('Representatives pending' in summary) == (len(dims) == 1)
        assert ('F1 → S7' in summary) == (seed == 1)
        assert (('| S7 | 2 |' if seed == 1 else '| S7 | 0 |') in summary)
        for i, dim in enumerate(dims):
            chosen = rows[i*30:i*30+30]
            assert chosen[0]['representative_round'] == first
            assert chosen[0]['representative_group'] == ('S1-S7' if seed == 1 else 'S0')
            if seed == 1:
                assert float(chosen[0]['representative_mean']) == 20  # per-trial minimum would average 0
            assert chosen[1]['co_best_members'] == 'S0|S3'
            assert float(chosen[1]['representative_std']) == np.std(np.arange(30), ddof=0)
            out = dest.parent / f'cec2014_{dim}D' / 'comparison_four_baselines'
            table = read_csv(out / 'comparison_table.csv')
            assert list(table[0]) == ['Benchmark', 'CMA-ES', 'ES', 'JHSolver', 'SGA', 'Representative solver']
            assert table[1]['Representative solver'].endswith('[S0]')
            assert [table[1][name][-1] for name in ('CMA-ES', 'ES', 'JHSolver')] == ['+', '=', '-']
            totals = read_csv(out / 'win_tie_loss.csv')
            assert len(totals) == 4 and {r['reference_algorithm'] for r in totals} == set(BASELINES)
            assert len(list(out.glob('team_size_*'))) == 4
            for total in totals:
                assert total['team_size'] == '8' and sum(int(total[k]) for k in ('wins','ties','losses')) == 30
                details = read_csv(out / f'team_size_8_vs_{total["reference_algorithm"]}_{dim}D.csv')
                assert len(details) == 30
                assert [r['selected_solver_id'] for r in details] == [r['representative_solver_id'] for r in chosen]
                assert all(r['samples_tested_per_group'] == '30' and 0 <= float(r['p_value']) <= 1 for r in details)
                if total['reference_algorithm'] == 'es':
                    assert float(details[1]['p_value']) == 1


def test_missing_or_damaged_reference_preserves_votes(tmp_path, references):
    exp = experiment(tmp_path, 1, (10,))
    path = references / 'es_10.pickle'
    path.write_bytes(path.read_bytes() + b'changed')
    for message in ('hash', 'Missing 10D reference algorithms: es'):
        assert analyze(exp, references) == 1
        dest = exp / 'benchmark' / 'representatives'
        summary = (dest / 'summary.md').read_text(encoding='utf-8')
        assert message in summary and '120/120' not in summary
        assert len(read_csv(dest / 'per_instance.csv')) == 30
        assert not (dest.parent / 'cec2014_10D' / 'comparison_four_baselines').exists()
        manifest = references / 'manifest.json'
        data = json.loads(manifest.read_bytes())
        data['files'] = [e for e in data['files'] if e['algorithm'] != 'es']
        write_json(manifest, data)


def test_duplicate_and_missing_trial_leave_dimension_pending(tmp_path, references):
    exp = experiment(tmp_path, 1, (10,))
    path = exp / 'benchmark' / 'cec2014_10D' / 'records.json'
    rows = json.loads(path.read_bytes())
    rows[0] = rows[1]
    for message in ('duplicate', '7199'):
        write_json(path, rows)
        assert analyze(exp, references) == 1
        dest = exp / 'benchmark' / 'representatives'
        assert read_csv(dest / 'per_instance.csv') == []
        summary = (dest / 'summary.md').read_text(encoding='utf-8')
        assert message in summary and '| S0 |' not in summary
        rows.pop(0)


def test_rejects_mixed_experiment_or_protocol(tmp_path, references):
    exp = experiment(tmp_path, 1, (10,))
    base = exp / 'benchmark'
    manifest_path = base / 'cec2014_10D' / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    for field, wrong, message in [('source', {'sha256': 'other'}, 'source hash'),
                                  ('seed', 1, 'seed'), ('max_evaluations', 1200, 'max_evaluations'),
                                  ('team', manifest['team'][1:], 'team')]:
        write_json(manifest_path, {**manifest, field: wrong})
        assert analyze(exp, references) == 1
        assert message in (base / 'representatives' / 'summary.md').read_text(encoding='utf-8')
        assert read_csv(base / 'representatives' / 'per_instance.csv') == []
