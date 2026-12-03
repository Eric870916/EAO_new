"""Single-experiment CEC2014 reports for the external S0 and seven SG winners."""

from collections import Counter
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from src.benchmark import load_completed_results
from src.validation.comparison import _write_csv, compare_results, representative_indices
from src.validation.team_benchmark import load_solver_team


BASELINES = ('cmaes', 'es', 'JHSolver', 'sga')
FIELDS = ('training_seed', 'dimension', 'function_id', 'representative_solver_id',
          'representative_round', 'representative_group', 'representative_mean',
          'representative_std', 'co_best_members')
FUNCTIONS = list(range(1, 31))


def _instance_rows(values, team, seed, dimension):
    means = np.mean(values, axis=2)
    selected = representative_indices(means)
    rows = []
    for index, winner in enumerate(selected):
        member = team[winner]
        minimum = means[winner, index]
        tied = np.flatnonzero(means[:, index] == minimum)
        rows.append(dict(training_seed=seed, dimension=dimension, function_id=FUNCTIONS[index],
                         representative_solver_id=member['solver_id'], representative_round=member['round'],
                         representative_group='S0' if member['round'] == 0 else 'S1-S7',
                         representative_mean=float(minimum), representative_std=float(values[winner, index].std()),
                         co_best_members='|'.join(f"S{team[i]['round']}" for i in tied)))
    return rows


def _count_table(rows):
    counts = Counter(row['representative_round'] for row in rows)
    generated = sum(counts[r] for r in range(1, 8))
    if counts[0] + generated != len(rows):
        raise ValueError('Representative counts do not reconcile')
    lines = ['| Group or member | Instances | Share |', '|---|---:|---:|']
    for name, count in [('S0', counts[0]), ('S1-S7', generated)]:
        lines.append(f'| {name} | {count} | {100 * count / len(rows):.2f}% |')
    lines.extend(f'| S{r} | {counts[r]} | |' for r in range(1, 8))
    lines.append(f'| Total | {len(rows)} | 100.00% |')
    return lines


def _compare_dimension(values, team, rows, reference_dir, dimension, bench):
    destination = bench / 'comparison_four_baselines'
    # Validate the complete comparison before publishing any new table.
    with TemporaryDirectory(prefix='.representatives-', dir=bench) as temp:
        staging = Path(temp)
        report = compare_results(values, FUNCTIONS, reference_dir, dimension, staging,
                                 member_rounds=[m['round'] for m in team],
                                 algorithms=BASELINES, full_team_only=True)
        full, = report['teams']
        if (full['team_size'] != 8 or set(full['comparisons']) != set(BASELINES)
                or full['selected_solver_ids'] != [row['representative_solver_id'] for row in rows]):
            raise ValueError('Comparison disagrees with the eight-member representative selection')
        for algorithm, result in full['comparisons'].items():
            details = result['functions']
            if len(details) != len(FUNCTIONS) or sum(result[k] for k in ('wins', 'ties', 'losses')) != 30:
                raise ValueError(f'Incomplete comparison for {algorithm}')
            for instance, detail in zip(rows, details):
                if (detail['function_id'] != instance['function_id']
                        or detail['selected_solver_id'] != instance['representative_solver_id']
                        or detail['team_mean'] != instance['representative_mean']
                        or detail['team_std'] != instance['representative_std']
                        or detail['samples_tested_per_group'] != 30):
                    raise ValueError(f'Comparison disagrees with representative for {algorithm}, F{instance["function_id"]}')
        destination.mkdir(exist_ok=True)
        for path in staging.iterdir():
            path.replace(destination / path.name)


def analyze_experiment(experiment, reference_dir=None):
    experiment = Path(experiment).resolve()
    config = yaml.safe_load((experiment / 'config_dump.yaml').read_text(encoding='utf-8'))
    seed = config['seed']
    team = load_solver_team(experiment)
    if (type(seed) is not int or config.get('initial_solver') != 'lshade'
            or [m['round'] for m in team] != list(range(8))
            or team[0]['external']['callable'] != 'pyade.lshade.apply'):
        raise ValueError(f'{experiment}: expected training seed and S0=L-SHADE followed by S1-S7')
    source_hash = hashlib.sha256((experiment / 'rounds_summary.json').read_bytes()).hexdigest()
    output = experiment / 'benchmark' / 'representatives'
    output.mkdir(parents=True, exist_ok=True)
    summary = ['# CEC2014 representatives', '', f'Experiment: `{experiment.name}`',
               f'Training seed: {seed}. Benchmark seed: 2026.', '',
               'Each function casts one vote for the lowest full-sample mean error. Exact ties go to the '
               'earliest manifest member. Standard deviations use ddof=0.', '',
               'Tests use 30 CEC errors per group, two-sided unpaired rank sums, unadjusted alpha 0.05. '
               'Signs are from the team perspective. Historical EA budgets and seeds are uncertified.', '']
    all_rows = []
    complete = True
    for dimension, budget in ((10, 30000), (30, 100000)):
        bench = output.parent / f'cec2014_{dimension}D'
        table = f'../{bench.name}/comparison_four_baselines/comparison_table.csv'
        summary.extend([f'## {dimension}D', ''])
        try:
            manifest, values = load_completed_results(bench, expected_manifest={
                'suite': 'CEC2014', 'team': team, 'dimension': dimension, 'runs': 30,
                'seed': 2026, 'max_evaluations': budget, 'expected_tasks': 7200})
            ids = manifest['function_ids']
            if sorted(ids) != FUNCTIONS:
                raise ValueError('Expected every function F1-F30')
            if manifest['source']['sha256'] != source_hash:
                raise ValueError('Benchmark source hash disagrees with this experiment')
            if ids != FUNCTIONS:
                values = values[:, [ids.index(fid) for fid in FUNCTIONS], :]
            rows = _instance_rows(values, team, seed, dimension)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            reason = f'Missing file: {Path(exc.filename).name}.' if isinstance(exc, FileNotFoundError) else str(exc)
            summary.extend([f'Representatives pending. {reason}', '',
                            f'Four-baseline comparison pending. Target: `{table}`. Prior tables, if present, are not current.', ''])
            complete = False
            continue
        all_rows.extend(rows)
        summary.extend(['Representatives complete (7,200 unique trials).', '', *_count_table(rows), ''])
        generated = [f"F{r['function_id']} → S{r['representative_round']}" for r in rows if r['representative_round']]
        summary.extend(['Generated representatives: ' + (', '.join(generated) or 'none') + '.', ''])
        try:
            _compare_dimension(values, team, rows, reference_dir, dimension, bench)
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            summary.extend([f'Four-baseline comparison pending. {exc}', '',
                            f'Target: `{table}`. Prior tables, if present, are not current.', ''])
            complete = False
        else:
            summary.extend([f'Four-baseline comparison complete (120/120 tests). [Comparison table]({table}).', ''])
    if len(all_rows) == 60:
        summary.extend(['## Both dimensions (this experiment)', '', *_count_table(all_rows), ''])
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        _write_csv(staging / 'per_instance.csv', all_rows, FIELDS)
        (staging / 'summary.md').write_text('\n'.join(summary), encoding='utf-8')
        for name in ('per_instance.csv', 'summary.md'):
            (staging / name).replace(output / name)
    return output / 'summary.md', complete
