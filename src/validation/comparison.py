"""Compare solver teams with archived CEC2014 and sampled-problem observations."""

import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


DEFAULT_REFERENCE_DIR = (
    Path(__file__).resolve().parents[2] / 'validation' / 'reference_results' / 'cec2014'
)
DEFAULT_SAMPLED_REFERENCE_DIR = DEFAULT_REFERENCE_DIR.parent / 'sampled'
REFERENCE_LABELS = {
    'cmaes': 'CMA-ES', 'es': 'ES', 'JHSolver': 'JHSolver',
    'lshade': 'L-SHADE', 'sga': 'SGA',
}


def _normalize_suite(suite):
    if not isinstance(suite, str) or suite.lower() not in ('cec2014', 'sampled'):
        raise ValueError("suite must be 'cec2014' or 'sampled'")
    return suite.lower()


def get_reference_dir(suite='cec2014'):
    """Return the bundled reference directory for the requested problem suite."""
    return (
        DEFAULT_SAMPLED_REFERENCE_DIR if _normalize_suite(suite) == 'sampled'
        else DEFAULT_REFERENCE_DIR
    )


def load_reference_results(reference_dir, dimension, suite='cec2014', *, algorithms=None):
    """Load the 30-function, 30-run reference arrays and verify archived hashes."""
    suite = _normalize_suite(suite)
    reference_dir = get_reference_dir(suite) if reference_dir is None else Path(reference_dir)
    manifest_path = reference_dir / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if 'suite' in manifest and _normalize_suite(manifest['suite']) != suite:
            raise ValueError(f'Reference manifest belongs to {manifest["suite"]}, not {suite}')
        entries = [entry for entry in manifest['files'] if entry['dimension'] == dimension]
        if algorithms is not None:
            if (manifest.get('suite') != 'CEC2014' or suite != 'cec2014'
                    or manifest.get('objective') != 'error = raw objective - 100 * function_id; lower is better'
                    or manifest.get('function_ids') != list(range(1, 31)) or manifest.get('runs') != 30):
                raise ValueError('Expected a CEC2014 reference manifest for F1-F30, 30 runs, on the CEC error scale')
            entries = [entry for entry in entries if entry['algorithm'] in algorithms]
            missing = set(algorithms) - {entry['algorithm'] for entry in entries}
            if missing:
                raise ValueError(f'Missing {dimension}D reference algorithms: {", ".join(sorted(missing))}')
    else:
        if algorithms is not None:
            raise ValueError(f'Missing reference manifest for {", ".join(algorithms)}: {manifest_path}')
        prefix = 'rand_gen_prob_' if suite == 'sampled' else 'benchmark_'
        entries = [
            {
                'algorithm': path.name[len(prefix):].split('_result_')[0],
                'file': path.name,
            }
            for path in sorted(reference_dir.glob(f'{prefix}*_result_{dimension}D.pickle'))
        ]
    if not entries:
        raise ValueError(f'No {suite} reference results found for {dimension}D in {reference_dir}')

    references = {}
    for entry in entries:
        path = reference_dir / entry['file']
        if path.resolve().parent != reference_dir.resolve():
            raise ValueError('Reference manifest filenames must stay inside the reference directory')
        data = path.read_bytes()
        if algorithms is not None and not entry.get('sha256'):
            raise ValueError(f'Missing SHA-256 for {entry["algorithm"]}: {path.name}')
        if entry.get('sha256') and hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Reference file hash does not match its manifest: {path.name}')
        try:
            values = np.asarray(pickle.loads(data), dtype=float)
        except (pickle.UnpicklingError, EOFError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Invalid reference data for {entry["algorithm"]}: {path.name}') from exc
        if values.shape != (30, 30) or not np.isfinite(values).all():
            raise ValueError(f'Reference results must contain 30 finite runs for all 30 functions: {path.name}')
        algorithm = entry['algorithm']
        if algorithm in references:
            raise ValueError(f'Duplicate reference algorithm: {algorithm}')
        references[algorithm] = values
    return references


def _write_csv(path, rows, fieldnames):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_comparison_tables(report, output_dir):
    """Write a full-team mean/std comparison table and per-problem solver choices.

    Signs always describe the team: + wins, = ties and - losses. Reference
    columns display the archived reference mean/std beside that team outcome.
    The final row lists counts in (+/=/-) order.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    team = report['teams'][-1]
    comparisons = team['comparisons']
    algorithms = [name for name in REFERENCE_LABELS if name in comparisons]
    algorithms.extend(sorted(name for name in comparisons if name not in REFERENCE_LABELS))
    labels = {name: REFERENCE_LABELS.get(name, name) for name in algorithms}
    representative_rows = []
    table_rows = []
    for index, function_id in enumerate(report['function_ids']):
        representative = comparisons[algorithms[0]]['functions'][index]
        solver_id = team['selected_solver_ids'][index]
        member_round = report['member_rounds'][solver_id - 1] if 'member_rounds' in report else solver_id
        row = {'Benchmark': function_id}
        for algorithm in algorithms:
            result = comparisons[algorithm]['functions'][index]
            row[labels[algorithm]] = (
                f"{result['reference_mean']:.4e} ({result['reference_std']:.4e}) {result['outcome']}"
            )
        row['Representative solver'] = (
            f"{representative['team_mean']:.4e} ({representative['team_std']:.4e}) [S{member_round}]"
        )
        table_rows.append(row)
        representative_rows.append({
            'function_id': function_id,
            'representative_solver_id': solver_id,
            'team_mean': representative['team_mean'],
            'team_std': representative['team_std'],
            'runs': representative['team_runs'],
        })
    footer = {'Benchmark': '(+/=/-)', 'Representative solver': ''}
    for algorithm in algorithms:
        counts = comparisons[algorithm]
        footer[labels[algorithm]] = f"({counts['wins']}/{counts['ties']}/{counts['losses']})"
    table_rows.append(footer)
    _write_csv(
        output_dir / 'comparison_table.csv', table_rows,
        ['Benchmark'] + [labels[name] for name in algorithms] + ['Representative solver'],
    )
    _write_csv(
        output_dir / 'representative_solvers.csv', representative_rows,
        ['function_id', 'representative_solver_id', 'team_mean', 'team_std', 'runs'],
    )
    return {
        'comparison_table': output_dir / 'comparison_table.csv',
        'representative_solvers': output_dir / 'representative_solvers.csv',
    }


def representative_indices(means):
    """One member per function, resolving exact mean ties in manifest order."""
    if not np.isfinite(means).all():
        raise ValueError('Solver sample means must be finite')
    return np.argmin(means, axis=0)


def compare_results(solver_results, benchmark_ids, reference_dir, dimension, output_dir,
                    alpha=0.05, suite='cec2014', member_rounds=None, *,
                    algorithms=None, full_team_only=False):
    """Compare every first-k team using the legacy best-mean and rank-sum rules.

    ``solver_results`` has shape (solvers, functions, runs), in round order.
    For each function, a team keeps all observations from the solver with the
    smallest run mean; ties select the earlier solver. The rank-sum samples
    are truncated to the smaller run count, as in the original validation code.
    """
    from scipy.stats import ranksums

    suite = _normalize_suite(suite)
    reference_dir = get_reference_dir(suite) if reference_dir is None else Path(reference_dir)
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError('alpha must be between zero and one')
    benchmark_ids = list(benchmark_ids)
    if (
        not benchmark_ids
        or any(not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 30
               for value in benchmark_ids)
        or len(set(benchmark_ids)) != len(benchmark_ids)
    ):
        raise ValueError('benchmark_ids must contain distinct function IDs from 1 to 30')
    values = np.asarray(solver_results, dtype=float)
    if (
        values.ndim != 3
        or values.shape[0] == 0
        or values.shape[1] != len(benchmark_ids)
        or values.shape[2] == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError('solver_results must be a finite, nonempty (solvers, functions, runs) array')

    references = load_reference_results(reference_dir, dimension, suite=suite, algorithms=algorithms)
    means = np.mean(values, axis=2)
    manifest_path = Path(reference_dir) / 'manifest.json'
    reference_manifest = (
        json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else None
    )
    if algorithms is not None:
        reference_manifest['files'] = [entry for entry in reference_manifest['files']
                                       if entry['algorithm'] in references and entry['dimension'] == dimension]
    report = {
        'schema_version': 1,
        'suite': 'SAMPLED' if suite == 'sampled' else 'CEC2014',
        'dimension': dimension,
        'function_ids': benchmark_ids,
        'runs_per_solver': values.shape[2],
        'member_rounds': list(range(1, values.shape[0] + 1)) if member_rounds is None else member_rounds,
        'objective_scale': 'raw_composite_objective' if suite == 'sampled' else 'cec_error_f_minus_100F',
        'objective': (
            'raw legacy composite objective; lower is better; no CEC bias subtraction'
            if suite == 'sampled' else 'error = raw objective - 100 * function_id; lower is better'
        ),
        'method': {
            'team_selection': 'lowest mean among first k solvers for each function',
            'equal_mean_selection': 'earliest solver in round order',
            'samples': 'all runs of the selected solver, never a per-run minimum across solvers',
            'test': 'scipy.stats.ranksums',
            'alternative': 'two-sided',
            'alpha': alpha,
            'multiple_comparison_correction': None,
            'std_ddof': 0,
            'rank_sum_sample_count': 'min(team runs, reference runs), matching legacy significant_test.py',
            'outcome': '+ = team wins, = = tie, - = team loses; lower complete-sample mean wins',
            'comparison_table': {
                'team_size': values.shape[0],
                'reference_column_order': [label for name, label in REFERENCE_LABELS.items()
                                           if algorithms is None or name in references],
                'numeric_format': '.4e',
                'outcome_direction': 'team',
                'footer_order': ['wins', 'ties', 'losses'],
                'representative_solver': 'mean (population std) [S + source round, including bootstrap round 0]',
            },
        },
        'reference_manifest': reference_manifest,
        'historical_budget_compatibility': 'not certified: historical reference files did not store evaluation budgets',
        'teams': [],
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    fields = [
        'function_id', 'team_size', 'selected_solver_id', 'team_mean', 'team_std',
        'reference_mean', 'reference_std', 'team_runs', 'reference_runs',
        'samples_tested_per_group', 'p_value', 'outcome',
    ]
    first_size = values.shape[0] if full_team_only else 1
    for team_size in range(first_size, values.shape[0] + 1):
        selected = representative_indices(means[:team_size])
        team_values = values[selected, np.arange(len(benchmark_ids))]
        team_report = {
            'team_size': team_size,
            'selected_solver_ids': [int(index) + 1 for index in selected],
            'comparisons': {},
        }
        for algorithm, reference in references.items():
            rows = []
            counts = {'wins': 0, 'ties': 0, 'losses': 0}
            for index, function_id in enumerate(benchmark_ids):
                sample = team_values[index]
                baseline = reference[function_id - 1]
                tested = min(len(sample), len(baseline))
                p_value = float(ranksums(sample[:tested], baseline[:tested]).pvalue)
                team_mean = float(np.mean(sample))
                baseline_mean = float(np.mean(baseline))
                if not np.isfinite(p_value):
                    raise ValueError(f'Non-finite rank-sum p-value for F{function_id}, {algorithm}')
                if p_value < alpha and team_mean < baseline_mean:
                    outcome = '+'
                    counts['wins'] += 1
                elif p_value < alpha and team_mean > baseline_mean:
                    outcome = '-'
                    counts['losses'] += 1
                else:
                    outcome = '='
                    counts['ties'] += 1
                rows.append({
                    'function_id': function_id,
                    'team_size': team_size,
                    'selected_solver_id': int(selected[index]) + 1,
                    'team_mean': team_mean,
                    'team_std': float(np.std(sample, ddof=0)),
                    'reference_mean': baseline_mean,
                    'reference_std': float(np.std(baseline, ddof=0)),
                    'team_runs': len(sample),
                    'reference_runs': len(baseline),
                    'samples_tested_per_group': tested,
                    'p_value': p_value,
                    'outcome': outcome,
                })
            # Algorithm names come from filenames in the bundled reference archive.
            if Path(algorithm).name != algorithm or any(c in algorithm for c in '/\\'):
                raise ValueError('Reference algorithm names must be plain filenames')
            _write_csv(output_dir / f'team_size_{team_size}_vs_{algorithm}_{dimension}D.csv', rows, fields)
            team_report['comparisons'][algorithm] = {**counts, 'functions': rows}
            summary_rows.append({
                'team_size': team_size, 'reference_algorithm': algorithm,
                **counts, 'functions': len(benchmark_ids), 'alpha': alpha,
            })
        report['teams'].append(team_report)

    _write_csv(
        output_dir / 'win_tie_loss.csv', summary_rows,
        ['team_size', 'reference_algorithm', 'wins', 'ties', 'losses', 'functions', 'alpha'],
    )
    export_comparison_tables(report, output_dir)
    (output_dir / 'comparison.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8',
    )
    return report
