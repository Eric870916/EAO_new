"""Run a saved solver team on CEC2014 or archived sampled problems."""

import argparse
import json
import math
import os
from pathlib import Path


def _configure_threads():
    # Run before importing NumPy; Windows workers inherit these process variables.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def load_completed_results(result_dir, *, expected_manifest=None):
    """Validate a finished run and return manifest plus [solver, function, run]."""
    import numpy as np

    result_dir = Path(result_dir)
    manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
    supported_scales = {
        "CEC2014": "cec_error_f_minus_100F",
        "SAMPLED": "raw_composite_objective",
    }
    if (manifest.get("schema_version") != 1
            or manifest.get("suite") not in supported_scales
            or manifest.get("objective_scale") != supported_scales[manifest["suite"]]):
        raise ValueError("Unsupported benchmark manifest or objective scale")
    if expected_manifest is not None:
        from src.validation.team_benchmark import _validate_record, task_seed

        for field, expected_value in expected_manifest.items():
            if manifest.get(field) != expected_value:
                raise ValueError(f"Benchmark manifest disagrees with this experiment or protocol: {field}")
    team = manifest["team"]
    function_ids = manifest["function_ids"]
    runs = manifest["runs"]
    if not team or not function_ids or type(runs) is not int or runs <= 0:
        raise ValueError("Benchmark manifest must specify a nonempty team and tasks")
    solver_ids = [member["solver_id"] for member in team]
    if len(set(solver_ids)) != len(solver_ids) or len(set(function_ids)) != len(function_ids):
        raise ValueError("Duplicate solver or function IDs in manifest")
    if any(type(fid) is not int or not 1 <= fid <= 30 for fid in function_ids):
        raise ValueError("Benchmark problem IDs must be integers in 1..30")
    records = json.loads((result_dir / "records.json").read_text(encoding="utf-8"))
    expected = len(team) * len(function_ids) * runs
    if not isinstance(records, list) or len(records) != expected:
        found = len(records) if isinstance(records, list) else "invalid"
        raise ValueError(f"Benchmark is incomplete: found {found}, expected {expected} run records")
    solver_indices = {sid: index for index, sid in enumerate(solver_ids)}
    function_indices = {fid: index for index, fid in enumerate(function_ids)}
    values = np.empty((len(team), len(function_ids), runs), dtype=float)
    seen = set()
    for record in records:
        sid, fid, run_id = record["solver_id"], record["function_id"], record["run_id"]
        key = sid, fid, run_id
        if (type(sid) is not int or type(fid) is not int or sid not in solver_indices or fid not in function_indices
                or type(run_id) is not int or not 1 <= run_id <= runs or key in seen):
            raise ValueError(f"Unexpected or duplicate run record: {key}")
        if expected_manifest is not None:
            task = dict(team[solver_indices[sid]], function_id=fid, run_id=run_id,
                        seed=task_seed(manifest["seed"], sid, fid, run_id, runs),
                        max_evaluations=manifest["max_evaluations"])
            _validate_record(record, {key: task})
        if isinstance(record["objective"], (bool, str)):
            raise ValueError(f"Invalid objective in run record: {key}")
        value = float(record["objective"])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite objective in run record: {key}")
        values[solver_indices[sid], function_indices[fid], run_id - 1] = value
        seen.add(key)
    return manifest, values


def compare_benchmark(result_dir, reference_dir=None, output_dir=None, alpha=0.05):
    from src.validation.comparison import compare_results, get_reference_dir

    result_dir = Path(result_dir).resolve()
    manifest, values = load_completed_results(result_dir)
    suite = "sampled" if manifest["suite"] == "SAMPLED" else "cec2014"
    destination = Path(output_dir).resolve() if output_dir else result_dir / "comparison"
    compare_results(
        values, manifest["function_ids"],
        Path(reference_dir).resolve() if reference_dir else get_reference_dir(suite),
        manifest["dimension"], destination, alpha=alpha, suite=suite,
        member_rounds=[member["round"] for member in manifest["team"]],
    )
    # Keep the mapping from array positions in comparison tables to saved rounds.
    context = {
        "benchmark_result_dir": str(result_dir),
        "suite": manifest["suite"],
        "team": manifest["team"],
        "runs": manifest["runs"],
        "seed": manifest["seed"],
        "nominal_max_evaluations": manifest["max_evaluations"],
        "objective_scale": manifest["objective_scale"],
        "historical_reference_budget_and_seeds_verified": False,
        "note": "Historical reference files do not record their evaluation budgets or seeds.",
    }
    (destination / "benchmark_context.json").write_text(
        json.dumps(context, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def _progress(record, completed, total):
    print(
        f"[{completed}/{total}] solver {record['solver_id']} "
        f"F{record['function_id']:02d} run {record['run_id']} "
        f"error={record['objective']:.8g} FE={record['evaluations']}",
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Evaluate the saved team in member order")
    run.add_argument("--experiment", required=True, help="Experiment directory or rounds_summary.json")
    run.add_argument("--suite", choices=("cec2014", "sampled"), default="cec2014",
                     help="CEC2014 or the fixed legacy randomly sampled problem sets")
    run.add_argument("--dimension", type=int, choices=(10, 30), default=10)
    run.add_argument("--runs", type=int, default=30, help="Independent runs per solver and function (default: 30)")
    run.add_argument("--functions", type=int, nargs="+", default=None, help="Optional subset of problem IDs 1..30")
    run.add_argument("--workers", type=int, default=2, help="Parallel processes (default: 2)")
    run.add_argument("--budget", type=int, default=None, help="Nominal FE budget; default 30000 (10D), 100000 (30D)")
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--output", default=None, help="Default: EXPERIMENT/benchmark/SUITE_DIMD")
    run.add_argument("--resume", action="store_true", help="Continue an existing run with identical settings")
    run.add_argument("--no-compare", action="store_true", help="Only evaluate; compare separately later")
    run.add_argument("--reference-dir", default=None)
    run.add_argument("--alpha", type=float, default=0.05)
    compare = subparsers.add_parser("compare", help="Compare a completed benchmark without rerunning solvers")
    compare.add_argument("--results", required=True, help="Benchmark directory containing manifest.json and records.json")
    compare.add_argument("--reference-dir", default=None)
    compare.add_argument("--output", default=None)
    compare.add_argument("--alpha", type=float, default=0.05)
    representatives = subparsers.add_parser(
        "representatives", help="Report one mixed team's CEC2014 representatives and four baseline comparisons")
    representatives.add_argument("--experiment", required=True, type=Path)
    representatives.add_argument("--reference-dir", type=Path, default=None,
                                 help="CEC2014 reference archive with a checksummed manifest")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_threads()
    try:
        if args.command == "representatives":
            from src.validation.representatives import analyze_experiment

            path, complete = analyze_experiment(args.experiment, args.reference_dir)
            print(f"{'Complete' if complete else 'Pending dimensions or comparisons'}: {path}")
            return 0 if complete else 1
        if not 0 < args.alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        if args.command == "compare":
            destination = compare_benchmark(args.results, args.reference_dir, args.output, args.alpha)
            print(f"Comparison saved to: {destination}")
            return 0

        from src.validation.team_benchmark import load_solver_team, run_team_benchmark

        # Fail early on missing comparison dependencies or reference assets.
        if not args.no_compare:
            from scipy.stats import ranksums as _ranksums
            from src.validation.comparison import get_reference_dir, load_reference_results
            load_reference_results(
                Path(args.reference_dir).resolve() if args.reference_dir else get_reference_dir(args.suite),
                args.dimension, suite=args.suite,
            )
        team = load_solver_team(args.experiment)
        functions = args.functions if args.functions is not None else list(range(1, 31))
        count = len(team) * len(functions) * args.runs
        print(
            f"{args.suite} {args.dimension}D: {len(team)} solvers x {len(functions)} problems "
            f"x {args.runs} runs = {count} evaluations of complete solver runs; "
            f"workers={args.workers}, native threads per worker=1",
            flush=True,
        )
        result_dir = run_team_benchmark(
            args.experiment, args.output, dimension=args.dimension, runs=args.runs,
            function_ids=args.functions, workers=args.workers, seed=args.seed,
            max_evaluations=args.budget, resume=args.resume, progress=_progress,
            suite=args.suite,
        )
        print(f"Benchmark saved to: {result_dir}")
        if not args.no_compare:
            destination = compare_benchmark(result_dir, args.reference_dir, alpha=args.alpha)
            print(f"Comparison saved to: {destination}")
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Completed benchmark runs are checkpointed; rerun with --resume.")
        return 130
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"Benchmark error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
