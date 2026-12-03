"""Reproducible benchmark evaluation of every saved adversarial-round solver.

The append-only journal commits each finished run before more work is collected.
JSON snapshots and legacy 30-by-30 pickles are published from those committed runs.
Numerical imports stay inside the worker so CLI thread limits apply before import.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import signal
import statistics
import tempfile
import time


GENE_BOUNDS = ((0, 2), (1, 4), (1, 2), (0, 2), (1, 6), (1, 6),
               (1, 6), (1, 3), (1, 3), (1, 5), (1, 5))
OBJECTIVE_SCALE = "cec_error_f_minus_100F"
SAMPLED_OBJECTIVE_SCALE = "raw_composite_objective"


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _summary_path(experiment_path):
    path = Path(experiment_path).resolve()
    return path / "rounds_summary.json" if path.is_dir() else path


def load_solver_team(experiment_path):
    """Read the saved team, checking mixed membership against the winner archive."""
    source = _summary_path(experiment_path)
    with source.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError("rounds_summary.json must contain a nonempty list of rounds")
    config_file = source.parent / "config_dump.yaml"
    config = {}
    if config_file.exists():
        import yaml

        with config_file.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, dict):
            raise ValueError("Experiment config_dump.yaml must contain a mapping")
        if (config.get("mode", "single") != "single"
                or config.get("solver", {}).get("template") == "moead"):
            raise ValueError("Benchmark team validation requires a single-objective experiment")
    team_file = source.parent / "solver_team.json"
    saved = None
    if team_file.exists():
        saved = json.loads(team_file.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("schema_version") != 1:
            raise ValueError("Invalid solver_team.json")
    initial = config.get("initial_solver", saved.get("initial_solver") if saved is not None else "random_native")
    for row in rows:
        opponent = row.get("pg_opponent") if isinstance(row, dict) else None
        if isinstance(opponent, dict) and "external" in opponent and initial != "lshade":
            raise ValueError("External S0 in rounds_summary.json requires the matching mixed solver_team.json")
    team = []
    if initial == "lshade":
        from src.solver_template.external import external_descriptor
        if not saved:
            raise ValueError("Incomplete L-SHADE experiment: solver_team.json with S0 is required")
        team.append({"solver_id": 1, "round": 0, "external": external_descriptor(initial)})
    elif initial != "random_native":
        raise ValueError(f"Unsupported initial_solver: {initial}")
    seen_rounds = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every saved round must be a mapping")
        round_id = _positive_integer(row.get("round"), "round")
        if round_id in seen_rounds:
            raise ValueError(f"Duplicate saved round {round_id}")
        seen_rounds.add(round_id)
        raw_gene = row.get("best_solver_gene")
        if not isinstance(raw_gene, list) or len(raw_gene) != len(GENE_BOUNDS):
            raise ValueError(f"Round {round_id}: expected 11 single-objective solver genes")
        gene = []
        for value, (low, high) in zip(raw_gene, GENE_BOUNDS):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or int(value) != value
                    or not low <= value <= high):
                raise ValueError(f"Round {round_id}: invalid solver gene {raw_gene}")
            gene.append(int(value))
        team.append({"solver_id": len(team) + 1, "round": round_id, "gene": gene})
    if saved is not None and (saved.get("initial_solver") != initial or saved.get("members") != team):
        raise ValueError("Incomplete or inconsistent solver_team.json: S0 and winners must match")
    return team


def task_seed(base_seed, solver_id, function_id, run_id, runs):
    """Assign distinct uint32 seeds within one team evaluation, independent of workers."""
    return (base_seed + ((solver_id - 1) * 30 + function_id - 1) * runs
            + run_id - 1) % (2 ** 32)


def _atomic_write(path, payload, *, binary=False):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb" if binary else "w", **({} if binary else {"encoding": "utf-8"})) as handle:
            if binary:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                json.dump(payload, handle, indent=2, allow_nan=False)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _record_key(record):
    return record["solver_id"], record["function_id"], record["run_id"]


def _validate_record(record, tasks):
    if not isinstance(record, dict):
        raise ValueError("Invalid benchmark run record")
    try:
        key = _record_key(record)
        task = tasks[key]
        for name in ("solver_id", "round", "function_id", "run_id", "seed"):
            if isinstance(record[name], bool) or not isinstance(record[name], int) or record[name] != task[name]:
                raise ValueError(f"Run record {name} disagrees with its task")
        if isinstance(record["objective"], bool) or not isinstance(record["objective"], (int, float)):
            raise ValueError("Benchmark objective must be numeric")
        if not math.isfinite(record["objective"]):
            raise ValueError("Benchmark objective must be finite")
        _positive_integer(record["evaluations"], "actual evaluations")
        if record["evaluations"] < task["max_evaluations"]:
            raise ValueError("Solver stopped before the nominal evaluation budget")
        if (isinstance(record["seconds"], bool) or not isinstance(record["seconds"], (int, float))
                or not math.isfinite(record["seconds"]) or record["seconds"] < 0):
            raise ValueError("Benchmark run duration must be finite and nonnegative")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid or unexpected benchmark run record") from exc
    return record


def _restore_journal(path, tasks):
    """Accept only committed newline-terminated rows; discard an interrupted last write."""
    records = []
    seen = set()
    if not path.exists():
        return records
    committed_end = 0
    with path.open("rb") as handle:
        while line := handle.readline():
            if not line.endswith(b"\n"):
                # A process interruption may leave the final append incomplete.
                break
            try:
                record = _validate_record(json.loads(line), tasks)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"Corrupt benchmark journal at byte {committed_end}") from exc
            key = _record_key(record)
            if key in seen:
                raise ValueError(f"Duplicate benchmark task in journal: {key}")
            seen.add(key)
            records.append(record)
            committed_end = handle.tell()
    if path.stat().st_size != committed_end:
        with path.open("r+b") as handle:
            handle.truncate(committed_end)
            handle.flush()
            os.fsync(handle.fileno())
    return records


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _sampled_dataset_identity(dimension):
    from src.problem_template.sampled_benchmark import DATA_MANIFEST, load_sampled_problems

    # Validate the selected data against its provenance before admitting a new
    # run or comparing an existing run's immutable manifest for resumption.
    load_sampled_problems(dimension)
    path = Path(DATA_MANIFEST).resolve()
    return {"manifest_path": str(path),
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _run_benchmark_task(task):
    # Spawned workers inherit these limits from the CLI; direct API callers get
    # conservative defaults before numerical libraries are imported here.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    import numpy as np
    from src.solver_template.EA_self_adaptive_framework import Solver
    from src.utils.debugger import debugger

    random.seed(task["seed"])
    np.random.seed(task["seed"])
    debugger.enabled = False
    started = time.perf_counter()
    try:
        if task.get("suite", "cec2014") == "sampled":
            from src.problem_template.sampled_benchmark import SampledBenchmark

            problem = SampledBenchmark(task["dimension"], task["function_id"])
            lower_bound, upper_bound = -5, 5
        else:
            from src.problem_template.benchmark import cec14_benchmark

            problem = cec14_benchmark(task["dimension"], task["function_id"])
            lower_bound, upper_bound = -100, 100
        if "external" in task:
            from src.solver_template.external import run_external
            _, objective, _, evaluations = run_external(
                task["external"]["name"], problem, task["dimension"], lower_bound, upper_bound,
                task["max_evaluations"], task["seed"])
        else:
            solver = Solver(task["gene"], task["dimension"], lower_bound, upper_bound,
                            max_evaluations=task["max_evaluations"])
            objective, evaluations, _ = solver.optimize(problem, record_data=False, display=False)
        record = {name: task[name] for name in ("solver_id", "round", "function_id", "run_id", "seed")}
        record.update(objective=float(objective), evaluations=int(evaluations),
                      seconds=time.perf_counter() - started)
        return record
    except Exception as exc:
        raise RuntimeError(
            f"Benchmark failed for solver {task['solver_id']}, F{task['function_id']}, "
            f"run {task['run_id']} (seed {task['seed']}): {exc}"
        ) from exc


def _publish_snapshots(output_dir, manifest, records):
    records = sorted(records, key=_record_key)
    _atomic_write(output_dir / "records.json", records)
    complete = len(records) == manifest["expected_tasks"]
    groups = {}
    for record in records:
        groups.setdefault((record["solver_id"], record["function_id"]), []).append(record)
    results = []
    for solver in manifest["team"]:
        benchmarks = []
        for function_id in manifest["function_ids"]:
            rows = groups.get((solver["solver_id"], function_id), [])
            if not rows:
                continue
            values = [row["objective"] for row in rows]
            benchmarks.append({"function_id": function_id, "n": len(rows),
                               "mean": statistics.mean(values),
                               "std": statistics.pstdev(values),
                               "min": min(values), "max": max(values),
                               "mean_evaluations": statistics.mean(row["evaluations"] for row in rows),
                               "max_evaluations": max(row["evaluations"] for row in rows)})
        results.append({"solver_id": solver["solver_id"], "round": solver["round"],
                        "benchmarks": benchmarks})
    _atomic_write(output_dir / "summary.json", {
        "complete": complete, "completed_tasks": len(records), "std_ddof": 0,
        "expected_tasks": manifest["expected_tasks"], "results": results,
    })
    if complete and manifest["function_ids"] == list(range(1, 31)) and manifest["runs"] == 30:
        for solver in manifest["team"]:
            matrix = [[record["objective"] for record in sorted(
                groups[(solver["solver_id"], function_id)], key=lambda record: record["run_id"])]
                for function_id in range(1, 31)]
            prefix = "rand_gen_prob" if manifest.get("suite") == "SAMPLED" else "benchmark"
            filename = f"{prefix}_adv_{solver['solver_id']}_result_no_archive_{manifest['dimension']}D.pickle"
            _atomic_write(output_dir / filename, matrix, binary=True)


def run_team_benchmark(experiment_path, output_dir=None, *, dimension=10, runs=30,
                       function_ids=None, workers=2, seed=2026, max_evaluations=None,
                       resume=False, progress=None, suite="cec2014"):
    """Run each saved round solver on selected benchmark problems and checkpoint runs.

    A successful standard evaluation contains S x 30 x 30 records. ``workers=1``
    runs sequentially; larger counts use spawn-safe process workers. Resumption
    can change worker count but never experiment, seeds, budget, or task layout.
    The nominal budget retains the existing solver's whole-generation stopping
    behavior, and every record exposes its actual number of evaluations.
    """
    if suite not in ("cec2014", "sampled"):
        raise ValueError("suite must be 'cec2014' or 'sampled'")
    dimensions = (10, 30) if suite == "sampled" else (10, 30, 50, 100)
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension not in dimensions:
        raise ValueError(f"{suite} dimension must be one of {dimensions}")
    _positive_integer(runs, "runs")
    _positive_integer(workers, "workers")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in 0..2**32-1")
    if max_evaluations is None:
        if dimension not in (10, 30):
            raise ValueError("Specify max_evaluations explicitly for dimensions other than 10 or 30")
        max_evaluations = 30000 if dimension == 10 else 100000
    _positive_integer(max_evaluations, "max_evaluations")
    function_ids = list(range(1, 31)) if function_ids is None else list(function_ids)
    if (not function_ids or any(isinstance(i, bool) or not isinstance(i, int) or not 1 <= i <= 30 for i in function_ids)
            or len(set(function_ids)) != len(function_ids)):
        raise ValueError("function_ids must be distinct benchmark problem IDs in 1..30")
    function_ids.sort()
    source = _summary_path(experiment_path)
    team = load_solver_team(source)
    if len(team) * 30 * runs >= 2 ** 32:
        raise ValueError("Too many tasks to assign distinct uint32 run seeds")
    output_dir = (Path(output_dir).resolve() if output_dir is not None
                  else source.parent / "benchmark" / f"{suite}_{dimension}D")
    manifest = {
        "schema_version": 1, "suite": "CEC2014" if suite == "cec2014" else "SAMPLED",
        "objective_scale": OBJECTIVE_SCALE if suite == "cec2014" else SAMPLED_OBJECTIVE_SCALE,
        "dimension": dimension, "runs": runs, "max_evaluations": max_evaluations,
        "seed": seed, "function_ids": function_ids, "team": team,
        "source": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
        "expected_tasks": len(team) * len(function_ids) * runs,
    }
    if suite == "sampled":
        manifest["dataset"] = _sampled_dataset_identity(dimension)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(f"Benchmark output already exists; use resume=True: {output_dir}")
        with manifest_path.open(encoding="utf-8") as handle:
            if json.load(handle) != manifest:
                raise ValueError("Cannot resume: experiment, team, or benchmark settings have changed")
    else:
        if resume:
            raise FileNotFoundError(f"Cannot resume without manifest.json: {output_dir}")
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite nonempty benchmark output: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(manifest_path, manifest)
    tasks = []
    for solver in team:
        for function_id in function_ids:
            for run_id in range(1, runs + 1):
                task = dict(solver, function_id=function_id, run_id=run_id,
                            dimension=dimension, max_evaluations=max_evaluations, suite=suite,
                            seed=task_seed(seed, solver["solver_id"], function_id, run_id, runs))
                tasks.append(task)
    tasks_by_key = {_record_key(task): task for task in tasks}
    journal_path = output_dir / "results.jsonl"
    records = _restore_journal(journal_path, tasks_by_key)
    done = {_record_key(record) for record in records}
    pending = [task for task in tasks if _record_key(task) not in done]
    pool = None
    try:
        if workers == 1:
            completed = map(_run_benchmark_task, pending)
        elif pending:
            pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init)
            completed = pool.imap_unordered(_run_benchmark_task, pending, chunksize=1)
        else:
            completed = ()
        with journal_path.open("ab") as journal:
            for record in completed:
                record = _validate_record(record, tasks_by_key)
                key = _record_key(record)
                if key in done:
                    raise ValueError(f"Worker returned duplicate benchmark task {key}")
                encoded = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
                journal.write(encoded)
                journal.flush()
                os.fsync(journal.fileno())
                records.append(record)
                done.add(key)
                if progress is not None:
                    progress(record, len(records), len(tasks))
        if pool is not None:
            pool.close()
            pool.join()
            pool = None
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
            pool = None
        raise
    finally:
        _publish_snapshots(output_dir, manifest, records)
    return output_dir
