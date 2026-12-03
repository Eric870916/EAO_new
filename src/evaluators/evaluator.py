# src/evaluators/parallel_evaluator.py
# Parallel evaluator for solver and problem chromosomes with retry mechanism

import sys
import time
import math
import multiprocessing as mp
import random
import numpy as np
import json
from src.solver_template.external import ExternalSolver, run_external
from src.problem_template.comp_problem_numba import Com_Problem_Numba
from src.problem_template.CMOP_generator import CMOP_Generator_Numba
from src.solver_template.EA_self_adaptive_framework import Solver, EVAL_TERMINATION
from src.solver_template.MOEAD_framework import MOEADSolver


class EvaluationError(RuntimeError):
    """An evaluation failed or returned unusable experimental results."""


def _validate_result(result):
    if isinstance(result, (str, bytes, dict)):
        raise EvaluationError("Expected an evaluation result triple")
    try:
        best, maximum, elapsed = (float(value) for value in result)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError(
            "Expected an evaluation result (best objective, observed maximum, duration)"
        ) from exc
    if not all(math.isfinite(value) for value in (best, maximum, elapsed)):
        raise EvaluationError("Evaluation objective, maximum and duration must be finite")
    if elapsed < 0:
        raise EvaluationError("Evaluation duration must be nonnegative")
    return best, maximum, elapsed


def _validate_results(results, expected_count):
    if isinstance(results, (str, bytes, dict)):
        raise EvaluationError("Expected a batch of evaluation result triples")
    try:
        results = list(results)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("Expected a batch of evaluation result triples") from exc
    if len(results) != expected_count:
        raise EvaluationError(
            f"Expected {expected_count} evaluation results, received {len(results)}"
        )
    return [_validate_result(result) for result in results]


def _finite_mean(values):
    # Scale first so even a mean of several near-float-max values stays finite.
    scale = max(abs(value) for value in values)
    if scale == 0:
        return 0.0
    mean = (math.fsum(value / scale for value in values) / len(values)) * scale
    if not math.isfinite(mean):
        raise EvaluationError("Mean evaluation objective is not finite")
    return mean


def _summarize_results(results, normalize=False):
    best_values = [result[0] for result in results]
    durations = [result[2] for result in results]
    score = _finite_mean(best_values)
    if normalize:
        maximum = max(result[1] for result in results)
        score = score / maximum if maximum > 0 else 0.0
    if not math.isfinite(score):
        raise EvaluationError("Aggregated evaluation fitness is not finite")
    return best_values, durations, score


def _repeat_count(config, kind):
    repeat = config[kind]['repeat']
    if not isinstance(repeat, int) or repeat <= 0:
        raise EvaluationError(f"{kind} repeat must be a positive integer")
    return repeat


def _unevaluated_population(population):
    unevaluated = []
    for chrom in population:
        fitness = getattr(chrom, 'fitness', None)
        if fitness is None:
            unevaluated.append(chrom)
            continue
        if isinstance(fitness, (str, bytes)):
            raise EvaluationError("Cached chromosome fitness must be a finite number")
        try:
            valid = math.isfinite(float(fitness))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise EvaluationError("Cached chromosome fitness must be finite")
    return unevaluated


def _get_cmop_config(problem_chrom):
    if not hasattr(problem_chrom, 'get_phi_dict'):
        raise TypeError("MOEA/D evaluation requires CMOPProblemChromosome")
    phi = problem_chrom.get_phi_dict()
    return problem_chrom.m, problem_chrom.n, problem_chrom.lb, problem_chrom.ub, phi

def _evaluation_worker_task(solver_chrom, problem_chrom, max_retries, repeat_idx=1,
                            total_repeats=1, budget=None, external_seed=None, record_fe=False):
    """
    Top-level function for multiprocessing, ensuring it's completely picklable.
    Runs the simulation once with the given solver and problem with retries.
    """
    if not isinstance(max_retries, int) or max_retries <= 0:
        raise EvaluationError("max_retries must be a positive integer")
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            if getattr(solver_chrom, 'solver_template', None) == 'moead':
                m, n, lb, ub, phi = _get_cmop_config(problem_chrom)
                problem = CMOP_Generator_Numba(m, n, phi)
                reference_front = problem.get_cpf(problem_chrom.reference_points)
                safe_solver_gene = solver_chrom.get_parsed_gene()
                solver = MOEADSolver(safe_solver_gene, n, lb, ub, n_objectives=m)
                t_start = time.perf_counter()
                igd, _, max_igd = solver.optimize(
                    problem=problem,
                    reference_front=reference_front,
                    run=repeat_idx,
                    total_runs=total_repeats,
                    result_dir=None,
                    record_data=False,
                    display=False
                )
                t_elapsed = time.perf_counter() - t_start
                return _validate_result((igd, max_igd, t_elapsed))

            # Fetch parsed gene to ensure integer bounds
            safe_gene = problem_chrom.get_parsed_gene()
            sel_num, dim, lb, ub = problem_chrom.get_problem_dimensions()
            
            # Build problem instance
            problem = Com_Problem_Numba(
                safe_gene,
                sel_num,
                dim,
                lb,
                ub
            )
            t_start = time.perf_counter()
            if isinstance(solver_chrom, ExternalSolver):
                if external_seed is None:
                    raise ValueError("External solver requires an explicit repeat seed")
                _, obj_value, max_value, fe = run_external(
                    solver_chrom.name, problem, dim, lb, ub, budget, external_seed)
            else:
                solver = Solver(solver_chrom.get_parsed_gene(), dim, lb, ub, max_evaluations=budget)
                obj_value, fe, max_value = solver.optimize(
                    problem=problem, run=repeat_idx, total_runs=total_repeats,
                    result_dir=None, record_data=False, display=False)
            t_elapsed = time.perf_counter() - t_start
            triple = _validate_result((obj_value, max_value, t_elapsed))
            return (triple, fe) if record_fe else triple
        except Exception as e:
            last_error = e
            print(f"[EvalError][Retry {attempt}] {e}")
            if attempt < max_retries:
                time.sleep(0.1)
    raise EvaluationError(
        f"Evaluation failed after {max_retries} attempts "
        f"(repeat {repeat_idx}/{total_repeats}, "
        f"solver {getattr(solver_chrom, 'id', 'unknown')}, "
        f"problem {getattr(problem_chrom, 'id', 'unknown')}): {last_error}"
    ) from last_error

class Evaluator:
    """
    Handles evaluation of solver and problem chromosomes.
    Supports sequential or parallel processing based on config flag.
    Uses a process pool and supports automatic retries on exceptions.
    """
    def __init__(self, config: dict, seed_ctrl):
        '''
        Initialize evaluator with GA config and seed controller.
        :param config: GA_CONFIG dict loaded from config/default_config.py
        :param seed_ctrl: instance of SeedControl to manage randomness
        '''
        self.config = config
        self.seed_ctrl = seed_ctrl
        self.current_solver = None
        self.current_problem = None
        self.audit_path = None
        self.budget = config.get('training_budget', EVAL_TERMINATION)
        if type(self.budget) is not int or self.budget <= 0:
            raise ValueError("training_budget must be a positive integer")
        
        cfg_workers = config.get('n_workers')
        if cfg_workers is not None and cfg_workers > 0:
            self.n_workers = cfg_workers
        else:
            try:
                self.n_workers = mp.cpu_count()
            except NotImplementedError:
                self.n_workers = 4
                
        self.use_parallel = config.get('use_parallel', False)
        self.max_retries = config.get('max_retries', 3)
        self.pool = None

        if self.use_parallel:
            # Set random seed in worker processes
            if sys.platform != 'win32':
                try:
                    mp.set_start_method('fork', force=True)
                except RuntimeError:
                    pass
            self.pool = mp.Pool(
                processes=self.n_workers,
                initializer=self._init_worker,
                initargs=(config['seed'],)
            )

    @staticmethod
    def _init_worker(seed):
        '''
        Worker initializer to set random seed in each subprocess.
        Also ignores SIGINT so that Ctrl+C doesn't crash the worker pipes, letting the main process gracefully terminate them.
        '''
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        random.seed(seed)
        np.random.seed(seed)

    def begin_stage(self, result_dir, round_id, phase):
        self.audit_path = result_dir / 'solver_repeats.jsonl'
        self.round_id = round_id
        self.phase = phase
        self.candidate_count = 0
        self.seed_offset = int(np.random.SeedSequence(
            [self.config['seed'], round_id]).generate_state(1)[0])

    def _execute_evaluation(self, args):
        '''
        Helper method to run the evaluation tasks either sequentially or in parallel.
        Returns the raw list of results.
        '''
        records = []
        if self.audit_path is not None:
            tasks = []
            for solver, problem, retries, repeat_id, repeats in args:
                if repeat_id == 1:
                    self.candidate_count += 1
                external = isinstance(solver, ExternalSolver)
                seed = None
                if external:
                    # External bootstrap is PG1 only. Dispatch ordinals are assigned
                    # by the parent, never by worker scheduling or UUID generation.
                    ordinal = (self.candidate_count - 1) * repeats + repeat_id - 1
                    if ordinal >= 2**32:
                        raise ValueError("Too many external repeats for distinct uint32 seeds")
                    seed = (self.seed_offset + ordinal) % 2**32
                record = dict(round=self.round_id, phase=self.phase, candidate=self.candidate_count,
                              problem_id=problem.id, repeat=repeat_id, seed=seed,
                              solver=solver.name if external else 'native',
                              nominal_fe=self.budget)
                if external:
                    record['problem_gene'] = problem.get_parsed_gene()
                else:
                    record['solver_chromosome_id'] = solver.id
                records.append(record)
                tasks.append((solver, problem, retries, repeat_id, repeats, self.budget, seed, True))
            args = tasks
        if self.pool:
            results = self.pool.starmap(_evaluation_worker_task, args)
        else:
            # Sequential execution
            results = [_evaluation_worker_task(*arg) for arg in args]
            
        if records:
            triples = []
            with self.audit_path.open('a', encoding='utf-8') as handle:
                for record, (triple, fe) in zip(records, results):
                    best, maximum, elapsed = triple
                    record.update(best=best, observed_max=maximum, elapsed=elapsed, actual_fe=int(fe))
                    handle.write(json.dumps(record, allow_nan=False) + '\n')
                    triples.append(triple)
            return triples
        return results

    def evaluate_solver(self, solver_chrom):
        '''
        Evaluate a solver chromosome by running on current problem in parallel.
        Returns mean objective value (lower is better).
        '''
        if self.current_problem is None:
            raise ValueError("current_problem not set")
        repeat = _repeat_count(self.config, 'solver')
        args = [(solver_chrom, self.current_problem, self.max_retries, i+1, repeat) for i in range(repeat)]
        
        results = _validate_results(self._execute_evaluation(args), len(args))
        best_vals, eval_times, score = _summarize_results(results)
        solver_chrom.raw_fitness = best_vals
        solver_chrom.eval_times = eval_times
        return score

    def evaluate_problem(self, problem_chrom):
        '''
        Evaluate a problem chromosome by running current solver on it in parallel.
        Returns normalized mean objective value.
        '''
        if self.current_solver is None:
            raise ValueError("current_solver not set")
        repeat = _repeat_count(self.config, 'problem')
        args = [(self.current_solver, problem_chrom, self.max_retries, i+1, repeat) for i in range(repeat)]
        
        results = _validate_results(self._execute_evaluation(args), len(args))
        best_vals, eval_times, score = _summarize_results(results, normalize=True)
        problem_chrom.raw_fitness = best_vals
        problem_chrom.eval_times = eval_times
        return score

    def evaluate_solver_population(self, solver_pop):
        '''
        Evaluate a population of solver chromosomes in parallel.
        Ignores chromosomes that already have fitness assigned.
        '''
        if self.current_problem is None:
            raise ValueError("current_problem not set")
            
        unevaluated = _unevaluated_population(solver_pop)
        if not unevaluated:
            return

        repeat = _repeat_count(self.config, 'solver')
        args = [(chrom, self.current_problem, self.max_retries, i+1, repeat) for chrom in unevaluated for i in range(repeat)]
        
        start_time = time.time()
        results = _validate_results(self._execute_evaluation(args), len(args))
        end_time = time.time()
        
        mode = "Parallel" if self.use_parallel else "Sequential"
        print(f"[Timer] evaluate_solver_population ({mode}): evaluated {len(unevaluated)} chromosomes in {end_time - start_time:.4f} seconds")
        
        summaries = [
            _summarize_results(results[index:index + repeat])
            for index in range(0, len(results), repeat)
        ]
        for chrom, (best_vals, eval_times, score) in zip(unevaluated, summaries):
            chrom.raw_fitness = best_vals
            chrom.eval_times = eval_times
            chrom.fitness = score

    def evaluate_problem_population(self, problem_pop):
        '''
        Evaluate a population of problem chromosomes in parallel.
        Ignores chromosomes that already have fitness assigned.
        '''
        if self.current_solver is None:
            raise ValueError("current_solver not set")
            
        unevaluated = _unevaluated_population(problem_pop)
        if not unevaluated:
            return

        repeat = _repeat_count(self.config, 'problem')
        args = [(self.current_solver, chrom, self.max_retries, i+1, repeat) for chrom in unevaluated for i in range(repeat)]
        
        start_time = time.time()
        results = _validate_results(self._execute_evaluation(args), len(args))
        end_time = time.time()
        
        mode = "Parallel" if self.use_parallel else "Sequential"
        print(f"[Timer] evaluate_problem_population ({mode}): evaluated {len(unevaluated)} chromosomes in {end_time - start_time:.4f} seconds")
        
        summaries = [
            _summarize_results(results[index:index + repeat], normalize=True)
            for index in range(0, len(results), repeat)
        ]
        for chrom, (best_vals, eval_times, score) in zip(unevaluated, summaries):
            chrom.raw_fitness = best_vals
            chrom.eval_times = eval_times
            chrom.fitness = score

    def close(self, force=False):
        '''
        Close the pool when done.
        '''
        if self.pool:
            if force:
                self.pool.terminate()
            else:
                self.pool.close()
            self.pool.join()
