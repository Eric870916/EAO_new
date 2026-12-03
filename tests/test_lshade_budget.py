"""Stage B fixed continuous-problem FE and deterministic replay probe."""
import json
import random

import numpy as np
import pytest

from src.models.problem_chromosome import ProblemChromosome
from src.evaluators import evaluator
from src.problem_template.comp_problem_numba import Com_Problem_Numba
from src.solver_template.EA_self_adaptive_framework import Solver
from src.solver_template.external import ExternalSolver, run_external


def test_fixed_training_budget():
    pytest.importorskip("pyade", reason="optional L-SHADE environment")
    seed = 7841
    random.seed(seed)
    np.random.seed(seed)
    chromosome = ProblemChromosome({})
    problem = Com_Problem_Numba(chromosome.get_parsed_gene(), *chromosome.get_problem_dimensions())
    py_state = random.getstate()
    np_state = np.random.get_state()
    result = run_external("lshade", problem, 10, -5, 5, 30000, seed)
    replay = run_external("lshade", problem, 10, -5, 5, 30000, seed)
    x, best, maximum, fe = result
    np.testing.assert_array_equal(x, replay[0])
    assert result[1:] == replay[1:]
    assert random.getstate() == py_state
    restored = np.random.get_state()
    np.testing.assert_array_equal(restored[1], np_state[1])
    assert restored[0] == np_state[0] and restored[2:] == np_state[2:]
    gene = [1, 2, 2, 2, 6, 1, 2, 3, 1, 1, 4]
    native_best, native_fe, native_max = Solver(gene, 10, -5, 5).optimize(problem)
    assert fe >= 30000 and native_fe >= 30000
    print(json.dumps(dict(seed=seed, dimension=10, budget=30000, best_x=x.tolist(),
                          best=best, observed_max=maximum, evaluations=fe,
                          replay_equal=True, native_gene=gene, native_best=native_best,
                          native_max=native_max, native_evaluations=native_fe)))


def test_worker_retry_replays_external_task(monkeypatch):
    pytest.importorskip("pyade", reason="optional L-SHADE environment")
    calls = []

    def transient_failure(*args):
        result = run_external(*args)
        calls.append(result)
        if len(calls) == 1:
            raise RuntimeError("simulate failure after evaluation")
        return result

    monkeypatch.setattr(evaluator, "run_external", transient_failure)
    random.seed(7841)
    problem = ProblemChromosome({})
    triple, fe = evaluator._evaluation_worker_task(
        ExternalSolver("lshade"), problem, 2, budget=1200, external_seed=123, record_fe=True)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    assert calls[0][1:] == calls[1][1:] == (triple[0], triple[1], fe)
