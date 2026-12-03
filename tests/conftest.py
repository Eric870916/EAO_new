import pytest
import logging
from unittest.mock import MagicMock

@pytest.fixture
def mock_logger():
    # Return a dummy logger
    logger = logging.getLogger("test_logger")
    logger.setLevel(logging.CRITICAL) 
    return logger

@pytest.fixture
def ga_config():
    # Return a standard configuration for tests
    return {
        'pop_size': 10,
        'generations': 2,
        'k_tournament': 2,
        'crossover_rate': 0.9,
        'mutation_rate': 0.1,
        'repeat': 1,
        'n_workers': 1,
        'use_parallel': False,
        'max_retries': 3,
        'seed': 42
    }

@pytest.fixture
def mock_evaluator():
    # An evaluator mock that returns dummy fitnesses
    evaluator = MagicMock()
    def assign_scores(population):
        for index, chromosome in enumerate(population):
            chromosome.fitness = float(index)

    evaluator.evaluate_problem_population.side_effect = assign_scores
    evaluator.evaluate_solver_population.side_effect = assign_scores
    return evaluator
