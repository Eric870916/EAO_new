import pytest
from unittest.mock import MagicMock
from src.generators.solver_generator import SolverGenerator
from src.generators.problem_generator import ProblemGenerator

@pytest.fixture
def base_generator_deps(mock_evaluator, mock_logger):
    return {
        'evaluator': mock_evaluator,
        'logger': mock_logger
    }

def test_solver_generator_init(ga_config, base_generator_deps):
    generator = SolverGenerator(ga_config, base_generator_deps['evaluator'], base_generator_deps['logger'])
    
    assert generator.population == []
    assert generator.best_solution is None
    assert generator.history == []

def test_solver_generator_initialize_population(ga_config, base_generator_deps):
    generator = SolverGenerator(ga_config, base_generator_deps['evaluator'], base_generator_deps['logger'])
    
    generator.initialize_population()
    
    # Check size based on pop_size from config
    assert len(generator.population) == 10
    assert generator.best_solution is not None
    base_generator_deps['evaluator'].evaluate_solver_population.assert_called_once_with(generator.population)
    assert generator.best_solution.fitness == 0.0

def test_problem_generator_initialize_population(ga_config, base_generator_deps):
    generator = ProblemGenerator(ga_config, base_generator_deps['evaluator'], base_generator_deps['logger'])
    
    generator.initialize_population()
    
    assert len(generator.population) == 10
    assert generator.best_solution is not None
    base_generator_deps['evaluator'].evaluate_problem_population.assert_called_once_with(generator.population)
    assert generator.best_solution.fitness == 9.0
