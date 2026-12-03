import pytest
from unittest.mock import patch, MagicMock
from src.evaluators.evaluator import Evaluator
from src.models.solver_chromosome import SolverChromosome
from src.models.problem_chromosome import ProblemChromosome

@pytest.fixture
def mock_seed_ctrl():
    return MagicMock()

def test_evaluator_sequential_init(ga_config, mock_seed_ctrl):
    # n_workers = 1, use_parallel = False -> No pool
    ga_config['use_parallel'] = False
    
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    
    assert evaluator.pool is None
    assert evaluator.use_parallel is False

def test_evaluator_parallel_init(ga_config, mock_seed_ctrl):
    # use_parallel = True -> Should create Pool
    ga_config['use_parallel'] = True
    ga_config['n_workers'] = 2
    
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    
    assert evaluator.pool is not None
    assert evaluator.use_parallel is True
    evaluator.close()

@patch('src.evaluators.evaluator._evaluation_worker_task')
def test_evaluate_solver_sequential(mock_task, ga_config, mock_seed_ctrl):
    ga_config['use_parallel'] = False
    ga_config['solver'] = {'repeat': 3}
    
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    evaluator.current_problem = MagicMock()
    
    # Worker fitness contract: best, observed maximum, elapsed seconds.
    mock_task.return_value = (10.0, 50.0, 0.01)
    
    solver_chrom = MagicMock()
    result = evaluator.evaluate_solver(solver_chrom)
    
    # Called 'repeat' times
    assert mock_task.call_count == 3
    # Average of 10.0 * 3 / 3
    assert result == 10.0
    
    # Verify raw_fitness was bound
    assert solver_chrom.raw_fitness == [10.0, 10.0, 10.0]

@patch('src.evaluators.evaluator._evaluation_worker_task')
def test_evaluate_problem_normalization_sequential(mock_task, ga_config, mock_seed_ctrl):
    ga_config['use_parallel'] = False
    ga_config['problem'] = {'repeat': 3}
    
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    evaluator.current_solver = MagicMock()
    
    # Simulate 3 worker tasks returning (obj, max)
    # Global max across maxes is max(100, 100, 50) = 100.0
    mock_task.side_effect = [(10.0, 100.0, 0.01), (20.0, 100.0, 0.02), (15.0, 50.0, 0.03)]
    
    problem_chrom = MagicMock()
    result = evaluator.evaluate_problem(problem_chrom)
    
    assert mock_task.call_count == 3
    # Expected normalized values: 10/100, 20/100, 15/100 -> 0.1, 0.2, 0.15
    # Mean: 0.45 / 3 = 0.15
    assert pytest.approx(result) == 0.15
    assert problem_chrom.raw_fitness == [10.0, 20.0, 15.0]

@patch('src.evaluators.evaluator._evaluation_worker_task')
def test_evaluate_problem_zero_max(mock_task, ga_config, mock_seed_ctrl):
    ga_config['use_parallel'] = False
    ga_config['problem'] = {'repeat': 2}
    
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    evaluator.current_solver = MagicMock()
    
    # Simulate runs returning 0.0 max to test division guard
    mock_task.side_effect = [(0.0, 0.0, 0.01), (0.0, 0.0, 0.02)]
    
    problem_chrom = MagicMock()
    result = evaluator.evaluate_problem(problem_chrom)
    
    assert result == 0.0

def test_evaluate_solver_integration(ga_config, mock_seed_ctrl):
    """
    Integration test: truly run the optimizer with valid Problem and Solver chromosomes.
    """
    ga_config['use_parallel'] = False
    
    # Needs explicit repeat count to prevent KeyError
    ga_config['solver'] = {'repeat': 1}
    ga_config['problem'] = {'repeat': 1}
    
    # Evaluator needs setting n_workers to false logic (tested previously)
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    
    # 1. Create real Problem and Solver chromosomes
    # We pass an empty dict (or ga_config) so their internal `.config.get` returns defaults
    evaluator.current_problem = ProblemChromosome({})
    solver_chrom = SolverChromosome({})
    
    # 2. Real evaluation (Execution)
    score = evaluator.evaluate_solver(solver_chrom)
    
    # 3. Validation
    assert isinstance(score, float)
    assert score != float('inf')
    assert hasattr(solver_chrom, 'raw_fitness')

def test_evaluate_problem_integration(ga_config, mock_seed_ctrl):
    """
    Integration test: truly run the optimizer to test problem normalization
    """
    ga_config['use_parallel'] = False
    ga_config['solver'] = {'repeat': 1}
    ga_config['problem'] = {'repeat': 1}
    
    evaluator = Evaluator(ga_config, mock_seed_ctrl)
    evaluator.current_solver = SolverChromosome({})
    problem_chrom = ProblemChromosome({})
    
    # Execute problem evaluation
    score = evaluator.evaluate_problem(problem_chrom)
    
    assert isinstance(score, float)
    assert score != float('inf')
    assert hasattr(problem_chrom, 'raw_fitness')
    # Because it is normalized and max > 0, score usually should be <= 1.0 (though it's theoretically possible to exceed if best > max, which shouldn't happen)
    assert score <= 1.0
