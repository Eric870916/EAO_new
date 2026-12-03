import json
import hashlib
import os
import subprocess
from pathlib import Path
import yaml
from datetime import datetime
from src.solver_template.external import ExternalSolver, external_descriptor, load_external
from src.validation.team_benchmark import _atomic_write


def program_version(root):
    # The digest also identifies uncommitted and newly added executable source.
    digest = hashlib.sha256()
    for folder in ('src', 'config'):
        for path in sorted((root / folder).rglob('*.py')):
            digest.update(path.relative_to(root).as_posix().encode() + b'\0')
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    try:
        head = subprocess.check_output(
            ['git', '-c', f'safe.directory={root.as_posix()}', '-C', str(root), 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    return {'git_head': head, 'python_sources_sha256': digest.hexdigest()}

class Runner:
    def __init__(self, config, logger):
        from src.utils.mode_config import apply_mode_templates
        config = apply_mode_templates(config)
        self.config = config
        self.logger = logger

        # Seed control
        from src.utils.seed_control import SeedControl
        self.seed_ctrl = SeedControl(config['seed'])
        if config['initial_solver'] == 'lshade':
            load_external('lshade')

        # Evaluator
        from src.evaluators.evaluator import Evaluator
        self.evaluator = Evaluator(config, self.seed_ctrl)

        # Generator classes
        from src.generators.solver_generator import SolverGenerator
        from src.generators.problem_generator import ProblemGenerator
        self.SolverGenerator = SolverGenerator
        self.ProblemGenerator = ProblemGenerator

    @staticmethod
    def create_result_dir(config):
        root = Path(__file__).resolve().parents[1]
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        name = f"exp_{timestamp}_seed{config['seed']}_{config.get('initial_solver', 'random_native')}"
        result_dir = root / config.get('result_root', 'results') / name
        result_dir.mkdir(parents=True, exist_ok=False)
        return result_dir

    def run_adversarial(self, rounds: int, result_dir=None):
        if result_dir is None:
            result_dir = self.create_result_dir(self.config)
        initial = self.config['initial_solver']
        self.logger.info(f"Starting {rounds} rounds: master seed={self.config['seed']}, "
                         f"initial solver={initial}, results={result_dir}")
        self.config['program_version'] = program_version(Path(__file__).resolve().parents[1])
        if self.config.get('mode', 'single') == 'single':
            self.config['training_budget'] = self.evaluator.budget
        
        with open(os.path.join(result_dir, "config_dump.yaml"), "w") as f:
            yaml.dump(self.config, f)
            
        rounds_summary = []

        # Bootstrap: Provide a random solver to let the problem evolve against it initially
        from src.models.solver_chromosome import SolverChromosome
        from src.models.moead_solver_chromosome import MOEADSolverChromosome
        solver_cls = MOEADSolverChromosome if self.config['solver'].get('template') == 'moead' else SolverChromosome
        members = []
        if initial == 'lshade':
            best_solver = ExternalSolver(initial)
            opponent = {'round': 0, 'external': external_descriptor(initial)}
            members.append(dict(solver_id=1, **opponent))
        else:
            best_solver = solver_cls(self.config['solver'])
            opponent = {'round': 0, 'gene': best_solver.gene}
        self.logger.info(f'Initial PG opponent S0: {opponent}')

        # Iterative rounds
        try:
            for r in range(1, rounds + 1):
                self.logger.info(f'=== Round {r} ===')

                # Initialize generators fresh for each round
                solver_generator = self.SolverGenerator(self.config['solver'], self.evaluator, self.logger)
                problem_generator = self.ProblemGenerator(self.config['problem'], self.evaluator, self.logger)

                # 1. Problem optimization
                self.logger.info('Currently Optimizing: Problem')
                if self.config.get('mode', 'single') == 'single':
                    self.evaluator.begin_stage(result_dir, r, 'PG')
                problem_generator.set_solver(best_solver)
                best_problem = problem_generator.optimize()
                
                if hasattr(best_problem, 'get_phi_dict'):
                    self.logger.info(f'Best CMOP problem phi: {best_problem.get_phi_dict()}')
                else:
                    # Extract clean indices for console logging only
                    from src.models.problem_chromosome import TOTAL_FUNCTIONS
                    sel_num, _, _, _ = best_problem.get_problem_dimensions()
                    total_functions = TOTAL_FUNCTIONS
                    log_gene = [max(-1, min(total_functions - 1, int(round(g)))) for g in best_problem.gene[:sel_num]]
                    self.logger.info(f'Best problem gene (functions): {log_gene}')

                # 2. Solver optimization
                self.logger.info('Currently Optimizing: Solver')
                if self.config.get('mode', 'single') == 'single':
                    self.evaluator.begin_stage(result_dir, r, 'SG')
                solver_generator.set_problem(best_problem)
                best_solver = solver_generator.optimize()
                self.logger.info(f'Best solver gene: {best_solver.gene}')
                
                # Export round records
                rounds_summary.append({
                    'round': r,
                    'pg_opponent': opponent,
                    'best_problem_gene': best_problem.gene,
                    'best_problem_fitness': best_problem.fitness,
                    'best_solver_gene': best_solver.gene,
                    'best_solver_fitness': best_solver.fitness
                })
                opponent = {'round': r, 'gene': best_solver.gene}
                if initial == 'lshade':
                    members.append(dict(solver_id=len(members) + 1, **opponent))
                    _atomic_write(result_dir / 'solver_team.json', {
                        'schema_version': 1, 'initial_solver': initial, 'members': members})
                _atomic_write(result_dir / 'rounds_summary.json', rounds_summary)
                    
                with open(os.path.join(result_dir, f"round_{r}_problem_generation_history.json"), "w") as f:
                    json.dump(problem_generator.history, f, indent=4)
                    
                with open(os.path.join(result_dir, f"round_{r}_solver_generation_history.json"), "w") as f:
                    json.dump(solver_generator.history, f, indent=4)

            self.logger.info(f"Adversarial co-evolution completed: master seed={self.config['seed']}, "
                             f"results={result_dir}")
            return result_dir
        except KeyboardInterrupt:
            self.logger.warning("\n[KeyboardInterrupt] User aborted the process. Terminating parallel workers forcefully...")
            self.evaluator.close(force=True)
            import sys
            sys.exit(130)
        except Exception:
            self.logger.exception(f"Run failed: master seed={self.config['seed']}, results={result_dir}")
            raise
        finally:
            self.evaluator.close()
