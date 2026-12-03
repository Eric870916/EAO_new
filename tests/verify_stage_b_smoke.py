"""Read back a two-round Stage B smoke and replay its first external task."""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import yaml

from src.benchmark import load_completed_results
from src.evaluators.evaluator import _evaluation_worker_task
from src.models.problem_chromosome import ProblemChromosome
from src.solver_template.external import ExternalSolver
from src.validation.team_benchmark import load_solver_team


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root, mode):
    config = yaml.safe_load((root / "config_dump.yaml").read_text(encoding="utf-8"))
    assert config["initial_solver"] == mode and config["seed"] == 4862
    assert config["n_workers"] == 2 and config["use_parallel"]
    rounds = read(root / "rounds_summary.json")
    assert len(rounds) == 2
    assert rounds[1]["pg_opponent"] == {"round": 1, "gene": rounds[0]["best_solver_gene"]}
    team = load_solver_team(root)
    mixed = mode == "lshade"
    assert [m["round"] for m in team] == ([0, 1, 2] if mixed else [1, 2])
    assert [m["gene"] for m in team if "gene" in m] == [r["best_solver_gene"] for r in rounds]
    assert [m["solver_id"] for m in team] == list(range(1, len(team) + 1))
    rows = [json.loads(line) for line in (root / "solver_repeats.jsonl").read_text().splitlines()]
    counts = Counter((r["round"], r["phase"], r["solver"]) for r in rows)
    expected = {(1, "PG", "lshade" if mixed else "native"): 16, (1, "SG", "native"): 16,
                (2, "PG", "native"): 16, (2, "SG", "native"): 16}
    assert counts == expected
    assert all(r["actual_fe"] >= r["nominal_fe"] == 1200 for r in rows)
    winner_ids = set()
    for phase, kind in (("PG", "problem"), ("SG", "solver")):
        for round_id in (1, 2):
            groups = defaultdict(list)
            for row in rows:
                if row["round"] == round_id and row["phase"] == phase:
                    key = row["problem_id"] if phase == "PG" else row["solver_chromosome_id"]
                    groups[key].append(row)
            assert len(groups) == 8
            scores = {}
            for key, pair in groups.items():
                assert [r["repeat"] for r in pair] == [1, 2]
                score = mean(r["best"] for r in pair)
                if phase == "PG":
                    maximum = max(r["observed_max"] for r in pair)
                    score = score / maximum if maximum > 0 else 0.0
                scores[key] = score
            winner = rounds[round_id - 1]
            selected = (max if phase == "PG" else min)(scores.values())
            assert math.isclose(selected, winner[f"best_{kind}_fitness"], rel_tol=1e-12)
            history = read(root / f"round_{round_id}_{kind}_generation_history.json")
            assert [g["generation"] for g in history] == [0, 1]
            for generation in history:
                assert len(generation["individuals"]) == 4
                for member in generation["individuals"]:
                    key = member["id"]
                    assert member["metrics"]["raw_fitness"] == [r["best"] for r in groups[key]]
                    assert math.isclose(scores[key], member["fitness"], rel_tol=1e-12)
                    if phase == "SG" and round_id == 1 and member["gene"] == winner["best_solver_gene"]:
                        winner_ids.add(key)
    pg2_ids = {r["solver_chromosome_id"] for r in rows if r["phase"] == "PG" and r["round"] == 2}
    assert len(pg2_ids) == 1 and pg2_ids <= winner_ids
    external = [r for r in rows if r["solver"] == "lshade"]
    replay = None
    if mixed:
        assert len({r["seed"] for r in external}) == len(external)
        task = external[0]
        problem = ProblemChromosome({})
        problem.gene = task["problem_gene"]
        triple, fe = _evaluation_worker_task(ExternalSolver("lshade"), problem, 1,
                                             budget=task["nominal_fe"], external_seed=task["seed"],
                                             record_fe=True)
        assert (triple[0], triple[1], fe) == (task["best"], task["observed_max"], task["actual_fe"])
        pair = external[:2]
        replay = dict(candidate=task["candidate"], seeds=[r["seed"] for r in pair],
                      best=[r["best"] for r in pair], maximum=[r["observed_max"] for r in pair],
                      actual_fe=[r["actual_fe"] for r in pair],
                      fitness=mean(r["best"] for r in pair) / max(r["observed_max"] for r in pair),
                      first_task_replayed=True)
    bench = root / "benchmark" / "cec2014_10D"
    manifest, values = load_completed_results(bench)
    records = read(bench / "records.json")
    assert manifest["team"] == team and values.shape == (len(team), 1, 1)
    assert read(bench / "summary.json")["complete"] and len(records) == len(team)
    for member, record, value in zip(team, records, values[:, 0, 0]):
        assert (member["solver_id"], member["round"]) == (record["solver_id"], record["round"])
        assert record["function_id"] == record["run_id"] == 1
        assert record["objective"] == value and math.isfinite(value) and record["evaluations"] >= 1200
    return dict(mode=mode, root=str(root), program=config["program_version"], team=team,
                counts={str(key): v for key, v in counts.items()}, pg2_solver_id=pg2_ids.pop(),
                replay=replay, benchmark_records=records)


if __name__ == "__main__":
    print(json.dumps([verify(Path(path), mode) for path, mode in
                      zip(sys.argv[1:], ("lshade", "random_native"), strict=True)], indent=2))
