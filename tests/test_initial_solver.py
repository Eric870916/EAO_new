import json
from unittest.mock import patch

from click.testing import CliRunner
import pytest
import yaml

from src.main import main
from src.benchmark import compare_benchmark
from src.solver_template.external import external_descriptor
from src.validation.team_benchmark import load_solver_team, run_team_benchmark


@pytest.mark.parametrize(("settings", "options", "mode", "seed"), [
    ({}, [], "random_native", None),
    ({}, ["--initial-solver", "random_native"], "random_native", None),
    ({"initial_solver": "lshade", "seed": 17}, [], "lshade", 17),
    ({"initial_solver": "lshade", "seed": 17},
     ["--initial-solver", "random_native", "--seed", "0"], "random_native", 0),
    ({"seed": 9}, ["--initial-solver", "lshade", "--seed", "4294967295"], "lshade", 2**32 - 1),
])
def test_cli_precedence(tmp_path, settings, options, mode, seed):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    with patch("src.main.Runner") as runner, patch("src.utils.logger.setup_logger"):
        runner.create_result_dir.return_value = tmp_path
        result = CliRunner().invoke(main, ["--config", str(path), "--rounds", "2", *options])
        assert result.exit_code == 0, result.exception
        config = runner.call_args.args[0]
        assert config["initial_solver"] == mode and config["rounds"] == 2
        if seed is None:
            assert 0 <= config["seed"] <= 1000000
        else:
            assert config["seed"] == seed


@pytest.mark.parametrize(("settings", "options", "message"), [
    ({"mode": "multi"}, ["--initial-solver", "lshade"], "single-objective"),
    ({"seed": -1}, [], "seed"), ({"seed": True}, [], "seed"),
    ({}, ["--seed", "4294967296"], "seed"), ({"initial_solver": "typo"}, [], "initial_solver"),
])
def test_invalid_config(tmp_path, settings, options, message):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    result = CliRunner().invoke(main, ["--config", str(path), *options])
    assert result.exit_code == 2 and message in result.output


def test_summary_with_external_opponent_requires_mixed_team(tmp_path):
    row = {"round": 1, "best_solver_gene": [1] * 11,
           "pg_opponent": {"round": 0, "external": external_descriptor("lshade")}}
    (tmp_path / "rounds_summary.json").write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="External S0"):
        load_solver_team(tmp_path)


def test_mixed_team_is_required_and_checked_on_resume(tmp_path):
    source = tmp_path / "rounds_summary.json"
    gene = [1] * 11
    source.write_text(json.dumps([{"round": 1, "best_solver_gene": gene}]))
    assert load_solver_team(source) == [{"round": 1, "solver_id": 1, "gene": gene}]
    (tmp_path / "config_dump.yaml").write_text("initial_solver: lshade\n")
    with pytest.raises(ValueError, match="S0"):
        load_solver_team(source)
    team_file = tmp_path / "solver_team.json"
    members = [{"solver_id": 1, "round": 0, "external": external_descriptor("lshade")},
               {"solver_id": 2, "round": 1, "gene": gene}]
    team = {"initial_solver": "lshade", "schema_version": 1, "members": members}
    team_file.write_text(json.dumps(team))
    assert load_solver_team(tmp_path) == members
    out = tmp_path / "benchmark"
    options = dict(function_ids=[1], runs=1, workers=1, max_evaluations=1000)
    with patch("src.validation.team_benchmark._run_benchmark_task", side_effect=RuntimeError("stop")):
        with pytest.raises(RuntimeError, match="stop"):
            run_team_benchmark(source, out, **options)
    team["members"][0]["external"]["callable"] = "pyade.ilshade.apply"
    team_file.write_text(json.dumps(team))
    with pytest.raises(ValueError, match="inconsistent"):
        run_team_benchmark(source, out, resume=True, **options)
    team_file.unlink()
    (tmp_path / "config_dump.yaml").write_text("initial_solver: random_native\n")
    with pytest.raises(ValueError, match="Cannot resume"):
        run_team_benchmark(source, out, resume=True, **options)


@pytest.mark.parametrize("external", [False, True])
def test_comparison_prefix_uses_source_round(tmp_path, external):
    first = 0 if external else 1
    team = [{"solver_id": 1, "round": first}, {"solver_id": 2, "round": first + 1}]
    manifest = dict(schema_version=1, suite="CEC2014", objective_scale="cec_error_f_minus_100F",
                    function_ids=[1], runs=1, seed=42, max_evaluations=1200, dimension=10, team=team)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rows = [dict(solver_id=i, function_id=1, run_id=1, objective=float(i)) for i in (1, 2)]
    (tmp_path / "records.json").write_text(json.dumps(rows))
    out = compare_benchmark(tmp_path)
    report = json.loads((out / "comparison.json").read_text())
    assert report["teams"][0]["selected_solver_ids"] == [1]
    assert report["member_rounds"][0] == first
    assert f"[S{first}]" in (out / "comparison_table.csv").read_text(encoding="utf-8")
