import json
import sys

from benchmark import reporter
from benchmark.config import resolve_results_path
from benchmark.reporter import load_all_results


def test_load_all_results_skips_checkpoint_and_ablation_summary_files(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"model_id": "test-model"}))
    (tmp_path / "checkpoint_test-model.json").write_text(json.dumps({"model_id": "partial"}))
    (tmp_path / "ablation_summary_20261201_120000.json").write_text(
        json.dumps({"models": ["test-model"], "results": []})
    )

    results = load_all_results(tmp_path)

    assert [path.name for path, _ in results] == ["result.json"]


def _assert_aligned(table):
    positions = [[index for index, char in enumerate(line) if char == "|"] for line in table]
    assert all(row == positions[0] for row in positions)


def test_cli_formats_terminal_and_markdown_output(tmp_path, monkeypatch, capsys):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "result.json").write_text(json.dumps({
        "model_id": "model",
        "total_tasks": 1,
        "passed_tasks": 1,
        "pass_rate": 1.0,
        "run_settings": {
            "dataset": "qiskit_quantumkatas",
            "dataset_sha256": "e4f2abcd",
            "variant": "temp0.2_instr-AGENTS-3e6fe314",
        },
        "results": [{
            "category": "BasicGates",
            "evaluation": {"passed": True},
            "generation": {},
        }],
    }))
    monkeypatch.setattr(sys, "argv", ["qk-compare", "--results-dir", str(results_dir)])
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    reporter.main()
    terminal_output = capsys.readouterr().out
    category_lines = terminal_output.split("## Results by Category\n\n")[1].splitlines()
    _assert_aligned(category_lines)
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in category_lines]
    assert cells[0] == ["Category", "model"]
    assert cells[1] == ["", "(katas-e4f2)"]
    assert cells[2] == ["", "[t-0.2_i-AGENTS-3e6f]"]
    assert cells[4] == ["BasicGates", "100% (1/1)"]
    assert "<br>" not in terminal_output

    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    reporter.main()
    assert "model<br>(katas-e4f2)<br>[t-0.2_i-AGENTS-3e6f]" in capsys.readouterr().out

    output = tmp_path / "report.md"
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys, "argv", [
        "qk-compare", "--results-dir", str(results_dir), "--output", str(output),
    ])
    reporter.main()
    assert "model<br>(katas-e4f2)<br>[t-0.2_i-AGENTS-3e6f]" in output.read_text()


def test_results_paths_are_relative_to_the_results_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("benchmark.config.RESULTS_DIR", tmp_path)
    run = tmp_path / "smoke"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"model_id": "model", "results": []}))

    assert resolve_results_path("smoke") == run
    assert resolve_results_path(str(run)) == run

    monkeypatch.setattr(
        sys, "argv", ["qk-compare", "--results-dir", "smoke", "--output", "report.md"]
    )
    reporter.main()
    assert (run / "report.md").is_file()
    assert not (tmp_path / "report.md").exists()
