import json
import sys

from benchmark import reporter
from benchmark.reporter import compare_reports, generate_report, load_all_results


def test_load_all_results_skips_checkpoint_and_ablation_summary_files(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"model_id": "test-model"}))
    (tmp_path / "checkpoint_test-model.json").write_text(json.dumps({"model_id": "partial"}))
    (tmp_path / "ablation_summary_20261201_120000.json").write_text(
        json.dumps({"models": ["test-model"], "results": []})
    )

    results = load_all_results(tmp_path)

    assert [path.name for path, _ in results] == ["result.json"]


def _report(model, dataset, digest, variant=None, include_stats=True, concurrency=None):
    return generate_report({
        "model_id": model,
        "total_tasks": 1,
        "passed_tasks": 1,
        "pass_rate": 1.0,
        "run_settings": {
            "dataset": dataset, "dataset_sha256": digest, "variant": variant,
            "concurrency": concurrency,
        },
        "results": [{
            "category": "BasicGates",
            "evaluation": {"passed": True},
            "generation": {"latency_ms": 12},
        }],
    }, include_stats=include_stats)


def _assert_aligned(table):
    positions = [[index for index, char in enumerate(line) if char == "|"] for line in table]
    assert all(row == positions[0] for row in positions)


def test_comparison_tables_align_and_shorten_dataset_labels():
    reports = [
        _report(
            "model", "qiskit_quantumkatas", "e4f2abcd",
            "temp0.2_instr-AGENTS-3e6fe314", concurrency=8,
        ),
        _report("another-model", "qiskit-humaneval-standard", "1234abcd", include_stats=False),
        _report("third", "qiskit-humaneval-hard", "9876abcd"),
    ]

    text = compare_reports(reports, include_categories=True)
    overall = text.split("## Overall Results\n\n")[1].split("\n\n")[0].splitlines()
    model_cells = [line.split("|")[1].strip() for line in overall[2:]]
    assert model_cells == ["model", "another-model", "third"]
    header_cells = [cell.strip() for cell in overall[0].strip("|").split("|")]
    assert header_cells[-2:] == ["Dataset", "Flags"]
    assert "(hevl1-1234)" in text
    assert "(hevl2-9876)" in text
    assert "not directly comparable" in text

    categories = text.split("## Results by Category\n\n")[1].splitlines()
    _assert_aligned(overall)
    _assert_aligned(categories)
    first_cells = [cell.strip() for cell in overall[2].strip("|").split("|")]
    assert first_cells[6] == "12ms (8x)"
    assert first_cells[7:] == ["(katas-e4f2)", "[t-0.2_i-AGENTS-3e6f]"]
    cells = [cell.strip() for cell in overall[3].strip("|").split("|")]
    assert cells[2] == "-" and cells[3:6] == ["1", "0", "0"]
    assert cells[6:] == ["12ms", "(hevl1-1234)", ""]
    category_cells = [
        [cell.strip() for cell in line.strip("|").split("|")] for line in categories
    ]
    assert category_cells[0] == [
        "Category<br><br>",
        "another-model<br>(hevl1-1234)<br>-",
        "model<br>(katas-e4f2)<br>[t-0.2_i-AGENTS-3e6f]",
        "third<br>(hevl2-9876)<br>-",
    ]
    assert all(set(cell) == {"-"} for cell in category_cells[1])
    assert category_cells[2] == ["BasicGates", "100% (1/1)", "100% (1/1)", "100% (1/1)"]

    without_ci = compare_reports(reports, include_ci=False)
    overall = without_ci.split("## Overall Results\n\n")[1].splitlines()
    _assert_aligned(overall)
    assert "95% CI" not in overall[0]
    cells = [cell.strip() for cell in overall[2].strip("|").split("|")]
    assert cells[-2:] == ["(katas-e4f2)", "[t-0.2_i-AGENTS-3e6f]"]


def test_comparison_preserves_long_model_and_custom_dataset_names():
    first = "a-model-name-longer-than-twenty-first"
    second = "a-model-name-longer-than-twenty-second"
    text = compare_reports([
        _report(first, "custom-dataset", "abcd1234"),
        _report(second, None, None),
    ])

    assert "a-model-name-long..." in text
    assert "a-model-name-longe~2" in text
    assert "(custom-dataset-abcd)" in text
    overall = text.split("## Overall Results\n\n")[1].split("\n\n")[0].splitlines()
    cells = [cell.strip() for cell in overall[3].strip("|").split("|")]
    assert cells[-2:] == ["", ""]
    assert f"`a-model-name-long...`: `{first}`" in text
    assert f"`a-model-name-longe~2`: `{second}`" in text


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
