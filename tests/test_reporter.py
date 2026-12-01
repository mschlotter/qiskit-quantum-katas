import json

from benchmark.reporter import load_all_results


def test_load_all_results_skips_checkpoint_and_ablation_summary_files(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"model_id": "test-model"}))
    (tmp_path / "checkpoint_test-model.json").write_text(json.dumps({"model_id": "partial"}))
    (tmp_path / "ablation_summary_20261201_120000.json").write_text(
        json.dumps({"models": ["test-model"], "results": []})
    )

    results = load_all_results(tmp_path)

    assert [path.name for path, _ in results] == ["result.json"]
