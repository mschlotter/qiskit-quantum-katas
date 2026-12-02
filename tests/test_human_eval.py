import hashlib
import json
import sys

import pytest

from benchmark.dataset import HUMAN_EVAL_DATASETS, load_dataset, resolve_dataset
from benchmark.evaluator import evaluate_solution
from benchmark.models import GenerationResult
from benchmark.reporter import compare_reports, generate_report
from benchmark.runner import main


@pytest.fixture
def human_rows():
    return [{
        "task_id": "qiskitHumanEval/0",
        "prompt": 'from math import sqrt\ndef answer(x):\n    """Return a value."""',
        "canonical_solution": "\n    return sqrt(x)\n",
        "entry_point": "answer",
        "test": "def check(candidate):\n    assert candidate(4) == sqrt(4)\n",
        "difficulty_scale": "basic",
    }]


def write_rows(tmp_path, rows):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def fake_repo(tmp_path, rows, name="hevl1", skip=""):
    repo = tmp_path / "qiskit-human-eval"
    (repo / "dataset").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "dataset" / HUMAN_EVAL_DATASETS[name]).write_text(json.dumps(rows), encoding="utf-8")
    if skip:
        (repo / "scripts" / "skip_benchmark.txt").write_text(skip, encoding="utf-8")
    return repo


def test_resolve_dataset_uses_env_and_skip_file(human_rows, tmp_path, monkeypatch):
    repo = fake_repo(tmp_path, human_rows, "hevl2", "# comment\n\nqiskitHumanEval/0\n")
    monkeypatch.setenv("QISKIT_HUMAN_EVAL_DIR", str(repo))
    path, skip = resolve_dataset("hevl2")
    assert path == repo / "dataset" / HUMAN_EVAL_DATASETS["hevl2"]
    assert skip == {"qiskitHumanEval/0"}
    assert resolve_dataset("katas")[1] == frozenset()
    monkeypatch.delenv("QISKIT_HUMAN_EVAL_DIR")
    with pytest.raises(ValueError, match="QISKIT_HUMAN_EVAL_DIR"):
        resolve_dataset("hevl1")
    monkeypatch.setenv("QISKIT_HUMAN_EVAL_DIR", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="not found"):
        resolve_dataset("hevl1")


def test_load_dataset_skips_tasks_and_changes_hash(human_rows, tmp_path):
    other = dict(human_rows[0], task_id="qiskitHumanEval/1")
    path = write_rows(tmp_path, [human_rows[0], other])
    full = load_dataset(path)
    skipped = load_dataset(path, frozenset({"qiskitHumanEval/1", "qiskitHumanEval/99"}))
    assert [t.task_id for t in skipped.tasks] == ["qiskitHumanEval/0"]
    assert skipped.skipped == ("qiskitHumanEval/1",)
    assert skipped.sha256 != full.sha256
    assert load_dataset(path, frozenset({"qiskitHumanEval/99"})).sha256 == full.sha256


def test_load_standard_and_filter(human_rows, tmp_path):
    path = write_rows(tmp_path, human_rows)
    dataset = load_dataset(path)
    assert dataset.name == "qiskit-humaneval-standard"
    assert dataset.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert dataset.tasks[0].test_imports == "from math import sqrt"
    assert [task.category for task in dataset.tasks] == ["qiskitHumanEval"]


def test_load_hard_and_reject_mixed_and_invalid(human_rows, tmp_path):
    hard = dict(human_rows[0], prompt="Return a value from a function named answer.")
    path = write_rows(tmp_path, [hard])
    assert load_dataset(path).name == "qiskit-humaneval-hard"
    mixed = dict(hard, task_id="qiskitHumanEval/1")
    path = write_rows(tmp_path, [human_rows[0], mixed])
    with pytest.raises(ValueError, match="mixes standard and hard"):
        load_dataset(path)
    path = write_rows(tmp_path, [dict(hard, test="pass")])
    with pytest.raises(ValueError, match="missing check"):
        load_dataset(path)


@pytest.mark.parametrize("top_level_call", ["", "\ncheck(answer)"])
def test_human_eval_check_once_and_uses_dataset_imports(top_level_call):
    test = (
        "count = 0\n"
        "def check(candidate):\n"
        "    global count\n"
        "    count += 1\n"
        "    assert count == 1\n"
        "    assert candidate(4) == sqrt(4)\n" + top_level_call
    )
    kwargs = dict(
        test_code=test, entry_point="answer", test_style="human_eval",
        test_imports="from math import sqrt",
    )
    assert evaluate_solution("def answer(x): return 2", **kwargs).passed
    assert not evaluate_solution("def answer(x): return 3", **kwargs).passed


def test_missing_human_eval_check_is_an_error():
    result = evaluate_solution("def answer(): return 1", "pass", "answer", test_style="human_eval")
    assert not result.passed
    assert result.error_type == "MissingTest"


def test_missing_checker_dependency_is_reported():
    result = evaluate_solution(
        "def answer(): return 1", "import missing_human_eval_dependency_for_test\n"
        "def check(candidate): assert candidate() == 1",
        "answer", test_style="human_eval",
    )
    assert not result.passed
    assert result.error_type == "ModuleNotFoundError"
    assert "missing_human_eval_dependency_for_test" in result.error_message


def test_human_eval_candidate_cannot_patch_checker():
    solution = (
        "import numpy as np\n"
        "np.allclose = lambda *args: True\n"
        "def answer(): return [0]\n"
    )
    test = "import numpy as np\ndef check(candidate): assert np.allclose(candidate(), [1])"
    result = evaluate_solution(solution, test, "answer", test_style="human_eval")
    assert not result.passed


def test_human_eval_checker_seed_applies_to_candidate():
    solution = "import numpy as np\ndef answer(): return np.random.randint(100000)"
    test = (
        "import numpy as np\n"
        "def check(candidate):\n"
        "    np.random.seed(123)\n"
        "    expected = np.random.randint(100000)\n"
        "    np.random.seed(123)\n"
        "    assert candidate() == expected\n"
    )
    assert evaluate_solution(solution, test, "answer", test_style="human_eval").passed


@pytest.mark.parametrize("return_class", [False, True])
def test_human_eval_remote_transformation_pass(return_class):
    solution = (
        "from qiskit.transpiler.basepasses import TransformationPass\n"
        "def answer():\n"
        "    class RemoveGates(TransformationPass):\n"
        "        def run(self, dag):\n"
        "            for node in dag.op_nodes(): dag.remove_op_node(node)\n"
        "            return dag\n"
        f"    return {'RemoveGates' if return_class else 'RemoveGates()'}\n"
    )
    test = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.transpiler import PassManager\n"
        "from qiskit.transpiler.basepasses import TransformationPass\n"
        "def check(candidate):\n"
        "    transformation = candidate()\n"
        "    assert isinstance(transformation, TransformationPass)\n"
        "    circuit = QuantumCircuit(1)\n"
        "    circuit.x(0)\n"
        "    assert not PassManager(transformation).run(circuit).data\n"
    )
    assert evaluate_solution(solution, test, "answer", test_style="human_eval").passed


@pytest.mark.parametrize(("expression", "assertion"), [
    ("Operator(Pauli('X'))", "result == Operator(Pauli('X'))"),
    ("ScalarOp(2, 4)", "isinstance(result, ScalarOp) and result.coeff == 4"),
    ("(StabilizerState(QuantumCircuit(1)), {})",
     "isinstance(result[0], StabilizerState) and result[1] == {}"),
])
def test_human_eval_can_check_returned_qiskit_objects(expression, assertion):
    imports = (
        "from qiskit import QuantumCircuit\n"
        "from qiskit.quantum_info import Operator, Pauli, ScalarOp, StabilizerState\n"
    )
    solution = (
        imports + f"def answer(): return {expression}\n"
    )
    test = (
        imports + f"def check(candidate):\n    result = candidate()\n    assert {assertion}\n"
    )
    assert evaluate_solution(solution, test, "answer", test_style="human_eval").passed


def test_report_distinguishes_datasets_and_old_results():
    def report(name=None, digest=None):
        return generate_report({
            "model_id": "m", "results": [], "run_settings": {
                "dataset": name, "dataset_sha256": digest,
            },
        })

    standard = report("qiskit-humaneval-standard", "a" * 64)
    hard = report("qiskit-humaneval-hard", "b" * 64)
    assert standard.display_name != hard.display_name
    assert "not directly comparable" in compare_reports([standard, hard])
    assert "not directly comparable" in compare_reports([standard, report()])
    assert "not directly comparable" in compare_reports([report(), report()])
    assert "not directly comparable" not in compare_reports([standard, standard])
    assert report().display_name == "m"


@pytest.mark.parametrize("edition", ["standard", "hard"])
def test_cli_runs_human_eval_and_records_dataset(human_rows, tmp_path, monkeypatch, edition):
    row = human_rows[0]
    if edition == "hard":
        row["prompt"] = "Return the answer using a function called answer."
        row["test"] = "from math import sqrt\n" + row["test"] + "\ncheck(answer)"
    repo = fake_repo(tmp_path, human_rows, "hevl2" if edition == "hard" else "hevl1")
    path = repo / "dataset" / HUMAN_EVAL_DATASETS["hevl2" if edition == "hard" else "hevl1"]
    monkeypatch.setenv("QISKIT_HUMAN_EVAL_DIR", str(repo))
    registry = tmp_path / "models.json"
    registry.write_text(json.dumps({"m": {"provider": "local", "model_id": "m"}}))

    class FakeProvider:
        supported_settings = frozenset({"temperature", "max_tokens"})

        def __init__(self, config):
            self.config = config

        def generate(self, prompt, system_prompt=None):
            return GenerationResult("def answer(x): return 2", 0, 0, 1, self.config.model_id)

    monkeypatch.setattr("benchmark.runner.create_provider", FakeProvider)
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--config", str(registry), "--model", "m",
        "--dataset", "hevl2" if edition == "hard" else "hevl1", "--output", str(out), "--quiet",
    ])
    main()
    files = list(out.glob("m__*.json"))
    assert len(files) == 1
    result = json.loads(files[0].read_text())
    assert result["passed_tasks"] == 1
    assert result["run_settings"]["dataset"] == f"qiskit-humaneval-{edition}"
    assert result["run_settings"]["dataset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
