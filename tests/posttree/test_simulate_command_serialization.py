"""AliSim subprocess argv and checkpoint/resume command data."""
from __future__ import annotations

import csv
import json
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from phyloai.core.runner import Runner
from phyloai.posttree import simulate_alisim_iqtree as alisim


EXTRA_ARGV = [
    "--fixture-label", "O'Brien with spaces", "--fixture-unicode", "树 Ω",
    "--fixture-empty", "", "--fixture-literal", "$HOME; touch SHOULD_NOT_EXIST",
    "--fixture-backslash", "C:\\data folder\\tree\\",
]


@pytest.fixture
def runtime_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Capture subprocess argv with a Python launcher and run workers in threads."""
    capture = tmp_path / "received argv.jsonl"
    script = tmp_path / "AliSim fixture.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "argv = sys.argv[1:]\n"
        f"with open({str(capture)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(argv, ensure_ascii=False) + '\\n')\n"
        "tree = pathlib.Path(argv[argv.index('-t') + 1])\n"
        "assert tree.is_file() and tree.read_text(encoding='utf-8').strip().endswith(';')\n"
        "if '--fixture-fail' in argv:\n"
        "    print('fixture rejected input', file=sys.stderr)\n"
        "    sys.exit(7)\n"
        "prefix = argv[argv.index('--alisim') + 1]\n"
        "pathlib.Path(prefix + '.fa').write_text('>A\\nACGT\\n>B\\nACGA\\n', encoding='utf-8')\n"
        "print('fixture simulation complete')\n",
        encoding="utf-8",
    )

    class FixtureRunner(Runner):
        def run(self, cmd, tool_name, cwd=None, env=None):
            return super().run([sys.executable, str(script), *cmd], tool_name, cwd, env)

    monkeypatch.setattr(alisim, "Runner", FixtureRunner)
    monkeypatch.setattr(alisim, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.chdir(tmp_path)

    def received():
        if not capture.exists():
            return []
        return [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]

    return received


def _tree(tmp_path: Path) -> Path:
    tree = tmp_path / "O'Brien 树 $; input tree.nwk"
    tree.write_text("(A:0.1,B:0.2);\n", encoding="utf-8")
    return tree


def _single_kwargs(tmp_path: Path) -> dict:
    return dict(
        ref_tree=_tree(tmp_path), model="GTR", seq_type="DNA", length=4,
        msa_prefix="sim O'Brien 树 $;", seed=42, iqtree_path=sys.executable,
        tool_args=shlex.join(EXTRA_ARGV), output_dir=tmp_path / "single output", quiet=True,
    )


def _batch_kwargs(tmp_path: Path) -> dict:
    table = tmp_path / "O'Brien 树 $; params.tsv"
    row = dict.fromkeys(alisim.REQUIRED_COLUMNS, "")
    row.update(
        id="gene", seqtype="DNA", length="4", subs_model="GTR",
        tree_path=str(_tree(tmp_path)),
    )
    with table.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=alisim.REQUIRED_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    return dict(
        model_params=table, strategy="complete", num_simulations=3,
        msa_prefix="sim O'Brien 树 $;", seed=42, threads=1,
        iqtree_path=sys.executable, tool_args=shlex.join(EXTRA_ARGV),
        output_dir=tmp_path / "batch output", quiet=True,
    )


def test_single_success_records_actual_subprocess_argv(tmp_path: Path, runtime_tool) -> None:
    kwargs = _single_kwargs(tmp_path)
    payload = alisim.run_alisim_iqtree(**kwargs)
    assert payload["status"] == "success"
    assert payload["key_results"]["n_msas_generated"] == 1
    cmd = payload["data"]["cmd"]
    assert runtime_tool() == [cmd]
    assert cmd[-len(EXTRA_ARGV):] == EXTRA_ARGV
    cli_argv = shlex.split(payload["command"])
    assert cli_argv[cli_argv.index("--tool-args") + 1] == kwargs["tool_args"]
    assert cli_argv[cli_argv.index("--ref-tree") + 1] == str(kwargs["ref_tree"])
    saved = json.loads((kwargs["output_dir"] / "result.json").read_text(encoding="utf-8"))
    assert saved["data"]["cmd"] == cmd
    assert not (tmp_path / "SHOULD_NOT_EXIST").exists()


def test_single_error_displays_exact_executed_argv(tmp_path: Path, runtime_tool) -> None:
    kwargs = _single_kwargs(tmp_path)
    kwargs["tool_args"] = shlex.join([*EXTRA_ARGV, "--fixture-fail"])
    with pytest.raises(alisim.IQTreeExecutionError) as exc:
        alisim.run_alisim_iqtree(**kwargs)
    [actual] = runtime_tool()
    message = str(exc.value)
    command = message.split("\nCommand: ", 1)[1].split("\n", 1)[0]
    assert shlex.split(command) == actual
    assert "exit code 7" in message
    assert "fixture rejected input" in message
    assert not (tmp_path / "SHOULD_NOT_EXIST").exists()


def test_batch_completion_and_repeated_resume_preserve_exact_argv(tmp_path: Path, runtime_tool) -> None:
    kwargs = _batch_kwargs(tmp_path)
    first = alisim.run_alisim_iqtree(**kwargs)
    assert first["key_results"]["n_simulations_completed"] == 3
    actual = runtime_tool()
    assert len(actual) == 3
    expected = {item["simulation_id"]: item["cmd"] for item in first["data"]["files"]}
    assert list(expected.values()) == actual
    checkpoint_path = kwargs["output_dir"] / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    for task in checkpoint["tasks"]:
        cmd = expected[task["task_id"]]
        assert cmd[-len(EXTRA_ARGV):] == EXTRA_ARGV
        assert task["input"] == shlex.join(cmd)
        assert shlex.split(task["input"]) == cmd
    for _ in range(2):
        resumed = alisim.run_alisim_iqtree(**kwargs, resume=True)
        assert resumed["key_results"]["n_simulations_completed"] == 3
        assert {item["simulation_id"]: item["cmd"] for item in resumed["data"]["files"]} == expected
        assert runtime_tool() == actual
    assert not (tmp_path / "SHOULD_NOT_EXIST").exists()


@pytest.mark.parametrize("retain_result", [False, True])
def test_partial_resume_combines_retained_and_rerun_provenance(
    tmp_path: Path, runtime_tool, retain_result: bool,
) -> None:
    kwargs = _batch_kwargs(tmp_path)
    first = alisim.run_alisim_iqtree(**kwargs)
    original = {item["simulation_id"]: item for item in first["data"]["files"]}
    rerun_id = next(iter(original))
    output_dir = kwargs["output_dir"]
    (output_dir / original[rerun_id]["output_file"]).unlink()
    if not retain_result:
        (output_dir / "result.json").unlink()
    resumed = alisim.run_alisim_iqtree(**kwargs, resume=True)
    assert resumed["key_results"]["n_simulations_completed"] == 3
    assert len(runtime_tool()) == 4
    assert runtime_tool()[-1] == original[rerun_id]["cmd"]
    for item in resumed["data"]["files"]:
        if retain_result or item["simulation_id"] == rerun_id:
            assert item["cmd"] == original[item["simulation_id"]]["cmd"]
        else:
            assert "cmd" not in item
            assert item["command"] == shlex.join(original[item["simulation_id"]]["cmd"])
    repeated = alisim.run_alisim_iqtree(**kwargs, resume=True)

    def provenance(payload):
        return {
            item["simulation_id"]: (item.get("cmd"), item.get("command"))
            for item in payload["data"]["files"]
        }

    assert provenance(repeated) == provenance(resumed)
    assert len(runtime_tool()) == 4


@pytest.mark.parametrize(
    "prior_result", ["missing", "legacy-string", "malformed", "invalid-shape", "invalid-argv"],
)
@pytest.mark.parametrize("legacy_text", [False, True])
def test_resume_without_retained_argv_preserves_only_command_text(
    tmp_path: Path, runtime_tool, prior_result: str, legacy_text: bool,
) -> None:
    kwargs = _batch_kwargs(tmp_path)
    first = alisim.run_alisim_iqtree(**kwargs)
    actual = runtime_tool()
    output_dir = kwargs["output_dir"]
    checkpoint_path = output_dir / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if legacy_text:
        for task in checkpoint["tasks"]:
            task["input"] = " ".join(
                next(
                    item["cmd"]
                    for item in first["data"]["files"]
                    if item["simulation_id"] == task["task_id"]
                )
            )
        checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    texts = {task["task_id"]: task["input"] for task in checkpoint["tasks"]}
    result_path = output_dir / "result.json"
    if prior_result == "missing":
        result_path.unlink()
    elif prior_result == "malformed":
        result_path.write_text("{", encoding="utf-8")
    elif prior_result == "invalid-shape":
        result_path.write_text(json.dumps({"data": {"files": {"cmd": []}}}), encoding="utf-8")
    else:
        for item in first["data"]["files"]:
            item["cmd"] = texts[item["simulation_id"]] if prior_result == "legacy-string" else [None]
        result_path.write_text(json.dumps(first), encoding="utf-8")
    for _ in range(2):
        resumed = alisim.run_alisim_iqtree(**kwargs, resume=True)
        assert resumed["key_results"]["n_simulations_completed"] == 3
        for item in resumed["data"]["files"]:
            assert "cmd" not in item
            assert item["command"] == texts[item["simulation_id"]]
        assert runtime_tool() == actual
    saved_checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert {task["task_id"]: task["input"] for task in saved_checkpoint["tasks"]} == texts


def test_single_dry_run_preserves_empty_tool_args(tmp_path: Path) -> None:
    kwargs = _single_kwargs(tmp_path)
    kwargs["tool_args"] = ""
    kwargs["dry_run"] = True
    payload = alisim.run_alisim_iqtree(**kwargs)
    cli_argv = shlex.split(payload["command"])
    assert cli_argv[cli_argv.index("--tool-args") + 1] == ""
