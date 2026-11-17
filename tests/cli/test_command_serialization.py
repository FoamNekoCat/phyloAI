"""Command argument preservation through CLI output and result records."""
from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from phyloai.cli.main import cli
from phyloai.posttree.dating_hessian import HESSIAN_OUTPUT_FILES, run_hessian


NAME = "sample O'Brien 空 白"
TOKENS = ["two words", "O'Brien", 'double"quote', "tab\tvalue", "", "进化树", "$HOME;`id`&*?", r"C:\data\gene file.fa"]


def _alignment(tmp_path: Path) -> Path:
    matrix = tmp_path / f"{NAME}.fa"
    matrix.write_text(">a\nMKTLLL\n>b\nMKTVLL\n>c\nMKTILL\n", encoding="utf-8")
    return matrix


def _tree(tmp_path: Path, label: str = "tree") -> Path:
    tree = tmp_path / f"{label} {NAME}.nwk"
    tree.write_text("((a,b),c);\n", encoding="utf-8")
    return tree


def _invoke(args: list[str]):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    return result


def _commands(output: str, executable: str) -> list[list[str]]:
    """Parse command lines from dry-run output."""
    commands = []
    for line in output.splitlines():
        if line.startswith("Would run: "):
            line = line.removeprefix("Would run: ")
        if line.startswith(executable + " "):
            commands.append(shlex.split(line))
    assert commands, output
    return commands


@pytest.mark.parametrize("backend,executable", [("fasttree", "FastTree"), ("iqtree", "iqtree3")])
@pytest.mark.parametrize("batch", [False, True])
def test_ml_dry_run_preserves_input_and_raw_tokens(tmp_path: Path, backend: str, executable: str, batch: bool):
    matrix = _alignment(tmp_path)
    args = ["tree", "ml", backend]
    args += ["--msa-dir", str(tmp_path)] if batch else ["--matrix", str(matrix)]
    args += ["--output-dir", str(tmp_path / f"out {NAME}"), "--seq-type", "AA", "--dry-run",
             "--tool-args", shlex.join(["--serialization-probe", *TOKENS])]
    result = _invoke(args)
    commands = _commands(result.output, executable)
    assert len(commands) == 1
    cmd = commands[0]
    assert str(matrix.resolve()) in cmd
    start = cmd.index("--serialization-probe")
    assert cmd[start + 1:start + 1 + len(TOKENS)] == TOKENS


def test_msc_dry_run_preserves_input_output_and_raw_tokens(tmp_path: Path):
    tree = _tree(tmp_path)
    out = tmp_path / f"out {NAME}"
    result = _invoke(["tree", "msc", "--tree", str(tree), "-o", str(out), "--dry-run",
                      "--tool-args", shlex.join(["--serialization-probe", *TOKENS])])
    cmd, = _commands(result.output, "wastral")
    assert cmd[cmd.index("-i") + 1] == str(tree.resolve())
    assert cmd[cmd.index("-o") + 1] == str(out / "wastral.tre")
    assert cmd[-len(TOKENS):] == TOKENS


@pytest.mark.parametrize("mode,executable", [("gcf", "iqtree3"), ("scfl", "iqtree3"), ("qcf", "wastral")])
def test_cf_dry_run_preserves_paths_and_prefix(tmp_path: Path, mode: str, executable: str):
    ref = _tree(tmp_path, "reference")
    trees = _tree(tmp_path, "genes")
    out = tmp_path / f"out {NAME}"
    args = ["tree", "cf", "--cf", mode, "--ref-tree", str(ref), "--prefix", NAME,
            "-o", str(out), "--dry-run"]
    if mode == "scfl":
        args += ["--matrix", str(_alignment(tmp_path)), "--model-expr", "LG+F+G4"]
    else:
        args += ["--tree", str(trees)]
    result = _invoke(args)
    cmd, = _commands(result.output, executable)
    assert str(ref.resolve()) in cmd
    if mode != "scfl":
        assert str(trees.resolve()) in cmd
    if mode != "qcf":
        assert cmd[cmd.index("--prefix") + 1] == NAME


def test_pb_dry_run_preserves_matrix_and_each_chain_name(tmp_path: Path):
    matrix = _alignment(tmp_path)
    result = _invoke(["tree", "bi", "pb", "--matrix", str(matrix), "--chain-prefix", NAME,
                      "--chains", "2", "-o", str(tmp_path / "out"), "--dry-run"])
    commands = _commands(result.output, "mpirun")
    assert len(commands) == 2
    for index, cmd in enumerate(commands, 1):
        assert cmd[cmd.index("-d") + 1] == str(matrix.resolve())
        assert cmd[-1] == f"{NAME}{index}"


@pytest.mark.parametrize("subcommand,suffix", [("bpcomp", ".chain"), ("tracecomp", ".trace")])
def test_bi_comparison_dry_run_preserves_chain_paths(tmp_path: Path, subcommand: str, suffix: str):
    chain_dir = tmp_path / f"chains {NAME}"
    chain_dir.mkdir()
    names = [f"{NAME}1", f"{NAME}2"]
    for name in names:
        (chain_dir / f"{name}{suffix}").write_text("")
    out = tmp_path / f"out {NAME}"
    result = _invoke(["tree", "bi", subcommand, "--chain-dir", str(chain_dir), "-o", str(out), "--dry-run"])
    cmd, = _commands(result.output, subcommand)
    expected_suffix = suffix if subcommand == "tracecomp" else ""
    assert cmd[-2:] == [os.path.relpath(chain_dir / f"{name}{expected_suffix}", out) for name in names]


def test_readpb_dry_run_preserves_chain_name_for_each_mode(tmp_path: Path):
    chain = tmp_path / NAME
    Path(str(chain) + ".chain").write_text("runtime fixture")
    result = _invoke(["tree", "bi", "readpb", "--chain", str(chain), "--mode", "rr,ss",
                      "-o", str(tmp_path / "out"), "--dry-run"])
    commands = _commands(result.output, "mpirun")
    assert len(commands) == 2
    assert all(cmd[-1] == NAME for cmd in commands)


def test_align_dry_run_preserves_gene_path(tmp_path: Path):
    matrix = _alignment(tmp_path)
    result = _invoke(["pretree", "align", "--seq-dir", str(tmp_path), "--method", "linsi",
                      "--seq-type", "AA", "-o", str(tmp_path / "out"), "--dry-run"])
    cmd, = _commands(result.output, "mafft")
    assert cmd == ["mafft", "--maxiterate", "1000", "--localpair", "--thread", "1", str(matrix.resolve())]


@pytest.mark.parametrize("analysis", ["topology", "hessian"])
def test_posttree_dry_run_preserves_matrix_tree_and_raw_tokens(tmp_path: Path, analysis: str):
    matrix = _alignment(tmp_path)
    tree = _tree(tmp_path)
    tree.write_text("(a,(b,c))'<4.2';\n")
    args = ["posttree"]
    if analysis == "hessian":
        args += ["dating", "hessian", "--rooted-tree", str(tree)]
    else:
        args += ["topology", "--candidate-trees", str(tree)]
    args += ["--matrix", str(matrix), "--model-expr", "LG+F+G4", "-o", str(tmp_path / "out"),
             "--tool-args", shlex.join(["--serialization-probe", *TOKENS]), "--dry-run"]
    result = _invoke(args)
    cmd, = _commands(result.output, "iqtree3")
    assert cmd[cmd.index("-s") + 1] == str(matrix.resolve())
    assert str(tree.resolve()) in cmd
    assert cmd[-len(TOKENS):] == TOKENS


@pytest.mark.parametrize("subcommand", ["pb", "bpcomp", "tracecomp", "readpb"])
def test_bi_validation_errors_record_reparseable_cli_command(tmp_path: Path, subcommand: str):
    out = tmp_path / f"out {NAME}"
    if subcommand == "readpb":
        chain = tmp_path / f"chain {NAME}"
        Path(str(chain) + ".chain").write_text("runtime fixture")
        result = CliRunner().invoke(cli, [
            "tree", "bi", "readpb", "--chain", str(chain), "--mode", "rr",
            "--pb-path", str(tmp_path / "missing tool directory"), "-o", str(out),
        ])
        expected_exit = 3
        expected_values = [("--chain", str(chain)), ("--mode", "rr"),
                           ("--pb-path", str(tmp_path / "missing tool directory"))]
    else:
        missing = tmp_path / f"missing {NAME}"
        flag = {"pb": "--matrix", "bpcomp": "--chain-dir", "tracecomp": "--chain-dir"}[subcommand]
        result = CliRunner().invoke(cli, ["tree", "bi", subcommand, flag, str(missing), "-o", str(out)])
        expected_exit = 3 if subcommand in {"bpcomp", "tracecomp"} else 1
        expected_values = [(flag, str(missing))]
    assert result.exit_code == expected_exit, result.output
    payload = json.loads((out / "result.json").read_text())
    cmd = shlex.split(payload["command"])
    assert cmd[:4] == ["phyloai", "tree", "bi", subcommand]
    for flag, value in expected_values:
        assert cmd[cmd.index(flag) + 1] == value
    assert cmd[cmd.index("--output-dir") + 1] == str(out)
    assert payload["status"] == "error"


def test_pipeline_real_conversion_failure_preserves_recorded_cli_command(tmp_path: Path):
    source = tmp_path / f"empty {NAME}"
    source.mkdir()
    out = tmp_path / f"out {NAME}"
    result = CliRunner().invoke(cli, ["run", "--seq-dir", str(source), "--output-dir", str(out), "--quiet"])
    assert result.exit_code != 0
    payload = json.loads((out / "result.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((out / "run_checkpoint.json").read_text(encoding="utf-8"))
    expected = ["phyloai", "run", "--seq-dir", str(source), "--mode", "supermatrix", "--speed", "normal",
                "--output-dir", str(out), "--threads", "4", "--quiet"]
    assert shlex.split(payload["command"]) == expected
    assert shlex.split(checkpoint["command"]) == expected
    assert payload["status"] == "error"


@pytest.mark.parametrize("subcommand", ["plot", "correlate"])
def test_metrics_result_command_preserves_labels_and_paths(tmp_path: Path, subcommand: str, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    table = tmp_path / f"metrics {NAME}.csv"
    table.write_text("loci,entropy,rcfv\na,0.1,0.2\nb,0.3,0.5\nc,0.6,0.4\nd,0.9,0.8\n")
    title = "two words O'Brien \"quoted\"\ttitle 空白 $HOME;`id` & " + r"C:\data\gene.fa"
    out = tmp_path / f"{subcommand} {NAME}"
    args = ["pretree", "metrics", subcommand, "--csv", str(table), "--title", title,
            "--output-dir", str(out), "--quiet", "--fig-width", "3", "--fig-height", "3", "--dpi", "72"]
    if subcommand == "plot":
        args += ["--metric", "entropy", "--xlabel", ""]
    else:
        args += ["--metrics", "entropy,rcfv"]
    _invoke(args)
    payload = json.loads((out / "result.json").read_text())
    cmd = shlex.split(payload["command"])
    assert cmd[cmd.index("--csv") + 1] == str(table)
    assert cmd[cmd.index("--output-dir") + 1] == str(out.resolve())
    assert cmd[cmd.index("--title") + 1] == title
    if subcommand == "plot":
        assert cmd[cmd.index("--xlabel") + 1] == ""
    assert payload["status"] == "success"


def test_hessian_library_dry_run_command_matches_argv(tmp_path: Path):
    matrix = _alignment(tmp_path)
    tree = _tree(tmp_path)
    tree.write_text("(a,(b,c))'<4.2';\n")
    payload = run_hessian(matrix=matrix, rooted_tree=tree, output_dir=tmp_path / "out", dry_run=True,
                          tool_args=shlex.join(["--serialization-probe", *TOKENS]))
    assert payload["status"] == "success"
    assert shlex.split(payload["command"]) == payload["data"]["cmd"]
    assert payload["data"]["cmd"][-len(TOKENS):] == TOKENS


@pytest.mark.skipif(os.name == "nt", reason="Executable fixture requires a POSIX shebang")
@pytest.mark.parametrize("succeeds", [False, True])
def test_hessian_library_records_executed_argv_for_success_and_failure(tmp_path: Path, succeeds: bool):
    matrix = _alignment(tmp_path)
    tree = _tree(tmp_path)
    tree.write_text("(a,(b,c))'<4.2';\n")
    fixture = tmp_path / f"iqtree fixture {NAME}"
    fixture.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('IQ-TREE version 3.0.0')\n"
        "    raise SystemExit(0)\n"
        "pathlib.Path('received.json').write_text(json.dumps(sys.argv[1:]))\n"
        f"outputs = {HESSIAN_OUTPUT_FILES!r} if {succeeds!r} else ()\n"
        "for name in outputs:\n"
        "    pathlib.Path(name).write_text('runtime fixture output')\n"
        f"raise SystemExit({0 if succeeds else 7})\n",
        encoding="utf-8",
    )
    fixture.chmod(0o755)
    out = tmp_path / f"out {NAME}"
    payload = run_hessian(matrix=matrix, rooted_tree=tree, output_dir=out, iqtree_path=str(fixture),
                          tool_args=shlex.join(["--serialization-probe", *TOKENS]), stream_output=False)
    received = json.loads((out / "received.json").read_text())
    assert payload["status"] == ("success" if succeeds else "error")
    assert payload["data"]["cmd"] == [str(fixture.resolve()), *received]
    assert shlex.split(payload["command"]) == payload["data"]["cmd"]
    assert received[-len(TOKENS):] == TOKENS


@pytest.mark.skipif(os.name == "nt", reason="Runtime fixture uses a POSIX shebang")
def test_hessian_next_step_preserves_output_directory(tmp_path: Path):
    matrix = _alignment(tmp_path)
    tree = _tree(tmp_path)
    tree.write_text("(a,(b,c))'<4.2';\n")
    fixture = tmp_path / "iqtree fixture"
    fixture.write_text(
        f"#!{sys.executable}\nimport pathlib,sys\n"
        "if '--version' in sys.argv:\n"
        "    print('IQ-TREE version 3.0.0'); raise SystemExit(0)\n"
        f"for name in {HESSIAN_OUTPUT_FILES!r}:\n"
        "    pathlib.Path(name).write_text('runtime fixture output')\n",
        encoding="utf-8",
    )
    fixture.chmod(0o755)
    output = tmp_path / f"Hessian {NAME}"
    result = _invoke(["posttree", "dating", "hessian", "--matrix", str(matrix),
                      "--rooted-tree", str(tree), "--model-expr", "LG+F+G4",
                      "--iqtree-path", str(fixture), "-o", str(output)])
    next_command = result.output.split("Next step:\n", 1)[1].strip().splitlines()[0]
    assert shlex.split(next_command) == ["phyloai", "posttree", "dating", "mcmc", "--hessian-dir", str(output)]


@pytest.mark.parametrize("analysis", ["topology", "hessian"])
def test_posttree_empty_tool_args_preserved_in_recorded_command(tmp_path: Path, analysis: str):
    from phyloai.cli.commands.posttree import _build_hessian_cli_command
    from phyloai.posttree.topology import run_topology

    matrix = _alignment(tmp_path)
    tree = _tree(tmp_path)
    tree.write_text("(a,(b,c))'<4.2';\n")
    out = tmp_path / f"out {analysis}"

    if analysis == "topology":
        payload = run_topology(
            matrix=matrix, candidate_trees=[tree], model_expr="LG+F+G4",
            output_dir=out, tool_args="", dry_run=True, quiet=True,
        )
        err_result = CliRunner().invoke(cli, [
            "posttree", "topology", "--matrix", str(matrix),
            "--candidate-trees", str(tree), "--tool-args", "", "-o", str(out),
        ])
        assert err_result.exit_code == 1
        err_payload = json.loads((out / "result.json").read_text(encoding="utf-8"))
        for command in (payload["command"], err_payload["command"]):
            tokens = shlex.split(command)
            assert tokens[tokens.index("--tool-args") + 1] == ""
    else:
        out.mkdir()
        (out / "existing.txt").write_text("keep")
        err_result = CliRunner().invoke(cli, [
            "posttree", "dating", "hessian", "--matrix", str(matrix),
            "--rooted-tree", str(tree), "--seq-type", "AA", "--tool-args", "", "-o", str(out),
        ])
        assert err_result.exit_code == 1
        err_payload = json.loads((out / "result.json").read_text(encoding="utf-8"))
        built = _build_hessian_cli_command(
            matrix=matrix, rooted_tree=tree, seq_type="AA", model_expr="LG+F+G4",
            partitions=None, output_dir=out, threads=1, iqtree_path=None,
            tool_args="", overwrite=False, resume=False, dry_run=True, quiet=True,
        )
        for command in (built, err_payload["command"]):
            tokens = shlex.split(command)
            assert tokens[tokens.index("--tool-args") + 1] == ""
