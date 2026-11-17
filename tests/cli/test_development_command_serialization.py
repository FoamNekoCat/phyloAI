"""IQ-TREE dry-run displays match published argv."""
from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest
from click.testing import CliRunner

from phyloai.cli.main import cli


EXTRA_ARGV = [
    "--fixture-label", "O'Brien with spaces", "--fixture-unicode", "树 Ω",
    "--fixture-empty", "", "--fixture-literal", "$HOME; touch SHOULD_NOT_EXIST",
    "--fixture-backslash", "C:\\data folder\\tree\\",
]


def _inputs(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "O'Brien input 树 $;"
    root.mkdir()
    files = {
        name: root / filename
        for name, filename in {
            "matrix": "matrix.fa", "trees": "candidate trees.nwk",
            "ranges": "locus ranges.txt", "taxsets": "tax sets.csv",
            "gene_trees": "gene trees",
        }.items()
    }
    files["matrix"].write_text(
        ">A\nACGT\n>B\nACGA\n>C\nACGG\n>D\nACGC\n", encoding="utf-8",
    )
    files["trees"].write_text("((A,B),(C,D));\n((A,C),(B,D));\n", encoding="utf-8")
    files["ranges"].write_text("DNA, gene1 = 1-4\n", encoding="utf-8")
    files["taxsets"].write_text("taxon,taxset\nA,G1\nB,G2\nC,G3\nD,G4\n", encoding="utf-8")
    files["gene_trees"].mkdir()
    (files["gene_trees"] / "gene1.nwk").write_text("((A,B),(C,D));\n", encoding="utf-8")
    return files


@pytest.mark.parametrize("route", ["lnl", "consistent", "fclm", "modelcompare"])
@pytest.mark.parametrize("existing_result", [False, True])
def test_native_dry_run_display_matches_published_argv(
    tmp_path: Path, route: str, existing_result: bool,
) -> None:
    inputs = _inputs(tmp_path)
    output_dir = tmp_path / "O'Brien output 树 $;"
    if existing_result:
        output_dir.mkdir()
        (output_dir / "result.json").write_text('{"previous": true}', encoding="utf-8")
        (output_dir / "retained.txt").write_text("keep me", encoding="utf-8")
    if route == "modelcompare":
        argv = [
            "posttree", "modelcompare", "iqtree",
            "--homogeneous-model", "GTR", "--seq-type", "NT",
        ]
    else:
        argv = ["posttree", "signal", route, "--model-expr", "GTR"]
        if route in {"lnl", "consistent"}:
            argv += ["--candidate-trees", str(inputs["trees"])]
        if route == "consistent":
            argv += [
                "--tree-dir", str(inputs["gene_trees"]),
                "--locus-ranges", str(inputs["ranges"]),
            ]
        if route == "fclm":
            argv += ["--taxset-csv", str(inputs["taxsets"])]
    prefix = "O'Brien preview 树 $;"
    tool_args = shlex.join(EXTRA_ARGV)
    argv += [
        "--matrix", str(inputs["matrix"]), "--prefix", prefix,
        "--tool-args", tool_args, "-o", str(output_dir), "--dry-run",
    ]
    result = CliRunner().invoke(cli, argv)
    assert result.exit_code == 0, result.output
    published = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    assert published["status"] == "success"
    assert "previous" not in published
    cmd = published["data"]["cmd"]
    assert isinstance(cmd, list)
    assert cmd[-len(EXTRA_ARGV):] == EXTRA_ARGV
    assert cmd[cmd.index("-s") + 1] == str(inputs["matrix"].resolve())
    assert cmd[cmd.index("--prefix") + 1] == prefix
    lines = [
        line.removeprefix("Would run: ")
        for line in result.output.splitlines()
        if line.startswith("Would run: ")
    ]
    assert len(lines) == 1
    assert shlex.split(lines[0]) == cmd
    cli_argv = shlex.split(published["command"])
    assert cli_argv[cli_argv.index("--tool-args") + 1] == tool_args
    assert cli_argv[cli_argv.index("--prefix") + 1] == prefix
    # Dry runs publish result.json without native IQ-TREE artifacts.
    assert {path.name for path in output_dir.iterdir()} == (
        {"result.json", "retained.txt"} if existing_result else {"result.json"}
    )
    if existing_result:
        assert (output_dir / "retained.txt").read_text(encoding="utf-8") == "keep me"
    assert not (tmp_path / "SHOULD_NOT_EXIST").exists()


@pytest.mark.parametrize("route", ["lnl", "consistent", "fclm", "modelcompare"])
def test_native_dry_run_preserves_empty_tool_args(tmp_path: Path, route: str) -> None:
    inputs = _inputs(tmp_path)
    output_dir = tmp_path / f"empty_tool_args_{route}"
    if route == "modelcompare":
        argv = ["posttree", "modelcompare", "iqtree", "--homogeneous-model", "GTR", "--seq-type", "NT"]
    else:
        argv = ["posttree", "signal", route, "--model-expr", "GTR"]
        if route in {"lnl", "consistent"}:
            argv += ["--candidate-trees", str(inputs["trees"])]
        if route == "consistent":
            argv += ["--tree-dir", str(inputs["gene_trees"]), "--locus-ranges", str(inputs["ranges"])]
        if route == "fclm":
            argv += ["--taxset-csv", str(inputs["taxsets"])]
    argv += ["--matrix", str(inputs["matrix"]), "--tool-args", "", "-o", str(output_dir), "--dry-run"]
    result = CliRunner().invoke(cli, argv)
    assert result.exit_code == 0, result.output
    published = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    cli_argv = shlex.split(published["command"])
    assert cli_argv[cli_argv.index("--tool-args") + 1] == ""
