"""Command argument preservation in pretree results and resumed runs."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

import pytest

from phyloai.pretree import align, convert, filter as filtering, trim
from phyloai.pretree.checkpoint_helpers import build_initial_checkpoint, mark_task


AA = ">a\nMKT\n>b\nMKA\n"
NT = ">a\nATGAAGACT\n>b\nATGAAGGCT\n"
VALUES = ["two words", "O'Brien", 'a"b', "a\tb", "", "树", "$(echo unsafe); & | *", r"C:\Users\O'Brien\gene data"]
EXTRA = [token for value in VALUES for token in ("--fixture-value", value)]
TOOL_ARGS = shlex.join(EXTRA)


@pytest.fixture
def msa(tmp_path):
    path = tmp_path / "input's data" / "gene's alignment.fa"
    path.parent.mkdir()
    path.write_text(AA)
    return path


@pytest.fixture
def executable_tools(tmp_path, monkeypatch):
    """Capture subprocess argv while copying alignment contents."""
    if os.name == "nt":
        pytest.skip("Executable fixtures require POSIX")
    calls = tmp_path / "executed argv.jsonl"
    monkeypatch.setenv("PHYLOAI_SERIALIZATION_CALLS", str(calls))
    tools_dir = tmp_path / "tool's directory"
    tools_dir.mkdir()
    source = '''#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
if (len(args) == 1 and args[0] in ("--version", "-version", "-v", "-h", "-?")) or (len(args) == 2 and args[-1] == "-h"):
    print("Version 1.2.3")
    raise SystemExit(0)
with open(os.environ["PHYLOAI_SERIALIZATION_CALLS"], "a") as handle:
    handle.write(json.dumps(sys.argv) + "\\n")
if "--fixture-exit" in args or "fail-mafft" in Path(sys.argv[0]).name or ("--fixture-fail-backtrans" in args and "-backtrans" in args):
    print("fixture failure", file=sys.stderr)
    raise SystemExit(7)
if "--fixture-empty-output" in args:
    raise SystemExit(0)
if args[:1] == ["-jar"]:
    args = args[2:]
def value(flag):
    return args[args.index(flag) + 1]
if "-backtrans" in args:
    input_path = value("-backtrans")
elif "-in" in args:
    input_path = value("-in")
elif "-i" in args:
    input_path = value("-i")
else:
    input_path = args[0] if "-o" in args else args[-1]
content = Path(input_path).read_text()
output_flag = next((flag for flag in ("-out", "-of", "-o") if flag in args), None)
if output_flag:
    output = Path(value(output_flag))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    if "-l" in args:
        Path(str(output) + ".log").write_text("1 keep\\n2 keep\\n3 keep\\n")
else:
    print(content, end="")
'''

    def make(name):
        path = tools_dir / f"{name} fixture's executable"
        path.write_text(source)
        path.chmod(0o755)
        return path

    def executed():
        return [json.loads(line) for line in calls.read_text().splitlines()]

    return make, executed


@pytest.mark.parametrize("value", VALUES)
def test_recorded_convert_and_trim_commands_preserve_values(value):
    input_path = Path(value or ".")
    output_path = Path("result's output")
    command = convert._build_convert_command(input_path, output_path, "fasta", None, "AA", "x", 4, False)
    parsed = shlex.split(command)
    assert parsed[parsed.index("--input") + 1] == str(input_path)
    assert parsed[parsed.index("--output-dir") + 1] == str(output_path)
    params = {"msa_dir": input_path, "output_dir": output_path, "tool": "trimal", "seq_type": "AA", "threads": 4, "tool_args": value}
    parsed = shlex.split(trim._build_trim_command(params))
    assert parsed[parsed.index("--msa-dir") + 1] == str(input_path)
    assert parsed[parsed.index("--tool-args") + 1] == value


def test_convert_result_command_preserves_input_and_output_paths(msa, tmp_path):
    output = tmp_path / "converted's output"
    result = convert.convert_input(msa, output, seq_type="AA")
    command = shlex.split(result["command"])
    assert command[command.index("--input") + 1] == str(msa)
    assert command[command.index("--output-dir") + 1] == str(output)
    assert result["data"]["summary"]["n_converted"] == 1


def test_align_live_and_resumed_records_match_execution(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    executable = make("mafft")
    output = tmp_path / "aligned's output"
    result = align.run_align(msa.parent, output, method="auto", seq_type="AA", mafft_path=executable, threads=1)
    actual = executed()[0]
    assert result["data"]["files"][0]["cmd"] == actual
    assert actual == [str(executable), "--auto", "--thread", "1", str(msa)]
    command = shlex.split(result["command"])
    assert command[command.index("--seq-dir") + 1] == str(msa.parent)
    assert command[command.index("--output-dir") + 1] == str(output)
    resumed = align.run_align(msa.parent, output, method="auto", seq_type="AA", mafft_path=executable, threads=1, resume=True)
    assert resumed["data"]["files"][0]["cmd"] == actual
    assert executed() == [actual]


def test_magus_preserves_live_random_workdir_without_inventing_resume_argv(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    result = align._align_one(msa, tmp_path / "magus's output", "magus", "AA", TOOL_ARGS, False, magus_executable=str(make("magus")))
    assert result["status"] == "success"
    actual = executed()[0]
    assert result["cmd"] == actual
    assert shlex.split(result["tool_cmd"]) == actual
    assert actual[-len(EXTRA):] == EXTRA
    assert not Path(actual[actual.index("-d") + 1]).exists()
    checkpoint = build_initial_checkpoint(step="pretree.align", command="phyloai pretree align", params={"method": "magus"}, inputs=[msa], output_for=lambda _: Path(result["output_aa"]), nt_output_for=lambda _: None)
    mark_task(checkpoint, msa.stem, status="success", reason=None)
    kwargs = dict(checkpoint=checkpoint, params=checkpoint.params, tool_versions={}, wall_time=0, skipped_inputs=[], scan_warnings=[])
    live = align.reconstruct_align_result(**kwargs, file_results=[result])
    assert live["data"]["files"][0]["cmd"] == actual
    resumed = align.reconstruct_align_result(**kwargs)
    assert "cmd" not in resumed["data"]["files"][0]


def test_align_backtrans_command_matches_execution(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    nt = tmp_path / "original's coding sequences.fa"
    nt.write_text(NT)
    output = tmp_path / "backtrans output's.fa"
    result = align._backtrans_one(msa, nt, output, False, str(make("trimal")))
    assert result["status"] == "success"
    assert result["cmd"] == executed()[0]
    assert shlex.split(result["tool_cmd"]) == executed()[0]
    assert output.read_text() == NT


@pytest.mark.parametrize("missing", [False, True])
def test_align_backtrans_failure_preserves_command(msa, tmp_path, executable_tools, missing):
    make, executed = executable_tools
    nt = tmp_path / "coding's input.fa"
    nt.write_text(NT)
    executable = str(tmp_path / "missing's executable") if missing else str(make("fail-mafft"))
    result = align._backtrans_one(msa, nt, tmp_path / "failed's output.fa", False, executable)
    assert result["status"] == "skipped"
    assert result["cmd"][0] == executable
    assert result["cmd"][result["cmd"].index("-backtrans") + 1] == str(nt)
    assert shlex.split(result["tool_cmd"]) == result["cmd"]
    if not missing:
        assert result["cmd"] == executed()[0]


@pytest.mark.parametrize("backend", ["trimal", "clipkit"])
def test_trim_success_payload_keeps_execution_argv(backend, msa, tmp_path, executable_tools):
    make, executed = executable_tools
    executable = str(make(backend))
    output = tmp_path / "trimmed's output"
    if backend == "trimal":
        result = trim._trim_one_trimal(msa, output, None, None, "automated1", "AA", TOOL_ARGS, False, executable)
    else:
        result = trim._trim_one_clipkit(msa, output, None, None, "smart-gap", "AA", TOOL_ARGS, False, executable)
    assert result["status"] == "success"
    actual = executed()[0]
    assert result["cmd"] == actual
    assert shlex.split(result["tool_cmd"]) == actual
    assert actual[-len(EXTRA):] == EXTRA
    params = {"msa_dir": str(msa.parent), "output_dir": str(output), "tool": backend, "seq_type": "AA", "threads": 4}
    payload = trim._build_trim_payload(file_results=[result], skipped=[], params=params, global_warnings=[], wall_time=0, tool_versions={})
    assert payload["data"]["files"][0]["cmd"] == actual


def test_bmge_success_payload_keeps_execution_argv(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    java = make("java")
    jar = tmp_path / "BMGE jars's directory" / "BMGE.jar"
    jar.parent.mkdir()
    jar.write_text("runtime fixture")
    output = tmp_path / "trimmed's output"
    result = trim._trim_one_bmge(msa, output, None, "AA", "BLOSUM62", 0.5, TOOL_ARGS, False, str(java), str(jar))
    assert result["status"] == "success"
    actual = executed()[0]
    assert result["cmd"] == actual
    assert shlex.split(result["tool_cmd"]) == actual
    assert actual[1:3] == ["-jar", str(jar)]
    assert actual[-len(EXTRA):] == EXTRA
    params = {"msa_dir": str(msa.parent), "output_dir": str(output), "tool": "bmge", "seq_type": "AA", "threads": 4, "bmge_entropy": 0.5}
    payload = trim._build_trim_payload(file_results=[result], skipped=[], params=params, global_warnings=[], wall_time=0, tool_versions={})
    assert payload["data"]["files"][0]["cmd"] == actual


def test_run_trim_payload_and_resume_with_apostrophes(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    executable = make("trimal")
    output = tmp_path / "trim run's output"
    kwargs = dict(msa_dir=msa.parent, output_dir=output, tool="trimal", seq_type="AA", threads=1, trimal_path=executable, tool_args=TOOL_ARGS)
    result = trim.run_trim(**kwargs)
    assert result["data"]["files"][0]["cmd"] == executed()[0]
    command = shlex.split(result["command"])
    assert command[command.index("--tool-args") + 1] == TOOL_ARGS
    resumed = trim.run_trim(**kwargs, resume=True)
    assert resumed["data"]["summary"]["n_trimmed"] == 1
    assert "cmd" not in resumed["data"]["files"][0]
    assert len(executed()) == 1


def test_trimal_dual_dry_run_serializes_each_command(msa, tmp_path):
    nt = tmp_path / "coding's input.fa"
    nt.write_text(NT)
    aa_dir, nt_dir = tmp_path / "AA's output", tmp_path / "NT's output"
    executable = r"C:\tool's directory\trim al"
    result = trim._trim_one_trimal(msa, aa_dir, nt_dir, nt, "automated1", "AA", TOOL_ARGS, True, executable)
    # Distinguish the command separator from quoted ampersands.
    lexer = shlex.shlex(result["cmd"], posix=True, punctuation_chars="&")
    lexer.whitespace_split = True
    tokens = list(lexer)
    assert tokens.count("&&") == 1
    split = tokens.index("&&")
    expected_aa = trim._build_trimal_cmd(msa, aa_dir / msa.name, "automated1", executable) + EXTRA
    expected_nt = trim._build_trimal_cmd(msa, nt_dir / msa.name, "automated1", executable, nt) + EXTRA
    assert tokens[:split] == expected_aa
    assert tokens[split + 1:] == expected_nt


def test_trimal_codon_dry_run_quotes_placeholders_and_custom_executable(msa, tmp_path):
    msa.write_text(NT)
    executable = r"C:\tool's directory\trim al"
    output = tmp_path / "CODON's output"
    result = trim._trim_one_trimal(msa, output / "faa", output / "fna", None, "automated1", "CODON", TOOL_ARGS, True, executable)
    assert result["cmd"].startswith("[CODON] ")
    tokens = shlex.split(result["cmd"].removeprefix("[CODON] "))
    expected = trim._build_trimal_cmd(Path("<temp_aa_msa>"), output / "fna" / msa.name, "automated1", executable, Path("<temp_cds>")) + EXTRA
    assert tokens == expected
    assert not output.exists()


@pytest.mark.parametrize("mode", ["dual", "CODON"])
def test_trimal_backtrans_records_exact_temporary_input(mode, msa, tmp_path, executable_tools):
    make, executed = executable_tools
    nt = tmp_path / "coding's input.fa"
    nt.write_text(NT)
    if mode == "CODON":
        msa.write_text(NT)
    output = tmp_path / "backtrans trim's output"
    result = trim._trim_one_trimal(msa, output / "faa", output / "fna", nt if mode == "dual" else None, "automated1", "AA" if mode == "dual" else "CODON", TOOL_ARGS, False, str(make("trimal")))
    assert result["status"] == "success"
    assert result["cmd"] == executed()[-1]
    assert shlex.split(result["tool_cmd"]) == executed()[-1]
    assert not Path(result["cmd"][result["cmd"].index("-backtrans") + 1]).exists()
    assert Path(result["output_nt"]).read_text() == NT


def test_taper_public_payload_preserves_argv_and_dry_run(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    julia = make("julia")
    taper = tmp_path / "TAPER's correction_multi.jl"
    taper.write_text("# TAPER fixture\n")
    output = tmp_path / "TAPER's output"
    kwargs = dict(msa_dir=msa.parent, output_dir=output, seq_type="AA", julia_path=julia, taper_path=taper, tool_args=TOOL_ARGS, threads=1)
    dry = filtering.run_taper(**kwargs, dry_run=True)
    result = filtering.run_taper(**kwargs)
    actual = executed()[0]
    assert result["status"] == "success"
    assert result["data"]["files"][0]["cmd"] == actual
    assert shlex.split(dry["data"]["dry_run_cmds"][0]) == actual
    assert actual[4:-1] == EXTRA
    assert actual[-1] == str(msa)
    resumed = filtering.run_taper(**kwargs, resume=True)
    assert resumed["data"]["files"][0]["cmd"] == []
    assert len(executed()) == 1


@pytest.mark.parametrize("backend", ["mafft", "magus", "trimal", "bmge", "clipkit", "taper"])
def test_failed_tools_keep_parseable_commands(backend, msa, tmp_path, executable_tools):
    make, executed = executable_tools
    executable = str(make("fail-mafft" if backend == "mafft" else backend))
    output = tmp_path / "failed output's directory"
    args = shlex.join(EXTRA + ["--fixture-exit"])
    if backend == "mafft":
        result = align._align_one(msa, output, "auto", "AA", None, False, mafft_executable=executable)
    elif backend == "magus":
        result = align._align_one(msa, output, "magus", "AA", args, False, magus_executable=executable)
    elif backend == "trimal":
        result = trim._trim_one_trimal(msa, output, None, None, "automated1", "AA", args, False, executable)
    elif backend == "bmge":
        java = make("java")
        jar = tmp_path / "BMGE fixture.jar"
        jar.write_text("runtime fixture")
        result = trim._trim_one_bmge(msa, output, None, "AA", "BLOSUM62", 0.5, args, False, str(java), str(jar))
    elif backend == "clipkit":
        result = trim._trim_one_clipkit(msa, output, None, None, "smart-gap", "AA", args, False, executable)
    else:
        result = filtering._run_taper_one(msa, output / msa.name, "AA", 3, executable, "TAPER's script.jl", args)
    assert result["status"] in {"skipped", "failed"}
    assert shlex.split(result["cmd"] if backend == "taper" else result["tool_cmd"]) == executed()[0]


def test_bmge_zero_exit_missing_output_retains_parseable_command(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    java = make("java")
    jar = tmp_path / "BMGE fixture.jar"
    jar.write_text("runtime fixture")
    result = trim._trim_one_bmge(msa, tmp_path / "missing's output", None, "AA", "BLOSUM62", 0.5, "--fixture-empty-output", False, str(java), str(jar))
    assert result["status"] == "skipped"
    assert "did not create output file" in result["reason"]
    assert shlex.split(result["tool_cmd"]) == executed()[0]


def test_treeshrink_recorded_and_dry_commands_preserve_tool_args(tmp_path, executable_tools):
    make, _ = executable_tools
    trees = tmp_path / "gene trees's input"
    trees.mkdir()
    (trees / "gene.treefile").write_text("(a:1,b:1);\n")
    executable = make("treeshrink")
    result = filtering.run_treeshrink(trees, tmp_path / "treeshrink's output", treeshrink_path=executable, tool_args=TOOL_ARGS, keep_work_dir=True, dry_run=True)
    command = shlex.split(result["command"])
    assert command[command.index("--tool-args") + 1] == TOOL_ARGS
    dry = shlex.split(result["data"]["dry_run_cmd"])
    assert dry[0] == str(executable)
    assert dry[-len(EXTRA):] == EXTRA


def test_symtest_dry_command_quotes_executable_and_placeholders(msa, tmp_path, executable_tools):
    make, _ = executable_tools
    executable = make("iqtree")
    result = filtering.run_symtest(msa.parent, tmp_path / "symtest's output", iqtree_path=executable, symtest_type="Mar", symtest_keep_zero=True, threads=1, dry_run=True)
    assert shlex.split(result["data"]["dry_run_cmd"]) == [str(executable), "-s", "<matrix>", "-p", "<partitions>", "--symtest-only", "--symtest-type", "Mar", "--symtest-keep-zero"]


@pytest.mark.parametrize("backend, mode", [("bmge", "dual"), ("clipkit", "dual"), ("clipkit", "CODON")])
def test_projected_trim_records_preserve_temporary_execution_argv(backend, mode, msa, tmp_path, executable_tools):
    make, executed = executable_tools
    executable = str(make(backend))
    nt = tmp_path / "projected's coding alignment.fa"
    nt.write_text(NT)
    output = tmp_path / "projected's output"
    if backend == "bmge":
        executable = str(make("java"))
        jar = tmp_path / "BMGE jar's directory" / "BMGE.jar"
        jar.parent.mkdir()
        jar.write_text("runtime fixture")
        result = trim._trim_one_bmge(nt, output / "faa", output / "fna", "CODON", "BLOSUM62", 0.5, TOOL_ARGS, False, executable, str(jar))
    else:
        if mode == "CODON":
            msa.write_text(NT)
        result = trim._trim_one_clipkit(msa, output / "faa", output / "fna", nt if mode == "dual" else None, "smart-gap", "AA" if mode == "dual" else "CODON", TOOL_ARGS, False, executable)
    assert result["status"] == "success"
    assert result["cmd"] == executed()[0]
    assert shlex.split(result["tool_cmd"]) == executed()[0]
    assert result["cmd"][-len(EXTRA):] == EXTRA
    assert Path(result["output_nt"]).read_text() == NT


def test_trim_dry_run_payload_serializes_argv(msa, tmp_path):
    result = trim.run_trim(msa.parent, tmp_path / "dry trim's output", tool="clipkit", seq_type="AA", threads=1, tool_args=TOOL_ARGS, dry_run=True)
    command = shlex.split(result["data"]["dry_run_cmds"][0])
    assert command == trim._build_clipkit_cmd(msa, tmp_path / "dry trim's output" / "seqs" / msa.name, "smart-gap", False, None) + EXTRA


def test_align_dry_run_payload_preserves_paths(msa, tmp_path):
    result = align.run_align(msa.parent, tmp_path / "dry align's output", method="auto", seq_type="AA", threads=1, dry_run=True)
    assert result["data"]["files"][0]["cmd"] == ["mafft", "--auto", "--thread", "1", str(msa)]
    command = shlex.split(result["command"])
    assert command[command.index("--seq-dir") + 1] == str(msa.parent)


def test_align_successful_tool_with_invalid_output_keeps_command(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    result = align._align_one(msa, tmp_path / "invalid output's directory", "magus", "AA", "--fixture-empty-output", False, magus_executable=str(make("magus")))
    assert result["status"] == "skipped"
    assert shlex.split(result["tool_cmd"]) == executed()[0]


def test_missing_alignment_executable_keeps_parseable_command(msa, tmp_path):
    executable = str(tmp_path / "missing tool's executable")
    result = align._align_one(msa, tmp_path / "missing's output", "auto", "AA", None, False, mafft_executable=executable)
    assert result["status"] == "skipped"
    assert shlex.split(result["tool_cmd"]) == [executable, "--auto", "--thread", "1", str(msa)]


def test_trimal_nt_failure_after_aa_success_keeps_failed_command(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    nt = tmp_path / "failed backtrans's coding.fa"
    nt.write_text(NT)
    output = tmp_path / "partially trimmed's output"
    args = shlex.join(EXTRA + ["--fixture-fail-backtrans"])
    result = trim._trim_one_trimal(msa, output / "faa", output / "fna", nt, "automated1", "AA", args, False, str(make("trimal")))
    assert result["status"] == "skipped"
    assert "NT backtrans" in result["reason"]
    assert len(executed()) == 2
    assert shlex.split(result["tool_cmd"]) == executed()[-1]
    assert (output / "faa" / msa.name).read_text() == AA


def test_taper_failed_public_result_keeps_exact_argv(msa, tmp_path, executable_tools):
    make, executed = executable_tools
    taper = tmp_path / "failed TAPER's correction_multi.jl"
    taper.write_text("# TAPER fixture\n")
    args = shlex.join(EXTRA + ["--fixture-exit"])
    result = filtering.run_taper(msa.parent, tmp_path / "failed TAPER's output", seq_type="AA", julia_path=make("julia"), taper_path=taper, tool_args=args, threads=1)
    assert result["status"] == "error"
    assert result["data"]["files"][0]["status"] == "dropped"
    assert result["data"]["files"][0]["cmd"] == executed()[0]
