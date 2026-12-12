"""题面六类命令行参数解析缺陷的行为测试。

覆盖：
1. 参数顺序无关（顺序调换不再报未知选项）；
2. 同一选项重复指定直接判错，不再静默覆盖；
3. 缺必填只输出一行错误、以非零码退出，不抛 traceback；
4. 端口传 abc 等非整数立即拦下，不带着坏值继续执行；
5. 带空格的路径放在引号里保持一个完整参数；
6. 帮助信息里的默认值与实际生效的默认值同源一致。

同时覆盖 0–7 全部八个标签、长短选项的各种写法以及探针内核契约。
运行：python -m pytest -q
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from desktop import pipeline
from desktop.pipeline import (
    CLIError,
    LABEL_DEFAULT,
    LABEL_DUPLICATE,
    LABEL_ERROR,
    LABEL_MISSING,
    LABEL_OK,
    LABEL_RANGE,
    LABEL_TYPE,
    LABEL_UNKNOWN,
    ArgumentParser,
    Option,
    format_help,
    main,
    parse_args,
    parse_command,
    split_command,
)

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = ["--config", "app.yaml", "--output", "out.json"]


def label_of(argv):
    """解析 argv 并返回标签（成功取 result.label，失败取异常 label）。"""
    try:
        return parse_args(argv).label
    except CLIError as exc:
        return exc.label


# ---------------------------------------------------------------------------
# 修复 1：参数顺序无关
# ---------------------------------------------------------------------------
class TestOrderIndependence:
    def test_reversed_pair_order(self):
        argv = [
            "--verbose", "--retries", "5", "--host", "0.0.0.0",
            "--port", "9000", "--output", "out.json",
            "--config", "app.yaml",
        ]
        result = parse_args(argv)
        assert result.label == LABEL_OK
        assert result.options["port"] == 9000
        assert result.options["config"] == "app.yaml"

    def test_same_input_any_order_equivalent(self):
        a = parse_args(
            ["--port", "9000", "--config", "a", "--verbose", "--output", "b"]
        )
        b = parse_args(
            ["--output", "b", "--verbose", "--config", "a", "--port", "9000"]
        )
        assert a.options == b.options

    def test_unknown_option_detected_in_any_position(self):
        assert label_of(["--bogus"] + REQUIRED) == LABEL_UNKNOWN
        assert label_of(REQUIRED + ["--bogus"]) == LABEL_UNKNOWN
        assert label_of(["--config", "a", "--bogus", "--output", "b"]) == LABEL_UNKNOWN

    def test_short_options_mixed_with_long(self):
        result = parse_args(
            ["-c", "a.yaml", "-o", "b.json", "-p", "9000", "-v", "-H", "::1"]
        )
        assert result.options["config"] == "a.yaml"
        assert result.options["host"] == "::1"
        assert result.options["verbose"] is True

    def test_equals_form_and_inline_short(self):
        result = parse_args(
            ["--config=a.yaml", "--output=b.json", "-p9000", "-r=2"]
        )
        assert result.options["config"] == "a.yaml"
        assert result.options["port"] == 9000
        assert result.options["retries"] == 2


# ---------------------------------------------------------------------------
# 修复 2：重复指定不静默覆盖
# ---------------------------------------------------------------------------
class TestDuplicateRejected:
    def test_duplicate_long_option(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["--config", "a", "--config", "b", "--output", "c"])
        assert exc.value.label == LABEL_DUPLICATE

    def test_duplicate_short_option(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["-c", "a", "-c", "b", "-o", "c"])
        assert exc.value.label == LABEL_DUPLICATE

    def test_duplicate_mixed_long_short(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["--config", "a", "-c", "b", "-o", "c"])
        assert exc.value.label == LABEL_DUPLICATE

    def test_duplicate_flag(self):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--verbose", "--verbose"])
        assert exc.value.label == LABEL_DUPLICATE

    def test_first_value_not_silently_overwritten(self):
        # 即便重复也必须报错，而不是留下第二个值继续运行。
        with pytest.raises(CLIError):
            parse_args(REQUIRED + ["--port", "8000", "--port", "9000"])


# ---------------------------------------------------------------------------
# 修复 3：缺必填不抛堆栈
# ---------------------------------------------------------------------------
class TestMissingRequired:
    def test_missing_one_required(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["--config", "a"])
        assert exc.value.label == LABEL_MISSING

    def test_missing_all_required(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["--port", "9000"])
        assert exc.value.label == LABEL_MISSING

    def test_empty_string_counts_as_missing(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["--config", "", "--output", "b"])
        assert exc.value.label == LABEL_MISSING

    def test_main_prints_one_line_and_returns_code(self, capsys):
        rc = main(["--port", "9000"])
        captured = capsys.readouterr()
        assert rc == 2
        assert captured.out == ""
        assert captured.err.startswith("错误：")
        # 只有一行错误说明，没有 Traceback 字样。
        assert "Traceback" not in captured.err
        assert captured.err.count("\n") == 1

    def test_main_never_raises_on_bad_input(self):
        for argv in ([], ["--port", "abc"], ["--nope"], ["--config", "a"]):
            assert isinstance(main(argv), int)


# ---------------------------------------------------------------------------
# 修复 4：类型严格校验
# ---------------------------------------------------------------------------
class TestStrictTypes:
    @pytest.mark.parametrize("bad", ["abc", "9.5", "12ff", "0x10", "1e3", ""])
    def test_port_non_integer_rejected(self, bad):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--port", bad])
        assert exc.value.label == LABEL_TYPE

    def test_does_not_continue_with_bad_value(self):
        # 抛异常即意味着程序不会带着端口 abc 往下跑。
        with pytest.raises(CLIError):
            parse_args(REQUIRED + ["--port", "abc"])

    @pytest.mark.parametrize("bad", ["x", "1.0", ""])
    def test_retries_non_integer_rejected(self, bad):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--retries", bad])
        assert exc.value.label == LABEL_TYPE

    def test_valid_ints_accepted(self):
        result = parse_args(REQUIRED + ["--port", "8080", "--retries", "0"])
        assert result.options["port"] == 8080
        assert result.options["retries"] == 0
        assert isinstance(result.options["port"], int)


# ---------------------------------------------------------------------------
# 区间校验：标签 6
# ---------------------------------------------------------------------------
class TestRange:
    @pytest.mark.parametrize("port", ["0", "-1", "65536", "99999"])
    def test_port_out_of_range(self, port):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--port", port])
        assert exc.value.label == LABEL_RANGE

    @pytest.mark.parametrize("port", ["1", "8080", "65535"])
    def test_port_boundaries_accepted(self, port):
        result = parse_args(REQUIRED + ["--port", port])
        assert result.options["port"] == int(port)

    def test_negative_value_reaches_range_check(self):
        # --port -1 不能被误判成“缺值”，应进入区间校验。
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--port", "-1"])
        assert exc.value.label == LABEL_RANGE

    def test_retries_range(self):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--retries", "11"])
        assert exc.value.label == LABEL_RANGE

    def test_type_error_takes_priority_over_range(self):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--port", "abc"])
        assert exc.value.label == LABEL_TYPE


# ---------------------------------------------------------------------------
# 修复 5：引号与空格路径
# ---------------------------------------------------------------------------
class TestQuotedPaths:
    def test_double_quoted_path_with_spaces(self):
        result = parse_command(
            '--config "C:\\Program Files\\app\\config.yaml" --output out.json'
        )
        assert result.options["config"] == "C:\\Program Files\\app\\config.yaml"

    def test_single_quoted_path_with_spaces(self):
        result = parse_command(
            "--config '/home/me/my config/a.yaml' --output b.json"
        )
        assert result.options["config"] == "/home/me/my config/a.yaml"

    def test_unquoted_space_splits_into_tokens(self):
        # 不加引号时空格仍是分隔符：第二个片段成为位置参数 -> 未知参数。
        with pytest.raises(CLIError) as exc:
            parse_command("--config /home/me/my config/a.yaml --output b.json")
        assert exc.value.label == LABEL_UNKNOWN

    def test_unclosed_quote_is_syntax_error(self):
        with pytest.raises(CLIError) as exc:
            parse_command('--config "C:\\broken --output b.json')
        assert exc.value.label == LABEL_ERROR

    def test_split_command_basic(self):
        tokens = split_command('--config a.yaml --output "b c.json" -v')
        assert tokens == ["--config", "a.yaml", "--output", "b c.json", "-v"]

    def test_backslash_path_preserved_in_double_quotes(self):
        result = parse_command('--config "D:\\dir\\sub dir\\c.yaml" --output o')
        assert result.options["config"] == "D:\\dir\\sub dir\\c.yaml"

    def test_empty_and_none_command(self):
        assert split_command("") == []
        assert split_command(None) == []


# ---------------------------------------------------------------------------
# 修复 6：帮助默认值与实际同源
# ---------------------------------------------------------------------------
class TestHelpDefaults:
    def test_help_lists_real_defaults(self):
        text = format_help()
        assert "默认：8080" in text
        assert "默认：127.0.0.1" in text
        assert "默认：3" in text

    def test_actual_defaults_match_help(self):
        result = parse_args(REQUIRED)
        assert result.label == LABEL_DEFAULT
        assert result.options["port"] == 8080
        assert result.options["host"] == "127.0.0.1"
        assert result.options["retries"] == 3
        assert result.options["verbose"] is False

    def test_help_is_rendered_from_spec(self):
        custom = ArgumentParser(
            specs=[
                Option("n", None, "int", default=42, help_text="数量"),
            ]
        )
        text = custom.format_help()
        assert "默认：42" in text
        assert custom.parse([]).options["n"] == 42

    def test_main_help_exit_code(self, capsys):
        assert main(["--help"]) == 0
        assert "8080" in capsys.readouterr().out

    def test_no_duplicated_default_sources(self):
        # 规格表是默认值唯一来源：所有默认值都能在 SPECS 里找到。
        for spec in pipeline.SPECS:
            rendered = spec.format_default()
            if spec.kind == "flag":
                assert rendered == "默认：关闭"
            elif spec.default is not None:
                assert str(spec.default) in rendered


# ---------------------------------------------------------------------------
# 标签 0/1：成功与默认
# ---------------------------------------------------------------------------
class TestSuccessLabels:
    def test_all_explicit_is_label_zero(self):
        result = parse_args(
            REQUIRED + ["--port", "9000", "--host", "::1",
                        "--retries", "5", "--verbose"]
        )
        assert result.label == LABEL_OK
        assert result.used_defaults == []

    def test_any_default_is_label_one(self):
        result = parse_args(REQUIRED)
        assert result.label == LABEL_DEFAULT
        assert set(result.used_defaults) == {"port", "host", "retries", "verbose"}

    def test_mapping_access(self):
        result = parse_args(REQUIRED)
        assert result["label"] == LABEL_DEFAULT
        assert dict(result)["options"]["port"] == 8080


# ---------------------------------------------------------------------------
# 未知参数与语法错误
# ---------------------------------------------------------------------------
class TestUnknownAndSyntax:
    def test_unknown_long(self):
        assert label_of(REQUIRED + ["--wat"]) == LABEL_UNKNOWN

    def test_unknown_short(self):
        assert label_of(REQUIRED + ["-x"]) == LABEL_UNKNOWN

    def test_positional_rejected(self):
        assert label_of(REQUIRED + ["extra"]) == LABEL_UNKNOWN

    def test_flag_with_value_rejected(self):
        with pytest.raises(CLIError) as exc:
            parse_args(REQUIRED + ["--verbose=yes"])
        assert exc.value.label == LABEL_UNKNOWN

    def test_option_missing_value(self):
        with pytest.raises(CLIError) as exc:
            parse_args(["--config"])
        assert exc.value.label == LABEL_ERROR

    def test_double_dash_separator(self):
        assert label_of(REQUIRED + ["--", "x"]) == LABEL_UNKNOWN


# ---------------------------------------------------------------------------
# 子进程黑盒：模拟平台侧的真实调用方式
# ---------------------------------------------------------------------------
class TestSubprocessBlackBox:
    def _run(self, *argv):
        return subprocess.run(
            [sys.executable, "-m", "desktop.pipeline", *argv],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_success_emits_json_and_zero(self):
        proc = self._run("--config", "a.yaml", "--output", "b.json",
                         "--port", "9000")
        assert proc.returncode == 0
        payload = json.loads(proc.stdout)
        assert payload["port"] == 9000 and payload["config"] == "a.yaml"
        assert proc.stderr == ""

    def test_error_exit_no_traceback(self):
        proc = self._run("--port", "abc")
        assert proc.returncode == 2
        assert "Traceback" not in proc.stderr
        assert proc.stderr.startswith("错误：")

    def test_duplicate_exit_code(self):
        proc = self._run("-c", "a", "-c", "b", "-o", "c")
        assert proc.returncode == 2
        assert "重复" in proc.stderr

    def test_help_exit_zero(self):
        proc = self._run("--help")
        assert proc.returncode == 0
        assert "默认：8080" in proc.stdout

    def test_package_main_entry(self):
        # python -m desktop 走 __main__.py，行为应与 -m desktop.pipeline 一致。
        proc = subprocess.run(
            [sys.executable, "-m", "desktop", "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0
        assert "默认：8080" in proc.stdout


# ---------------------------------------------------------------------------
# 探针内核契约（与 bench/probe.py 同口径）
# ---------------------------------------------------------------------------
class TestProbeKernel:
    def test_label_is_sum_mod_8(self):
        for values in ([0], [7], [1, 2, 3], [31] * 8, list(range(8))):
            record = {"values": values}
            assert pipeline.classify(record) == sum(values) & 7

    def test_process_length_and_schema(self):
        batch = [{"values": [i, i + 1, i + 2]} for i in range(50)]
        outs = pipeline.process(batch)
        assert len(outs) == 50
        assert all(set(o) == {"label"} and 0 <= o["label"] <= 7 for o in outs)

    def test_determinism_and_reset(self):
        batch = [{"values": [1, 2, 3, 4]}]
        a = pipeline.process(batch)
        b = pipeline.process(batch)
        assert a == b
        pipeline.reset()
        assert pipeline.process(batch) == a

    def test_empty_and_none(self):
        assert pipeline.process([]) == []
        assert pipeline.process(None) == []

    def test_input_not_mutated(self):
        batch = [{"values": [1, 2, 3]}]
        snapshot = [dict(r) for r in batch]
        pipeline.process(batch)
        assert batch == snapshot

    def test_malformed_record_isolated(self):
        # 任何坏记录都兜底为失败标签，不让整批中断。
        outs = pipeline.process([{"nope": 1}, None, 42, {"values": [8]}])
        assert [o["label"] for o in outs] == [
            pipeline.FALLBACK_LABEL, pipeline.FALLBACK_LABEL,
            pipeline.FALLBACK_LABEL, 0,
        ]

    def test_cli_records_via_process(self):
        batch = [
            {"argv": REQUIRED + ["--port", "abc"]},
            {"command": "--config a --output b"},
            {"argv": REQUIRED + ["--port", "9000", "--host", "h",
                                  "--retries", "1", "--verbose"]},
        ]
        assert [o["label"] for o in pipeline.process(batch)] == [
            LABEL_TYPE, LABEL_DEFAULT, LABEL_OK,
        ]

    def test_prepare_tolerates_none(self):
        assert pipeline.prepare(None) is None
        assert pipeline.prepare([]) is None

    def test_mixed_batch_falls_back_to_generic_dispatch(self):
        # 首条是探针形态、后面混入 CLI / 畸形记录时，仍需逐条正确分类。
        batch = [
            {"values": [8]},          # 0
            {"argv": REQUIRED + ["--port", "abc"]},  # 4
            {"nope": 1},              # 兜底 4
            {"values": [7]},          # 7
        ]
        assert [o["label"] for o in pipeline.process(batch)] == [0, 4, 4, 7]

    def test_malformed_values_falls_back(self):
        batch = [{"values": [1]}, {"values": "not-a-list"}]
        outs = pipeline.process(batch)
        assert outs[0]["label"] == 1
        assert outs[1]["label"] == pipeline.FALLBACK_LABEL
