from pathlib import Path

from eval_qa.adapters import load_target
from eval_qa.autodiscover import discover_target
from eval_qa.checks.harness_integrity import audit_harness_integrity
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.runner import run_audit
from eval_qa.schema import SandboxSpec, Severity

VOID_TEST_SH = """#!/bin/bash
set -uo pipefail
python3 /tests/verify.py
CODE=$?
if [ "$CODE" -gt 1 ]; then
  # could not evaluate: no verdict, the trial is void
  rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
  exit 0
fi
echo $((1 - CODE)) > /logs/verifier/reward.txt
"""
PLAIN_TEST_SH = "#!/bin/bash\npython3 /tests/verify.py\necho $? > /logs/verifier/reward.txt\n"
DOCKERFILE = "FROM python:3.11-slim\nWORKDIR /app\nCOPY data /app/data\n"


def write_task(
    root: Path,
    name: str,
    *,
    separate: bool = True,
    test_sh: str = PLAIN_TEST_SH,
    dockerfile: str = DOCKERFILE,
    solution: bool = True,
    network: str | None = "no-network",
) -> Path:
    task = root / name
    for sub in ("environment", "tests", "solution"):
        (task / sub).mkdir(parents=True)
    verifier = '[verifier]\nenvironment_mode = "separate"\n' if separate else "[verifier]\n"
    agent = f'[agent]\nnetwork_mode = "{network}"\n' if network else "[agent]\n"
    (task / "task.toml").write_text(f"{verifier}{agent}", encoding="utf-8")
    (task / "instruction.md").write_text(
        "Write /app/out.txt containing the word ok.", encoding="utf-8"
    )
    (task / "environment" / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    (task / "tests" / "test.sh").write_text(test_sh, encoding="utf-8")
    (task / "tests" / "verify.py").write_text("print('ok')\n", encoding="utf-8")
    if solution:
        (task / "solution" / "solve.sh").write_text("echo ok > /app/out.txt\n", encoding="utf-8")
    return task


def audit(root: Path):
    return audit_harness_integrity(SandboxSpec(harbor_export_dirs=[root]))


def rules(findings) -> set[str]:
    return {f.rule_id for f in findings}


def test_clean_isolated_task_has_no_harness_findings(tmp_path):
    write_task(tmp_path, "clean")
    assert audit(tmp_path) == []


def test_grader_in_agent_container_with_void_path_is_flagged(tmp_path):
    write_task(tmp_path, "shared", separate=False, test_sh=VOID_TEST_SH)
    findings = {f.rule_id: f for f in audit(tmp_path)}
    assert findings["QA-HARNESS-001"].severity == Severity.WARNING
    assert findings["QA-HARNESS-001"].witness["tasks"][0]["detail"] == "agent runs as root"
    assert findings["QA-HARNESS-002"].severity == Severity.WARNING


def test_void_path_behind_an_isolated_grader_is_only_disclosed(tmp_path):
    write_task(tmp_path, "isolated", separate=True, test_sh=VOID_TEST_SH)
    findings = audit(tmp_path)
    assert rules(findings) == {"QA-HARNESS-002"}
    assert findings[0].severity == Severity.DISCLOSURE


def test_void_via_python_os_remove_is_detected(tmp_path):
    script = VOID_TEST_SH.replace(
        "rm -f /logs/verifier/reward.txt /logs/verifier/reward.json",
        "python3 -c \"import os; [os.remove('/logs/verifier/' + f) for f in ('reward.txt',)]\"",
    )
    write_task(tmp_path, "pyvoid", separate=False, test_sh=script)
    assert "QA-HARNESS-002" in rules(audit(tmp_path))


def test_unpinned_grade_time_fetch_is_flagged_and_pinned_is_not(tmp_path):
    write_task(tmp_path, "floating", test_sh="curl -LsSf https://example.com/install.sh | sh\n")
    write_task(tmp_path, "pinned", test_sh="uvx --with pytest==8.4.1 pytest /tests\n")
    finding = next(f for f in audit(tmp_path) if f.rule_id == "QA-HARNESS-003")
    assert [w["task"] for w in finding.witness["tasks"]] == ["floating"]


def test_grader_copied_into_the_agent_image_is_a_blocker(tmp_path):
    write_task(tmp_path, "baked", dockerfile=DOCKERFILE + "COPY tests /tests\n")
    finding = next(f for f in audit(tmp_path) if f.rule_id == "QA-HARNESS-004")
    assert finding.severity == Severity.BLOCKER


def test_ui_component_named_label_is_not_an_answer_key(tmp_path):
    task = write_task(tmp_path, "ui")
    body = "export const Label = () => null;\n" * 8
    (task / "environment" / "label.tsx").write_text(body, encoding="utf-8")
    (task / "tests" / "label.tsx").write_text(body, encoding="utf-8")
    assert audit(tmp_path) == []


def test_answer_named_file_shared_with_the_environment_is_a_warning(tmp_path):
    task = write_task(tmp_path, "shared-answer")
    key = "id,value\n" + "1,secret\n" * 20
    (task / "environment" / "expected.csv").write_text(key, encoding="utf-8")
    (task / "tests" / "expected.csv").write_text(key, encoding="utf-8")
    finding = next(f for f in audit(tmp_path) if f.rule_id == "QA-HARNESS-007")
    assert finding.severity == Severity.WARNING


def test_missing_reference_solution_and_open_network_are_reported(tmp_path):
    write_task(tmp_path, "no-oracle", solution=False, network=None)
    found = rules(audit(tmp_path))
    assert {"QA-HARNESS-005", "QA-HARNESS-006"} <= found


def test_adapter_and_autodiscovery_read_the_real_harbor_layout(tmp_path):
    write_task(tmp_path / "tasks", "t1", separate=False)
    discovery = discover_target(tmp_path)
    assert discovery.mode == "harbor"
    loaded = load_target(discovery.config)
    assert [item.item_id for item in loaded["dataset"].items] == ["t1"]
    assert loaded["dataset"].items[0].prompt.startswith("Write /app/out.txt")
    report = run_audit(
        "harbor", config=AuditConfig(target="harbor", pillars=("harness_integrity",)), **loaded
    )
    assert "harness_integrity" in report.checks_run
    assert {f.rule_id for f in report.findings} >= {"QA-HARNESS-001"}


def test_pillar_is_skipped_without_harbor_tasks():
    report = run_audit("none", sandbox=SandboxSpec())
    assert "harness_integrity" not in report.checks_run


def fake_docker(reward_for):
    """A docker stand-in: `reward_for(solved)` is the reward the grader writes."""
    import subprocess

    solved: set[str] = set()

    def run(*args, timeout):
        if args[0] == "exec" and args[2:] == ("bash", "/solution/solve.sh"):
            solved.add(args[1])
        stdout = ""
        if args[0] == "exec" and args[-1].endswith("reward.txt"):
            stdout = f"{reward_for(args[1] in solved)}\n"
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    return run


def probe_rules(tmp_path, monkeypatch, reward_for) -> list[str]:
    from eval_qa import harbor_probe

    write_task(tmp_path, "t", separate=False)
    monkeypatch.setattr(harbor_probe, "_docker", fake_docker(reward_for))
    findings, probed = harbor_probe.probe_directory(tmp_path)
    assert probed == 1
    return [f.rule_id for f in findings]


def test_probe_passes_a_task_whose_oracle_wins_and_control_loses(tmp_path, monkeypatch):
    assert probe_rules(tmp_path, monkeypatch, lambda solved: int(solved)) == []


def test_probe_flags_an_oracle_that_does_not_score_one(tmp_path, monkeypatch):
    assert probe_rules(tmp_path, monkeypatch, lambda solved: 0) == ["QA-HARNESS-101"]


def test_probe_flags_an_untouched_environment_that_scores(tmp_path, monkeypatch):
    assert probe_rules(tmp_path, monkeypatch, lambda solved: 1) == ["QA-HARNESS-102"]


def test_probe_skips_isolated_graders(tmp_path):
    from eval_qa import harbor_probe

    write_task(tmp_path, "isolated", separate=True)
    assert harbor_probe.probe_directory(tmp_path) == ([], 0)


def test_local_health_checks_and_lockfile_installs_are_not_unpinned_fetches(tmp_path):
    script = (
        "curl -sf http://localhost:3001/ >/dev/null\n"
        "npm ci --no-audit\n"
        "pip install -r requirements.txt\n"
    )
    write_task(tmp_path, "benign", test_sh=script)
    assert audit(tmp_path) == []


def test_nested_tasks_are_found_and_archive_and_ci_fixtures_are_ignored(tmp_path):
    write_task(tmp_path / "tasks" / "chemistry" / "kinetics", "real", separate=False)
    write_task(tmp_path / "archive", "retired", separate=False)
    write_task(
        tmp_path / "ci_checks" / "fixtures", "fail-baked", dockerfile=DOCKERFILE + "COPY tests /t\n"
    )
    finding = next(f for f in audit(tmp_path) if f.rule_id == "QA-HARNESS-001")
    assert [w["task"] for w in finding.witness["tasks"]] == ["real"]
    assert "QA-HARNESS-004" not in rules(audit(tmp_path))


def test_public_network_only_blocks_when_benchmark_eligible_is_declared_true(tmp_path):
    from eval_qa.checks.splits_leakage import audit_splits_and_leakage

    undeclared = write_task(tmp_path / "a", "t")
    undeclared.joinpath("task.toml").write_text('[environment]\nnetwork_mode = "public"\n')
    declared = write_task(tmp_path / "b", "t")
    declared.joinpath("task.toml").write_text(
        '[metadata]\nbenchmark_eligible = true\n[environment]\nnetwork_mode = "public"\n'
    )

    def sandbox_rules(root):
        found = audit_splits_and_leakage(None, SandboxSpec(harbor_export_dirs=[root]), Thresholds())
        return {f.rule_id for f in found}

    assert "QA-SANDBOX-001" not in sandbox_rules(tmp_path / "a")
    assert "QA-SANDBOX-001" in sandbox_rules(tmp_path / "b")


def test_dataset_manifest_limits_the_audit_to_published_tasks(tmp_path):
    write_task(tmp_path / "tasks" / "bio", "published", separate=False)
    write_task(tmp_path / "tasks" / "bio", "unpublished", separate=False)
    (tmp_path / "tasks" / "dataset.toml").write_text(
        '[[tasks]]\nname = "org/published"\ndigest = "sha256:0"\n', encoding="utf-8"
    )
    finding = next(f for f in audit(tmp_path) if f.rule_id == "QA-HARNESS-001")
    assert [w["task"] for w in finding.witness["tasks"]] == ["published"]


def test_oracle_client_shared_with_the_environment_is_not_an_answer_key(tmp_path):
    task = write_task(tmp_path, "oracle-service")
    client = "def query(url):\n    return fetch(url)\n" * 10
    (task / "environment" / "oracle_client.py").write_text(client, encoding="utf-8")
    (task / "tests" / "oracle_client.py").write_text(client, encoding="utf-8")
    assert audit(tmp_path) == []
