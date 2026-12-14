"""CLI entry point for `eval-qa`: check, audit, attest, verify-attestation, init, propose, selftest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval_qa import attest, autodiscover, propose, report, selftest
from eval_qa.adapters import load_target
from eval_qa.config import PILLARS, AuditConfig, load_config
from eval_qa.llm import DEFAULT_API_KEY_ENV, DEFAULT_API_URL, make_http_judge
from eval_qa.profiles import PROFILES, get_profile
from eval_qa.runner import run_audit
from eval_qa.schema import RunBundle

SAMPLE_CONFIG_TEMPLATE = """# eval-qa configuration (harness-agnostic benchmark QA & CI gate)
target = "my-benchmark"
adapter = "generic"            # generic | harbor | phenobench
fail_on_warning = false

pillars = [
{pillar_lines}
]

{type_block}
[options]
# items_jsonl = "data/items.jsonl"
# trials_jsonl = "runs/trials.jsonl"
# allowed_signal_fields = ["question_text", "sequence"]
# forbidden_visible_keys = ["label", "answer", "ground_truth"]
# public_dirs = ["data/public"]
# compose_files = ["docker-compose.yml"]
# canary_guid = "REPLACE-WITH-YOUR-CANARY-GUID"

[thresholds]
shortcut_min_logloss_gain = 0.03
shortcut_min_auroc_gain = 0.05
ceiling_exceed_rate_blocker = 0.05
query_budget_ratio_blocker = 1.5

# Optional LLM transcript judge, used only with `eval-qa check --llm-judge`. Its findings stay at
# WARNING until it agrees with your human labels (calibration_jsonl) on enough trials.
# [judge]
# model = "anthropic/claude-sonnet-4.5"
# calibration_jsonl = "runs/human_labels.jsonl"   # {"model", "item_id", "trial_index", "category"}

# Signed waivers downgrade an intentional property to a logged DISCLOSURE (never silently hidden):
# [[waivers]]
# rule_id = "QA-WEB-003"
# scope = "*"
# owner = "eval-team"
# reason = "Open-book web track is explicitly documented as an upper bound."
"""


UNTYPED_BLOCK = """# Pillars that must actually execute. A required pillar that is skipped for missing inputs fails
# the gate (QA-GATE-002); a run where nothing executes always fails (QA-GATE-001).
# Or set eval_type (mcq, short_answer, code, agentic, llm_judge, pairwise, forecasting) to get
# that type's required pillars and a coverage table of which error classes were checked.
required_pillars = ["scorer_fuzz", "task_validity", "splits_leakage"]
"""


def render_sample_config(eval_type: str | None = None) -> str:
    if eval_type is None:
        type_block = UNTYPED_BLOCK
    else:
        profile = get_profile(eval_type)
        type_block = (
            f"# {profile.description}. Sets required pillars "
            f"{list(profile.required_pillars)} and reports per-error-class coverage.\n"
            f'eval_type = "{eval_type}"\n'
        )
    pillar_lines = "\n".join(f'  "{p}",' for p in PILLARS)
    return SAMPLE_CONFIG_TEMPLATE.replace("{pillar_lines}", pillar_lines).replace(
        "{type_block}", type_block
    )


def attach_judge(cfg: AuditConfig, runs: RunBundle | None) -> None:
    """Wire the configured LLM transcript judge and its human calibration labels into `runs`."""
    if runs is None:
        raise SystemExit("--llm-judge needs run trials (trials_jsonl)")
    if not cfg.judge.get("model"):
        raise SystemExit("--llm-judge needs a [judge] table with a model in the config")
    runs.judge_fn = make_http_judge(
        str(cfg.judge["model"]),
        api_url=str(cfg.judge.get("api_url", DEFAULT_API_URL)),
        api_key_env=str(cfg.judge.get("api_key_env", DEFAULT_API_KEY_ENV)),
    )
    labels_path = cfg.judge.get("calibration_jsonl")
    if labels_path:
        path = Path(labels_path)
        path = path if path.is_absolute() else cfg.base_dir / path
        runs.judge_calibration = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _parse_expected_artifacts(raw_items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in raw_items:
        name, sep, digest = entry.partition("=")
        if not sep or not name.strip() or not digest.strip():
            raise ValueError(f"--expected-artifact must use NAME=SHA256 format, got {entry!r}")
        parsed[name.strip()] = digest.strip()
    return parsed


def _run_harbor_probe(args: argparse.Namespace) -> int:
    from eval_qa.harbor_probe import probe_directory

    findings, probed = probe_directory(
        args.path, only=set(args.task) or None, keep_images=args.keep_images
    )
    print(f"probed {probed} task(s) with a shared-container grader")
    for finding in findings:
        print(f"{finding.severity.value} {finding.rule_id} {finding.summary}")
    if args.json_out:
        _write_text(args.json_out, json.dumps([f.to_dict() for f in findings], indent=2) + "\n")
    return 1 if any(f.severity.value == "BLOCKER" for f in findings) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval-qa",
        description="Harness-agnostic forensic QA and CI gate for AI benchmarks and RL environments.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Write a starter evalqa.toml config file")
    p_init.add_argument("--out", type=Path, default=Path("evalqa.toml"))
    p_init.add_argument("--force", action="store_true")
    p_init.add_argument("--type", choices=sorted(PROFILES), help="Eval type profile to start from")

    p_check = sub.add_parser("check", help="Run deterministic + statistical QA audit")
    p_check.add_argument(
        "-c", "--config", type=Path, default=Path("evalqa.toml"), help="Path to evalqa.toml"
    )
    p_check.add_argument("--json-out", type=Path, help="Write machine-readable JSON report")
    p_check.add_argument("--md-out", type=Path, help="Write Markdown summary report")
    p_check.add_argument("--sarif-out", type=Path, help="Write SARIF 2.1.0 report for GitHub CI")
    p_check.add_argument(
        "--fail-on-warning", action="store_true", help="Treat warnings as CI gate failures"
    )
    p_check.add_argument(
        "--llm-judge",
        action="store_true",
        help="Run the [judge] LLM over transcripts (costs API calls; off by default)",
    )

    p_audit = sub.add_parser(
        "audit",
        help="Zero-config public repo auditor: auto-discovers benchmark layout and prints Coverage Scorecard",
    )
    p_audit.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Path to a benchmark repo, Harbor export dir, or evalqa.toml (default: .)",
    )
    p_audit.add_argument("--items", type=Path, help="Optional items JSONL file overlay")
    p_audit.add_argument("--trials", type=Path, help="Optional trials JSONL file overlay")
    p_audit.add_argument("--canary", help="Optional benchmark canary GUID to verify")
    p_audit.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Interpret primary score in --trials as lower-is-better",
    )
    p_audit.add_argument(
        "--fail-on-warning", action="store_true", help="Treat warnings as gate failures"
    )
    p_audit.add_argument("--json-out", type=Path, help="Write full JSON AuditReport")
    p_audit.add_argument("--md-out", type=Path, help="Write Markdown Coverage Scorecard + report")
    p_audit.add_argument("--sarif-out", type=Path, help="Write SARIF 2.1.0 report")
    p_audit.add_argument(
        "--attest-out", type=Path, help="Write strictly sanitized attestation.json receipt"
    )

    p_attest = sub.add_parser(
        "attest",
        help="Audit locally and emit a zero-leakage, tamper-evident attestation.json receipt",
    )
    p_attest.add_argument(
        "-c", "--config", type=Path, default=Path("evalqa.toml"), help="Path to evalqa.toml"
    )
    p_attest.add_argument(
        "--out",
        type=Path,
        default=Path("attestation.json"),
        help="Output path for sanitized attestation receipt (default: attestation.json)",
    )
    p_attest.add_argument(
        "--scorecard-out", type=Path, help="Optional Markdown Coverage Scorecard output path"
    )
    p_attest.add_argument(
        "--artifacts",
        nargs="*",
        type=Path,
        default=[],
        help="Additional file paths whose SHA-256 hashes should be recorded in the receipt",
    )
    p_attest.add_argument(
        "--fail-on-warning", action="store_true", help="Treat warnings as gate failures"
    )
    p_attest.add_argument(
        "--llm-judge",
        action="store_true",
        help="Run the [judge] LLM over transcripts (costs API calls; off by default)",
    )

    p_verify = sub.add_parser(
        "verify-attestation",
        help="Verify tamper integrity and pillar coverage of a published attestation.json receipt",
    )
    p_verify.add_argument("receipt_json", type=Path, help="Path to attestation.json")
    p_verify.add_argument(
        "--require-pillar",
        action="append",
        default=[],
        help="Require this pillar to have status PASS (repeatable)",
    )
    p_verify.add_argument(
        "--expected-commit", help="Require the receipt's git commit to match this SHA or prefix"
    )
    p_verify.add_argument(
        "--min-verified",
        type=int,
        default=1,
        help="Minimum number of verified (non-UNVERIFIED) pillars required (default: 1)",
    )
    p_verify.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow attestations generated from a dirty git working tree",
    )
    p_verify.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Reject receipts that contain any warning findings",
    )
    p_verify.add_argument(
        "--expected-artifact",
        action="append",
        default=[],
        help="Require recorded artifact SHA-256 in NAME=SHA256 format (repeatable)",
    )

    p_prop = sub.add_parser(
        "propose", help="Generate remediation plan or optional LLM fix proposals"
    )
    p_prop.add_argument("report_json", type=Path, help="Path to report.json from `eval-qa check`")
    p_prop.add_argument("--out", type=Path, help="Write remediation markdown to file")
    p_prop.add_argument(
        "--llm", action="store_true", help="Call an LLM API to draft concrete patches"
    )
    p_prop.add_argument("--model", default="anthropic/claude-sonnet-4-5")
    p_prop.add_argument("--api-url", default="https://openrouter.ai/api/v1/chat/completions")
    p_prop.add_argument("--api-key-env", default="OPENROUTER_API_KEY")

    p_probe = sub.add_parser(
        "harbor-probe",
        help="Docker-run each Harbor task's oracle and an untouched environment through its grader",
    )
    p_probe.add_argument("path", type=Path, help="Harbor task directory or a repo with tasks/")
    p_probe.add_argument(
        "--task", action="append", default=[], help="Probe only this task (repeatable)"
    )
    p_probe.add_argument("--keep-images", action="store_true", help="Do not delete built images")
    p_probe.add_argument("--json-out", type=Path)

    p_self = sub.add_parser(
        "selftest", help="Measure eval-qa recall on its seeded-defect corpus and null FP rate"
    )
    p_self.add_argument("--null-seeds", type=int, default=100)
    p_self.add_argument("--json-out", type=Path)

    args = parser.parse_args(argv)

    if args.command == "selftest":
        result = selftest.run_selftest(null_seeds=args.null_seeds)
        print(selftest.format_selftest(result))
        if args.json_out:
            _write_text(args.json_out, json.dumps(result, indent=2) + "\n")
        return 0 if selftest.selftest_passed(result) else 1

    if args.command == "harbor-probe":
        return _run_harbor_probe(args)

    if args.command == "init":
        if args.out.exists() and not args.force:
            print(f"{args.out} already exists (use --force to overwrite)", file=sys.stderr)
            return 2
        _write_text(args.out, render_sample_config(args.type))
        print(f"Wrote starter config to {args.out}")
        return 0

    if args.command == "check":
        cfg = load_config(args.config)
        if args.fail_on_warning:
            cfg.fail_on_warning = True
        loaded = load_target(cfg)
        if args.llm_judge:
            attach_judge(cfg, loaded.get("runs"))
        res = run_audit(
            target=cfg.target,
            dataset=loaded.get("dataset"),
            scorers=loaded.get("scorers"),
            runs=loaded.get("runs"),
            sandbox=loaded.get("sandbox"),
            tasks=loaded.get("tasks"),
            config=cfg,
        )
        md = report.to_markdown(res)
        print(md)
        if args.json_out:
            _write_text(args.json_out, report.to_json(res))
        if args.md_out:
            _write_text(args.md_out, md)
        if args.sarif_out:
            _write_text(args.sarif_out, report.to_sarif(res))
        return 0 if res.passed else 1

    if args.command == "audit":
        try:
            disc = autodiscover.discover_target(
                args.path,
                items_jsonl=args.items,
                trials_jsonl=args.trials,
                canary_guid=args.canary,
                higher_is_better=not args.lower_is_better,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.fail_on_warning:
            disc.config.fail_on_warning = True
        res = run_audit(
            target=disc.config.target,
            dataset=disc.loaded.get("dataset"),
            scorers=disc.loaded.get("scorers"),
            runs=disc.loaded.get("runs"),
            sandbox=disc.loaded.get("sandbox"),
            tasks=disc.loaded.get("tasks"),
            config=disc.config,
        )
        receipt = attest.build_attestation(
            res, repo_dir=disc.repo_dir, artifact_paths=disc.artifact_paths
        )
        scorecard = attest.render_scorecard_markdown(receipt)
        full_md = scorecard
        if res.findings:
            full_md = f"{scorecard}\n---\n\n{report.to_markdown(res)}"
        print(f"[eval-qa audit] discovery_mode={disc.mode}")
        print(full_md)
        if args.json_out:
            _write_text(args.json_out, report.to_json(res))
        if args.md_out:
            _write_text(args.md_out, full_md)
        if args.sarif_out:
            _write_text(args.sarif_out, report.to_sarif(res))
        if args.attest_out:
            _write_text(
                args.attest_out,
                json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            )
        return 0 if res.passed else 1

    if args.command == "attest":
        cfg_path = args.config.resolve()
        cfg = load_config(cfg_path)
        if args.fail_on_warning:
            cfg.fail_on_warning = True
        loaded = load_target(cfg)
        if args.llm_judge:
            attach_judge(cfg, loaded.get("runs"))
        res = run_audit(
            target=cfg.target,
            dataset=loaded.get("dataset"),
            scorers=loaded.get("scorers"),
            runs=loaded.get("runs"),
            sandbox=loaded.get("sandbox"),
            tasks=loaded.get("tasks"),
            config=cfg,
        )
        artifact_paths = autodiscover.collect_artifact_paths(
            cfg, loaded, config_path=cfg_path, extra_paths=list(args.artifacts)
        )
        receipt = attest.build_attestation(
            res, repo_dir=cfg.base_dir, artifact_paths=artifact_paths
        )
        _write_text(
            args.out,
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        scorecard = attest.render_scorecard_markdown(receipt)
        print(scorecard)
        print(f"Wrote sanitized attestation receipt to {args.out}")
        if args.scorecard_out:
            _write_text(args.scorecard_out, scorecard)
        return 0 if res.passed else 1

    if args.command == "verify-attestation":
        try:
            receipt = json.loads(args.receipt_json.read_text(encoding="utf-8"))
            expected_artifacts = _parse_expected_artifacts(args.expected_artifact)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 1

        problems = attest.verify_attestation(
            receipt,
            required_pillars=args.require_pillar,
            expected_commit=args.expected_commit,
            allow_dirty=args.allow_dirty,
            min_verified_pillars=args.min_verified,
            expected_artifacts=expected_artifacts or None,
            fail_on_warning=args.fail_on_warning,
        )
        if problems:
            print("INVALID attestation receipt:")
            for p in problems:
                print(f"- {p}")
            return 1

        cov = receipt.get("coverage") or {}
        commit = (receipt.get("git") or {}).get("commit") or "unknown"
        digest = str(receipt.get("receipt_sha256") or "")[:12]
        print(
            f"VALID: {receipt.get('target', 'benchmark')} "
            f"({cov.get('verified_pillars', 0)}/{cov.get('total_pillars', 0)} pillars verified, "
            f"commit={commit}, receipt={digest}...)"
        )
        return 0

    if args.command == "propose":
        data = json.loads(args.report_json.read_text(encoding="utf-8"))
        text = (
            propose.propose_with_llm(
                data, model=args.model, api_url=args.api_url, api_key_env=args.api_key_env
            )
            if args.llm
            else propose.build_plan(data)
        )
        if args.out:
            _write_text(args.out, text)
        else:
            print(text)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
