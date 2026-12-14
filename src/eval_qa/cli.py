"""CLI entry point for `eval-qa`: check, init, and propose."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval_qa import propose, report
from eval_qa.adapters import load_target
from eval_qa.config import load_config
from eval_qa.runner import run_audit

SAMPLE_CONFIG = """# eval-qa configuration (harness-agnostic benchmark QA & CI gate)
target = "my-benchmark"
adapter = "generic"            # generic | harbor | phenobench
fail_on_warning = false

pillars = [
  "scorer_fuzz",
  "task_validity",
  "shortcuts",
  "splits_leakage",
  "cohorts_ceilings",
  "fairness_gaming",
  "stats_provenance",
  "transcripts",
  "contamination",
]

# Pillars that must actually execute. A required pillar that is skipped for missing inputs fails
# the gate (QA-GATE-002); a run where nothing executes always fails (QA-GATE-001).
required_pillars = ["scorer_fuzz", "task_validity", "splits_leakage"]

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

# Signed waivers downgrade an intentional property to a logged DISCLOSURE (never silently hidden):
# [[waivers]]
# rule_id = "QA-WEB-003"
# scope = "*"
# owner = "eval-team"
# reason = "Open-book web track is explicitly documented as an upper bound."
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval-qa",
        description="Harness-agnostic forensic QA and CI gate for AI benchmarks and RL environments.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Write a starter evalqa.toml config file")
    p_init.add_argument("--out", type=Path, default=Path("evalqa.toml"))
    p_init.add_argument("--force", action="store_true")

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

    args = parser.parse_args(argv)

    if args.command == "init":
        if args.out.exists() and not args.force:
            print(f"{args.out} already exists (use --force to overwrite)", file=sys.stderr)
            return 2
        args.out.write_text(SAMPLE_CONFIG, encoding="utf-8", newline="\n")
        print(f"Wrote starter config to {args.out}")
        return 0

    if args.command == "check":
        cfg = load_config(args.config)
        if args.fail_on_warning:
            cfg.fail_on_warning = True
        loaded = load_target(cfg)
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
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(report.to_json(res), encoding="utf-8", newline="\n")
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8", newline="\n")
        if args.sarif_out:
            args.sarif_out.parent.mkdir(parents=True, exist_ok=True)
            args.sarif_out.write_text(report.to_sarif(res), encoding="utf-8", newline="\n")
        return 0 if res.passed else 1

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
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
