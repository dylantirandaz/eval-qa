"""CLI entry point for `eval-qa`: check, init, and propose."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval_qa import propose, report, selftest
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
            args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0 if selftest.selftest_passed(result) else 1

    if args.command == "init":
        if args.out.exists() and not args.force:
            print(f"{args.out} already exists (use --force to overwrite)", file=sys.stderr)
            return 2
        args.out.write_text(render_sample_config(args.type), encoding="utf-8", newline="\n")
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
