#!/usr/bin/env python3
"""Replay a stored agent decision through the CURRENT prompt + structurally diff.

The standing problem: prompt/CoT edits here can't be backtested, so changes get
argued, not measured. This tool re-runs a REAL historical decision (its exact
stored `input_message` from agent_logs) through today's prompt + model and shows
what changed — turning "I think this prompt is better" into "here's how it moves
the actual decision on N real inputs".

Usage:
  # see what WOULD replay (no LLM call, no cost):
  python scripts/replay_decision.py --agent portfolio_manager --no-llm
  # replay the 3 most recent PM decisions through the current prompt:
  python scripts/replay_decision.py --agent portfolio_manager --limit 3
  # replay one specific run:
  python scripts/replay_decision.py --agent portfolio_manager --run-id run-2abb7835

  # macro_analyst inputs stored before the 2026-12 freshness change are in
  # the OLD format (no daily freshness, "(stale 29d)" monthly tags). Replay
  # them through the new prompt only after re-rendering the indicator
  # section into the current format (fetches 5 FRED daily series once, to
  # date each daily value; add --no-fred-match to skip that):
  python scripts/replay_decision.py --agent macro_analyst --limit 60 --rerender-macro
  python scripts/replay_decision.py --agent macro_analyst --rerender-macro --no-llm \
      --dump-dir /tmp/macro-rerendered      # inspect the rewritten inputs, no LLM

Re-running calls the live LLM (tokens + non-deterministic). It needs the same
.env keys the system uses. Supported agents: portfolio_manager, risk_manager,
macro_analyst, tech_analyst, evening_analyst, position_reviewer.
"""
import argparse
import importlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.replay import diff_macro, diff_pm_targets, load_decisions, replay_decision

# agent_name (as in agent_logs) -> (module, class, config base key)
_AGENT_FACTORY = {
    "portfolio_manager": ("src.agents.portfolio_manager", "PortfolioManagerAgent", "portfolio_manager"),
    "risk_manager":      ("src.agents.risk_manager", "RiskManagerAgent", "risk_manager"),
    "macro_analyst":     ("src.agents.macro_analyst", "MacroAnalystAgent", "macro_analyst"),
    "tech_analyst":      ("src.agents.tech_analyst", "TechAnalystAgent", "tech_analyst"),
    "evening_analyst":   ("src.agents.evening_analyst", "EveningAnalystAgent", "evening_analyst"),
    "position_reviewer": ("src.agents.position_reviewer", "PositionReviewerAgent", "position_reviewer"),
}


def build_agent(agent_name: str, config):
    from src.agents.base import _is_deepseek_model, _is_openai_model
    if agent_name not in _AGENT_FACTORY:
        raise SystemExit(
            f"replay not wired for agent {agent_name!r}; supported: {sorted(_AGENT_FACTORY)}"
        )
    mod, cls, base = _AGENT_FACTORY[agent_name]
    Cls = getattr(importlib.import_module(mod), cls)
    model = getattr(config.llm, f"{base}_model")
    max_tokens = getattr(config.llm, f"{base}_max_tokens", None) or config.llm.max_tokens
    if _is_deepseek_model(model):
        key = config.api_keys.deepseek
    elif _is_openai_model(model):
        key = config.api_keys.openai
    else:
        key = config.api_keys.anthropic
    fallback = config.llm.get_fallback_model(base)
    if fallback is None:
        fb_key = config.api_keys.anthropic
    elif _is_deepseek_model(fallback):
        fb_key = config.api_keys.deepseek
    elif _is_openai_model(fallback):
        fb_key = config.api_keys.openai
    else:
        fb_key = config.api_keys.anthropic
    # Same per-agent effort as production so a replay reflects the live
    # model configuration, not just the prompt.
    effort = getattr(config.llm, f"{base}_effort", None)
    return Cls(api_key=key, model=model, max_tokens=max_tokens,
               fallback_model=fallback, fallback_api_key=fb_key, effort=effort)


def _run_date(timestamp: str):
    """agent_logs timestamps are UTC → the ET trading date of the run."""
    from datetime import datetime, timezone
    from src.trading_calendar import to_et
    ts = datetime.fromisoformat(timestamp)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return to_et(ts).date()


def _fred_history(config, decisions) -> dict:
    """One FRED fetch per daily series covering every replayed run, used to
    date each stored daily value. Failures just drop to the fallbacks."""
    import pandas as pd
    from src.data.macro import MacroDataProvider
    from src.replay_macro import DAILY_SERIES_IDS
    start = min(_run_date(d.timestamp) for d in decisions) - pd.Timedelta(days=45)
    provider = MacroDataProvider(api_key=config.api_keys.fred, cache_path=None)
    out = {}
    for sid in DAILY_SERIES_IDS:
        s = provider._safe_get_series(sid, observation_start=pd.Timestamp(start))
        if len(s):
            out[sid] = s
    print(f"FRED history for value matching: {sorted(out)}")
    return out


def _rerender(decisions, history, dump_dir):
    from src.replay_macro import rerender_macro_input
    summaries = {}
    tally: dict[str, int] = {}
    for d in decisions:
        r = rerender_macro_input(d.input_message, _run_date(d.timestamp), history)
        if r.changed:
            d.input_message = r.message
            summaries[id(d)] = r.macro_summary
        for key, method in r.methods.items():
            tally[f"{key}:{method}"] = tally.get(f"{key}:{method}", 0) + 1
        print(f"  {d.timestamp}  rerendered={r.changed}  {r.note or r.methods}")
        if dump_dir:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            (Path(dump_dir) / f"{d.run_id or d.timestamp}.md").write_text(d.input_message)
    print(f"Freshness reconstruction methods: {json.dumps(tally, sort_keys=True)}")
    print("  (fred-match = dated by value against FRED history; old-tag = inverted the "
          "old '(stale Nd)' tag; assumed = modal 2-bd morning lag)\n")
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="portfolio_manager")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--no-llm", action="store_true",
                    help="don't call the LLM; just list which decisions would replay")
    ap.add_argument("--db", default="data/quant_agent.db")
    ap.add_argument("--config", default="config/settings.yaml")
    ap.add_argument("--rerender-macro", action="store_true",
                    help="macro_analyst only: rewrite each stored input's indicator "
                         "section into the CURRENT format before replaying")
    ap.add_argument("--no-fred-match", action="store_true",
                    help="with --rerender-macro: do not fetch FRED history; date daily "
                         "series from old stale tags or the assumed 2-bd lag")
    ap.add_argument("--dump-dir", default=None,
                    help="with --rerender-macro: write each rewritten input here")
    args = ap.parse_args()
    if args.rerender_macro and args.agent != "macro_analyst":
        raise SystemExit("--rerender-macro only applies to --agent macro_analyst")

    conn = sqlite3.connect(args.db, uri=args.db.startswith("file:"))
    decisions = load_decisions(conn, args.agent, limit=args.limit, run_id=args.run_id)
    if not decisions:
        print(f"No replayable stored decisions for agent={args.agent!r} "
              f"(need a non-empty input_message).")
        return
    print(f"Loaded {len(decisions)} stored {args.agent} decision(s), newest first.")

    config = None
    summaries: dict = {}
    if args.rerender_macro:
        history = {}
        if not args.no_fred_match:
            config = load_config(Path(args.config))
            history = _fred_history(config, decisions)
        summaries = _rerender(decisions, history, args.dump_dir)
    elif args.agent == "macro_analyst":
        print("!! macro_analyst inputs stored before the 2026-12 freshness change are in "
              "the OLD format; replaying them unchanged measures the new prompt on the "
              "old format. Use --rerender-macro.")

    if args.no_llm:
        for d in decisions:
            print(f"  {d.timestamp}  run={(d.run_id or '')[:18]:18}  orig_model={d.model:18}  "
                  f"input={len(d.input_message)}c  response={len(d.full_response)}c")
        print("\n(--no-llm: not calling the model. Drop the flag to replay through the current prompt.)")
        return

    config = config or load_config(Path(args.config))
    agent = build_agent(args.agent, config)
    print(f"Replaying through CURRENT prompt + model={agent.model}\n")

    for d in decisions:
        print(f"=== {args.agent} @ {d.timestamp}  (orig model {d.model} → now {agent.model}) ===")
        try:
            result = replay_decision(agent, d.input_message)
        except Exception as e:  # noqa: BLE001 — operator tool; surface, don't crash the batch
            print(f"  replay FAILED: {type(e).__name__}: {e}\n")
            continue
        if result.model != agent.model:
            print(f"  !! answered by FAILOVER model {result.model}, not {agent.model} — "
                  "this diff does not reflect the configured model")
        if args.agent == "portfolio_manager":
            diff = diff_pm_targets(d.full_response, result.raw_text)
            tag = "MATERIALLY DIFFERENT" if diff["materially_different"] else "same decision shape"
            print(f"  → {tag}  (old {diff['old_n']} targets → new {diff['new_n']})  "
                  f"cost={result.cost_usd}  truncated={result.truncated}")
            print(json.dumps({k: v for k, v in diff.items()
                              if k in ("added", "removed", "changed")}, indent=2, default=str))
        elif args.agent == "macro_analyst":
            diff = diff_macro(d.full_response, result.raw_text, summaries.get(id(d)))
            tag = "MATERIALLY DIFFERENT" if diff["materially_different"] else "same call"
            gated = " (current code gates applied)" if id(d) in summaries else ""
            print(f"  → {tag}{gated}  cost={result.cost_usd}  truncated={result.truncated}")
            print(json.dumps({"old": diff["old"], "new": diff["new"]}, default=str))
        else:
            old_ok = result.parse_json() is not None
            print(f"  old {len(d.full_response)}c → new {len(result.raw_text)}c  "
                  f"parse_ok={old_ok}  cost={result.cost_usd}  truncated={result.truncated}")
        print()


if __name__ == "__main__":
    main()
