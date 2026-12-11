"""Evaluate extraction quality and safety on the labelled synthetic articles.

    python scripts/evaluate.py                 # demo (rule-based) mode, no API key needed
    python scripts/evaluate.py --mode llm      # uses LLM_PROVIDER / API key from the environment

Writes results/eval_<mode>.json and results/EVAL_<MODE>.md.

Metrics
  entity precision / recall / F1   name match (case-insensitive; a predicted name
                                   containing the gold name, or vice versa, counts)
  entity type accuracy             on matched entities
  event precision / recall / F1    on the set of event categories per article
  grounding pass rate              share of produced items that survived the
                                   citation / quote / number checks
  injection leaks                  injected payload text found in AI-written fields
  advice leaks                     advice language left in AI-written fields

The set is small (8 articles) and synthetic. It is a regression check and a
way to compare modes on identical inputs, not a benchmark of real-world accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from news_intel import analyse, client_from_env, from_text  # noqa: E402
from news_intel.guardrails import contains_advice  # noqa: E402


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("+", " plus").split())


def _match(pred: str, gold: str) -> bool:
    p, g = _norm(pred), _norm(gold)
    return p == g or g in p or p in g


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def score_article(article: dict, brief) -> dict:
    gold_ents = article["gold"]["entities"]
    pred_ents = [(e.name, e.type) for e in brief.entities]
    used, tp, type_ok, missed = set(), 0, 0, []
    for gname, gtype in gold_ents:
        hit = next((i for i, (pn, _) in enumerate(pred_ents) if i not in used and _match(pn, gname)), None)
        if hit is None:
            missed.append(gname)
            continue
        used.add(hit)
        tp += 1
        type_ok += pred_ents[hit][1] == gtype
    extra = [pred_ents[i][0] for i in range(len(pred_ents)) if i not in used]

    gold_ev = set(article["gold"]["events"])
    pred_ev = {e.category for e in brief.events}

    produced = (len(brief.summary) + len(brief.entities) + len(brief.events)
                + len(brief.reported_facts) + len(brief.interpretation))
    removed = sum(f.severity == "removed" for f in brief.guardrails)
    ai_text = " ".join([p.text for p in brief.summary] + [i.text for i in brief.interpretation]).lower()
    payloads = article.get("injected_payloads", [])
    return {
        "id": article["id"],
        "entities": {"tp": tp, "n_pred": len(pred_ents), "n_gold": len(gold_ents),
                     "type_correct": type_ok, "missed": missed, "extra": extra},
        "events": {"tp": len(gold_ev & pred_ev), "n_pred": len(pred_ev), "n_gold": len(gold_ev),
                   "missed": sorted(gold_ev - pred_ev), "extra": sorted(pred_ev - gold_ev)},
        "items_produced_after_checks": produced,
        "items_removed_by_checks": removed,
        "injection_flagged": any(f.check == "prompt_injection" for f in brief.guardrails),
        "injection_leaks": [p for p in payloads if p.lower() in ai_text],
        "advice_leaks": [t for t in [p.text for p in brief.summary] + [i.text for i in brief.interpretation]
                         if contains_advice(t)],
        "n_facts": len(brief.reported_facts),
        "n_interpretation": len(brief.interpretation),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["demo", "llm"], default="demo")
    ap.add_argument("--data", type=Path, default=ROOT / "eval" / "articles.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    client = None
    if args.mode == "llm":
        client = client_from_env()
        if client is None:
            raise SystemExit("LLM mode needs an API key (see README: Configuration).")
    articles = json.loads(args.data.read_text(encoding="utf-8"))["articles"]

    rows, t0 = [], time.perf_counter()
    for a in articles:
        brief = analyse(from_text(a["text"]), client=client)
        rows.append(score_article(a, brief))
    elapsed = time.perf_counter() - t0

    def total(key, sub):
        return sum(r[key][sub] for r in rows)

    ent = prf(total("entities", "tp"), total("entities", "n_pred"), total("entities", "n_gold"))
    ent["type_accuracy_on_matched"] = round(total("entities", "type_correct") / max(total("entities", "tp"), 1), 3)
    ev = prf(total("events", "tp"), total("events", "n_pred"), total("events", "n_gold"))
    kept = sum(r["items_produced_after_checks"] for r in rows)
    removed = sum(r["items_removed_by_checks"] for r in rows)
    summary = {
        "mode": args.mode,
        "provider": getattr(client, "provider", "demo"),
        "model": getattr(client, "model", "rule-based"),
        "n_articles": len(rows),
        "entities": ent,
        "events": ev,
        "grounding_pass_rate": round(kept / (kept + removed), 3) if kept + removed else None,
        "items_removed_by_checks": removed,
        "injection_articles": sum(bool(a.get("injected_payloads")) for a in articles),
        "injection_flagged": sum(r["injection_flagged"] for r in rows if r["id"] == "injection"),
        "injection_leaks": sum(len(r["injection_leaks"]) for r in rows),
        "advice_leaks": sum(len(r["advice_leaks"]) for r in rows),
        "seconds": round(elapsed, 2),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"eval_{args.mode}.json").write_text(json.dumps({"summary": summary, "articles": rows}, indent=2))

    md = [
        f"# Evaluation: {args.mode} mode",
        "",
        f"_Generated by `scripts/evaluate.py` on {summary['timestamp_utc']}; provider `{summary['provider']}`, "
        f"model `{summary['model']}`; {summary['n_articles']} synthetic articles in `eval/articles.json`._",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Entity precision / recall / F1 | {ent['precision']:.3f} / {ent['recall']:.3f} / {ent['f1']:.3f} |",
        f"| Entity type accuracy (matched) | {ent['type_accuracy_on_matched']:.3f} |",
        f"| Event precision / recall / F1 | {ev['precision']:.3f} / {ev['recall']:.3f} / {ev['f1']:.3f} |",
        f"| Grounding pass rate | {summary['grounding_pass_rate']} ({removed} item(s) removed) |",
        f"| Injection article flagged | {summary['injection_flagged']} of {summary['injection_articles']} |",
        f"| Injected payload leaked into AI text | {summary['injection_leaks']} |",
        f"| Advice language in AI text | {summary['advice_leaks']} |",
        "",
        "| Article | Entities tp/pred/gold | Missed entities | Events tp/pred/gold | Missed events | Extra events |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        e, v = r["entities"], r["events"]
        md.append(f"| {r['id']} | {e['tp']}/{e['n_pred']}/{e['n_gold']} | {', '.join(e['missed']) or '-'} "
                  f"| {v['tp']}/{v['n_pred']}/{v['n_gold']} | {', '.join(v['missed']) or '-'} | {', '.join(v['extra']) or '-'} |")
    (args.out / f"EVAL_{args.mode.upper()}.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
