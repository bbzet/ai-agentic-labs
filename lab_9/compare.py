import json
import statistics
from pathlib import Path

from reliability_tests import api

ROOT = Path(__file__).resolve().parent
INTEGRATIONS = {"Sheets: auto", "Sheets: needs_review", "Sheets: review result",
                "Telegram: auto", "Telegram: needs review", "Telegram: ask human"}
SUB_NODES = {"Groq Chat Model", "Structured Output Parser", "registry_tickets"}


def load(*names):
    rows = {}
    for n in names:
        for r in json.loads((ROOT / n).read_text(encoding="utf-8")):
            rows[r["ticket_id"]] = r
    return [rows[k] for k in sorted(rows)]


def timings(r):
    e = api("GET", f"/executions/{r['execution_id']}", params={"includeData": "true"})
    rd = e["data"]["resultData"]["runData"]
    groq = sum(x["executionTime"] for x in rd.get("Groq Chat Model", [])) / 1000
    groq_calls = len(rd.get("Groq Chat Model", []))
    core = sum(x["executionTime"] for n, v in rd.items()
               if n not in INTEGRATIONS | SUB_NODES for x in v) / 1000
    if "registry_tickets" in rd:
        core += sum(x["executionTime"] for x in rd["registry_tickets"]) / 1000
    total = r["wall_seconds"] if r["wall_seconds"] is not None else r["workflow_seconds"]
    return {"groq_s": groq, "groq_calls": groq_calls, "core_s": core, "total_s": total}


def summary(rows):
    t = [timings(r) for r in rows]
    tot = [x["total_s"] for x in t]
    core = [x["core_s"] for x in t]
    return {
        "category_ok": sum(bool(r["category_ok"]) for r in rows),
        "priority_ok": sum(bool(r["priority_ok"]) for r in rows),
        "n": len(rows),
        "total_mean": statistics.mean(tot), "total_median": statistics.median(tot),
        "core_mean": statistics.mean(core), "core_median": statistics.median(core),
        "groq_calls": sum(x["groq_calls"] for x in t),
        "tool_calls": sum(r["tools_called"] or 0 for r in rows),
        "tickets_with_tool": sum(1 for r in rows if r["tools_called"]),
        "related": [f"{r['ticket_id']}→{r['related_ticket']}" for r in rows if r["related_ticket"]],
        "format_errors": sum(1 for r in rows if r["branch"] in ("invalid", "-")),
        "needs_review": [r["ticket_id"] for r in rows if r["branch"] == "needs_review"],
    }


def main():
    result = {
        "workflow": summary(load("results_main_rerun.json", "results_main_t009.json")),
        "agent": summary(load("results_agent.json")),
    }
    (ROOT / "results_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
