import argparse
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT.parent / ".env")

N8N_URL = os.getenv("N8N_URL", "http://localhost:5678")
HEADERS = {"X-N8N-API-KEY": os.environ["N8N_API_KEY"]}
FORMS = {"main": "helpdesk-zamirbekov", "agent": "helpdesk-agent-zamirbekov"}
WAIT_NODES = {"Telegram: ask human", "Sheets: review result"}
SUB_NODES = {"Groq Chat Model", "Structured Output Parser", "registry_tickets"}


def submit(path, t):
    data = {"field-0": t["ticket_id"], "field-1": t["sender"],
            "field-2": t["subject"], "field-3": t["text"]}
    r = requests.post(f"{N8N_URL}/form/{path}", files={k: (None, v) for k, v in data.items()},
                      timeout=120)
    return r.status_code


def executions(workflow_id, since):
    r = requests.get(f"{N8N_URL}/api/v1/executions", headers=HEADERS, timeout=60,
                     params={"workflowId": workflow_id, "limit": 100})
    r.raise_for_status()
    found = [e for e in r.json()["data"] if (e.get("startedAt") or e.get("createdAt") or "") >= since]
    if any(e["status"] in ("running", "new", "queued") for e in found):
        return found
    return [requests.get(f"{N8N_URL}/api/v1/executions/{e['id']}", headers=HEADERS, timeout=60,
                         params={"includeData": "true"}).json() for e in found]


def out(run_data, name):
    try:
        return run_data[name][0]["data"]["main"][0][0]["json"]
    except (KeyError, IndexError, TypeError):
        return None


def summarize(e):
    rd = e.get("data", {}).get("resultData", {}).get("runData", {})
    prep = out(rd, "Prepare") or {}
    res = out(rd, "Merge LLM result") or {}
    if "Stop: invalid LLM answer" in rd:
        branch = "invalid"
    elif "Sheets: auto" in rd:
        branch = "auto"
    elif "Sheets: needs_review" in rd:
        branch = "needs_review"
    else:
        branch = "-"
    llm_node = "AI Agent" if "AI Agent" in rd else "Classify ticket"
    llm_ms = sum(r.get("executionTime", 0) for r in rd.get(llm_node, []))
    work_ms = sum(r.get("executionTime", 0) for n, runs in rd.items()
                  if n not in WAIT_NODES | SUB_NODES for r in runs)
    err = e.get("data", {}).get("resultData", {}).get("error")
    wall = None
    if e.get("stoppedAt") and e["status"] != "waiting":
        fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
        wall = round((datetime.strptime(e["stoppedAt"], fmt) - datetime.strptime(e["startedAt"], fmt)).total_seconds(), 2)
    return {
        "execution_id": e["id"],
        "status": e["status"],
        "ticket_id": prep.get("ticket_id"),
        "category": res.get("category"),
        "priority": res.get("priority"),
        "confidence": res.get("confidence"),
        "summary": res.get("summary"),
        "related_ticket": res.get("related_ticket"),
        "tools_called": res.get("tools_called"),
        "branch": branch,
        "llm_seconds": round(llm_ms / 1000, 2),
        "workflow_seconds": round(work_ms / 1000, 2),
        "wall_seconds": wall,
        "error": (err or {}).get("message"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["main", "agent"], default="main")
    ap.add_argument("--set", choices=["tests", "history"], default="tests")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--pause", type=float, default=8)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ids = json.loads((ROOT / "workflow_ids.json").read_text(encoding="utf-8"))
    tickets = json.loads((ROOT / "tickets.json").read_text(encoding="utf-8"))[args.set]
    if args.ids:
        tickets = [t for t in tickets if t["ticket_id"] in args.ids]

    since = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
    for t in tickets:
        code = submit(FORMS[args.target], t)
        print(f"{t['ticket_id']}: form -> {code}")
        time.sleep(args.pause)

    deadline = time.time() + 300
    while True:
        found = executions(ids[args.target], since)
        busy = [e for e in found if e["status"] in ("running", "new", "queued")]
        if len(found) >= len(tickets) and not busy or time.time() > deadline:
            break
        time.sleep(5)

    rows = {}
    for e in sorted(found, key=lambda e: e["startedAt"]):
        s = summarize(e)
        rows[s["ticket_id"] or s["execution_id"]] = s
    expected = {t["ticket_id"]: t for t in tickets}
    results = []
    for tid, s in rows.items():
        exp = expected.get(tid, {})
        s["expected_category"] = exp.get("expected_category")
        s["expected_priority"] = exp.get("expected_priority")
        s["category_ok"] = s["category"] == s["expected_category"] if exp.get("expected_category") else None
        s["priority_ok"] = s["priority"] == s["expected_priority"] if exp.get("expected_priority") else None
        results.append(s)

    name = f"results_{args.target}{('_' + args.tag) if args.tag else ''}.json"
    (ROOT / name).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| ID | Категория (ожид.) | Приоритет (ожид.) | conf | Ветка | related | tools | LLM, с | Всего, с | Статус |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in results:
        mark = lambda ok: "" if ok is None else (" ✓" if ok else " ✗")
        print(f"| {s['ticket_id']} | {s['category']} ({s['expected_category']}){mark(s['category_ok'])} "
              f"| {s['priority']} ({s['expected_priority']}){mark(s['priority_ok'])} | {s['confidence']} "
              f"| {s['branch']} | {s['related_ticket'] or ''} | {s['tools_called'] if s['tools_called'] is not None else ''} "
              f"| {s['llm_seconds']} | {s['wall_seconds'] if s['wall_seconds'] is not None else str(s['workflow_seconds']) + '*'} | {s['status']} |")
    scored = [s for s in results if s["category_ok"] is not None]
    if scored:
        print(f"\nКатегории: {sum(s['category_ok'] for s in scored)}/{len(scored)}, "
              f"приоритеты: {sum(s['priority_ok'] for s in scored)}/{len(scored)}, "
              f"среднее время LLM: {statistics.mean(s['llm_seconds'] for s in scored):.2f} с, "
              f"среднее время workflow без ожидания человека: "
              f"{statistics.mean(s['workflow_seconds'] for s in scored):.2f} с")
    print(f"Сохранено: {name}")


if __name__ == "__main__":
    main()
