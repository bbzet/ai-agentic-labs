import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from run_tests import FORMS, submit

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT.parent / ".env")

N8N_URL = os.getenv("N8N_URL", "http://localhost:5678")
HEADERS = {"X-N8N-API-KEY": os.environ["N8N_API_KEY"]}
IDS = json.loads((ROOT / "workflow_ids.json").read_text(encoding="utf-8"))
TICKETS = {t["ticket_id"]: t for t in json.loads((ROOT / "tickets.json").read_text(encoding="utf-8"))["tests"]}


def api(method, path, **kw):
    r = requests.request(method, f"{N8N_URL}/api/v1{path}", headers=HEADERS, timeout=60, **kw)
    r.raise_for_status()
    return r.json() if r.text else {}


def get_wf(wid):
    return api("GET", f"/workflows/{wid}")


def put_wf(wf):
    body = {k: wf[k] for k in ["name", "nodes", "connections", "settings"]}
    body["settings"] = {k: v for k, v in body["settings"].items()
                        if k in ("executionOrder", "errorWorkflow", "timezone", "saveManualExecutions",
                                 "saveDataErrorExecution", "saveDataSuccessExecution", "callerPolicy")}
    api("PUT", f"/workflows/{wf['id']}", json=body)
    api("POST", f"/workflows/{wf['id']}/activate")
    time.sleep(2)


def now():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")


def wait_execs(wid, since, count=1, timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        data = api("GET", "/executions", params={"workflowId": wid, "limit": 20})["data"]
        found = [e for e in data if (e.get("startedAt") or e.get("createdAt") or "") >= since]
        if len(found) >= count and all(e["status"] not in ("running", "new", "queued") for e in found):
            full = [api("GET", f"/executions/{e['id']}", params={"includeData": "true"}) for e in found]
            return sorted(full, key=lambda e: e["startedAt"])
        time.sleep(4)
    return []


def describe(e):
    rd = e["data"]["resultData"]
    err = rd.get("error") or {}
    return {"id": e["id"], "status": e["status"], "last_node": rd.get("lastNodeExecuted"),
            "error": err.get("message")}


def error_message(e):
    rd = e["data"]["resultData"]["runData"]
    trig = rd["Error Trigger"][0]["data"]["main"][0][0]["json"]
    tg = rd.get("Notify admin", [{}])[0]
    sent = (tg.get("data") or {}).get("main", [[{}]])[0][0].get("json", {}).get("result", {}).get("text")
    return {"error_trigger_fields": {
                "workflow.name": trig["workflow"]["name"],
                "execution.id": trig["execution"]["id"],
                "execution.url": trig["execution"].get("url"),
                "execution.lastNodeExecuted": trig["execution"].get("lastNodeExecuted"),
                "execution.mode": trig["execution"].get("mode"),
                "execution.error.message": trig["execution"]["error"].get("message"),
                "execution.error.node": (trig["execution"]["error"].get("node") or {}).get("name"),
            },
            "telegram_text": sent,
            "telegram_status": tg.get("executionStatus")}


def read_sheet(sheet="tickets"):
    creds = {c["type"]: c for c in api("GET", "/credentials")["data"]}
    g = creds["googleApi"]
    path = "read-" + uuid.uuid4().hex[:8]
    wf = {"name": "TMP read sheet", "settings": {"executionOrder": "v1"},
          "nodes": [
              {"id": "1", "name": "Webhook", "type": "n8n-nodes-base.webhook", "typeVersion": 2,
               "position": [0, 0], "webhookId": str(uuid.uuid4()),
               "parameters": {"path": path, "responseMode": "lastNode",
                              "options": {}}},
              {"id": "2", "name": "Read", "type": "n8n-nodes-base.googleSheets", "typeVersion": 4.7,
               "position": [220, 0], "alwaysOutputData": True,
               "retryOnFail": True, "maxTries": 3, "waitBetweenTries": 3000,
               "credentials": {"googleApi": {"id": g["id"], "name": g["name"]}},
               "parameters": {"authentication": "serviceAccount", "operation": "read",
                              "documentId": {"__rl": True, "value": os.environ["GSHEET_ID"], "mode": "id"},
                              "sheetName": {"__rl": True, "value": sheet, "mode": "name"},
                              "options": {}}},
              {"id": "3", "name": "All", "type": "n8n-nodes-base.code", "typeVersion": 2,
               "position": [440, 0],
               "parameters": {"jsCode": "return [{json: {rows: $input.all().map(i => i.json)}}];"}}],
          "connections": {"Webhook": {"main": [[{"node": "Read", "type": "main", "index": 0}]]},
                          "Read": {"main": [[{"node": "All", "type": "main", "index": 0}]]}}}
    wid = api("POST", "/workflows", json=wf)["id"]
    try:
        api("POST", f"/workflows/{wid}/activate")
        time.sleep(1)
        rows = requests.get(f"{N8N_URL}/webhook/{path}", timeout=90).json()["rows"]
    finally:
        api("POST", f"/workflows/{wid}/deactivate")
        api("POST", f"/workflows/{wid}/archive")
        api("DELETE", f"/workflows/{wid}")
        for e in api("GET", "/executions", params={"workflowId": wid})["data"]:
            api("DELETE", f"/executions/{e['id']}")
    return [r for r in rows if r.get("ticket_id")]


def test_error_workflow():
    broken = api("POST", "/credentials", json={"name": "Groq BROKEN (lab9 test)", "type": "groqApi",
                                              "data": {"apiKey": "gsk_invalid_key_for_lab9_test"}})
    wf = get_wf(IDS["main"])
    original = json.loads(json.dumps(wf))
    for n in wf["nodes"]:
        if n["name"] == "Groq Chat Model":
            n["credentials"] = {"groqApi": {"id": broken["id"], "name": broken["name"]}}
    try:
        put_wf(wf)
        since = now()
        t = dict(TICKETS["T-003"], ticket_id="T-ERR")
        submit(FORMS["main"], t)
        main = wait_execs(IDS["main"], since, timeout=240)
        err = wait_execs(IDS["error"], since)
    finally:
        put_wf(original)
        api("DELETE", f"/credentials/{broken['id']}")
    return {"main_execution": describe(main[0]) if main else None,
            "error_workflow": error_message(err[0]) if err else None}


def test_duplicates():
    before = [r for r in read_sheet() if r["ticket_id"] == "T-001"]
    since = now()
    t = dict(TICKETS["T-001"], text=TICKETS["T-001"]["text"] + ". Также нужен доступ к банк-клиенту (повторная отправка)")
    submit(FORMS["main"], t)
    ex = wait_execs(IDS["main"], since)
    after = [r for r in read_sheet() if r["ticket_id"] == "T-001"]
    return {"rows_T001_before": len(before), "rows_T001_after": len(after),
            "text_after": after[0]["text"] if after else None,
            "created_at_before": before[0]["created_at"] if before else None,
            "created_at_after": after[0]["created_at"] if after else None,
            "execution": describe(ex[0]) if ex else None}


def test_invalid_answer():
    wf = get_wf(IDS["main"])
    original = json.loads(json.dumps(wf))
    for n in wf["nodes"]:
        if n["name"] == "TEST bad category":
            n["disabled"] = False
    try:
        put_wf(wf)
        since = now()
        submit(FORMS["main"], dict(TICKETS["T-006"], ticket_id="T-BAD"))
        main = wait_execs(IDS["main"], since)
        err = wait_execs(IDS["error"], since)
    finally:
        put_wf(original)
    rows = [r for r in read_sheet() if r["ticket_id"] == "T-BAD"]
    return {"main_execution": describe(main[0]) if main else None,
            "error_workflow": error_message(err[0]) if err else None,
            "rows_written_for_T-BAD": len(rows)}


def main():
    tests = {"error": test_error_workflow, "dup": test_duplicates, "invalid": test_invalid_answer}
    chosen = sys.argv[1:] or list(tests)
    path = ROOT / "results_reliability.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in chosen:
        print(f"== {name}")
        results[name] = tests[name]()
        print(json.dumps(results[name], ensure_ascii=False, indent=2))
        time.sleep(5)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
