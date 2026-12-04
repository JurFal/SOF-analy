import json
import sys
from collections import Counter

meta = {}
hosts = Counter()
executors = {}
errors = Counter()
stages = set()
for line in sys.stdin:
    try:
        row = json.loads(line)
    except (ValueError, UnicodeError):
        continue
    event = row.get("Event")
    if event == "SparkListenerLogStart":
        meta["spark_version"] = row.get("Spark Version")
    elif event == "SparkListenerApplicationStart":
        meta["application_id"] = row.get("App ID")
        meta["start_ms"] = row.get("Timestamp")
    elif event == "SparkListenerApplicationEnd":
        meta["end_ms"] = row.get("Timestamp")
    elif event == "SparkListenerExecutorAdded":
        executors[row["Executor ID"]] = row["Executor Info"]["Host"]
    elif event == "SparkListenerTaskEnd":
        info = row["Task Info"]
        reason = row.get("Task End Reason", {})
        if reason.get("Reason") == "Success":
            hosts[info["Host"]] += 1
            stages.add((row["Stage ID"], row["Stage Attempt ID"]))
        elif reason:
            errors[(reason.get("Description") or reason.get("Message") or reason.get("Reason", ""))[:450]] += 1
    elif event == "SparkListenerJobEnd" and row.get("Job Result", {}).get("Result") == "JobFailed":
        errors[str(row["Job Result"].get("Exception", {}).get("Message", "JobFailed"))[:450]] += 1
    elif event == "SparkListenerStageCompleted" and row.get("Stage Info", {}).get("Failure Reason"):
        errors[row["Stage Info"]["Failure Reason"][:450]] += 1
meta["executors"] = executors
meta["successful_tasks_per_host"] = dict(hosts)
meta["successful_stages"] = len(stages)
meta["failures"] = dict(errors)
if "start_ms" in meta and "end_ms" in meta:
    meta["application_seconds"] = round((meta["end_ms"] - meta["start_ms"]) / 1000, 3)
print(json.dumps(meta, indent=2, ensure_ascii=False))
