"""Count the contents of a raw-log directory: *_events.jsonl files, completed `outcome` runs, event lines, summaries, worker logs, total files.
Usage: python -I paper/scripts/raw_counts.py <raw_dir>   (prints JSON)"""
import json, os, sys
d = sys.argv[1]
names = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
ev = [f for f in names if f.endswith("_events.jsonl")]
lines = outcomes = 0
for f in ev:
    with open(os.path.join(d, f), encoding="utf-8") as fh:
        for l in fh:
            if not l.strip():
                continue
            lines += 1
            if json.loads(l).get("kind") == "outcome":
                outcomes += 1
print(json.dumps({"events_files": len(ev), "outcome_runs": outcomes, "event_lines": lines,
                  "summary_json": sum(f.endswith("_summary.json") for f in names), "summary_csv": sum(f.endswith("_summary.csv") for f in names),
                  "worker_logs": sum(f.endswith("_worker.log") for f in names), "total_files": len(names)}, indent=1))
