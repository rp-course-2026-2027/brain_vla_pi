"""Run with python -m scripts.analyze_execution path/to/log.jsonl."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def summarize(path):
    path = Path(path)
    groups = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            groups.setdefault((r["packet_index"], r["phase"]), []).append(r)
    out = path.with_name(path.stem + "_summary.csv")
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["packet", "phase", "accepted", "rejected", "dropped",
                    "invalid_packet", "ik_attempts", "mean_tracking_mm", "reason"])
        for key, rows in groups.items():
            status = [r["status"] for r in rows]
            errors = [1000*r["tracking_error_m"] for r in rows
                      if r.get("tracking_error_m") is not None]
            reason = next((r["reason"] for r in rows if r["status"] in
                           ("rejected", "invalid_packet")), "")
            w.writerow([*key, *(status.count(s) for s in
                       ("accepted", "rejected", "dropped", "invalid_packet")),
                       sum(r.get("ik_success") is not None for r in rows),
                       mean(errors) if errors else "", reason])
    return out


if __name__ == "__main__":
    print(summarize(sys.argv[1]))
