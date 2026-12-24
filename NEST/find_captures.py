#!/usr/bin/env python
"""Which IoT-23 captures contain the IPs / hostnames that your gold SQL filters on?

  python find_captures.py --zeek-dir iot23 --processed data/processed

Streams each capture's logs, looks for every IP/hostname literal used in the train+test gold SQL, and
reports (a) literals found per capture and (b) greedily, the smallest capture set that makes the most
test queries answerable. Load those captures with build_real_db.py.
"""
import argparse, re
from pathlib import Path
from nest import stage0
from nest.db import mine_literals

IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.[A-Za-z]{2,}\.?$")


def literals(sql):
    out = set()
    for vals in mine_literals([sql]).values():
        out |= {v for v in vals if isinstance(v, str) and (IP.match(v) or HOST.match(v))}
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--zeek-dir", type=Path, required=True)
    a.add_argument("--processed", default="data/processed")
    a = a.parse_args()
    test = stage0.load_jsonl(f"{a.processed}/test.jsonl")
    train = stage0.load_jsonl(f"{a.processed}/train.jsonl")
    need = {r["id"]: literals(r["gold_sql_canon"]) for r in test + train if r["gold_sql_canon"]}
    allv = set().union(*need.values())
    print(f"{len(allv)} distinct IP/host literals across {len(need)} gold queries")
    found = {}
    for cap in sorted(p for p in a.zeek_dir.iterdir() if p.is_dir()):
        hit = set()
        for f in list(cap.glob("*.log*")) + list((cap / "bro").glob("*.log*")):
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    for v in allv - hit:
                        if v in line:
                            hit.add(v)
                    if hit == allv:
                        break
        found[cap.name] = hit
        print(f"  {cap.name:<40} {len(hit):>4} literals")
    test_ids = {r["id"] for r in test}
    covered, chosen = set(), []
    while True:
        gain = lambda c: sum(1 for i in test_ids if need[i] and need[i] <= (covered | found[c]) and not need[i] <= covered)
        best = max(found, key=gain, default=None)
        if best is None or gain(best) == 0:
            break
        covered |= found[best]
        chosen.append(best)
    ok = sum(1 for i in test_ids if need.get(i) and need[i] <= covered)
    free = sum(1 for i in test_ids if not need.get(i))
    print(f"\nGreedy capture set: {chosen}\n -> {ok} test queries with literals fully covered, "
          f"{free} have no IP/host literals (answerable on any data)")


if __name__ == "__main__":
    main()
