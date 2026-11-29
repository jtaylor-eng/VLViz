"""Identity check between two metrics.csv files: every row of A must be in B with the same
value. usage: compare_csv.py A.csv B.csv [--ignore-tag]. Exit 0 when all of A's rows match exactly."""
import collections
import csv
import sys

KEY = ["model", "condition", "tag", "split", "view", "site", "readout", "metric", "token_idx"]
if "--ignore-tag" in sys.argv:
    KEY.remove("tag")


def load(path):
    return {tuple(r[k] for k in KEY): r["value"] for r in csv.DictReader(open(path))}


a, b = load(sys.argv[1]), load(sys.argv[2])
missing = [k for k in a if k not in b]
diff = collections.Counter()
worst = collections.defaultdict(float)
for k, v in a.items():
    if k in b and b[k] != v:
        name = k[-3] + "/" + k[-2]
        diff[name] += 1
        worst[name] = max(worst[name], abs(float(v) - float(b[k])))
extra = collections.Counter(k[-3] + "/" + k[-2] for k in b if k not in a)
same = len(a) - len(missing) - sum(diff.values())
print(f"A rows {len(a)}  identical in B {same}  different {sum(diff.values())}  missing from B {len(missing)}")
for name, n in diff.most_common():
    print(f"  differs: {name}  rows {n}  max |delta| {worst[name]:.3g}")
print("rows only in B (readout/metric: count):", dict(extra))
sys.exit(0 if same == len(a) else 1)
