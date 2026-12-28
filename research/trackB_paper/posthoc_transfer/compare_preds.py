"""Compare two prediction files from apply_encoders_lab.py (counts and summary numbers only; safe to share).
Usage: python compare_preds.py out\\preds.csv out\\preds_v1_clean.csv [out\\preds_v2_clean.csv ...]
Prints, per model column: spread of each file (min, median, max, SD, distinct values) and, against the first file,
Spearman correlation and the largest absolute difference over walks present in both."""
import sys, csv, math


def load(p):
    return {r["walk_id"]: {k: float(v) for k, v in r.items() if k.startswith("pred_") and v not in ("", "nan")}
            for r in csv.DictReader(open(p))}


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b); n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def spread(v):
    s = sorted(v); n = len(s); m = sum(s) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in s) / max(n - 1, 1))
    return f"n {n}, min {s[0]:.3f}, median {s[n // 2]:.3f}, max {s[-1]:.3f}, SD {sd:.3f}, distinct {len(set(round(x, 4) for x in s))}"


def main():
    files = sys.argv[1:]
    if not files:
        sys.exit(__doc__)
    P = [load(f) for f in files]
    cols = sorted({c for d in P for r in d.values() for c in r})
    for c in cols:
        print(f"== {c}")
        for f, d in zip(files, P):
            v = [r[c] for r in d.values() if c in r]
            print(f"  {f}: {spread(v) if v else 'none'}")
        base = P[0]
        for f, d in zip(files[1:], P[1:]):
            ids = [w for w in base if c in base[w] and w in d and c in d[w]]
            if len(ids) < 3:
                print(f"  vs {f}: fewer than 3 shared walks"); continue
            a = [base[w][c] for w in ids]; b = [d[w][c] for w in ids]
            print(f"  {files[0]} vs {f}: walks {len(ids)}, Spearman {spearman(a, b):.4f}, "
                  f"max |diff| {max(abs(x - y) for x, y in zip(a, b)):.4f}")


if __name__ == "__main__":
    main()
