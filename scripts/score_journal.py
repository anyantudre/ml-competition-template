#!/usr/bin/env python3
"""Journal of local, public and private scores, and what they say about trust.

Subcommands:
  add     append one submission (file, parent, kind of change, scores)
  set     fill in a score later, for example the private score after the reveal
  report  transfer ratio per kind of change, wrong signs per metric component,
          and after the reveal how often the public winner also won on private

CSV columns: file,parent,kind,local,public,private, plus three columns per
metric component: local_NAME, public_NAME, private_NAME. Optional columns, created
the first time they are used: holdout,date,id,question,expected.
A delta is always file minus parent. A ratio is public delta / local delta.

Reading rules built into the report:
  - below --min-pairs pairs of a kind, predict with --prior (default 0.5: half of
    the local gain reaches the board). It is a starting guess, not a constant.
  - a component whose local delta had the wrong sign twice (--max-wrong) no longer
    decides alone; changes that rest on it are decided by a submission.
  - rows of kind "probe" (deliberate tests) count only in their own line of the
    transfer table, never in the component verdicts or the public trust table.
  - local scores from two holdouts are never compared. A blank holdout is one more
    holdout: name the new one the day it changes, the old rows can stay blank.
  - under 8 pairs a kind is marked "too few pairs", and no "no transfer" is concluded.
  - "left out": files with both scores whose parent has no local or no board score.

Exit codes: 0 done, 1 input error, 2 usage.
Standard library only. Text is UTF-8 when piped, else what the terminal can show.
"""
import argparse
import csv
import os
import sys
from itertools import combinations
from statistics import median

BASE = ["file", "parent", "kind", "local", "public", "private"]
SIDES = ("local", "public", "private")
EXTRA = {"holdout": "validation set behind the local score, for example v2",
         "date": "day of the submission", "id": "submission id on the platform",
         "question": "what this submission must answer", "expected": "score expected before the upload"}
FEW = 8  # under this many pairs, a kind proves nothing
BINS = [(0, .005, "under 0.5 %"), (.005, .01, "0.5 to 1 %"), (.01, .02, "1 to 2 %"),
        (.02, .04, "2 to 4 %"), (.04, float("inf"), "4 % or more")]


class InputError(Exception):
    pass


def utf8_output():
    """UTF-8 in a pipe (cp1252 on Windows loses names), and "?" for what a terminal cannot show."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            piped = not stream.isatty() and "PYTHONIOENCODING" not in os.environ
            stream.reconfigure(errors="replace", **({"encoding": "utf-8"} if piped else {}))


def say(text=""):
    print(text)


def num(text, where):
    if text is None or str(text).strip() == "":
        return None
    try:
        value = float(text)
    except ValueError:
        raise InputError("%s: '%s' is not a number" % (where, text))
    if value != value or value in (float("inf"), float("-inf")):
        raise InputError("%s: the score must be finite" % where)
    return value


def load(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in BASE if c not in (reader.fieldnames or [])]
            if missing:
                raise InputError("%s: missing columns: %s" % (path, ", ".join(missing)))
            rows, fields = list(reader), list(reader.fieldnames)
    except (UnicodeDecodeError, csv.Error) as err:
        raise InputError("%s is not a readable UTF-8 CSV: %s" % (path, err))
    seen = set()
    for row in rows:
        if not row["file"]:
            raise InputError("%s: a row has no file name" % path)
        if row["file"] in seen:
            raise InputError("%s: duplicate file: %s" % (path, row["file"]))
        seen.add(row["file"])
        if None in row or None in row.values():
            raise InputError("%s: wrong number of columns in row %s" % (path, row["file"]))
    return fields, rows


def save(path, fields, rows):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fields, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def fill(args, fields, row):
    for side in SIDES:
        value = getattr(args, side)
        if value is not None:
            num(value, side)
            row[side] = value
    for name in EXTRA:
        value = getattr(args, name)
        if value is not None:
            if name == "expected":
                num(value, name)
            if name not in fields:
                fields.append(name)
            row[name] = value
    for item in args.component or []:
        name, eq, scores = item.partition("=")
        parts = scores.split(":")
        if not (name and eq) or len(parts) > 3:
            raise InputError("component must be NAME=LOCAL[:PUBLIC[:PRIVATE]], got " + item)
        for side in SIDES:
            if side + "_" + name not in fields:
                fields.append(side + "_" + name)
        for side, value in zip(SIDES, parts):
            if value != "":
                num(value, side + " " + name)
                row[side + "_" + name] = value


def cmd_add(args):
    fields, rows = load(args.journal) if os.path.exists(args.journal) else (list(BASE), [])
    names = {r["file"] for r in rows}
    if args.file in names:
        raise InputError("already in the journal, use set: " + args.file)
    if args.parent and args.parent not in names:
        raise InputError("parent not in the journal: " + args.parent)
    row = {"file": args.file, "parent": args.parent or "", "kind": args.kind or ""}
    fill(args, fields, row)
    save(args.journal, fields, rows + [row])
    say("added " + args.file)


def cmd_set(args):
    fields, rows = load(args.journal)
    row = next((r for r in rows if r["file"] == args.file), None)
    if row is None:
        raise InputError("not in the journal: " + args.file)
    fill(args, fields, row)
    save(args.journal, fields, rows)
    say("updated " + args.file)


def deltas(rows, left, right):
    """Files against their parent: (pairs, left out, moved).

    pairs: (row, left delta, right delta). left out: rows whose parent lacks one of the two scores.
    moved: rows whose parent was scored on another holdout."""
    by_name = {r["file"]: r for r in rows}
    pairs, out, moved = [], [], []
    for row in rows:
        if not row["parent"]:
            continue
        parent = by_name.get(row["parent"])
        if parent is None:
            raise InputError("%s: unknown parent %s" % (row["file"], row["parent"]))
        cells = [num(r.get(c), r["file"] + " " + c) for c in (left, right) for r in (row, parent)]
        if cells[0] is None or cells[2] is None:
            continue
        if None in cells:
            out.append(row)
        elif (row.get("holdout") or "") != (parent.get("holdout") or ""):
            moved.append(row)
        else:
            pairs.append((row, round(cells[0] - cells[1], 12), round(cells[2] - cells[3], 12)))
    return pairs, out, moved


def transfer(rows, side, args):
    pairs, out, moved = deltas(rows, "local", side)
    groups = {}
    for row, local, board in pairs:
        groups.setdefault(row["kind"] or "(no kind)", []).append((local, board, row["file"]))
    for row in out:
        groups.setdefault(row["kind"] or "(no kind)", [])
    say("Transfer local -> %s, by kind of change" % side)
    if not pairs:
        say("  no file has local and %s scores for itself and its parent" % side)
    else:
        say("  %-24s %5s %8s %7s %10s  %s" % ("kind", "pairs", "left out", "median", "wrong sign", "predict with"))
    doubtful = []
    for kind in sorted(groups) if pairs else []:
        used = [p for p in groups[kind] if abs(p[0]) > args.tie]
        wrong = sum(a * b < 0 for a, b, _ in used)
        mid = median([b / a for a, b, _ in used]) if used else None
        own = mid is not None and len(used) >= args.min_pairs
        use = "%.2f (own)" % mid if own else "%.2f (prior)" % args.prior
        if own and mid <= 0:
            use = "undecided" if len(used) < FEW else "nothing: no transfer"
            doubtful.append((kind, used))
        if len(used) < FEW:
            use += ", too few pairs"
        left = sum((r["kind"] or "(no kind)") == kind for r in out)
        say("  %-24s %5d %8d %7s %10d  %s" % (kind[:24], len(used), left, "-" if mid is None else "%.2f" % mid, wrong, use))
    for kind, used in doubtful:
        say("  pairs behind %s, local -> %s:" % (kind, side))
        for a, b, name in used:
            say("    %+.6g -> %+.6g  %s" % (a, b, name))
    ties = [row for row, local, _ in pairs if abs(local) <= args.tie]
    for label, found in (("left out, the parent has no local or no %s score" % side, out),
                         ("skipped, the parent was scored on another holdout", moved),
                         ("not counted, local change inside --tie", ties)):
        if found:
            say("  %d %s: %s" % (len(found), label, ", ".join(r["file"] for r in found)))


def components(rows, fields, args):
    names = [f[6:] for f in fields if f.startswith("local_")]
    if not names:
        return
    say()
    say("Metric components, local sign against public sign")
    for name in names:
        found, _, moved = deltas(rows, "local_" + name, "public_" + name)
        pairs = [(a, b) for row, a, b in found if abs(a) > args.tie and row["kind"] != "probe"]
        wrong = sum(a * b < 0 for a, b in pairs)
        verdict = "does NOT decide alone" if wrong >= args.max_wrong else "ok so far" if pairs else "no pair yet"
        if moved:
            verdict += ", %d skipped (other holdout)" % len(moved)
        say("  %-24s %5d pairs %3d wrong  %s" % (name[:24], len(pairs), wrong, verdict))


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def correlation(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** .5 if sxx and syy else float("nan")


def public_trust(rows, args):
    scores = [(num(r["public"], r["file"]), num(r["private"], r["file"])) for r in rows if r["kind"] != "probe"]
    scores = [s for s in scores if None not in s]
    if len(scores) < 3:
        return
    say()
    say("Public against private, %d files: rank correlation %.3f"
        % (len(scores), correlation(ranks([s[0] for s in scores]), ranks([s[1] for s in scores]))))
    scores.sort(reverse=args.direction == "higher")
    top = scores[:args.top] if args.top else scores
    say("Same winner on private, pairs of the %d best public files (pairs overlap, so a guide only)" % len(top))
    pairs = [(a, b) for a, b in combinations(top, 2) if a[0] != b[0] and a[1] != b[1]]
    for low, high, label in BINS:
        hits = [(a[0] - b[0]) * (a[1] - b[1]) > 0 for a, b in pairs
                if low <= abs(a[0] - b[0]) / max(min(abs(a[0]), abs(b[0])), 1e-12) < high]
        if hits:
            say("  public gap %-12s %5d pairs  %3.0f %%" % (label, len(hits), 100 * sum(hits) / len(hits)))


def cmd_report(args):
    fields, rows = load(args.journal)
    transfer(rows, "public", args)
    if any(r["private"] for r in rows):
        say()
        transfer(rows, "private", args)
    components(rows, fields, args)
    public_trust(rows, args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, func in (("add", cmd_add), ("set", cmd_set)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--journal", required=True)
        p.add_argument("--file", required=True)
        if name == "add":
            p.add_argument("--parent", help="file this one is compared with")
            p.add_argument("--kind", help="kind of change, for example ensembling, recipe, post-processing")
        for side in SIDES:
            p.add_argument("--" + side, help="for a negative value like -1e-5 write --%s=-1e-5" % side)
        for option, text in EXTRA.items():
            p.add_argument("--" + option, help=text)
        p.add_argument("--component", action="append", metavar="NAME=LOCAL[:PUBLIC[:PRIVATE]]")
    p = sub.add_parser("report")
    p.set_defaults(func=cmd_report)
    p.add_argument("--journal", required=True)
    p.add_argument("--direction", choices=("higher", "lower"), required=True, help="which score is better")
    p.add_argument("--prior", type=float, default=.5)
    p.add_argument("--min-pairs", type=int, default=3)
    p.add_argument("--max-wrong", type=int, default=2)
    p.add_argument("--tie", type=float, required=True, help="local noise, about 1 paired SE: smaller local deltas are ignored")
    p.add_argument("--top", type=int, default=0, help="pairs among the N best public files only (0: all)")
    utf8_output()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (InputError, OSError) as err:
        say("error: %s" % err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
