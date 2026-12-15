#!/usr/bin/env python3
"""Create and check the small docs/ folder of a competition project.

Subcommands:
  init    copy templates/docs/*.md (REGLES, METHODE, JOURNAL, RECHERCHE) into
          docs/, create docs/scores.csv and docs/runs.csv with their header row
          only, docs/figures/ and docs/figures/src/, and add _research/ to
          .gitignore when the project has one or is in a Git repository.
          Nothing is ever overwritten. A project with the old layout is left
          as it is, unless --force-new.
  check   per file: lines against the limit, characters, and the number of
          <...> placeholders still to fill (a note, not a finding). Then one line
          per finding: over the limit, missing standard file, stray .md file
          outside docs/, and one line per folder for files without header, table
          rows over 300 characters, broken relative links or images.
          docs/archive/ is skipped unless --archive.

The limit is in the first line of each file, so it can be changed there:
  <!-- max 200 lines | what this file holds -->
An extra file is fine when its first line has this header with a purpose.

Old layout: docs/RESUME.md, or a BETS.md or IDEAS.md without header, and no
docs/JOURNAL.md. Such a project keeps its files until it closes: check reads only
the files that have a header, so METHODE.md, scores.csv, runs.csv and digest.json
can be added without a warning. Next to JOURNAL.md, those old files are reported,
except a BETS.md or IDEAS.md with a header: it is an extra file added on purpose.

Findings are advice: check exits 0 with warnings, and 1 only with --strict.
At most 30 rows and 30 findings are printed; the last line counts them all.
Links inside HTML comments, code and formulas are ignored, URLs are not tested.

Exit codes: 0 done, 1 error (or findings with --strict), 2 usage.
Standard library only, no network.
"""
import argparse
import os
import re
import sys
from urllib.parse import unquote

sys.dont_write_bytecode = True  # no __pycache__ beside the scripts

TEMPLATES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates", "docs")
STANDARD = ("REGLES.md", "METHODE.md", "JOURNAL.md", "RECHERCHE.md")
OLD = ("RESUME.md", "BETS.md", "IDEAS.md")
RUNS = ("date", "name", "change", "question", "where", "hours", "cost", "local", "verdict", "link")
KNOWN = {"license", "licence", "changelog", "contributing", "claude", "agents", "design"}
SKIP_DIRS = {"_research", "node_modules", "site-packages", "venv", "env", "virtualenv", "vendor", "vendored",
             "third_party", "third-party", "external", "__pycache__"}
MAX_SHOWN = 30      # rows, then findings: an unsorted folder must not flood the report
MAX_PLACES = 5      # places named in a finding of a folder, the others are counted
MAX_ROW = 300       # characters in one table row
NO_HEADER = "file(s) without header, line 1 must be <!-- max 200 lines | what this file holds -->"
LONG_ROW = ("table row(s) over %d characters, put a long command in a script or config and give its path, "
            "a long text below the table" % MAX_ROW)
BROKEN = "broken link(s)"

HEADER = re.compile(r"\s*<!--\s*max\s+(\d{1,9})\s+(?:lines?|lignes?)\s*\|\s*(\S.*?)\s*-->", re.I)
# Parts of a page where a link is only an example. The leftmost match wins.
HIDDEN = re.compile(
    r"<!--.*?(?:-->|\Z)"
    r"|^[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t>]*(?P=fence)[`~]*[ \t]*$|\Z)"
    r"|(?<!`)(?P<tick>`+)(?!`)[^\n]+?(?<!`)(?P=tick)(?!`)"
    r"|\$\$.*?\$\$"
    r"|(?<![\\$])\$(?=[^\s$])[^$\n]*?(?<=[^\s\\])\$(?!\d)", re.S | re.M)
LINK = re.compile(
    r"\]\([ \t]*(<[^>\n]*>|(?:[^()\n]|\([^()\n]*\))+?)(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'))?[ \t]*\)"
    r"|^[ ]{0,3}\[(?!\^)[^\]\n]+\]:[ \t]*(<[^>\n]*>|\S+)(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'))?[ \t]*$", re.M)

# <..>, <date, heure UTC>, <compétition>: a space, two dots, $ or an accent inside. Not an HTML tag, URL, link target or comparison.
PLACEHOLDER = re.compile(
    r"(?<!\]\()<(?![\s/!?=-])(?=[^<>\n]*(?:\s|\.\.|\$|[^\x00-\x7f]))(?![^<>\n]*(?:=|://|@))[^<>\n]*[^<>\s/=-]>")


class InputError(Exception):
    pass


def say(text="", stream=None):
    """Print without a crash when the console cannot show a character (cp1252)."""
    stream = stream or sys.stdout
    code = getattr(stream, "encoding", None) or "ascii"
    print(str(text).encode(code, "replace").decode(code), file=stream)


def rel(path, project):
    return os.path.relpath(path, project).replace(os.sep, "/")


def read(path):
    """Text with LF line ends, BOM removed. Raises UnicodeDecodeError."""
    with open(path, "rb") as fh:
        text = fh.read().decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def has_header(path):
    try:
        return bool(HEADER.match(read(path).split("\n", 1)[0]))
    except (UnicodeDecodeError, OSError):
        return False


def old_files(docs):
    """With the header, BETS.md or IDEAS.md is an extra file added on purpose. RESUME.md never is."""
    paths = [(n, os.path.join(docs, n)) for n in OLD]
    return [n for n, path in paths if os.path.isfile(path) and (n == "RESUME.md" or not has_header(path))]


def has_standard(docs):
    return [n for n in STANDARD if os.path.isfile(os.path.join(docs, n))]


def is_old_layout(docs):
    return bool(old_files(docs)) and "JOURNAL.md" not in has_standard(docs)


def in_git(project):
    """A repository can start above the project; .git is a file in a worktree."""
    folder = project
    while True:
        if os.path.exists(os.path.join(folder, ".git")):
            return True
        parent = os.path.dirname(folder)
        if parent == folder:
            return False
        folder = parent


def ignore_research(project):
    path = os.path.join(project, ".gitignore")
    if not os.path.exists(path):
        if not in_git(project):
            return "skipped  .gitignore (no Git repository here)"
        with open(path, "wb") as fh:
            fh.write(b"_research/\n")
        return "created  .gitignore (_research/)"
    with open(path, "rb") as fh:
        data = fh.read()
    if b"\0" in data:
        return "skipped  .gitignore (not UTF-8: save it as UTF-8, then add the line _research/)"
    lines = [line.strip() for line in data.replace(b"\xef\xbb\xbf", b"").splitlines()]
    if any(line.strip(b"/") == b"_research" for line in lines):
        return "skipped  .gitignore (_research/ already there)"
    end = b"\r\n" if b"\r\n" in data else b"\n"
    with open(path, "ab") as fh:
        fh.write((b"" if not data or data.endswith((b"\n", b"\r")) else end) + b"_research/" + end)
    return "updated  .gitignore (+ _research/)"


def create(path, data, project):
    try:
        with open(path, "xb") as fh:
            fh.write(data)
        say("created  " + rel(path, project))
    except FileExistsError:
        say("skipped  %s (exists)" % rel(path, project))


def cmd_init(args, project):
    docs = os.path.join(project, "docs")
    if is_old_layout(docs) and not args.force_new:
        say("old layout found (docs/%s): nothing created. This project keeps its old layout until it closes."
            % ", docs/".join(old_files(docs)))
        say("To add the four files anyway: init --force-new")
        return 0
    missing = [n for n in STANDARD if not os.path.isfile(os.path.join(TEMPLATES, n))]
    if missing:
        raise InputError("template missing in %s: %s" % (TEMPLATES, ", ".join(missing)))
    for folder in (docs, os.path.join(docs, "figures"), os.path.join(docs, "figures", "src")):
        if os.path.isdir(folder):
            say("skipped  %s/ (exists)" % rel(folder, project))
        else:
            os.mkdir(folder)
            say("created  %s/" % rel(folder, project))
    names = list(STANDARD) + sorted(n for n in os.listdir(TEMPLATES) if n.endswith(".md") and n not in STANDARD)
    for name in names:
        with open(os.path.join(TEMPLATES, name), "rb") as fh:
            create(os.path.join(docs, name), fh.read().replace(b"\r\n", b"\n"), project)
    try:
        from score_journal import BASE      # here, so that check works without it
        create(os.path.join(docs, "scores.csv"), (",".join(BASE) + "\n").encode(), project)
    except ImportError:
        say("skipped  docs/scores.csv (score_journal.py is not next to this script)")
    create(os.path.join(docs, "runs.csv"), (",".join(RUNS) + "\n").encode(), project)
    say(ignore_research(project))
    return 0


def find_md(project, archive):
    """Every .md of the project, without dot, dependency, vendored, raw research and archive folders."""
    found = []
    for folder, dirs, files in os.walk(project):
        keep = []
        for name in sorted(dirs):
            path = os.path.join(folder, name)
            # pyvenv.cfg, conda-meta: a virtual environment under any name. .git: another repository cloned inside.
            if (name.startswith(".") or name.lower() in SKIP_DIRS
                    or (not archive and rel(path, project).lower() == "docs/archive")
                    or os.path.exists(os.path.join(path, "pyvenv.cfg"))
                    or os.path.exists(os.path.join(path, "conda-meta")) or os.path.exists(os.path.join(path, ".git"))):
                continue
            keep.append(name)
        dirs[:] = keep
        found += [os.path.join(folder, n) for n in sorted(files) if n.lower().endswith(".md")]
    return found


def broken_links(shown, path, project):
    for match in LINK.finditer(shown):
        target = (match.group(1) or match.group(2)).strip()
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1].strip()
        drive = re.match(r"[A-Za-z]:[\\/]", target)
        if not target or target.startswith(("#", "?", "//")) or (
                not drive and re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target)):
            continue
        base = project if target.startswith("/") else os.path.dirname(path)
        bare = re.split(r"[#?]", target)[0]
        # As written first: a real file name may hold # or %.
        tries = {target, bare, unquote(bare)}
        if not any(os.path.exists(t if drive else os.path.join(base, t.lstrip("/"))) for t in tries if "\0" not in t):
            yield shown.count("\n", 0, match.start()) + 1, target


def check_file(path, project, findings, groups):
    """Report one docs file: findings of the file, groups {(folder, kind): places}. Returns its line of the table."""
    name = rel(path, project)
    try:
        text = read(path)
    except UnicodeDecodeError:
        findings.append("%s: not UTF-8, save it again as UTF-8" % name)
        return "%-28s unreadable" % name
    except OSError as err:
        findings.append("%s: cannot be read (%s)" % (name, err.strerror))
        return "%-28s unreadable" % name
    count = text.count("\n") + (not text.endswith("\n") and text != "")
    header = HEADER.match(text.split("\n", 1)[0])
    if header:
        limit = int(header.group(1))
        if count > limit:
            findings.append("%s: %d lines, max %d: merge or delete stale lines, or raise the number in line 1"
                            % (name, count, limit))
    shown = HIDDEN.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)
    base = os.path.basename(name)
    places = [] if header else [(NO_HEADER, base)]
    for number, (line, seen) in enumerate(zip(text.split("\n"), shown.split("\n")), 1):
        if seen.lstrip().startswith("|") and len(line.strip()) > MAX_ROW:
            places.append((LONG_ROW, "%s:%d (%d)" % (base, number, len(line.strip()))))
    places += [(BROKEN, "%s:%d %s" % (base, line, target)) for line, target in broken_links(shown, path, project)]
    for kind, place in places:
        groups.setdefault((os.path.dirname(name) or ".", kind), []).append(place)
    empty = len(PLACEHOLDER.findall(shown))
    return "%-28s %d/%s lines, %d characters%s" % (
        name, count, header.group(1) if header else "?", len(text), ", %d placeholder(s) left" % empty if empty else "")


def show(lines, what):
    for line in lines[:MAX_SHOWN]:
        say(line)
    if len(lines) > MAX_SHOWN:
        say("... and %d more %s" % (len(lines) - MAX_SHOWN, what))


def cmd_check(args, project):
    docs = os.path.join(project, "docs")
    old, standard, keep_old = old_files(docs), has_standard(docs), is_old_layout(docs)
    paths = find_md(project, args.archive)
    if keep_old:
        paths = [path for path in paths if has_header(path)]
        say("old layout (docs/%s): kept until this competition closes, %s." % (
            ", docs/".join(old), "only files with a header are checked" if paths else "nothing to check"))
        if not paths:
            return 0
    findings, stray, rows, groups = [], [], [], {}
    if keep_old:
        pass
    elif not standard:
        findings.append("docs/: none of the four standard files, run init")
    else:
        findings += ["docs/%s: missing, run init" % n for n in STANDARD if n not in standard]
    for path in paths:
        name = os.path.basename(path)
        inside = rel(path, project).lower().startswith("docs/")
        if name.lower().startswith("readme") or name.lower().split(".")[0] in KNOWN:
            continue
        if not keep_old and name in old and os.path.dirname(path) == docs:
            findings.append("docs/%s: old layout next to the new files, move its content to JOURNAL.md" % name)
        elif inside or has_header(path):
            rows.append(check_file(path, project, findings, groups))
        else:
            stray.append(path)
    for (folder, kind), places in groups.items():
        more = len(places) - MAX_PLACES
        findings.append("%s/: %d %s: %s%s" % (folder, len(places), kind, ", ".join(places[:MAX_PLACES]),
                                              " and %d more" % more if more > 0 else ""))
    findings += ["%s: stray note, fold it into docs/ or move it to _research/" % rel(p, project) for p in stray]
    show(rows, "files")
    show(["WARN " + finding for finding in findings], "warnings")
    hidden = not args.archive and os.path.isdir(os.path.join(docs, "archive"))
    say("%d file(s), %s%s" % (len(rows), "%d warning(s)" % len(findings) if findings else "no warning",
                              ", docs/archive/ skipped (--archive to check it)" if hidden else ""))
    return 1 if findings and args.strict else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, func, text in (("init", cmd_init, "create docs/ from the templates, never overwrite"),
                             ("check", cmd_check, "report limits, headers, links and stray notes")):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        p.add_argument("--project", default=".", metavar="DIR", help="project folder (default: current folder)")
        if name == "init":
            p.add_argument("--force-new", action="store_true", help="create the four files next to an old layout")
        else:
            p.add_argument("--archive", action="store_true", help="check docs/archive/ too")
            p.add_argument("--strict", action="store_true", help="exit 1 when there is a finding")
    args = parser.parse_args(argv)
    try:
        project = os.path.abspath(args.project)
        if not os.path.isdir(project):
            raise InputError("no such folder: " + project)
        docs = os.path.join(project, "docs")
        if os.path.exists(docs) and not os.path.isdir(docs):
            raise InputError("docs exists and is not a folder: " + docs)
        return args.func(args, project)
    except (InputError, OSError) as err:
        say("error: %s" % err, sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
