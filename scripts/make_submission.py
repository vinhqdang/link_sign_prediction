"""Write the double-anonymous submission files: PDF, LaTeX source and code archive.

Usage: python scripts/make_submission.py OUT_DIR   (needs pdflatex and bibtex)
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = re.compile(r"vinh|\bdat le\b|ngoc dinh|buv\.edu|british university vietnam|dqvinh|\brmit\b|0000-0002-3877|0009-0005-5038|0000-0003-4026|uef\.edu|maeducation|millennia education", re.I)
CODE = ["lsp", "scripts", "tests", "results", "docs/lag_protocol.md", "docs/protocol_audit.md",
        "requirements.txt", "LICENSE", "README.md"]
AUTHORS = r"""\newcommand{\codeavailable}{are provided to the reviewers as supplementary material and will be made public on acceptance.}
\author{Anonymous Author(s)}
\affiliation{\institution{Anonymous Institution}\country{Anonymous}}
"""


def tracked(paths):
    out = subprocess.run(["git", "ls-files", "-z", *paths], cwd=ROOT, check=True, capture_output=True, text=True)
    return [Path(p) for p in out.stdout.split("\0") if p]


def copy(paths, dest):
    for p in tracked(paths):
        (dest / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / p, dest / p)


def leaks(folder):
    """Files that name an author, except the bibliography, where own work stays cited."""
    bad = []
    for f in folder.rglob("*"):
        if f.is_file() and f.suffix not in (".bib", ".bbl"):
            if NAMES.search(str(f.relative_to(folder))) or NAMES.search(f.read_bytes().decode("latin-1")):
                bad.append(str(f.relative_to(folder)))
    return bad


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        copy(["paper"], tmp / "a")
        src = tmp / "a" / "paper"
        (src / "stale-evidence.pdf").unlink(missing_ok=True)
        (src / "authors.tex").write_text(AUTHORS)
        tex = src / "stale-evidence.tex"
        t = tex.read_text()
        t = re.sub(r"^% scripts/make_submission.*?\n%.*?\n", "", t, flags=re.M)
        assert "[manuscript,screen,review]" in t
        tex.write_text(t.replace("[manuscript,screen,review]", "[manuscript,screen,review,anonymous]"))
        run = lambda *c: subprocess.run(c, cwd=src, capture_output=True)
        latex = ("pdflatex", "-interaction=nonstopmode", "stale-evidence")
        for cmd in (latex, ("bibtex", "stale-evidence"), latex, latex):
            run(*cmd)
        log = (src / "stale-evidence.log").read_text(errors="replace")
        problems = re.findall(r"^!.*|.*undefined.*", log, flags=re.M)
        assert not problems, problems
        shutil.move(src / "stale-evidence.pdf", out / "stale-evidence-anonymous.pdf")
        for ext in ("aux", "log", "out", "blg"):
            (src / f"stale-evidence.{ext}").unlink(missing_ok=True)
        code = tmp / "b" / "code"
        copy(CODE, code)
        (code / "scripts" / "make_submission.py").unlink(missing_ok=True)
        readme = code / "README.md"
        readme.write_text(anonymous_readme(readme.read_text()))
        walk = code / "lsp" / "models" / "random_walk.py"
        walk.write_text(walk.read_text().replace("Inspired by the 2017 random-walk + Doc2Vec pipeline in ``legacy/``",
                                                 "Random walks with Doc2Vec"))
        for folder in (src, code):
            assert not leaks(folder), leaks(folder)
        shutil.make_archive(str(out / "stale-evidence-anonymous-source"), "zip", src)
        shutil.make_archive(str(out / "stale-evidence-anonymous-code"), "zip", tmp / "b")


def anonymous_readme(text):
    """Drop the passages on the authors and on the 2017 code, which is not in the archive."""
    for pattern in (r"The repository started in 2017.*?\n\n", r"Legacy LSTM on the 2017.*?```\n.*?```\n\n",
                    r"legacy/ .*?\n", r"## Author\n.*"):
        text, n = re.subn(pattern, "", text, flags=re.S)
        assert n == 1, pattern
    return text


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
