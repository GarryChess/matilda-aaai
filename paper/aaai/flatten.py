"""Flatten a wrapper .tex into a single self-contained submission file:
inline every \\input{...} recursively (body, generated tables, checklist),
resolve the \\ifanonsubmission toggle statically, and copy referenced
figures + the .bbl. Usage: python3 flatten.py main|camera_ready outdir
"""
import re, shutil, sys
from pathlib import Path

job, outdir = sys.argv[1], Path(sys.argv[2])
if outdir.exists():  # start clean: the package must hold only what the paper uses
    shutil.rmtree(outdir)
outdir.mkdir(parents=True)
anon = job == "main"

def inline(path, depth=0):
    assert depth < 6, "input recursion"
    txt = Path(path).read_text()
    def sub(m):
        p = m.group(1)
        for cand in (Path(p), Path(p + ".tex")):
            if cand.exists():
                return "% >>> inlined from " + str(cand) + "\n" + inline(cand, depth + 1)
        raise FileNotFoundError(p)
    return re.sub(r"\\input\{([^}]+)\}", sub, txt)

s = inline(f"{job}.tex")
# statically resolve the anonymity toggle
def resolve_if(s, flag, val):
    out, i = [], 0
    tok = "\\if" + flag
    while True:
        j = s.find(tok, i)
        if j < 0:
            out.append(s[i:]); break
        out.append(s[i:j])
        k_else = s.find("\\else", j); k_fi = s.find("\\fi", j)
        body = s[s.index("\n", j)+1 : (k_else if 0 <= k_else < k_fi else k_fi)]
        alt = s[k_else+5:k_fi] if 0 <= k_else < k_fi else ""
        out.append(body if val else alt)
        i = k_fi + 3
    return "".join(out)
# strip comment-only lines FIRST (a comment mentions \ifanonsubmission and
# would shadow the real conditional); keep % DO NOT CHANGE lines
s = "\n".join(l for l in s.split("\n") if not (l.lstrip().startswith("%") and "DO NOT CHANGE" not in l))
s = s.replace("\\newif\\ifanonsubmission\n", "").replace("\\anonsubmissiontrue\n", "").replace("\\anonsubmissionfalse\n", "")
s = resolve_if(s, "anonsubmission", anon)
if anon:  # review upload: bibliography -> committed .bbl content (single-file rule)
    bbl = Path(f"{job}.bbl")
    if bbl.exists():
        s = re.sub(r"\\bibliography\{[^}]+\}", lambda m: bbl.read_text(), s)
else:  # camera-ready: AAAI wants the single .tex plus the .bib file(s) it cites
    bibs = re.findall(r"\\bibliography\{([^}]+)\}", s)
    assert len(bibs) == 1, bibs
    src = Path(bibs[0] + ".bib")
    shutil.copy(src, outdir / src.name)
    s = s.replace("\\bibliography{" + bibs[0] + "}", "\\bibliography{" + src.stem + "}")
# drop generated number macros (numbers.tex) the paper never uses
defs = re.compile(r"^\\newcommand\{\\(N[A-Za-z]+)\}\{.*\}$", re.M)
used = lambda name: re.search(r"\\" + name + r"(?![A-Za-z])", defs.sub("", s)) is not None
names = {m.group(1) for m in defs.finditer(s)}
keep = {n for n in names if used(n)}
s = defs.sub(lambda m: m.group(0) if m.group(1) in keep else "\0", s).replace("\0\n", "")
Path(outdir / f"{job if not anon else 'anonymous-submission'}.tex").write_text(s)
# figures referenced
for m in set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", s)):
    src = Path(m if Path(m).suffix else m + ".png")
    (outdir / "figures").mkdir(exist_ok=True)
    shutil.copy(src, outdir / "figures" / src.name)
# style/bst files required by the kit
for f in ("aaai2027.sty", "aaai2027.bst"):
    shutil.copy(f, outdir / f)
print(f"flattened -> {outdir} ({len(s.splitlines())} lines)")
