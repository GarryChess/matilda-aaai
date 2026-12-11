#!/usr/bin/env bash
# Build a self-contained arXiv submission zip (arxiv.zip) from the arxiv paper.
#
# main.tex pulls shared sources from outside this directory (../aaai/body.tex,
# ../shared/appendix_*.tex, and references.bib is a symlink into ../shared).
# arXiv rejects any path that escapes the upload root, so this script stages a
# flat copy, rewrites the \input paths, compiles (arXiv runs TeX but NOT
# bibtex, so the .bbl must ship inside the zip), and zips the sources.
#
# Usage: ./build_arxiv_zip.sh        (from anywhere; output: paper/arxiv/arxiv.zip)
set -euo pipefail
cd "$(dirname "$0")"

command -v pdflatex >/dev/null 2>&1 || export PATH="/Library/TeX/texbin:$PATH"
command -v pdflatex >/dev/null 2>&1 || { echo "pdflatex not found" >&2; exit 1; }

STAGE=arxiv_submission_stage
rm -rf "$STAGE" arxiv.zip
mkdir "$STAGE"

# Flatten the cross-directory \input paths into the staging root.
sed -e 's|\\input{\.\./aaai/body}|\\input{body}|' \
    -e 's|\\input{\.\./shared/|\\input{|g' \
    main.tex > "$STAGE/main.tex"

cp ../aaai/body.tex ../aaai/numbers.tex ../aaai/aaai2027.sty ../aaai/aaai2027.bst "$STAGE/"
# only the shared files main.tex actually inputs (an unfinished appendix may sit in ../shared)
for f in $(grep -o '\\input{\.\./shared/[^}]*}' main.tex | sed 's#\\input{\.\./shared/##;s#}##'); do cp "../shared/$f.tex" "$STAGE/"; done
# -L everywhere: references.bib, figures/ and tables/ are symlinks into
# ../shared -- they must land in the stage as real files.
cp -L references.bib "$STAGE/"
cp -RL figures tables "$STAGE/"
# ship only the figures the paper uses
used=$(cat "$STAGE"/*.tex | grep -o 'includegraphics\[[^]]*\]{[^}]*}' | sed 's/.*{figures\///;s/}//' | sort -u)
for f in "$STAGE"/figures/*; do
  b=$(basename "$f"); echo "$used" | grep -qx "${b%.*}" || rm -rf "$f"
done
usedt=$(cat "$STAGE"/*.tex | grep -o 'input{tables/[^}]*}' | sed 's/input{tables\///;s/}//;s/\.tex$//' | sort -u)
for f in "$STAGE"/tables/*; do
  b=$(basename "$f"); echo "$usedt" | grep -qx "${b%.tex}" || rm -f "$f"
done
find "$STAGE" -name .DS_Store -delete
# no stray inputs: every \input in the stage must resolve inside it
for i in $(cat "$STAGE"/*.tex | grep -o '\\input{[^}]*}' | sed 's/\\input{//;s/}//' | sort -u); do
  [ -f "$STAGE/$i" ] || [ -f "$STAGE/$i.tex" ] || { echo "missing input in stage: $i" >&2; exit 1; }
done

# Compile in the stage: verifies the flattened package is self-contained and
# produces main.bbl for the zip.
(
  cd "$STAGE"
  pdflatex -interaction=nonstopmode main >/dev/null
  bibtex main >/dev/null
  pdflatex -interaction=nonstopmode main >/dev/null
  pdflatex -interaction=nonstopmode main > last_pass.log 2>&1 || {
    echo "pdflatex failed; tail of log:" >&2; tail -40 main.log >&2; exit 1;
  }
)
[ -f "$STAGE/main.pdf" ] || { echo "no PDF produced" >&2; exit 1; }

echo "-- LaTeX warnings worth a look (undefined/multiply-defined/citations):"
grep -Ei "undefined|multiply" "$STAGE/main.log" | sort -u || true

(
  cd "$STAGE"
  zip -q -r ../arxiv.zip \
    main.tex body.tex numbers.tex acknowledgments.tex appendix_*.tex aaai2027.sty aaai2027.bst main.bbl references.bib figures tables
)

echo "-- arxiv.zip contents:"
unzip -l arxiv.zip
cp "$STAGE/main.pdf" main.pdf  # keep paper/arxiv/main.pdf identical to what arXiv will compile
echo "Built $(pwd)/arxiv.zip and main.pdf"
