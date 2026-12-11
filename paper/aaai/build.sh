#!/usr/bin/env bash
# Build the AAAI-27 PDFs from the kit-format .tex files (pdfLaTeX required --
# aaai2027.sty rejects XeTeX/tectonic). Produces:
#   camera_ready.pdf -- camera-ready paper (camera_ready.tex -> body.tex)
#   supplement.pdf   -- technical supplement (plain article)
#
#   bash build.sh                    # build both
#   bash build.sh camera_ready       # just the paper
#   bash build.sh camera-package     # flattened single-file camera-ready source in submission/camera/
#
# The arXiv version is built by ../arxiv/build_arxiv_zip.sh from the same sources.
set -e
cd "$(dirname "$0")"

command -v pdflatex >/dev/null || export PATH="/Library/TeX/texbin:$PATH"
if ! command -v pdflatex >/dev/null; then
  echo "ERROR: pdflatex not found (install TeX Live / MacTeX / BasicTeX)" >&2
  exit 1
fi
for sty in newtxtext.sty helvet.sty courier.sty xstring.sty mweights.sty fontaxes.sty; do
  if ! kpsewhich "$sty" >/dev/null; then
    echo "ERROR: $sty missing. Run:  tlmgr install newtx psnfss courier xstring mweights fontaxes" >&2
    exit 1
  fi
done

build () {  # $1 = jobname (tex stem)
  pdflatex -interaction=nonstopmode "$1.tex" >/dev/null || { tail -30 "$1.log"; exit 1; }
  bibtex "$1" >/dev/null || true
  pdflatex -interaction=nonstopmode "$1.tex" >/dev/null
  pdflatex -interaction=nonstopmode "$1.tex" >/dev/null || { tail -30 "$1.log"; exit 1; }
  echo "built $1.pdf"
}

if [ "$1" = "camera-package" ]; then
  build camera_ready
  python3 flatten.py camera_ready submission/camera
  (cd submission/camera && pdflatex -interaction=nonstopmode camera_ready.tex >/dev/null \
     && bibtex camera_ready >/dev/null && pdflatex -interaction=nonstopmode camera_ready.tex >/dev/null \
     && pdflatex -interaction=nonstopmode camera_ready.tex >/dev/null) || { echo "flattened camera build FAILED"; exit 1; }
  echo "flattened source in submission/camera/"
  exit 0
fi

for t in ${1:-camera_ready supplement}; do
  build "$t"
done
