#!/bin/bash
# Create pipeline/.venv from scratch. Run from pipeline/ (or repo root).
# Override interpreter explicitly with:  PYTHON=/path/to/python3.12 bash setup_venv.sh
set -e
cd "$(dirname "$0")"

works() {  # candidate must EXECUTE and be 3.12 (pyenv shims exist but may not run)
  "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' >/dev/null 2>&1
}

candidates() {
  [ -n "$PYTHON" ] && echo "$PYTHON"
  if command -v pyenv >/dev/null 2>&1; then
    pyenv versions --bare 2>/dev/null | grep -E '^3\.12' | while read -r v; do
      echo "$(pyenv root)/versions/$v/bin/python3.12"
    done
  fi
  echo python3.12
  echo /opt/homebrew/bin/python3.12
  echo /usr/local/bin/python3.12
  echo /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12
  echo python3
}

PY=""
while read -r c; do
  [ -n "$c" ] && works "$c" && { PY="$c"; break; }
done < <(candidates)
[ -z "$PY" ] && { echo "ERROR: no runnable Python 3.12 found. Try 'pyenv install 3.12' / 'brew install python@3.12', or pass PYTHON=/path/to/python3.12"; exit 1; }
echo "using: $PY ($("$PY" --version 2>&1))"

[ -L .venv ] && rm .venv          # replace the legacy symlink if present
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch, maia3, rliable, chess, pandas; print('venv OK:', torch.__version__, 'mps=', torch.backends.mps.is_available())"
