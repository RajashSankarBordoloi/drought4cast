#!/usr/bin/env bash
# Auto-recompile main.pdf whenever any .tex (or references.bib) under report/ changes.
# Polling watcher (this box has no inotify/entr/latexmk). Launch once, leave running:
#   cd report && nohup bash autobuild.sh >/dev/null 2>&1 &
# Stop with:  pkill -f autobuild.sh
# Build log (only place errors are reported):  report/autobuild.log
set -u
cd "$(dirname "$0")"
export TEXMFHOME="$HOME/texmf"      # local package shims (cleveref, etc.)
LOG=autobuild.log

sig() { find . \( -name '*.tex' -o -name 'references.bib' \) -printf '%T@ %p\n' 2>/dev/null | sort | md5sum; }

build() {
  local seg=build.seg
  : >"$seg"
  pdflatex -interaction=nonstopmode main.tex >>"$seg" 2>&1
  if [ references.bib -nt main.bbl ]; then          # citations changed -> refresh bibliography
    bibtex main         >>"$seg" 2>&1
    pdflatex -interaction=nonstopmode main.tex >>"$seg" 2>&1
  fi
  pdflatex -interaction=nonstopmode main.tex >>"$seg" 2>&1
  cat "$seg" >>"$LOG"
  if grep -q '^!' "$seg"; then
    echo ">>> $(date '+%H:%M:%S') LaTeX ERROR -- see lines starting with '!' just above" >>"$LOG"
  else
    echo ">>> $(date '+%H:%M:%S') OK  pages=$(pdfinfo main.pdf 2>/dev/null | awk '/^Pages/{print $2}')" >>"$LOG"
  fi
}

: >"$LOG"
echo "autobuild watching report/*.tex (pid $$)" >>"$LOG"
last=$(sig)
build                       # initial build so the PDF reflects the current sources
while true; do
  cur=$(sig)
  if [ "$cur" != "$last" ]; then
    sleep 1                 # let the editor finish writing the file
    last=$(sig)
    build
  fi
  sleep 2
done
