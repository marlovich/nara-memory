#!/usr/bin/env bash
# Compila as três versões: artigo_en.pdf (com autores), artigo_en_anon.pdf (CROS, duplo-cego) e artigo_pt.pdf.
set -e
cd "$(dirname "$0")"
python3 figs/make_figs.py
build() {  # $1 = jobname, $2 = prefixo TeX, $3 = arquivo
  pdflatex -interaction=nonstopmode -jobname="$1" "$2\input{$3}" >/dev/null
  bibtex "$1" >/dev/null
  pdflatex -interaction=nonstopmode -jobname="$1" "$2\input{$3}" >/dev/null
  pdflatex -interaction=nonstopmode -jobname="$1" "$2\input{$3}" | grep -E "Warning|Output written" || true
}
build artigo_en "" artigo_en
build artigo_en_anon '\def\ANON{}' artigo_en
[ -f artigo_pt.tex ] && build artigo_pt "" artigo_pt
rm -f *.aux *.log *.blg *.out
