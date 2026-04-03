#!/usr/bin/env bash
# build.sh — Install missing LaTeX packages and compile main.tex to PDF
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Checking/installing required LaTeX packages ==="

PACKAGES=(
  texlive-latex-extra        # booktabs, multirow, subcaption, float, enumitem,
                             # caption, listings, titlesec, colortbl, parskip
  texlive-latex-recommended  # xcolor, hyperref extras
  texlive-fonts-recommended  # lmodern
)

MISSING=()
for pkg in "${PACKAGES[@]}"; do
  dpkg -s "$pkg" &>/dev/null || MISSING+=("$pkg")
done

if [ ${#MISSING[@]} -gt 0 ]; then
  echo "Installing: ${MISSING[*]}"
  sudo apt-get update -qq
  sudo apt-get install -y "${MISSING[@]}"
else
  echo "All packages already installed."
fi

echo ""
echo "=== Compiling main.tex (pass 1) ==="
pdflatex -interaction=nonstopmode -halt-on-error main.tex

echo ""
echo "=== Compiling main.tex (pass 2 — resolve references) ==="
pdflatex -interaction=nonstopmode -halt-on-error main.tex

echo ""
echo "=== Done ==="
echo "Output: $SCRIPT_DIR/main.pdf"
