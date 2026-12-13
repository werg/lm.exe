.PHONY: pdf clean

TEX_EXPR := let pkgs = import (builtins.getFlake "nixpkgs") {}; in pkgs.texlive.combine { inherit (pkgs.texlive) scheme-small pgf xcolor booktabs natbib listings microtype multirow lm geometry hyperref amsmath amsfonts tools graphics latexmk; }

pdf:
	nix --extra-experimental-features "nix-command flakes" shell --impure --expr '$(TEX_EXPR)' -c bash -c 'set -e; pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex'

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.fls main.fdb_latexmk
