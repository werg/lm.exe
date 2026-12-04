"""Python callback for Racc's parser-text.rb rule from its pinned Rakefile.

This held callback accompanies the upstream Ruby action. See RACC-BSDL.
"""
from pathlib import Path
import re
import sys


def inline(match):
    library = match[1]
    path = Path("lib", library + ".rb")
    if not path.exists():
        return match[0]
    source = re.sub(r"\A(?:#[^\n]*\n)+", "", path.read_text())
    return (f"unless $\".find {{|p| p.end_with?('/{library}.rb')}}\n"
            f'$".push "#{{__dir__}}/{library}.rb"\n{source}\nend\n')


text = Path("lib/racc/parser.rb").read_text()
text = re.sub(r"\A# *frozen[-_]string[-_]literal:[^\n]*\n", "", text, count=1)
text = re.sub(r"(?:^#[^\n]*\n)+(?=module )", "#--\n", text, flags=re.MULTILINE)
text = re.sub(r"^require '(.*)'$", inline, text, flags=re.MULTILINE)
Path(sys.argv[1]).write_text(f"# :stopdoc:\nmodule Racc\n  PARSER_TEXT = <<'__end_of_file__'\n{text}#++\n\n__end_of_file__\nend\n")
