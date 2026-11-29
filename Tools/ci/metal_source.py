#!/usr/bin/env python3
"""Write the app's GPU shader source to a .metal file, exactly as the app hands it to the Metal compiler.

The app compiles GGUFMetalSource.code + "\\n" + GGUFMetalSource.matrixCode at run time (or only code on GPUs
without simdgroup matrices). CI compiles the same text with the iOS Metal compiler, so a shader that would fail
on an iPad fails CI first.

usage: metal_source.py GGUFMetalSource.swift OUT.metal [--no-matrix]
"""
import re
import sys


def literal(text, name):
    """The value of `static let NAME = \"\"\" ... \"\"\"` (a Swift multi-line string literal)."""
    match = re.search(r'^( *)static let %s = """\n(.*?)\n( *)"""$' % name, text, re.S | re.M)
    if not match:
        sys.exit(f"metal_source.py: no multi-line string `{name}` found")
    body, indent = match.group(2), match.group(3)
    if "\\" in body:
        # 逆スラッシュ（エスケープ・文字列の埋め込み）があると、Swift の値とここで作る文字列がずれるので止める
        sys.exit(f"metal_source.py: `{name}` has a backslash; teach this script Swift's escapes first")
    lines = []
    for line in body.split("\n"):
        if line.strip() == "":
            lines.append("")
        elif line.startswith(indent):
            lines.append(line[len(indent):])
        else:
            sys.exit(f"metal_source.py: `{name}` has a line indented less than its closing quotes: {line!r}")
    return "\n".join(lines)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    source, output = args
    text = open(source, encoding="utf-8").read()
    shader = literal(text, "code")
    if "--no-matrix" not in sys.argv:
        shader += "\n" + literal(text, "matrixCode")
    with open(output, "w", encoding="utf-8") as file:
        file.write(shader)


if __name__ == "__main__":
    main()
