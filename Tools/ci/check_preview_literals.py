#!/usr/bin/env python3
"""Swift Playgrounds のプレビューで壊れる文字列リテラルが無いかを確かめる。

Swift Playgrounds は、エディタで開いているファイルをプレビュー用にコンパイルし直すとき、関数の中の文字列リテラルを
`__designTimeString(_:fallback:)` の呼び出しに置き換える。この関数は `T: ExpressibleByStringLiteral` しか返せないので、
リテラルを 1 文字（Character・Unicode.Scalar）やキー（KeyEquivalent）として使っている所は、そのファイルを開くと
「No exact matches in call to ...」などのエラーになる（Xcode の普通のビルドや CI のビルドでは出ない。issue #18）。

ここでは同じ置き換えを再現する:
1. swiftc -dump-ast で、型が String でない文字列リテラルの場所を全部探す（String の所は置き換えても必ず通る）
2. その場所だけを `__designTimeString("k", fallback: <リテラル>)` に置き換えたコピーを作る
3. 置き換えの関数（同じ形）を足して、型チェックする。エラーがあれば、元のファイルの場所を出して失敗にする

usage: check_preview_literals.py WORKDIR -- SWIFTC_ARGS... SOURCES...
  SWIFTC_ARGS はふだんの型チェックと同じ（-sdk・-target・-module-name など）。ソースは .swift で終わるもの
"""
import os
import re
import shutil
import subprocess
import sys

STUB = "func __designTimeString<T: ExpressibleByStringLiteral>(_ key: String, fallback: T) -> T { fallback }\n"
PREFIX = '__designTimeString("k", fallback: '


def literal_end(text, start):
    """text[start] が " の、1 行の文字列リテラルの終わり（閉じる " の次）。複数行・raw のリテラルなら None。
    中に \\( … ) の埋め込みがあれば、その中のリテラル・かっこも飛ばす"""
    if text[start] != '"' or text.startswith('"""', start):
        return None
    i = start + 1
    while i < len(text):
        if text.startswith("\\(", i):
            i = skip_interpolation(text, i + 2)
            if i is None:
                return None
            continue
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return i + 1
        i += 1
    return None


def skip_interpolation(text, i):
    """\\( の次から、対応する ) の次まで（中の文字列リテラルとかっこを数える）"""
    depth = 1
    while i < len(text):
        ch = text[i]
        if ch == '"':
            end = literal_end(text, i)
            if end is None:
                return None
            i = end
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def literal_starts(text):
    """行の中で、文字列リテラルが始まる位置（埋め込みの中のリテラルも含む）。
    -dump-ast は、埋め込みのある文字列の地の部分（\\( の前後の切れ端）も string_literal_expr として出すので、
    それを置き換えないよう、本当にリテラルが始まる位置だけを置き換える"""
    starts = set()

    def scan(i, stop_at_paren):
        depth = 0
        while i < len(text):
            if text.startswith("//", i):
                return len(text)
            ch = text[i]
            if ch == '"':
                if text.startswith('"""', i):
                    return len(text)
                starts.add(i)
                i += 1
                while i < len(text):
                    if text.startswith("\\(", i):
                        i = scan(i + 2, True)
                        continue
                    if text[i] == "\\":
                        i += 2
                        continue
                    if text[i] == '"':
                        i += 1
                        break
                    i += 1
                continue
            if stop_at_paren:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        return i + 1
                    depth -= 1
            i += 1
        return i

    scan(0, False)
    return starts


def main():
    if "--" not in sys.argv:
        sys.exit(__doc__)
    split = sys.argv.index("--")
    workdir = sys.argv[1]
    args = sys.argv[split + 1:]
    sources = [a for a in args if a.endswith(".swift")]
    options = [a for a in args if not a.endswith(".swift")]
    os.makedirs(workdir, exist_ok=True)

    # 1. 型が String でない文字列リテラル
    dump = subprocess.run(["swiftc", "-dump-ast", *options, *sources], capture_output=True)
    text = dump.stdout.decode("utf-8", "replace") + dump.stderr.decode("utf-8", "replace")
    if dump.returncode != 0:
        print(text[-4000:])
        sys.exit("swiftc -dump-ast failed")
    pattern = re.compile(r'string_literal_expr type="([^"]+)" location=([^ ]+?):(\d+):(\d+) ')
    sites = {}
    for match in pattern.finditer(text):
        kind, path, line, column = match.group(1), match.group(2), int(match.group(3)), int(match.group(4))
        if kind == "String":
            continue
        sites.setdefault(os.path.normpath(path), {}).setdefault(line, set()).add(column)
    count = sum(len(c) for lines in sites.values() for c in lines.values())
    print(f"string literals that are not String: {count} in {len(sites)} files")

    # 2. その場所だけを置き換えたコピー（行の番号は変えない。列は行ごとに覚えておく）
    copy_root = os.path.join(workdir, "src")
    if os.path.exists(copy_root):
        shutil.rmtree(copy_root)
    copies = []
    shifted = {}  # (コピーのパス, 行) → [(コピーの列, 元の列)]
    for source in sources:
        normal = os.path.normpath(source)
        target = os.path.join(copy_root, normal.lstrip("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        content = open(source, encoding="utf-8").read()
        if normal in sites:
            lines = content.split("\n")
            for line, columns in sites[normal].items():
                raw = lines[line - 1].encode("utf-8")
                moves = []
                valid = literal_starts(raw.decode("utf-8"))
                for column in sorted(columns, reverse=True):
                    decoded = raw.decode("utf-8")
                    start = len(raw[:column - 1].decode("utf-8"))
                    # 置き換えるのは、右から順に（左の位置は変わらない）。本当にリテラルが始まる位置だけ
                    if start not in valid:
                        continue
                    end = literal_end(decoded, start)
                    if end is None:
                        continue
                    decoded = decoded[:start] + PREFIX + decoded[start:end] + ")" + decoded[end:]
                    raw = decoded.encode("utf-8")
                    moves.append(column)
                lines[line - 1] = raw.decode("utf-8")
                # 左から順に、置き換えた分だけ列がずれる
                offset, mapping = 0, []
                for column in sorted(moves):
                    mapping.append((column + offset, column))
                    offset += len(PREFIX) + 1
                shifted[(os.path.normpath(target), line)] = mapping
            content = "\n".join(lines)
        open(target, "w", encoding="utf-8").write(content)
        copies.append(target)
    stub = os.path.join(copy_root, "__DesignTimeStub.swift")
    open(stub, "w").write(STUB)

    # 3. 型チェック
    check = subprocess.run(["swiftc", "-typecheck", "-continue-building-after-errors", *options, *copies, stub],
                           capture_output=True)
    output = check.stdout.decode("utf-8", "replace") + check.stderr.decode("utf-8", "replace")
    errors = []
    for match in re.finditer(r"^(/?[^\s:]+\.swift):(\d+):(\d+): error: (.*)$", output, re.M):
        path, line, column, message = os.path.normpath(match.group(1)), int(match.group(2)), int(match.group(3)), match.group(4)
        original = os.path.relpath(path, copy_root) if path.startswith(os.path.normpath(copy_root)) else path
        mapping = shifted.get((path, line), [])
        near = min(mapping, key=lambda m: abs(m[0] - column))[1] if mapping else column
        errors.append(f"{original}:{line}:{near}: {message.replace('__designTimeString(_:fallback:)', 'the preview literal')}")
    if check.returncode != 0 and not errors:
        print(output[-4000:])
        sys.exit("typecheck failed")
    if errors:
        for error in sorted(set(errors)):
            print(error)
        print(f"::error::{len(set(errors))} places break the Swift Playgrounds preview. Write bytes as ASCIIByte.x, "
              'scalars as "x".scalar and characters as Character("x") inside functions (see Core/Util/ASCIIByte.swift).')
        sys.exit(1)
    print("Swift Playgrounds preview literals: ok")


if __name__ == "__main__":
    main()
