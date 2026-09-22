#!/usr/bin/env python3
"""Convert every unary math test under src/math to the sin test format.

The sin directory is the template. Its *_t.cc, *_t.cu, *_t.hip.cc, *_t.sycl.cc and mpfr_sin.h are
rewritten for every other function directory, with the function name substituted. Each function keeps
its own ulps_half, ulps_single and ulps_double values. Directories that do not match the unary format
are skipped and reported.

Usage:
    python3 sin_format.py SRC_MATH_DIR --backup BACKUP_DIR [--dry-run]
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

TEMPLATE = 'sin'
SUFFIXES = ('.cc', '.cu', '.hip.cc', '.sycl.cc')
ULPS_NAMES = ('ulps_half', 'ulps_single', 'ulps_double')

# The template name as a whole word, with an optional f or f16 suffix: sin, sinf, sinf16, mpfr_sin,
# sin_t. Longer words such as sinh or sine do not match.
TOKEN = re.compile(rf'(?<![A-Za-z0-9]){TEMPLATE}(?=(?:f16|f)?(?![A-Za-z0-9]))')


def convert_name(name: str, fn: str) -> str:
    return TOKEN.sub(fn, name)


def convert_text(text: str, fn: str, ulps: dict) -> str:
    text = TOKEN.sub(fn, text)
    for name in ULPS_NAMES:
        text = re.sub(rf'constexpr int {name} = \d+;', f'constexpr int {name} = {ulps[name]};', text)
    return text


def check(d: Path, fn: str):
    """Return (reason, ulps). reason is None if the directory can be converted."""
    cc = d / f'{fn}_t.cc'
    hdr = d / f'mpfr_{fn}.h'
    if not cc.exists():
        return f'no {cc.name}', None
    if not hdr.exists():
        return f'no {hdr.name}', None

    unary = re.compile(rf'inline\s+(?:float|double)\s+mpfr_{re.escape(fn)}\(xtd::arithmetic auto \w+\)')
    if not unary.search(hdr.read_text()):
        return f'{hdr.name} is not a unary wrapper', None

    cc_text = cc.read_text()
    for api in (fn, fn + 'f', fn + 'f16'):
        if not re.search(rf'xtd::{api}\b', cc_text):
            return f'{cc.name} does not use xtd::{api}', None

    ulps = {}
    for name in ULPS_NAMES:
        m = re.search(rf'constexpr int {name} = (\d+);', cc_text)
        if not m:
            return f'no {name} in {cc.name}', None
        ulps[name] = m.group(1)
    return None, ulps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('src_math', type=Path, help='the src/math directory')
    parser.add_argument('--backup', type=Path, required=True, help='copy of the tree is written here first')
    parser.add_argument('--dry-run', action='store_true', help='report what would change, write nothing')
    args = parser.parse_args()

    root = args.src_math
    tdir = root / TEMPLATE
    tmpl_texts = {}
    for s in SUFFIXES:
        f = tdir / f'{TEMPLATE}_t{s}'
        if f.exists():
            tmpl_texts[s] = f.read_text()
    if '.cc' not in tmpl_texts:
        print(f'error: no {TEMPLATE}_t.cc in {tdir}', file=sys.stderr)
        return 1
    tmpl_hdr = (tdir / f'mpfr_{TEMPLATE}.h').read_text()

    if not args.dry_run:
        if args.backup.exists():
            print(f'error: {args.backup} exists', file=sys.stderr)
            return 1
        shutil.copytree(root, args.backup)

    converted, skipped, warned = [], [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name != TEMPLATE):
        fn = d.name
        reason, ulps = check(d, fn)
        if reason:
            skipped.append(f'{fn}: {reason}')
            continue

        outputs = {}
        for s, text in tmpl_texts.items():
            target = d / convert_name(f'{TEMPLATE}_t{s}', fn)
            if target.exists():  # only convert files the directory already has
                outputs[target] = convert_text(text, fn, ulps)
        outputs[d / f'mpfr_{fn}.h'] = TOKEN.sub(fn, tmpl_hdr)

        for path, text in outputs.items():
            if TOKEN.search(text):
                warned.append(f'{path}: template name left in the output')
            if not args.dry_run:
                path.write_text(text)
        converted.append(fn)

    print(f'{"would convert" if args.dry_run else "converted"} {len(converted)} functions: {", ".join(converted)}')
    for s in skipped:
        print(f'skipped {s}')
    for w in warned:
        print(f'warning: {w}', file=sys.stderr)
    return 2 if warned else 0


if __name__ == '__main__':
    sys.exit(main())
