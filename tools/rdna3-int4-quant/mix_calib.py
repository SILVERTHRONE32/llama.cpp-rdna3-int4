"""Interleave plain-text files (one per language) into one GPTQ calibration file.

Each file contributes up to --chars characters (times its --weight), and paragraphs are interleaved in
proportion, so the calibration sequences that gptq_layerwise.py spreads over the file see every language
throughout. Text is normalized to Unicode NFC (precomposed accents, as in most web text), blank lines that
hold only spaces count as paragraph breaks (WikiText's format), and files without blank lines (one sentence
per line) are cut into paragraphs of a few lines.

Use --weight to give a file a bigger share, for example English when the model's job is translating into
English, and add translation pairs made with make_pairs.py:

    python mix_calib.py calib_mix.txt --chars 800000 --weight wiki.train.raw=2 \\
        wiki.train.raw pairs_grc_en.txt ar.txt he.txt tr.txt el.txt it.txt es.txt fr.txt
"""
import argparse, os, re, unicodedata
from dataclasses import dataclass

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("inputs", nargs="+", help="UTF-8 text files, one per language")
ap.add_argument("--chars", type=int, default=400_000, help="characters taken from each file (before --weight)")
ap.add_argument("--weight", action="append", default=[], metavar="FILE=N",
                help="take N times --chars from FILE (by path or file name); repeatable, N may be fractional")
ap.add_argument("--para", type=int, default=2000, help="longest paragraph in characters; longer blocks are split at line ends")
a = ap.parse_args()

weights = {}
for w in a.weight:
    name, sep, val = w.rpartition("=")
    try:
        if not sep or not name or float(val) <= 0:
            raise ValueError
        weights[name] = float(val)
    except ValueError:
        ap.error(f"--weight {w}: expected FILE=N with N above 0")
unused = set(weights) - {p for p in a.inputs} - {os.path.basename(p) for p in a.inputs}
if unused:
    ap.error(f"--weight names a file that is not an input: {', '.join(sorted(unused))}")


def paragraphs(text):
    for block in re.split(r"\n[ \t\r\f\v]*\n", text):
        block = block.strip()
        if len(block) <= a.para:
            if block: yield block
            continue
        cur = ""                                                     # one sentence per line, or a whole file without blank lines
        for line in block.splitlines():
            line = line.strip()
            if not line: continue
            if cur and len(cur) + 1 + len(line) > a.para:
                yield cur; cur = ""
            while len(line) > a.para:                                # a single huge line: cut at a space
                cut = line.rfind(" ", 0, a.para)
                cut = cut if cut > a.para // 2 else a.para
                yield line[:cut].strip(); line = line[cut:].strip()
            cur = cur + "\n" + line if cur else line
        if cur: yield cur


@dataclass
class Source:
    name: str
    paras: list
    chars: int
    budget: int
    weight: float
    pos: int = 0
    done: int = 0


sources: list[Source] = []
for path in a.inputs:
    weight = weights.get(path, weights.get(os.path.basename(path), 1.0))
    budget = int(a.chars * weight)
    with open(path, encoding="utf-8", errors="replace") as f:
        text = unicodedata.normalize("NFC", f.read())
    taken, n = [], 0
    for p in paragraphs(text):
        if n >= budget:
            break
        taken.append(p)
        n += len(p)
    sources.append(Source(os.path.basename(path), taken, n, budget, weight))

# interleave by share: always continue the file that is furthest behind its own total
total = sum(s.chars for s in sources)
with open(a.out, "w", encoding="utf-8") as out:
    live = [s for s in sources if s.paras]
    while live:
        cur = min(live, key=lambda s: s.done / s.chars)
        para = cur.paras[cur.pos]
        out.write(para + "\n\n")
        cur.pos += 1
        cur.done += len(para)
        if cur.pos == len(cur.paras):
            live.remove(cur)

for s in sources:
    share = 100.0 * s.chars / total if total else 0.0
    note = "  (short: add more text)" if s.chars < s.budget // 2 else ""
    w = f", weight {s.weight:g}" if s.weight != 1.0 else ""
    print(f"{s.name}: {len(s.paras)} paragraphs, {s.chars} characters, {share:.1f}% of the mix{w}{note}")
print("wrote", a.out)
