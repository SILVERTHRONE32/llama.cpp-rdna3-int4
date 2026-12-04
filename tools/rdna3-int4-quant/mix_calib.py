"""Interleave plain-text files (one per language) into one GPTQ calibration file.

Paragraphs are taken round-robin, each file contributing up to --chars characters, so the
calibration sequences that gptq_layerwise.py spreads over the file see every language.
Text is normalized to Unicode NFC (precomposed accents, as in most web text), blank lines
that hold only spaces count as paragraph breaks (WikiText's format), and files without blank
lines (one sentence per line) are cut into paragraphs of a few lines.

    python mix_calib.py calib_mix.txt wiki.train.raw ar.txt he.txt tr.txt el.txt it.txt es.txt fr.txt
"""
import argparse, os, re, unicodedata

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("inputs", nargs="+", help="UTF-8 text files, one per language")
ap.add_argument("--chars", type=int, default=400_000, help="characters taken from each file")
ap.add_argument("--para", type=int, default=2000, help="longest paragraph in characters; longer blocks are split at line ends")
a = ap.parse_args()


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


sources = []
for path in a.inputs:
    with open(path, encoding="utf-8", errors="replace") as f:
        text = unicodedata.normalize("NFC", f.read())
    taken, n = [], 0
    for p in paragraphs(text):
        if n >= a.chars:
            break
        taken.append(p)
        n += len(p)
    sources.append((os.path.basename(path), taken, n))

with open(a.out, "w", encoding="utf-8") as out:
    i = 0
    while any(i < len(t) for _, t, _ in sources):
        for _, t, _ in sources:
            if i < len(t):
                out.write(t[i] + "\n\n")
        i += 1

for name, t, n in sources:
    print(f"{name}: {len(t)} paragraphs, {n} characters" + ("  (short: add more text)" if n < a.chars // 2 else ""))
print("wrote", a.out)
