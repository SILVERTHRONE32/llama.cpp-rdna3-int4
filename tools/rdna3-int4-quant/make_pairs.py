"""Turn parallel text into calibration paragraphs: each original passage followed by its English translation.

Calibrating GPTQ on text that reads like the real task (a foreign passage, then English) protects both the
reading and the writing side of translation. Give the output to mix_calib.py like any other file.

Inputs (pick one):
  --src FILE --tgt FILE   two line-aligned files: line i of the original matches line i of the English
  --tsv FILE              headerless tab-separated pairs: "original<TAB>english", or Tatoeba's sentence-pair
                          export (id, sentence, id, translation); add --english-first if English comes first
  --table FILE            a table with a header: .parquet (needs pyarrow), .csv, .tsv or .jsonl, with columns
                          'original' and 'english' (change with --orig-col/--en-col); --language keeps only rows
                          whose 'language' column matches, e.g. the sol-r/ancient-aligned dataset

Pairs stay in their original order and are grouped into paragraphs of up to --para characters (original line,
then English line), so mix_calib.py keeps every pair whole. When there is more text than --chars, runs of
paragraphs are taken evenly from the whole file instead of only its beginning.

    python make_pairs.py pairs_grc_en.txt --table ancient-aligned.parquet --language greek
    python make_pairs.py pairs_ar_en.txt --tsv tatoeba_ara_eng.tsv --english-first
"""
import argparse, csv, json, os, sys, unicodedata
from typing import NoReturn

ap = argparse.ArgumentParser(description="Make original+English calibration paragraphs from parallel text.")
ap.add_argument("out")
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--src", help="original text, one segment per line (use with --tgt)")
src.add_argument("--tsv", help="headerless tab-separated pairs (2 columns, or Tatoeba's 4)")
src.add_argument("--table", help=".parquet, .csv, .tsv or .jsonl table with a header row")
ap.add_argument("--tgt", help="English translation, line-aligned with --src")
ap.add_argument("--english-first", action="store_true", help="in --tsv, English is the first text column")
ap.add_argument("--orig-col", default="original")
ap.add_argument("--en-col", default="english")
ap.add_argument("--lang-col", default="language")
ap.add_argument("--language", help="keep only table rows whose language column matches (case-insensitive)")
ap.add_argument("--para", type=int, default=1500, help="longest paragraph in characters (keep below mix_calib's --para, 2000)")
ap.add_argument("--chars", type=int, default=1_000_000, help="largest output; longer inputs are sampled evenly")
ap.add_argument("--run", type=int, default=4, help="consecutive paragraphs kept together when sampling")
a = ap.parse_args()


def clean(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).split())


def die(msg) -> NoReturn:
    sys.exit(f"make_pairs.py: {msg}")


def from_lines():
    if not a.tgt:
        die("--src needs --tgt (the English file)")
    with open(a.src, encoding="utf-8", errors="replace") as f:
        orig = f.read().splitlines()
    with open(a.tgt, encoding="utf-8", errors="replace") as f:
        eng = f.read().splitlines()
    if len(orig) != len(eng):
        die(f"the files are not line-aligned: {len(orig)} lines in {a.src}, {len(eng)} in {a.tgt}")
    return list(zip(orig, eng))


def from_tsv():
    pairs = []
    with open(a.tsv, encoding="utf-8", errors="replace", newline="") as f:
        for n, row in enumerate(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE), 1):
            if len(row) == 4:          # Tatoeba: id, sentence, id, translation
                x, y = row[1], row[3]
            elif len(row) >= 2:
                x, y = row[0], row[1]
            else:
                continue
            pairs.append((y, x) if a.english_first else (x, y))
    return pairs


def from_table():
    ext = os.path.splitext(a.table)[1].lower()
    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq  # ty: ignore[import-not-found]
        except ImportError:
            die("reading .parquet needs pyarrow: pip install pyarrow")
        rows = pq.read_table(a.table).to_pylist()
    elif ext in (".csv", ".tsv"):
        with open(a.table, encoding="utf-8", errors="replace", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","))
    elif ext in (".jsonl", ".json"):
        with open(a.table, encoding="utf-8", errors="replace") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        die(f"unknown table type {ext}: use .parquet, .csv, .tsv or .jsonl")
    if not rows:
        die("the table is empty")
    for col in (a.orig_col, a.en_col):
        if col not in rows[0]:
            die(f"no column '{col}' (columns: {', '.join(rows[0])}); set --orig-col/--en-col")
    if a.language:
        if a.lang_col not in rows[0]:
            die(f"no column '{a.lang_col}' to filter on; set --lang-col")
        want = a.language.lower()
        keep = [r for r in rows if str(r[a.lang_col]).lower() == want]
        if not keep:
            values = sorted({str(r[a.lang_col]) for r in rows})
            die(f"no rows with {a.lang_col} = {a.language}; values present: {', '.join(values[:20])}")
        rows = keep
    return [(r[a.orig_col], r[a.en_col]) for r in rows]


pairs = from_lines() if a.src else from_tsv() if a.tsv else from_table()
pairs = [(clean(x), clean(y)) for x, y in pairs]
pairs = [(x, y) for x, y in pairs if x and y]
if not pairs:
    die("no usable pairs found")

paras, cur = [], ""
for x, y in pairs:
    block = f"{x}\n{y}"
    if cur and len(cur) + 1 + len(block) > a.para:
        paras.append(cur)
        cur = ""
    cur = f"{cur}\n{block}" if cur else block
if cur:
    paras.append(cur)

total = sum(len(p) for p in paras)
if total > a.chars:            # take evenly spaced runs of consecutive paragraphs from the whole input
    runs = [paras[i:i + a.run] for i in range(0, len(paras), a.run)]
    want = max(1, min(len(runs), round(len(runs) * a.chars / total)))
    picks = [0] if want == 1 else [round(k * (len(runs) - 1) / (want - 1)) for k in range(want)]   # first to last run
    paras = [p for k in picks for p in runs[k]]

with open(a.out, "w", encoding="utf-8") as f:
    f.write("\n\n".join(paras) + "\n")
print(f"{a.out}: {len(pairs)} pairs read, {len(paras)} paragraphs, {sum(len(p) for p in paras)} characters written")
