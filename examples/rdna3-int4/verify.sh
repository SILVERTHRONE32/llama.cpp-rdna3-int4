#!/usr/bin/env bash
# Full check of a finished RDNA3 INT4 setup (docs/rdna3-int4/SETUP.md): the model file, GPU kernel self-tests,
# speed, quality, the Q8 cache, and a live server test with exact-quote and translation questions.
# Works for Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B: it recognises the model from the file and uses its targets.
#
# Run it from the llama.cpp-int4 folder once step 3 is done, with the same variables as step 5:
#     export INT4_BIN="$PWD/build-rdna3/bin" INT4_MODEL="$PWD/qwen38-27b-rotq4-gptq.gguf"
#     export INT4_HEAD="$PWD/head_iq4_xs.bin"      # only if you made the optional head cache
#     examples/rdna3-int4/verify.sh [--quick] [--no-server] [--switches] [--wiki FILE] [--port N] [--out DIR]
#
#   --quick      about 15 minutes: skips the extra kernel tests, the fast-preset quality run and the 32k-token test
#   --no-server  skip the live server test
#   --switches   also time each speed switch off, one at a time (about 10 more minutes; use it if decode is slow)
#   --wiki FILE  WikiText-2 wiki.test.raw (default: ./wiki.test.raw)
#   --port N     port for the temporary test server (default 18080)
#   --out DIR    folder for logs and the summary (default: int4-verify-<date-time>)
#
# Close other programs that use the GPU first. The full run takes about 40 minutes.
# When it finishes, paste summary.md from the output folder back to Claude.

set -uo pipefail

quick=0 server=1 switches=0 port=18080
wiki=$PWD/wiki.test.raw
out=int4-verify-$(date +%Y%m%d-%H%M)
while (( $# )); do
    case "$1" in
        --quick) quick=1; shift ;;
        --no-server) server=0; shift ;;
        --switches) switches=1; shift ;;
        --wiki) wiki=${2:?--wiki needs a file}; shift 2 ;;
        --port) port=${2:?--port needs a number}; shift 2 ;;
        --out) out=${2:?--out needs a folder}; shift 2 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
run="$here/run.sh"
: "${INT4_BIN:?Set INT4_BIN to the build-rdna3/bin folder (see the comment at the top of this script)}"
: "${INT4_MODEL:?Set INT4_MODEL to the rotated INT4 GGUF (see the comment at the top of this script)}"
for b in llama-bench llama-perplexity llama-server test-backend-ops; do
    [[ -x $INT4_BIN/$b ]] || { echo "missing $INT4_BIN/$b: build it (SETUP.md step 2)" >&2; exit 2; }
done
[[ -f $INT4_MODEL ]] || { echo "model not found: $INT4_MODEL" >&2; exit 2; }
[[ -z ${INT4_HEAD:-} || -f $INT4_HEAD ]] || { echo "INT4_HEAD file not found: $INT4_HEAD (unset it if you skipped step 4)" >&2; exit 2; }
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export LD_LIBRARY_PATH="$INT4_BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$out" && out=$(cd "$out" && pwd)
gguf_py="$PWD/gguf-py"

if [[ -t 1 ]]; then G=$'\e[32m' Y=$'\e[33m' R=$'\e[31m' B=$'\e[1m' N=$'\e[0m'; else G= Y= R= B= N=; fi
rows=() notes=() n_fail=0 n_warn=0
progress() { [[ -t 1 ]] && printf '\r\e[K  %s ...' "$*"; return 0; }
record() {   # status check value expected
    local c=$N
    [[ -t 1 ]] && printf '\r\e[K'
    case "$1" in PASS) c=$G ;; WARN) c=$Y; n_warn=$((n_warn + 1)) ;; FAIL) c=$R; n_fail=$((n_fail + 1)) ;; esac
    printf '%b%-4s%b  %-44s %s%s\n' "$c" "$1" "$N" "$2" "$3" "${4:+   (expected: $4)}"
    rows+=("$1|$2|$3|${4:-}")
}
section() { printf '\n%b%s%b\n' "$B" "$*" "$N"; }
note() { notes+=("$*"); }
strip() { sed 's/\x1b\[[0-9;]*m//g' "$1"; }
pct() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%+.1f", (a / b - 1) * 100 }'; }
ge()  { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a >= b) }'; }
fmt() { awk -v a="$1" 'BEGIN { printf "%.1f", a }'; }

bench_json() {   # file -> lines "n_prompt n_gen n_depth avg_ts"
    python3 - "$1" <<'EOF'
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
for r in rows:
    print(r.get("n_prompt", 0), r.get("n_gen", 0), r.get("n_depth", 0), r.get("avg_ts", 0))
EOF
}
bench_val() {    # file n_prompt n_gen n_depth -> avg tok/s (empty if absent)
    bench_json "$1" | awk -v p="$2" -v g="$3" -v d="$4" '$1 == p && $2 == g && $3 == d { print $4; exit }'
}
ppl_of() { strip "$1" | sed -nE 's/.*Final estimate: PPL = ([0-9.]+).*/\1/p' | tail -1; }
runlog() {       # logfile timeout-seconds command... (exit status of the command; 124 = timed out)
    local log=$1 t=$2; shift 2
    timeout "$t" "$@" > "$log" 2>&1
}
bench() {        # name timeout-seconds llama-bench-args...: JSON to <name>.json, progress to <name>.log
    local name=$1 t=$2; shift 2
    timeout "$t" "$run" llama-bench "$@" -o json > "$out/$name.json" 2> "$out/$name.log"
}

started=$(date +%s)
echo "RDNA3 INT4 verification -> $out"

# ---------------------------------------------------------------- 0. setup
section "0. Setup"
gpu=$( (rocminfo 2>/dev/null || "${ROCM_PATH:-/opt/rocm}/bin/rocminfo" 2>/dev/null) | awk '/Marketing Name:/ && /Radeon/ { sub(/.*Marketing Name:[ \t]+/, ""); print; exit }')
rocm_ver=$(cat "${ROCM_PATH:-/opt/rocm}/.info/version" 2>/dev/null || echo unknown)
commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
model_size=$(du -h "$INT4_MODEL" 2>/dev/null | cut -f1)
setup_info="GPU: ${gpu:-unknown} (HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES) | ROCm $rocm_ver | source commit $commit | model $(basename "$INT4_MODEL") ($model_size) | head cache: $([[ -n ${INT4_HEAD:-} ]] && echo yes || echo no)"
echo "$setup_info"

# ---------------------------------------------------------------- 1. model file
section "1. Model file"
meta=$(PYTHONPATH="$gguf_py" python3 - "$INT4_MODEL" 2>&1 <<'EOF'
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
def val(k):
    f = r.fields.get(k)
    return None if f is None else f.contents()
arch = val("general.architecture")
n = val(f"{arch}.block_count")
types = {t.name: t.tensor_type.name for t in r.tensors}
mtp = sum(1 for t in types if t.startswith(f"blk.{n}."))
q4 = sum(1 for t, ty in types.items() if ty == "Q4_0")
print(f"{val('ossicle.int4_rotation_block')}|{val('ossicle.int4_scale_group')}|{arch}|{n}|{mtp}|{q4}|{types.get('output.weight', 'tied')}|{types.get('token_embd.weight', '?')}|{val(f'{arch}.embedding_length')}")
EOF
)
IFS='|' read -r rot grp arch nl mtp q4 head emb hid <<< "$(tail -1 <<< "$meta")"
case "${hid:-}/${nl:-}" in
    5120/64) size=27b; model_name="Qwen3.8-27B" ;;
    4096/32) size=9b;  model_name="Qwen3.5-9B" ;;
    2560/32) size=4b;  model_name="Qwen3.5-4B" ;;
    *)       size=unknown; model_name="unrecognised" ;;
esac
# targets per model: Sachin Mahesh's RX 7900 XT measurements (fast preset), "fine" about 90% of them, "investigate" about 75-80%
case $size in
    9b) PP512=(6000 5000) PP2048=(5900 4900) TG=(114 100) TG32K=90  TG32K_EXP="about 105-120 (rough estimate)" PPL_MAX=25 GAP=(6 10) GAP_EXP="about +3%" SRV_TG=100 ;;
    4b) PP512=(9900 8300) PP2048=(9500 8000) TG=(180 160) TG32K=140 TG32K_EXP="about 170-190 (rough estimate)" PPL_MAX=30 GAP=(9 13) GAP_EXP="about +7%" SRV_TG=160 ;;
    *)  PP512=(1800 1500) PP2048=(1700 1400) TG=(44 40)   TG32K=38  TG32K_EXP="about 42-46" PPL_MAX=20 GAP=(6 10) GAP_EXP="about +3%" SRV_TG=40 ;;
esac
if [[ -z ${head:-} ]]; then
    record WARN "model metadata" "couldn't read it: $(tail -1 <<< "$meta" | cut -c1-120)" ""
else
    if [[ $rot == 256 ]]; then record PASS "rotated INT4 tag" "block $rot, scale group $grp" "256"
    else record FAIL "rotated INT4 tag" "${rot}: not a rotated INT4 file" "256"; fi
    if [[ $arch == qwen35 && $size != unknown ]]; then record PASS "model" "$model_name ($nl layers, width $hid, $q4 INT4 tensors)" ""
    else record WARN "model" "$arch, $nl layers, width ${hid:-?}: not a size this script knows, using the 27B's targets" "Qwen3.8-27B, Qwen3.5-9B or 4B"; fi
    if [[ -n ${INT4_HEAD:-} && $size != 27b ]]; then record WARN "head cache" "INT4_HEAD is set, but the head cache only applies to the 27B: unset it" ""; fi
    if [[ $mtp == 0 ]]; then record PASS "MTP layer dropped" "yes" ""; else record WARN "MTP layer dropped" "no ($mtp tensors left)" "dropped"; fi
    record INFO "output layer / embeddings" "$head / $emb" "Q8_0 for the accuracy setup (the 4B's output layer is tied to the embeddings)"
fi
if (( n_fail )); then echo; echo "Stopping: this is not the rotated INT4 model from step 3.7."; exit 1; fi

# ---------------------------------------------------------------- 2. kernels
section "2. GPU kernel self-tests (test-backend-ops)"
ops=(GATED_DELTA_NET FLASH_ATTN_EXT)
(( quick )) || ops+=(SSM_CONV L2_NORM ROPE SET_ROWS CONCAT RMS_NORM)
for op in "${ops[@]}"; do
    log="$out/kernels-$op.log"
    progress "$op"
    runlog "$log" 3600 "$INT4_BIN/test-backend-ops" -o "$op"; rc=$?
    txt=$(strip "$log")
    nfail=$(grep -E ': FAIL$|[^:]FAIL$' <<< "$txt" | grep -vc 'Backend ')
    passed=$(grep -E '^[[:space:]]+[0-9]+/[0-9]+ tests passed' <<< "$txt" | grep -v '^[[:space:]]*0/0' | tail -1 | xargs)
    bstat=$(grep -E 'Backend .*: (OK|FAIL)' <<< "$txt" | grep -v 'Backend CPU' | tail -1 | xargs)
    if (( rc == 124 )); then record FAIL "kernels: $op" "timed out" "OK"
    elif [[ -z $bstat ]]; then record FAIL "kernels: $op" "no GPU backend was tested (see $(basename "$log"))" "OK"
    elif [[ $bstat == *OK && $nfail == 0 ]]; then record PASS "kernels: $op" "${passed:-ok}" "all OK"
    else
        record FAIL "kernels: $op" "$nfail failed, ${passed:-?}" "all OK"
        note "$op failures (first 3; all in $(basename "$log")): $(grep -E 'FAIL$' <<< "$txt" | grep -v 'Backend ' | head -3 | sed 's/^[[:space:]]*//' | paste -sd ';' - | cut -c1-600)"
    fi
done

# ---------------------------------------------------------------- 3. speed
section "3. Speed (fast preset, F16 cache; llama-bench)"
progress "prompt reading"; bench bench-prefill 1800 -p 512,2048 -n 0 -r 5
progress "writing"; bench bench-decode 1800 -p 0 -n 128 -r 5
check_speed() {  # name value fine investigate
    if [[ -z $2 ]]; then record FAIL "$1" "no result (see the bench logs)" "$3+"
    elif ge "$2" "$3"; then record PASS "$1" "$(fmt "$2") tok/s" "$3+"
    elif ge "$2" "$4"; then record WARN "$1" "$(fmt "$2") tok/s, a little low" "$3+"
    else record FAIL "$1" "$(fmt "$2") tok/s" "$3+, investigate under $4"; fi
}
pp512=$(bench_val "$out/bench-prefill.json" 512 0 0)
pp2048=$(bench_val "$out/bench-prefill.json" 2048 0 0)
tg128=$(bench_val "$out/bench-decode.json" 0 128 0)
check_speed "prompt reading pp512" "$pp512" "${PP512[0]}" "${PP512[1]}"
check_speed "prompt reading pp2048" "$pp2048" "${PP2048[0]}" "${PP2048[1]}"
check_speed "writing tg128" "$tg128" "${TG[0]}" "${TG[1]}"
if [[ -n $tg128 ]] && ! ge "$tg128" "${TG[0]}" && (( ! switches )); then
    note "Writing speed is below ${TG[0]} tok/s: run again with --switches to see which speedup isn't working."
fi

# ---------------------------------------------------------------- 4. quality
section "4. Quality (WikiText-2, 24 chunks of 512 tokens)"
ppl_q= ppl_f= ppl_q8=
if [[ -f $wiki ]]; then
    progress "quality preset"
    GGML_INT4_PREFILL=quality runlog "$out/ppl-quality.log" 1800 "$run" llama-perplexity -f "$wiki" -c 512 --chunks 24
    ppl_q=$(ppl_of "$out/ppl-quality.log")
    if strip "$out/ppl-quality.log" | grep -q 'rotated INT4 weights.*GGML_INT4=3'; then record PASS "INT4 path switched on" "yes" ""
    else record WARN "INT4 path switched on" "the load log doesn't show it" "rotated INT4 weights ... GGML_INT4=3"; fi
    if [[ -z $ppl_q ]]; then record FAIL "perplexity, quality preset" "no result (see ppl-quality.log)" "under $PPL_MAX"
    elif ge "$PPL_MAX" "$ppl_q"; then record PASS "perplexity, quality preset" "$ppl_q" "under $PPL_MAX"
    else record FAIL "perplexity, quality preset" "$ppl_q: far too high, the model file or a kernel is wrong" "under $PPL_MAX"; fi

    if (( ! quick )); then
        progress "fast preset"
        runlog "$out/ppl-fast.log" 1800 "$run" llama-perplexity -f "$wiki" -c 512 --chunks 24
        ppl_f=$(ppl_of "$out/ppl-fast.log")
        if [[ -n $ppl_f && -n $ppl_q ]]; then
            d=$(pct "$ppl_f" "$ppl_q")
            if ge "${GAP[0]}" "${d#+}"; then record PASS "fast vs quality preset" "$ppl_f ($d%)" "$GAP_EXP"
            elif ge "${GAP[1]}" "${d#+}"; then record WARN "fast vs quality preset" "$ppl_f ($d%)" "$GAP_EXP"
            else record FAIL "fast vs quality preset" "$ppl_f ($d%)" "$GAP_EXP"; note "The fast preset loses too much: keep GGML_INT4_PREFILL=quality."; fi
        else record FAIL "perplexity, fast preset" "no result (see ppl-fast.log)" ""; fi
    fi

    progress "quality preset, Q8 cache"
    GGML_INT4_PREFILL=quality runlog "$out/ppl-quality-q8.log" 1800 "$run" llama-perplexity -f "$wiki" -c 512 --chunks 24 -ctk q8_0 -ctv q8_0 -fa on
    ppl_q8=$(ppl_of "$out/ppl-quality-q8.log")
    if [[ -n $ppl_q8 && -n $ppl_q ]]; then
        d=$(pct "$ppl_q8" "$ppl_q")
        if ge 1 "${d#[-+]}"; then record PASS "Q8 cache vs F16 cache" "$ppl_q8 ($d%)" "within about 0.5%"
        elif ge 2 "${d#[-+]}"; then record WARN "Q8 cache vs F16 cache" "$ppl_q8 ($d%)" "within about 0.5%"
        else record FAIL "Q8 cache vs F16 cache" "$ppl_q8 ($d%)" "within about 0.5%"; note "The Q8 cache costs too much quality: try GGML_FA_RDNA3_Q8=0 and report it."; fi
    else record FAIL "perplexity, Q8 cache" "no result (see ppl-quality-q8.log; was the build made with -DGGML_CUDA_FA_QUANTS=q8_0-q8_0?)" ""; fi
else
    record WARN "quality checks" "skipped: $wiki not found (use --wiki)" ""
fi

# ---------------------------------------------------------------- 5. long context with the Q8 cache
if (( ! quick )); then
    section "5. Q8 cache at 32k tokens of history (new Q8 kernel on, then off)"
    for v in on off; do
        progress "RDNA3 Q8 kernel $v"
        GGML_FA_RDNA3_Q8=$([[ $v == on ]] && echo 1 || echo 0) \
            bench "bench-q8-$v" 2400 -ctk q8_0 -ctv q8_0 -fa 1 -p 512 -n 128 -d 0,32768 -r 2
    done
    pp_on=$(bench_val "$out/bench-q8-on.json" 512 0 32768);  tg_on=$(bench_val "$out/bench-q8-on.json" 0 128 32768)
    pp_off=$(bench_val "$out/bench-q8-off.json" 512 0 32768); tg_off=$(bench_val "$out/bench-q8-off.json" 0 128 32768)
    if [[ -n $pp_on && -n $pp_off ]]; then
        d=$(pct "$pp_on" "$pp_off")
        if ge "$pp_on" "$(awk -v b="$pp_off" 'BEGIN { print b * 0.97 }')"; then record PASS "Q8 prompt reading at 32k" "$(fmt "$pp_on") tok/s ($d% vs kernel off)" "faster than off"
        else record WARN "Q8 prompt reading at 32k" "$(fmt "$pp_on") tok/s ($d% vs kernel off)" "faster than off"; note "The new Q8 prefill kernel is slower than without it on your card: set GGML_FA_RDNA3_Q8=0 and report it."; fi
    else record FAIL "Q8 prompt reading at 32k" "no result (see bench-q8-*.log)" ""; fi
    if [[ -n $tg_on ]]; then
        if ge "$tg_on" "$TG32K"; then record PASS "Q8 writing at 32k" "$(fmt "$tg_on") tok/s" "$TG32K_EXP"
        else record WARN "Q8 writing at 32k" "$(fmt "$tg_on") tok/s" "$TG32K_EXP"; fi
    fi
fi

# ---------------------------------------------------------------- 6. live server
srv_pid=
stop_server() { [[ -n $srv_pid ]] && kill "$srv_pid" 2>/dev/null && { for _ in $(seq 30); do kill -0 "$srv_pid" 2>/dev/null || break; sleep 1; done; kill -9 "$srv_pid" 2>/dev/null; }; srv_pid=; }
trap stop_server EXIT INT TERM
if (( server )); then
    section "6. Live server (Q8 cache, quality preset, 16k context)"
    INT4_KV=q8_0 INT4_CTX=16384 INT4_CKPT=0 GGML_INT4_PREFILL=quality \
        "$here/serve.sh" --port "$port" > "$out/server.log" 2>&1 &
    srv_pid=$!
    progress "loading the model into the server"
    ready=0
    for _ in $(seq 300); do
        kill -0 "$srv_pid" 2>/dev/null || break
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
        sleep 3
    done
    if (( ! ready )); then
        record FAIL "server start" "didn't become ready: $(strip "$out/server.log" | grep -iE 'error|fail|abort' | tail -1 | cut -c1-140)" "ready within 15 minutes"
        note "See server.log for why the server didn't start."
    else
        record PASS "server start" "ready on port $port" ""
        progress "asking the test questions"
        client=$(python3 - "$port" "$wiki" "$SRV_TG" "${TG[0]}" 2>&1 <<'EOF'
import json, re, sys, time, unicodedata, urllib.request
port, wiki, srv_tg, tg_fine = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]

def chat(prompt, max_tokens=200, temperature=0.0):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.load(r)
    msg = res["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip(), res.get("timings", {})

def norm(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().strip('"').strip()

def row(status, check, value, expected=""):
    print(f"{status}|{check}|{value}|{expected}")

def safe(name, fn):
    try:
        fn()
    except Exception as e:
        row("FAIL", name, f"request failed: {type(e).__name__}: {e}"[:150])

def quote():
    doc = ("The archive holds three kinds of manuscripts. Some were copied by monks who added notes in the margins. "
           "Every translation must keep the author's words, even where they seem strange to a modern reader. "
           "Later editors sometimes smoothed these passages, and their changes are marked in red.")
    want = "Every translation must keep the author's words, even where they seem strange to a modern reader."
    ans, _ = chat(f"Document:\n{doc}\n\nQuote the third sentence of the document exactly, word for word. Reply with the sentence only.", 80)
    ok = norm(want) in norm(ans)
    row("PASS" if ok else "FAIL", "exact quote, short document", "exact" if ok else f"got: {norm(ans)[:90]}", "word for word")

def translate(name, text, words):
    ans, _ = chat(f"Translate into English. Reply with the translation only.\n\n{text}", 80)
    low = ans.lower()
    ok = all(w in low for w in words)
    row("PASS" if ok else "WARN", name, norm(ans)[:90], " + ".join(words))

def needle():
    try:
        text = open(wiki, encoding="utf-8", errors="replace").read()
    except OSError:
        row("WARN", "exact quote, long document", "skipped: no wiki.test.raw")
        return
    body = re.sub(r"\s+", " ", text)[:36000]
    sentence = "The keeper of the archive wrote the password amaranth-seventeen in green ink on the last page."
    cut = body.rfind(". ", 0, int(len(body) * 0.6)) + 2
    doc = body[:cut] + sentence + " " + body[cut:]
    ans, t = chat(f"Document:\n{doc}\n\nOne sentence in the document mentions a password. Quote that sentence exactly, word for word. Reply with the sentence only.", 80)
    ok = norm(sentence) in norm(ans)
    pn, pps = t.get("prompt_n", 0), t.get("prompt_per_second", 0)
    row("PASS" if ok else "FAIL", "exact quote, long document", ("exact" if ok else f"got: {norm(ans)[:80]}") + f" ({pn} tokens read at {pps:.0f} tok/s)", "word for word")

def speed():
    ans, t = chat("Write about 250 words on why careful translation of ancient texts matters.", 320, 0.7)
    tps, n = t.get("predicted_per_second", 0), t.get("predicted_n", 0)
    row("PASS" if tps >= srv_tg else "WARN", "server writing speed", f"{tps:.1f} tok/s over {n} tokens", f"about {tg_fine}+")

safe("exact quote, short document", quote)
safe("translation, Ancient Greek", lambda: translate("translation, Ancient Greek", "Ἓν οἶδα ὅτι οὐδὲν οἶδα.", ["know", "nothing"]))
safe("translation, Arabic", lambda: translate("translation, Arabic", "العلم نور", ["light"]))
safe("translation, Hebrew", lambda: translate("translation, Hebrew", "בראשית ברא אלהים את השמים ואת הארץ", ["beginning", "earth"]))
safe("exact quote, long document", needle)
safe("server writing speed", speed)
EOF
)
        while IFS='|' read -r st chk val exp; do
            case "$st" in PASS|WARN|FAIL) record "$st" "$chk" "$val" "$exp" ;; "") ;; *) echo "  $st $chk $val" ;; esac
        done <<< "$client"
        if strip "$out/server.log" | grep -qiE 'GGML_ASSERT|segmentation|abort'; then
            record FAIL "server log" "contains an assert or crash" "clean"; note "See server.log: it shows an assert or crash."
        fi
    fi
    stop_server
fi

# ---------------------------------------------------------------- 7. switches
if (( switches )); then
    section "7. Speed switches, one at a time (a switch that changes nothing may not be working)"
    bench sw-base-tg 900 -p 0 -n 64 -r 3;  base_tg=$(bench_val "$out/sw-base-tg.json" 0 64 0)
    bench sw-base-pp 900 -p 512 -n 0 -r 3; base_pp=$(bench_val "$out/sw-base-pp.json" 512 0 0)
    record INFO "baseline" "writing $(fmt "${base_tg:-0}"), reading $(fmt "${base_pp:-0}") tok/s" ""
    for s in GGML_ATTN_PREP GGML_CONV_FOLD GGML_Z_DUAL GGML_QKV_MERGE GGML_GDN_AB GGML_MV_ROT GGML_MV_GATE GGML_FA_FOLD; do
        progress "$s=0"; export "$s=0"; bench "sw-$s" 900 -p 0 -n 64 -r 3; unset "$s"; v=$(bench_val "$out/sw-$s.json" 0 64 0)
        if [[ -n $v && -n $base_tg ]]; then d=$(pct "$v" "$base_tg"); record INFO "$s=0 (writing)" "$(fmt "$v") tok/s ($d%)" "lower than baseline"
        else record WARN "$s=0 (writing)" "no result" ""; fi
    done
    for s in GGML_FA_RDNA3 GGML_GDN_CHUNK; do
        progress "$s=0"; export "$s=0"; bench "sw-$s" 900 -p 512 -n 0 -r 3; unset "$s"; v=$(bench_val "$out/sw-$s.json" 512 0 0)
        if [[ -n $v && -n $base_pp ]]; then d=$(pct "$v" "$base_pp"); record INFO "$s=0 (reading)" "$(fmt "$v") tok/s ($d%)" "lower than baseline"
        else record WARN "$s=0 (reading)" "no result" ""; fi
    done
    note "Switch results: a switch whose 'off' result is within about 1% of the baseline is probably not firing on this llama.cpp version."
fi

# ---------------------------------------------------------------- summary
mins=$(( ($(date +%s) - started + 59) / 60 ))
{
    echo "# RDNA3 INT4 verification, $(date '+%Y-%m-%d %H:%M')"
    echo
    echo "$setup_info"
    echo
    echo "Model recognised as: ${model_name:-unknown}."
    echo
    echo "Options: quick=$quick server=$server switches=$switches, took about $mins minutes."
    echo
    echo "| Result | Check | Value | Expected |"
    echo "|---|---|---|---|"
    for r in "${rows[@]}"; do IFS='|' read -r a b c d <<< "$r"; echo "| $a | $b | ${c//|//} | ${d//|//} |"; done
    if (( ${#notes[@]} )); then echo; echo "Notes:"; for n in "${notes[@]}"; do echo "- $n"; done; fi
    echo
    echo "Logs: $(cd "$out" && ls | tr '\n' ' ')"
} > "$out/summary.md"

section "Summary"
echo "$n_fail failed, $n_warn warnings, took about $mins minutes."
for n in "${notes[@]}"; do echo "- $n"; done
echo "Paste this file back to Claude: $out/summary.md"
exit $(( n_fail > 0 ))
