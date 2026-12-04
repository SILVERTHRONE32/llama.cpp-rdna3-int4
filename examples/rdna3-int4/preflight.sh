#!/usr/bin/env bash
# Preflight check for the RDNA3 INT4 Qwen3.8-27B setup (docs/rdna3-int4/SETUP.md).
# Read-only: it inspects the machine and your files and changes nothing.
#
# Run it from the llama.cpp-int4 folder, before you start and again at any point to see your progress:
#     examples/rdna3-int4/preflight.sh [--size 27b|9b|4b] [--work DIR] [--build DIR]
#
#   --size S     which model you are making: 27b (Qwen3.8-27B, the default), 9b or 4b (Qwen3.5-9B / 4B);
#                sets the file names, disk and RAM the checks expect
#   --work DIR   folder that holds the model files and texts (default: the current folder)
#   --build DIR  build folder from SETUP.md step 2 (default: build-rdna3)
#
# Each line is PASS, WARN (works, but read the note) or FAIL (fix before continuing).
# A copy of the results is written to preflight-report.txt in the work folder.

set -uo pipefail

work=$PWD
build=build-rdna3
size=27b
while (( $# )); do
    case "$1" in
        --size)  size=${2:?--size needs 27b, 9b or 4b}; shift 2 ;;
        --work)  work=${2:?--work needs a folder}; shift 2 ;;
        --build) build=${2:?--build needs a folder}; shift 2 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done
[[ -d $work ]] || { echo "work folder not found: $work" >&2; exit 2; }
# per model: file-name stem, GPTQ output name, GiB for download / BF16 GGUF / INT4 GGUF, RAM pass/warn in GiB
case $size in
    27b) stem=qwen38-27b; gptq_out=gptq27b_g32.safetensors; d_hf=55; d_bf16=55; d_int4=17; ram_ok=30; ram_min=23; label="Qwen3.8-27B" ;;
    9b)  stem=qwen35-9b;  gptq_out=gptq9b_g32.safetensors;  d_hf=20; d_bf16=18; d_int4=7;  ram_ok=22; ram_min=14; label="Qwen3.5-9B" ;;
    4b)  stem=qwen35-4b;  gptq_out=gptq4b_g32.safetensors;  d_hf=10; d_bf16=9;  d_int4=4;  ram_ok=14; ram_min=10; label="Qwen3.5-4B" ;;
    *) echo "--size must be 27b, 9b or 4b" >&2; exit 2 ;;
esac
work=$(cd "$work" && pwd)
report="$work/preflight-report.txt"
: > "$report" 2>/dev/null || report=/dev/null

if [[ -t 1 ]]; then G=$'\e[32m' Y=$'\e[33m' R=$'\e[31m' B=$'\e[1m' N=$'\e[0m'; else G= Y= R= B= N=; fi
n_pass=0 n_warn=0 n_fail=0
out()     { printf '%s\n' "$*"; printf '%s\n' "$*" >> "$report"; }
emit()    { printf '%b%-5s%b %s\n' "$1" "$2" "$N" "$3"; printf '%-5s %s\n' "$2" "$3" >> "$report"; }
pass()    { emit "$G" PASS "$*"; n_pass=$((n_pass + 1)); }
warn()    { emit "$Y" WARN "$*"; n_warn=$((n_warn + 1)); }
fail()    { emit "$R" FAIL "$*"; n_fail=$((n_fail + 1)); }
info()    { emit "" "    " "$*"; }
section() { printf '\n%b%s%b\n' "$B" "$*" "$N"; printf '\n%s\n' "$*" >> "$report"; }
have()    { command -v "$1" >/dev/null 2>&1; }
gb()      { awk -v k="$1" 'BEGIN { printf "%.1f", k / 1048576 }'; }   # KiB -> GiB

out "RDNA3 INT4 preflight for $label, $(date '+%Y-%m-%d %H:%M'), work folder $work"

# ---------------------------------------------------------------- source tree
section "1. Source"
missing=()
for f in ggml/src/ggml-cuda/int4-wmma.cu ggml/src/ggml-cuda/fattn-rdna3.cu examples/rdna3-int4/run.sh \
         tools/rdna3-int4-quant/gptq_layerwise.py convert_hf_to_gguf.py; do
    [[ -f $f ]] || missing+=("$f")
done
if (( ${#missing[@]} )); then
    fail "not the patched llama.cpp folder (missing ${missing[*]}). cd into llama.cpp-int4 and run it again."
    echo; echo "Stopping: the other checks need the patched source."; exit 1
fi
pass "patched llama.cpp source found in $PWD"
if have git && git rev-parse --git-dir >/dev/null 2>&1; then
    info "git: branch $(git rev-parse --abbrev-ref HEAD 2>/dev/null), commit $(git rev-parse --short HEAD 2>/dev/null)"
fi

# ---------------------------------------------------------------- system
section "2. System"
if [[ $(uname -s) == Linux ]]; then pass "Linux $(uname -r)"; else fail "needs Linux (found $(uname -s))"; fi

mem_kib=$(awk '/^MemTotal:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
mem_g=$(gb "$mem_kib")
if   (( mem_kib >= ram_ok * 1048576 )); then pass "RAM ${mem_g} GiB"
elif (( mem_kib >= ram_min * 1048576 )); then warn "RAM ${mem_g} GiB: tight for the long calibration of the $label; try fewer samples (--calib 256)"
else fail "RAM ${mem_g} GiB: the GPTQ step for the $label needs about $((ram_ok + 2)) GB"; fi

threads=$(nproc 2>/dev/null || echo 0)
if (( threads >= 12 )); then pass "$threads CPU threads"
else warn "$threads CPU threads: run.sh uses 12; add -t $threads at the end of run.sh/serve.sh commands"; fi

# disk: count only what is still to be made
f_hf="$work/$stem"; f_gptq="$work/$gptq_out"; f_int4="$work/$stem-rotq4-gptq.gguf"
shopt -s nullglob
bf16_files=("$work/$stem"-bf16*.gguf)
shopt -u nullglob
need=10
[[ -f $f_int4 ]] || need=$((need + d_int4))
[[ -f $f_int4 || ${#bf16_files[@]} -gt 0 ]] || need=$((need + d_bf16))
[[ -f $f_int4 || -f $f_hf/config.json ]] || need=$((need + d_hf))
[[ -d $build ]] || need=$((need + 5))
avail_kib=$(df -Pk "$work" 2>/dev/null | awk 'NR == 2 { print $4 }')
avail_g=$(gb "${avail_kib:-0}")
if   (( ${avail_kib:-0} >= (need + 20) * 1048576 )); then pass "disk: ${avail_g} GiB free in the work folder, about ${need} GiB still needed"
elif (( ${avail_kib:-0} >= need * 1048576 ));        then warn "disk: ${avail_g} GiB free, about ${need} GiB still needed: tight, delete the download and BF16 file once step 3.7 succeeds"
else fail "disk: ${avail_g} GiB free, about ${need} GiB still needed in $work"; fi

# ---------------------------------------------------------------- GPU and ROCm
section "3. GPU and ROCm"
if [[ -e /dev/kfd ]]; then
    if [[ -r /dev/kfd && -w /dev/kfd ]]; then pass "/dev/kfd accessible (ROCm driver loaded)"
    else fail "/dev/kfd exists but you can't use it: run  sudo usermod -aG render,video \$USER  then log out and back in"; fi
else
    fail "/dev/kfd missing: the ROCm/amdgpu kernel driver isn't loaded (install ROCm, then reboot)"
fi

rocm=${ROCM_PATH:-/opt/rocm}
if [[ -d $rocm ]]; then
    ver=$(cat "$rocm/.info/version" 2>/dev/null || ("$rocm/bin/hipconfig" --version 2>/dev/null) || echo unknown)
    pass "ROCm at $rocm (version $ver)"
else
    fail "ROCm not found at $rocm (set ROCM_PATH if it is installed elsewhere)"
fi

gfx_idx=-1
rocminfo_bin=$(command -v rocminfo || echo "$rocm/bin/rocminfo")
if [[ -x $rocminfo_bin ]]; then
    gpus=$("$rocminfo_bin" 2>/dev/null | awk '
        /^Agent [0-9]+/                 { if (name != "" && type == "GPU") print name "|" mk; name = ""; mk = ""; type = "" }
        /^[ \t]+Name:/ && name == ""    { name = $2 }
        /^[ \t]+Marketing Name:/        { sub(/^[ \t]+Marketing Name:[ \t]+/, ""); mk = $0 }
        /^[ \t]+Device Type:/           { type = $3 }
        END                             { if (name != "" && type == "GPU") print name "|" mk }')
    if [[ -z $gpus ]]; then
        fail "rocminfo lists no GPU (driver or permission problem)"
    else
        i=0
        while IFS='|' read -r name mk; do
            info "GPU $i: $name ${mk:+($mk)}"
            [[ $name == gfx1100 && $gfx_idx -lt 0 ]] && gfx_idx=$i
            [[ $name =~ ^gfx110[12]$ && -z ${other_rdna3:-} ]] && other_rdna3="$i:$name"
            i=$((i + 1))
        done <<< "$gpus"
        if (( gfx_idx < 0 )) && [[ -n ${other_rdna3:-} && $size != 27b ]]; then
            target=${other_rdna3#*:}
            warn "GPU ${other_rdna3%%:*} is $target (an RX 7600/7700/7800-class RDNA3 card): untested; build with -DAMDGPU_TARGETS=$target and set HIP_VISIBLE_DEVICES=${other_rdna3%%:*}"
        elif (( gfx_idx < 0 )); then
            fail "no gfx1100 GPU (RX 7900 XT/XTX) found: the INT4 kernels were built and measured on gfx1100"
        elif (( gfx_idx == 0 )) || [[ -n ${HIP_VISIBLE_DEVICES:-} ]]; then
            pass "gfx1100 is GPU $gfx_idx${HIP_VISIBLE_DEVICES:+ (HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES)}"
        else
            warn "the RX 7900 is GPU $gfx_idx, not 0: run  export HIP_VISIBLE_DEVICES=$gfx_idx  in every shell (build, GPTQ and run.sh all use GPU 0 otherwise)"
        fi
    fi
else
    fail "rocminfo not found (is ROCm installed?)"
fi

target=${target:-gfx1100}
clang="$rocm/llvm/bin/clang++"
if [[ -x $clang ]]; then
    cver=$("$clang" --version 2>/dev/null | head -1)
    cmaj=$(sed -nE 's/.*clang version ([0-9]+).*/\1/p' <<< "$cver")
    info "compiler: $cver"
    tmp=$(mktemp -d)
    cat > "$tmp/probe.hip" <<'EOF'
typedef int int4v __attribute__((ext_vector_type(4)));
typedef int int2v __attribute__((ext_vector_type(2)));
typedef int int8v __attribute__((ext_vector_type(8)));
__attribute__((global)) void probe(int * p, int4v * o, int8v * acc) {
    __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void *) p, 0, 0x7fffffff, 0x31004000);
    *o = __builtin_amdgcn_raw_buffer_load_b128(r, 0, 0, 0);
    int2v a = {p[0], p[1]};
    *acc = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, a, *acc, false);
}
EOF
    if err=$("$clang" -x hip --offload-arch="$target" --cuda-device-only -nogpuinc -nogpulib -O1 -c "$tmp/probe.hip" -o "$tmp/probe.o" 2>&1); then
        pass "compiler builds the INT4 buffer-load and WMMA instructions for $target"
    else
        fail "compiler can't build the INT4 kernels (clang ${cmaj:-?}; needs LLVM 19 or newer): upgrade ROCm. First error: $(grep -m1 error <<< "$err")"
    fi
    rm -rf "$tmp"
else
    fail "ROCm clang not found at $clang"
fi

smi=$(command -v rocm-smi || echo "$rocm/bin/rocm-smi")
if [[ -x $smi ]]; then
    vram=$("$smi" --showmeminfo vram --csv 2>/dev/null | awk -F, 'NR > 1 && $2 + 0 > 0 { printf "%s %d %d\n", $1, $2 / 1048576, $3 / 1048576 }')
    if [[ -n $vram ]]; then
        while read -r card total used; do
            if (( total > 16000 && used > 1500 )); then
                warn "$card: ${used} of ${total} MiB VRAM already in use (desktop, browser or another program): expect less context; close them or use the other GPU for the display"
            else
                info "$card: ${used} of ${total} MiB VRAM in use"
            fi
        done <<< "$vram"
    else
        info "couldn't read VRAM use from rocm-smi (not a problem)"
    fi
fi

# ---------------------------------------------------------------- build tools
section "4. Build tools"
if have cmake; then
    cv=$(cmake --version | sed -nE '1s/.* ([0-9]+)\.([0-9]+).*/\1 \2/p')
    read -r cma cmi <<< "$cv"
    if (( ${cma:-0} > 3 || (${cma:-0} == 3 && ${cmi:-0} >= 21) )); then pass "cmake $cma.$cmi"
    else fail "cmake ${cma:-?}.${cmi:-?}: HIP builds need 3.21 or newer"; fi
else
    fail "cmake not installed"
fi
for t in git c++; do if have "$t"; then pass "$t found"; else fail "$t not installed"; fi; done
if have ninja || have make; then pass "build runner found ($(have ninja && echo ninja || echo make))"; else fail "neither ninja nor make installed"; fi
if have c++ && echo 'int main(){return 0;}' | c++ -fopenmp -x c++ - -o /dev/null 2>/dev/null; then
    pass "OpenMP works (needed only for the optional head-cache tool)"
else
    warn "c++ -fopenmp fails: only the optional head-cache tool (step 4) needs it"
fi

if [[ -f $build/CMakeCache.txt ]]; then
    cache="$build/CMakeCache.txt"
    if grep -q '^GGML_HIP:BOOL=ON' "$cache"; then pass "$build configured for HIP"; else fail "$build is not a HIP build: reconfigure with the cmake command in step 2"; fi
    if grep -qE "^(AMDGPU_TARGETS|GPU_TARGETS)[^=]*=.*$target" "$cache"; then pass "$build targets $target"; else fail "$build doesn't target $target (-DAMDGPU_TARGETS=$target)"; fi
    if grep -qE '^GGML_CUDA_FA_QUANTS[^=]*=.*q8_0' "$cache"; then pass "$build has the Q8 cache kernels"
    else warn "$build lacks -DGGML_CUDA_FA_QUANTS=q8_0-q8_0: a Q8 cache would be very slow"; fi
    absent=()
    for b in llama-bench llama-perplexity llama-server test-backend-ops; do [[ -x $build/bin/$b ]] || absent+=("$b"); done
    if (( ${#absent[@]} )); then warn "not built yet: ${absent[*]} (run the cmake --build line of step 2)"; else pass "llama-bench, llama-perplexity, llama-server and test-backend-ops built"; fi
    [[ -x $build/bin/quantize-head ]] && info "quantize-head built (optional step 4)"
else
    info "no build folder at $build yet (step 2)"
fi

# ---------------------------------------------------------------- python
section "5. Python (step 3)"
if have python3; then
    pyout=$(PYTHONPATH="$PWD/gguf-py${PYTHONPATH:+:$PYTHONPATH}" python3 - 2>&1 <<'EOF'
import importlib, inspect, sys
v = sys.version_info
print(("PASS" if v >= (3, 10) else "FAIL") + f"|Python {v.major}.{v.minor}.{v.micro}" + ("" if v >= (3, 10) else ": needs 3.10 or newer"))
for mod in ("numpy", "scipy", "safetensors", "sentencepiece", "huggingface_hub", "gguf"):
    try:
        m = importlib.import_module(mod)
        print(f"PASS|{mod} {getattr(m, '__version__', '')}".rstrip())
    except Exception as e:
        print(f"FAIL|{mod} missing ({type(e).__name__}): see step 3.1")
try:
    import transformers
    try:
        importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.masking_utils import create_causal_mask
        ok = "inputs_embeds" in inspect.signature(create_causal_mask).parameters
        print(("PASS" if ok else "FAIL") + f"|transformers {transformers.__version__}" + (" with Qwen3.5 support" if ok else ": too old for the GPTQ script, run  pip install -U transformers"))
    except Exception:
        print(f"FAIL|transformers {transformers.__version__} has no Qwen3.5 model: run  pip install -U transformers")
except Exception:
    print("FAIL|transformers missing: see step 3.1")
try:
    import torch
    hip = getattr(torch.version, "hip", None)
    if not hip:
        print(f"FAIL|PyTorch {torch.__version__} is not the ROCm build: install it with the ROCm line from pytorch.org")
    elif not torch.cuda.is_available():
        print(f"FAIL|PyTorch {torch.__version__} (ROCm {hip}) sees no GPU")
    else:
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f"PASS|PyTorch {torch.__version__} (ROCm {hip}), GPU 0 = {names[0]}")
        if len(names) > 1:
            print("INFO|PyTorch GPUs: " + ", ".join(f"{i}: {n}" for i, n in enumerate(names)) + " (GPTQ uses GPU 0)")
except Exception:
    print("FAIL|PyTorch missing: install the ROCm build from pytorch.org")
EOF
)
    while IFS='|' read -r st msg; do
        case "$st" in PASS) pass "$msg" ;; WARN) warn "$msg" ;; FAIL) fail "$msg" ;; INFO) info "$msg" ;; *) [[ -n $st ]] && info "$st $msg" ;; esac
    done <<< "$pyout"
else
    fail "python3 not installed"
fi
if have huggingface-cli; then pass "huggingface-cli found"
elif have hf; then warn "only the new 'hf' command is installed: in step 3.3 use  hf download  instead of  huggingface-cli download"
else fail "Hugging Face download tool missing: pip install huggingface_hub"; fi

# ---------------------------------------------------------------- files and progress
section "6. Your files and progress ($label, guide's default names, in $work)"
next=""
[[ -f $work/wiki.train.raw ]] && pass "wiki.train.raw present" || { warn "wiki.train.raw missing (WikiText-2 raw, needed in step 3)"; next=${next:-"get WikiText-2 raw (wiki.train.raw, wiki.test.raw)"}; }
[[ -f $work/wiki.test.raw ]] && pass "wiki.test.raw present" || warn "wiki.test.raw missing (needed for the quality check in step 5)"
if [[ -f $work/calib_mix.txt ]]; then
    chars=$(wc -m < "$work/calib_mix.txt")
    if (( chars >= 5000000 )); then pass "calib_mix.txt: $chars characters"
    else warn "calib_mix.txt: only $chars characters; --calib 512 --ctx 2048 needs over a million tokens (roughly 5 million characters): add text"; fi
else
    info "calib_mix.txt not made yet (step 3.2)"; next=${next:-"step 3.2: build calib_mix.txt"}
fi

if [[ -f $f_hf/config.json ]]; then
    shards=$(PYTHONPATH= python3 - "$f_hf" 2>/dev/null <<'EOF'
import json, os, sys
d = sys.argv[1]
idx = os.path.join(d, "model.safetensors.index.json")
if not os.path.exists(idx):
    print("noindex"); sys.exit()
files = sorted(set(json.load(open(idx))["weight_map"].values()))
bad = [f for f in files if not os.path.exists(os.path.join(d, f)) or os.path.getsize(os.path.join(d, f)) == 0]
print(f"{len(files)}|{' '.join(bad)}")
EOF
)
    if [[ $shards == noindex || -z $shards ]]; then info "$stem downloaded (couldn't verify the shards)"
    elif [[ ${shards#*|} == "" ]]; then pass "$stem download complete (${shards%%|*} weight files)"
    else fail "$stem download incomplete, missing: ${shards#*|} (run the download command again)"; fi
elif [[ ! -f $f_int4 ]]; then
    info "model not downloaded yet (step 3.3)"; next=${next:-"step 3.3: download the model"}
fi
if (( ${#bf16_files[@]} )); then pass "BF16 GGUF present (step 3.4 done)"
elif [[ ! -f $f_int4 ]]; then info "BF16 GGUF not made yet (step 3.4)"; next=${next:-"step 3.4: convert to BF16, then the step 3.5 check"}; fi
if [[ -f $f_gptq ]]; then pass "GPTQ result present (step 3.6 done)"
elif [[ ! -f $f_int4 ]]; then info "GPTQ result not made yet (step 3.6, the overnight run)"; next=${next:-"step 3.6: run GPTQ (overnight)"}; fi
if [[ -f $f_int4 ]]; then
    meta=$(PYTHONPATH="$PWD/gguf-py" python3 - "$f_int4" 2>/dev/null <<'EOF'
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
f = r.fields.get("ossicle.int4_rotation_block")
head = next((t.tensor_type.name for t in r.tensors if t.name == "output.weight"), "tied to the embeddings")
print(("yes" if f is not None else "no") + "|" + head)
EOF
)
    if [[ ${meta%%|*} == yes ]]; then pass "rotated INT4 GGUF present (step 3.7 done), output layer ${meta#*|}"
    elif [[ ${meta%%|*} == no ]]; then fail "$(basename "$f_int4") has no rotation tag: it isn't the rotated INT4 file, redo step 3.7"
    else info "rotated INT4 GGUF present (couldn't read its metadata)"; fi
else
    next=${next:-"step 3.7: write the rotated INT4 GGUF"}
fi
[[ -f $work/head_iq4_xs.bin && $size == 27b ]] && info "head cache present (optional step 4)"
[[ -f $f_int4 ]] && next=""          # the model file is made: earlier steps no longer matter
if [[ -z $next ]]; then
    if [[ -x $build/bin/llama-bench ]]; then next="step 5, or the full check: examples/rdna3-int4/verify.sh"; else next="step 2: build"; fi
fi

# ---------------------------------------------------------------- summary
section "Summary"
out "$n_pass passed, $n_warn warnings, $n_fail failed"
(( n_fail )) && out "Fix the FAIL lines first; each one says how."
out "Next: $next"
[[ $report != /dev/null ]] && out "Saved to $report"
exit $(( n_fail > 0 ))
