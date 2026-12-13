#!/usr/bin/env python3
"""Token-free rerun of the matched base vs v4 evaluation on one local GPU (H100, H200, B200, B300 or RTX 6000 PRO).

    python3 projects/local-assistant/results/h100_eval/rerun_local.py --out "$(mktemp -d)"

What it does, in order (about 84 minutes of evaluation on an H100, plus a 10 to 15 minute llama.cpp build):
  1. checks the tools it needs (Python 3.12 exactly, as ACEBench needs it; git, curl, tar, and for a build cmake and nvcc);
  2. clones the pinned public benchmarks: ACEBench 56dd66c and When2Call ecc8d42 (or uses --acebench / --when2call);
  3. builds llama.cpp b12907 llama-server with CUDA (or uses --llama-server);
  4. gets the two Q4_K_M GGUFs and checks their SHA-256 against ../BASE_GGUF_PROVENANCE.md:
       v4:   downloaded from https://huggingface.co/frankzhu1994/qwen35-4b-local-assistant-v4 (public);
       base: --base-gguf PATH, or --base-gguf-url URL, or the copy at base/qwen35-4b-base-Q4_K_M.gguf in the same public
             repo when it exists, or converted here from the public Qwen/Qwen3.5-4B with llama.cpp b12907
             (convert_hf_to_gguf.py then llama-quantize Q4_K_M; needs torch, transformers, numpy, gguf, safetensors);
  5. for each seed 0, 1, 2 serves each model with the published flags and runs ACEBench (verify_ace.py) and the When2Call
     generation sample (w2c_gen.py) into fresh directories, alternating the model order per seed;
  6. runs summarize.py: ACEBench means and standard deviations always, plus When2Call labels only with --judge
     (the free-text judge is the only step that costs money and needs OPENAI_API_KEY; without --judge only ACEBench
     is summarized, even if OPENAI_API_KEY is set).

It needs no Modal, AWS or Hugging Face token and installs nothing, apart from the pip packages of the ACEBench grader
(pandas, openpyxl, tqdm), which it checks for first. Everything lands in --out (must be new or empty); downloads are
cached in --work.

--dry-run prints the plan and checks the prerequisites without downloading or running anything.
--smoke runs 3 ACEBench items in two categories and 6 When2Call items for one seed (a few minutes, no summary).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LA = HERE.parents[1]
ACE_CODE = LA / "results/acebench/code"
W2C_CODE = LA / "results/when2call/generation/code"

LLAMA_TAG = "b12907"
ACEBENCH_REPO, ACEBENCH_COMMIT = "https://github.com/chenchen0103/ACEBench", "56dd66cf6439b0d9655ee1b353e4cd745c6f664e"
WHEN2CALL_REPO, WHEN2CALL_COMMIT = "https://github.com/NVIDIA/When2Call", "ecc8d42388e91ab37e7e737d48e16e8ecea3d1dc"
HUB = "https://huggingface.co/frankzhu1994/qwen35-4b-local-assistant-v4/resolve/main"
MODELS = {
    "base-4b": {"file": "qwen35-4b-base-Q4_K_M.gguf", "sha256": "9d0f54c86adc14e336f909bf615c81fae5b5651d7a260938447f7192b3611b66"},
    "sft-v4": {"file": "qwen35-4b-v4-Q4_K_M.gguf", "sha256": "dd49131d0d6dda58b929eda911c5afa9f33a6209149301a8665d18c874cdade5"},
}
SERVER_FLAGS = ["--jinja", "-ngl", "99", "-c", "49152", "-np", "4", "-cram", "0", "--host", "127.0.0.1", "--port", "8080",
                "--chat-template-kwargs", '{"enable_thinking":false}', "-t", "4"]


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def sh(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sh(["curl", "-fL", "--retry", "3", "-o", f"{dest}.part", url])
    os.replace(f"{dest}.part", dest)


def url_exists(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30):
            return True
    except Exception:
        return False


def clone_pinned(repo, commit, dest):
    if not (dest / ".git").exists():
        sh(["git", "clone", "-q", repo, dest])
    sh(["git", "-C", dest, "checkout", "-q", commit])
    head = subprocess.check_output(["git", "-C", dest, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise SystemExit(f"{dest} is at {head}, expected {commit}")


def check_checkout(path, commit):
    head = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise SystemExit(f"{path} is at {head}, expected {commit}")


def llama_source(work):
    src = work / f"llama.cpp-{LLAMA_TAG}"
    if not (src / "CMakeLists.txt").exists():
        tarball = work / f"llama.cpp-{LLAMA_TAG}.tar.gz"
        download(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_TAG}.tar.gz", tarball)
        sh(["tar", "xzf", tarball, "-C", work])
    return src


def build_llama(src, cuda_arch, cpu, targets):
    build = src / "build"
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
             "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF", "-DGGML_NATIVE=OFF"]
    flags += ["-DGGML_CUDA=OFF"] if cpu else ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}"]
    sh(["cmake", "-B", build, "-S", src, *flags])
    sh(["cmake", "--build", build, f"-j{os.cpu_count() or 4}", "--target", *targets])
    return build / "bin"


def prerequisites(args):
    problems = []
    if sys.version_info[:2] != (3, 12):
        problems.append(f"Python 3.12 is needed, not {sys.version.split()[0]} (ACEBench's AST decoder breaks on 3.14)")
    for tool in ["curl"] + ([] if args.acebench and args.when2call else ["git"]) + (["tar"] if not args.llama_server else []):
        if not shutil.which(tool):
            problems.append(f"{tool} not found")
    if not args.llama_server:
        if not shutil.which("cmake"):
            problems.append("cmake not found (needed to build llama.cpp; or pass --llama-server)")
        if not args.cpu and not shutil.which("nvcc") and not Path("/usr/local/cuda/bin/nvcc").exists():
            problems.append("nvcc not found (CUDA toolkit needed to build llama-server; or pass --llama-server)")
    if not args.cpu and not shutil.which("nvidia-smi"):
        problems.append("nvidia-smi not found: this evaluation needs one NVIDIA GPU (use --cpu only for a smoke test)")
    for module in ("pandas", "openpyxl", "tqdm"):
        if importlib.util.find_spec(module) is None:
            problems.append(f"Python package {module} is missing (the ACEBench grader needs pandas, openpyxl and tqdm)")
    return problems


def gpu_name(cpu):
    if cpu:
        return "CPU (smoke test)"
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                   text=True).strip().splitlines()[0]


def get_v4(args, work):
    path = Path(args.v4_gguf) if args.v4_gguf else work / "gguf" / MODELS["sft-v4"]["file"]
    if not path.exists():
        download(f"{HUB}/{MODELS['sft-v4']['file']}", path)
    return path


def get_base(args, work, src_getter, bin_dir_getter):
    if args.base_gguf:
        return Path(args.base_gguf)
    path = work / "gguf" / MODELS["base-4b"]["file"]
    if path.exists():
        return path
    url = args.base_gguf_url or f"{HUB}/base/{MODELS['base-4b']['file']}"
    if args.base_gguf_url or url_exists(url):
        download(url, path)
        return path
    log("no hosted base GGUF: converting the public Qwen/Qwen3.5-4B with llama.cpp " + LLAMA_TAG)
    src = src_getter()
    bin_dir = bin_dir_getter(["llama-quantize"])
    raw = work / "qwen35-4b-hf"
    if not raw.exists():
        sh([sys.executable, "-c", "from huggingface_hub import snapshot_download; "
            f"snapshot_download('Qwen/Qwen3.5-4B', local_dir={str(raw)!r})"])
    bf16 = work / "gguf" / "qwen35-4b-base-bf16.gguf"
    bf16.parent.mkdir(parents=True, exist_ok=True)
    sh([sys.executable, src / "convert_hf_to_gguf.py", raw, "--outtype", "bf16", "--outfile", bf16])
    sh([bin_dir / "llama-quantize", bf16, path, "Q4_K_M"], env={**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"})
    bf16.unlink()
    return path


def check_sha(label, path):
    """Returns the provenance record of one GGUF: the actual digest, the expected digest and whether they differ."""
    digest = sha256(path)
    expected = MODELS[label]["sha256"]
    record = {"file": Path(path).name, "sha256": digest, "expected_sha256": expected, "sha256_matches": digest == expected}
    if digest != expected:
        msg = f"{label}: SHA-256 MISMATCH: actual {digest}, expected {expected} (../BASE_GGUF_PROVENANCE.md)"
        if os.environ.get("ALLOW_SHA_MISMATCH") == "1":
            log("WARNING " + msg + "; continuing because ALLOW_SHA_MISMATCH=1. This is NOT the published model file, "
                "and the manifest records sha256_override=true.")
            record["sha256_override"] = True
            return record
        raise SystemExit(msg + ". Set ALLOW_SHA_MISMATCH=1 to run anyway.")
    log(f"{label}: {Path(path).name} sha256 ok ({digest})")
    return record


class Server:
    def __init__(self, binary, model_path, seed, logfile, flags, port):
        self.url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "LD_LIBRARY_PATH": f"{Path(binary).parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
        self.proc = subprocess.Popen([str(binary), "-m", str(model_path), *flags, "--seed", str(seed)],
                                     stdout=open(logfile, "w"), stderr=subprocess.STDOUT, env=env)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited; see {logfile}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5):
                    return
            except Exception:
                time.sleep(1)
        self.stop()
        raise SystemExit(f"llama-server did not become healthy; see {logfile}")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def run_logged(cmd, logfile, timeout):
    t0 = time.time()
    with open(logfile, "a") as stream:
        stream.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        stream.flush()
        result = subprocess.run([str(c) for c in cmd], stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise SystemExit(f"command failed ({result.returncode}); see {logfile}")
    return round(time.time() - t0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="new or empty run directory")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("HALO_EVAL_WORK", "/tmp/halo_h100_eval")))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--acebench", type=Path, help=f"existing ACEBench checkout at {ACEBENCH_COMMIT[:7]}")
    ap.add_argument("--when2call", type=Path, help=f"existing When2Call checkout at {WHEN2CALL_COMMIT[:7]}")
    ap.add_argument("--llama-server", type=Path, help=f"existing llama-server (llama.cpp {LLAMA_TAG}) instead of building one")
    ap.add_argument("--base-gguf", type=Path)
    ap.add_argument("--base-gguf-url")
    ap.add_argument("--v4-gguf", type=Path)
    ap.add_argument("--cuda-arch", default=os.environ.get("CUDA_ARCH", "90"), help="CMake CUDA arch: 90 H100/H200 (default), 100 B200/B300, 120 RTX 6000 PRO")
    ap.add_argument("--cpu", action="store_true", help="no GPU (-ngl 0, no CUDA build): smoke tests only")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--judge", action="store_true",
                    help="also label the free-text When2Call replies with the paid test-only Terra judge (needs OPENAI_API_KEY)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.smoke:
        seeds = seeds[:1]
    if not seeds or len(seeds) != len(set(seeds)):
        raise SystemExit(f"--seeds must list distinct seeds, got {args.seeds!r}")
    if args.judge and not args.smoke and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("--judge needs OPENAI_API_KEY (paid test-only judge); omit --judge to summarize ACEBench only")
    flags = list(SERVER_FLAGS)
    flags[flags.index("--port") + 1] = str(args.port)
    if args.cpu:
        flags[flags.index("-ngl") + 1] = "0"
    work = args.work

    problems = prerequisites(args)
    log(f"plan: seeds {seeds}, models {list(MODELS)}, out {args.out}, work {work}, mode {'smoke' if args.smoke else 'full'}")
    log("server flags: " + " ".join(flags) + " --seed <seed>")
    if problems:
        for p in problems:
            log("PREREQUISITE: " + p)
        if not args.dry_run:
            raise SystemExit(1)
    if args.dry_run:
        log("dry run: " + ("prerequisites missing, see above" if problems else "prerequisites ok") + "; nothing downloaded or run")
        return 1 if problems else 0
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"--out {args.out} must be new or empty")
    work.mkdir(parents=True, exist_ok=True)

    ace_root = args.acebench or work / "ACEBench"
    w2c_root = args.when2call or work / "When2Call"
    if args.acebench:
        check_checkout(ace_root, ACEBENCH_COMMIT)
    else:
        clone_pinned(ACEBENCH_REPO, ACEBENCH_COMMIT, ace_root)
    if args.when2call:
        check_checkout(w2c_root, WHEN2CALL_COMMIT)
    else:
        clone_pinned(WHEN2CALL_REPO, WHEN2CALL_COMMIT, w2c_root)

    state = {}

    def get_src():
        state.setdefault("src", llama_source(work))
        return state["src"]

    def get_bin(targets=("llama-server",)):
        if args.llama_server and targets == ("llama-server",):
            return args.llama_server.parent
        if "bin" not in state or not all((state["bin"] / t).exists() for t in targets):
            state["bin"] = build_llama(get_src(), args.cuda_arch, args.cpu, sorted({"llama-server", *targets}))
        return state["bin"]

    paths = {"sft-v4": get_v4(args, work)}
    paths["base-4b"] = get_base(args, work, get_src, get_bin)
    provenance = {label: check_sha(label, path) for label, path in paths.items()}
    server_bin = args.llama_server or get_bin() / "llama-server"

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "logs").mkdir()
    (args.out / "when2call").mkdir()
    items = args.out / "w2c_items.jsonl"
    sh([sys.executable, HERE / "build_w2c_items.py", w2c_root, items])
    version = subprocess.run([str(server_bin), "--version"], capture_output=True, text=True,
                             env={**os.environ, "LD_LIBRARY_PATH": f"{Path(server_bin).parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"})
    banner = [l for l in (version.stdout + version.stderr).splitlines() if "version" in l.lower()]
    log("llama-server: " + (banner[-1][:120] if banner else "version unknown") + f" (expected {LLAMA_TAG})")
    manifest = {"run_id": args.out.name, "gpu": gpu_name(args.cpu), "seeds": seeds, "smoke": args.smoke, "llama_cpp": LLAMA_TAG,
                "acebench": ACEBENCH_COMMIT, "when2call": WHEN2CALL_COMMIT, "server_flags": flags,
                "python": "Python " + sys.version.split()[0],
                "models": provenance, "runs": []}
    if any(p.get("sha256_override") for p in provenance.values()):
        manifest["sha256_override"] = True
    t_job = time.time()
    labels = list(MODELS)
    for i, seed in enumerate(seeds):
        for label in (labels if i % 2 == 0 else labels[::-1]):
            tag = f"{label}_seed{seed}"
            log(f"== {tag} start")
            entry = {"model": label, "seed": seed}
            t_run = time.time()
            server = Server(server_bin, paths[label], seed, args.out / f"logs/server_{tag}.log", flags, args.port)
            try:
                ace_out, w2c_out = args.out / "acebench" / tag, args.out / "when2call" / f"{tag}.jsonl"
                if args.smoke:
                    ace_cmd = [sys.executable, ACE_CODE / "ace_gen.py", "--root", ace_root, "--url", server.url, "--model", label,
                               "--out", ace_out, "--langs", "en", "--cats", "normal_atom_bool,special_incomplete", "--limit", "3"]
                    w2c_cmd = [sys.executable, W2C_CODE / "w2c_gen.py", "--items", items, "--url", server.url, "--out", w2c_out,
                               "--threads", "4", "--max-tokens", "512", "--limit", "6"]
                else:
                    ace_cmd = [sys.executable, ACE_CODE / "verify_ace.py", "--model", label, "--url", server.url, "--root", ace_root,
                               "--out", ace_out]
                    w2c_cmd = [sys.executable, W2C_CODE / "w2c_gen.py", "--items", items, "--url", server.url, "--out", w2c_out,
                               "--threads", "4", "--max-tokens", "512"]
                ace_log = args.out / f"logs/ace_{tag}.log"
                entry["ace_seconds"] = run_logged(ace_cmd, ace_log, 2 * 3600)
                if not args.smoke:
                    last = [l for l in ace_log.read_text().splitlines() if l.startswith("{")][-1]
                    entry["acebench"] = json.loads(last)[label]
                entry["w2c_seconds"] = run_logged(w2c_cmd, args.out / f"logs/w2c_{tag}.log", 3600)
                rows = [json.loads(l) for l in w2c_out.read_text().splitlines() if l.strip()]
                entry["w2c_rows"] = len(rows)
                entry["w2c_errors"] = sum(str(r.get("finish", "")).startswith("error") for r in rows)
            finally:
                server.stop()
            entry["run_seconds"] = round(time.time() - t_run, 1)
            manifest["runs"].append(entry)
            manifest["job_seconds"] = round(time.time() - t_job, 1)
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            log(f"== {tag} done {json.dumps(entry)}")
    log(f"all runs done in {manifest['job_seconds']} s")
    if args.smoke:
        log("smoke run finished (no summary)")
        return 0
    summary_cmd = [sys.executable, HERE / "summarize.py", args.out, args.out / "summary", "--seeds", ",".join(map(str, seeds))]
    if args.judge:
        summary_cmd.append("--judge")
    else:
        summary_cmd.append("--skip-w2c")
        log("summarizing ACEBench only (pass --judge to label When2Call with the paid judge). Raw When2Call replies are in "
            + str(args.out / "when2call"))
    sh(summary_cmd)
    log(f"summary: {args.out / 'summary' / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
