"""Matched base vs v4 evaluation on one Modal H100, in one job.

Both Q4_K_M GGUFs are served with llama.cpp b12907 llama-server using the published flags (greedy, temperature 0,
thinking off, -c 49152 -np 4). For every seed in --seeds the job serves each model with `--seed <seed>`
(server-side sampling seed) and runs, into fresh directories:
  * ACEBench zh+en non-agent: verify_ace.py (generation, coverage check, pinned ACEBench grader), label base-4b / sft-v4
  * When2Call generation, 600-item sample: w2c_gen.py raw replies (judged afterwards on the box, see README.md)
Model order alternates per seed. Outputs go to the Modal volume halo-h100-eval under runs/<run_id>/.

  modal run projects/local-assistant/results/h100_eval/modal_eval.py --mode smoke
  modal run projects/local-assistant/results/h100_eval/modal_eval.py --mode full --seeds 0,1,2
llama-server is compiled once for sm_90 by build_llama (CPU container) and kept on the volume.
The base GGUF must be on the volume at gguf/qwen35-4b-base-Q4_K_M.gguf (BASE_GGUF_PROVENANCE.md); v4 is downloaded
from Hugging Face. Both are checked against the provenance SHA-256 before use.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LA = HERE.parents[1] if len(HERE.parents) > 2 else HERE   # inside the container the file is /root/modal_eval.py
LLAMA_TAG = "b12907"
ACEBENCH_COMMIT = "56dd66cf6439b0d9655ee1b353e4cd745c6f664e"
WHEN2CALL_COMMIT = "ecc8d42388e91ab37e7e737d48e16e8ecea3d1dc"
GPU = "H100!"   # "!" stops Modal from substituting a different GPU type
VOL = "/vol"
MODELS = {
    "base-4b": {"path": f"{VOL}/gguf/qwen35-4b-base-Q4_K_M.gguf",
                "sha256": "9d0f54c86adc14e336f909bf615c81fae5b5651d7a260938447f7192b3611b66"},
    "sft-v4": {"path": f"{VOL}/gguf/qwen35-4b-v4-Q4_K_M.gguf",
               "url": "https://huggingface.co/frankzhu1994/qwen35-4b-local-assistant-v4/resolve/main/qwen35-4b-v4-Q4_K_M.gguf",
               "sha256": "dd49131d0d6dda58b929eda911c5afa9f33a6209149301a8665d18c874cdade5"},
}
SERVER_FLAGS = ["--jinja", "-ngl", "99", "-c", "49152", "-np", "4", "-cram", "0", "--host", "127.0.0.1",
                "--port", "8080", "--chat-template-kwargs", '{"enable_thinking":false}', "-t", "4"]

LLAMA_DIR = f"{VOL}/llama.cpp-{LLAMA_TAG}-sm90"
LLAMA_BIN = f"{LLAMA_DIR}/build/bin"
CMAKE = ("cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release "
         "-DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
         "-DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF "
         "-DLLAMA_BUILD_UI=OFF -DGGML_NATIVE=OFF -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined")
# The CPU build container has no libcuda.so.1; the linker flag lets llama-server link against the CUDA stub.

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "cmake", "build-essential", "ca-certificates")
    .run_commands(
        f"git clone https://github.com/chenchen0103/ACEBench /opt/ACEBench && git -C /opt/ACEBench checkout -q {ACEBENCH_COMMIT}",
        f"git clone https://github.com/NVIDIA/When2Call /opt/When2Call && git -C /opt/When2Call checkout -q {WHEN2CALL_COMMIT}",
    )
    .pip_install("pandas==2.2.3", "openpyxl==3.1.5", "tqdm==4.67.1")
    .env({"LD_LIBRARY_PATH": f"{LLAMA_BIN}:/usr/local/cuda/lib64"})
    .add_local_dir(LA / "results/acebench/code", "/code/acebench", ignore=["__pycache__"])
    .add_local_file(LA / "results/when2call/generation/code/w2c_gen.py", "/code/w2c/w2c_gen.py")
    .add_local_file(LA / "results/when2call/generation/code/w2c_sample.py", "/code/w2c/w2c_sample.py")
    .add_local_file(HERE / "build_w2c_items.py", "/code/h100/build_w2c_items.py")
    .add_local_file(LA / "results/when2call/sample_meta.json", "/code/when2call/sample_meta.json")
)

app = modal.App("halo-h100-eval", image=image)
volume = modal.Volume.from_name("halo-h100-eval", create_if_missing=True)


def sha256(path):
    out = subprocess.check_output(["sha256sum", path], text=True)
    return out.split()[0]


def fetch_models(log):
    for label, spec in MODELS.items():
        path = Path(spec["path"])
        if not path.exists() and spec.get("url"):
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-fsSL", "-o", f"{path}.part", spec["url"]], check=True)
            os.replace(f"{path}.part", path)
            volume.commit()
        digest = sha256(path)
        if digest != spec["sha256"]:
            raise RuntimeError(f"{label}: SHA-256 {digest} does not match provenance")
        log(f"{label}: {path.name} sha256 ok")


def start_server(label, seed, logfile):
    binary = f"{LLAMA_BIN}/llama-server"
    stream = open(logfile, "w")
    proc = subprocess.Popen([binary, "-m", MODELS[label]["path"], *SERVER_FLAGS, "--seed", str(seed)],
                            stdout=stream, stderr=subprocess.STDOUT)
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited for {label}; see {logfile}")
        if subprocess.run(["curl", "-sf", "http://127.0.0.1:8080/health"], capture_output=True).returncode == 0:
            return proc
        time.sleep(1)
    proc.kill()
    raise RuntimeError(f"llama-server did not become healthy for {label}")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run(cmd, logfile, timeout):
    t0 = time.time()
    with open(logfile, "a") as stream:
        stream.write("$ " + " ".join(cmd) + "\n")
        stream.flush()
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {logfile}")
    return round(time.time() - t0, 1)


@app.function(cpu=32.0, memory=32768, timeout=2 * 3600, volumes={VOL: volume})
def build_llama():
    """Compile llama.cpp b12907 llama-server for sm_90 once (CPU container) and keep it on the volume."""
    if Path(LLAMA_BIN, "llama-server").exists():
        return "cached"
    tmp = f"/tmp/llama.cpp-{LLAMA_TAG}"
    subprocess.run(f"curl -fsSL https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_TAG}.tar.gz | tar xz -C /tmp",
                   shell=True, check=True)
    subprocess.run(f"cd {tmp} && {CMAKE} && cmake --build build -j32 --target llama-server", shell=True, check=True)
    subprocess.run(f"rm -rf {LLAMA_DIR}.part && mkdir -p {LLAMA_DIR}.part/build && cp -a {tmp}/build/bin {LLAMA_DIR}.part/build/ "
                   f"&& mv {LLAMA_DIR}.part {LLAMA_DIR}", shell=True, check=True)
    volume.commit()
    return "built"


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=3 * 3600, volumes={VOL: volume})
def evaluate(run_id: str, seeds: list[int], smoke: bool = False):
    root = Path(VOL) / "runs" / run_id
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"{root} already exists; use a new run_id")
    root.mkdir(parents=True)
    (root / "logs").mkdir()
    job_log = root / "logs/job.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with job_log.open("a") as stream:
            stream.write(line + "\n")

    t_job = time.time()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                  text=True).strip()
    log(f"gpu: {gpu}")
    items = root / "w2c_items.jsonl"
    subprocess.run(["python", "/code/h100/build_w2c_items.py", "/opt/When2Call", str(items)], check=True,
                   env={**os.environ, "W2C_META": "/code/when2call/sample_meta.json"})
    fetch_models(log)
    manifest = {"run_id": run_id, "gpu": gpu, "seeds": seeds, "smoke": smoke, "llama_cpp": LLAMA_TAG,
                "acebench": ACEBENCH_COMMIT, "when2call": WHEN2CALL_COMMIT, "server_flags": SERVER_FLAGS,
                "python": subprocess.check_output(["python", "--version"], text=True).strip(),
                "models": {k: {"file": Path(v["path"]).name, "sha256": v["sha256"]} for k, v in MODELS.items()},
                "runs": []}
    labels = list(MODELS)
    for i, seed in enumerate(seeds):
        for label in (labels if i % 2 == 0 else labels[::-1]):
            tag = f"{label}_seed{seed}"
            log(f"== {tag} start")
            entry = {"model": label, "seed": seed}
            t_run = time.time()
            proc = start_server(label, seed, root / f"logs/server_{tag}.log")
            try:
                ace_out = root / "acebench" / tag
                w2c_out = root / "when2call" / f"{tag}.jsonl"
                w2c_out.parent.mkdir(parents=True, exist_ok=True)
                if smoke:
                    cmd = ["python", "/code/acebench/ace_gen.py", "--root", "/opt/ACEBench", "--url", "http://127.0.0.1:8080",
                           "--model", label, "--out", str(ace_out), "--langs", "en", "--cats", "normal_atom_bool,special_incomplete",
                           "--limit", "3"]
                    w2c_cmd = ["python", "/code/w2c/w2c_gen.py", "--items", str(items), "--out", str(w2c_out),
                               "--threads", "4", "--max-tokens", "512", "--limit", "6"]
                else:
                    cmd = ["python", "/code/acebench/verify_ace.py", "--model", label, "--url", "http://127.0.0.1:8080",
                           "--root", "/opt/ACEBench", "--out", str(ace_out)]
                    w2c_cmd = ["python", "/code/w2c/w2c_gen.py", "--items", str(items), "--out", str(w2c_out),
                               "--threads", "4", "--max-tokens", "512"]
                ace_log = root / f"logs/ace_{tag}.log"
                entry["ace_seconds"] = run(cmd, ace_log, 2 * 3600)
                if not smoke:
                    last = [l for l in ace_log.read_text().splitlines() if l.startswith("{")][-1]
                    entry["acebench"] = json.loads(last)[label]
                entry["w2c_seconds"] = run(w2c_cmd, root / f"logs/w2c_{tag}.log", 3600)
                rows = [json.loads(l) for l in w2c_out.read_text().splitlines() if l.strip()]
                entry["w2c_rows"] = len(rows)
                entry["w2c_errors"] = sum(str(r.get("finish", "")).startswith("error") for r in rows)
            finally:
                stop_server(proc)
            entry["run_seconds"] = round(time.time() - t_run, 1)
            manifest["runs"].append(entry)
            log(f"== {tag} done {json.dumps(entry)}")
            manifest["job_seconds"] = round(time.time() - t_job, 1)
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            volume.commit()
    manifest["job_seconds"] = round(time.time() - t_job, 1)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    volume.commit()
    log(f"ALL_DONE {manifest['job_seconds']} s")
    return manifest


@app.local_entrypoint()
def main(mode: str = "smoke", seeds: str = "0,1,2", run_id: str = ""):
    seed_list = [int(s) for s in seeds.split(",")]
    smoke = mode == "smoke"
    if smoke:
        seed_list = seed_list[:1]
    run_id = run_id or f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"run_id {run_id}")
    print("llama.cpp:", build_llama.remote())
    result = evaluate.remote(run_id, seed_list, smoke)
    print(json.dumps(result, indent=2))
