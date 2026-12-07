"""gpu_study.py
The assistant study on a GPU machine, with local models too big for a
laptop. It lists the models, downloads them through Ollama, warns when one
won't fit in graphics memory, then hands them to run_study.py. Results go to
results_gpu/ so they stay apart from the laptop runs in results/.

    python paper/agent_study/gpu_study.py --list         # the models and what they need
    python paper/agent_study/gpu_study.py --pull         # download the missing ones
    python paper/agent_study/gpu_study.py                # run the study on all of them
    python paper/agent_study/gpu_study.py --only qwen3-14b medgemma-27b --repeats 1
    python paper/agent_study/gpu_study.py --summarize    # rebuild the tables only
    python paper/agent_study/gpu_study.py --dictionary   # the data dictionary arm, in results_gpu_dict/

The context window defaults to 32768 tokens here (16384 in the app), since a
GPU machine has the memory for it. Set CLINTAB_LOCAL_CTX to change it.

Standard library only.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from clintab import local_llm              # noqa: E402
from run_study import ALL_TASKS, TASKS      # noqa: E402

RUN_STUDY = os.path.join(HERE, "run_study.py")
DEFAULT_OUT = os.path.join(HERE, "results_gpu")
DEFAULT_CTX = "32768"

# Smallest to largest. download_gb is the Ollama download (4-bit weights);
# vram_gb is a rough guess at the graphics memory needed with a 32K context.
# A model that doesn't fit still runs, with part of it on the CPU, slower.
# "tools": the model drives the assistant with tool calls, as Claude does.
# "scripted": code runs the steps and the model only writes (clintab/scripted.py).
MODELS = [
    {"key": "qwen3-14b", "tag": "qwen3:14b", "size": "small",
     "download_gb": 9.3, "vram_gb": 12, "modes": ["tools"],
     "about": "Next size up from qwen3:8b, the best local model on the laptop. "
              "Shows whether a little more size fixes its wrong cohort filters."},
    {"key": "medgemma-27b", "tag": "medgemma:27b", "size": "medium",
     "download_gb": 17, "vram_gb": 22, "modes": ["scripted"],
     "about": "Google's Gemma 3 trained further on medical text. Can't call tools "
              "in Ollama, so it runs in scripted mode only."},
    {"key": "qwen3-32b", "tag": "qwen3:32b", "size": "medium",
     "download_gb": 20, "vram_gb": 25, "modes": ["tools", "scripted"],
     "about": "A general model about MedGemma's size. Its scripted runs are the "
              "fair comparison for MedGemma; its tool runs show what the mode costs."},
    {"key": "gemma3-27b", "tag": "gemma3:27b", "size": "medium",
     "download_gb": 17, "vram_gb": 22, "modes": ["scripted"],
     "about": "The general model MedGemma 27B was trained from. Next to MedGemma it "
              "shows what the medical training changes. No tool calls in Ollama."},
    {"key": "gpt-oss-20b", "tag": "gpt-oss:20b", "size": "small",
     "download_gb": 14, "vram_gb": 16, "modes": ["tools", "scripted"],
     "about": "The small gpt-oss. It fits on one 32 GB card, so its runs show whether "
              "gpt-oss:120b's tool-call errors come from the model or from running "
              "partly on the CPU."},
    {"key": "gpt-oss-120b", "tag": "gpt-oss:120b", "size": "large",
     "download_gb": 65, "vram_gb": 70, "modes": ["tools"],
     "about": "OpenAI's largest open model, built for tool use and reasoning. "
              "The closest a local model gets to Claude on this task."},
]


def specs(model):
    """The run_study.py --models entries for one model."""
    return [("scripted:" if mode == "scripted" else "") + local_llm.PREFIX + model["tag"]
            for mode in model["modes"]]


def pick(keys):
    if not keys:
        return MODELS
    by_key = {m["key"]: m for m in MODELS}
    unknown = [k for k in keys if k not in by_key]
    if unknown:
        sys.exit(f"Unknown model: {', '.join(unknown)}. Choose from: {', '.join(by_key)}")
    return [by_key[k] for k in keys]


# ---------------------------------------------------------------------------
# the machine
# ---------------------------------------------------------------------------
def gpu_memory_gb():
    """Total graphics memory across the NVIDIA GPUs, in GB, or None if
    nvidia-smi isn't there. Ollama splits a big model across GPUs, so the
    total is what counts."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    mib = [float(x) for x in out.stdout.split() if x.strip().replace(".", "", 1).isdigit()]
    return round(sum(mib) / 1024, 1) if mib else None


def fits(model, gpu_gb):
    return gpu_gb is not None and gpu_gb >= model["vram_gb"]


def show(models, gpu_gb):
    print("GPU memory: " + (f"{gpu_gb} GB" if gpu_gb is not None
                            else "no NVIDIA GPU found, models would run on the CPU"))
    print()
    for m in models:
        fit = "fits" if fits(m, gpu_gb) else "partly on CPU"
        print(f"{m['key']}  ({m['size']}, Ollama tag {m['tag']})")
        print(f"  download {m['download_gb']} GB, needs about {m['vram_gb']} GB: {fit}")
        print(f"  runs as: {', '.join(specs(m))}")
        print(f"  {m['about']}")
        print()


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
def is_installed(tag, have):
    return tag in have or tag + ":latest" in have


def pull(tag):
    """Download one model through Ollama's API, printing progress."""
    print(f"Downloading {tag}")
    body = json.dumps({"model": tag, "stream": True}).encode("utf-8")
    req = urllib.request.Request(local_llm.URL + "/api/pull", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    last = ""
    try:
        # the timeout is per read, so a long download is fine while bytes arrive
        with urllib.request.urlopen(req, timeout=300) as resp:
            for line in resp:
                if not line.strip():
                    continue
                msg = json.loads(line)
                if msg.get("error"):
                    raise local_llm.LocalModelError(msg["error"])
                status = msg.get("status", "")
                total, done = msg.get("total"), msg.get("completed")
                if total and done:
                    print(f"\r  {status[:40]:40} {100 * done / total:5.1f}% of "
                          f"{total / 1e9:.1f} GB", end="", flush=True)
                elif status != last:
                    print(("\n" if last.startswith("pulling") else "") + "  " + status, flush=True)
                last = status
    except (urllib.error.URLError, OSError) as e:
        raise local_llm.LocalModelError(f"Downloading {tag} failed: {e}") from e
    print()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the models and stop")
    ap.add_argument("--pull", action="store_true", help="download the missing models and stop")
    ap.add_argument("--only", nargs="+", metavar="MODEL",
                    help="run some of the models: " + ", ".join(m["key"] for m in MODELS))
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(ALL_TASKS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", help=f"results folder (default {DEFAULT_OUT}, "
                                  "or results_gpu_dict with --dictionary)")
    ap.add_argument("--dictionary", action="store_true",
                    help="give every run the demo data dictionary (a separate study arm)")
    ap.add_argument("--summarize", action="store_true", help="only rebuild the tables")
    a = ap.parse_args()
    models = pick(a.only)
    out = os.path.abspath(a.out or (DEFAULT_OUT + "_dict" if a.dictionary else DEFAULT_OUT))

    if a.list:
        show(models, gpu_memory_gb())
        return
    if a.summarize:
        subprocess.run([sys.executable, RUN_STUDY, "--summarize", "--out", out], check=False)
        return

    try:
        have = local_llm.installed_models(timeout=5)
    except local_llm.LocalModelError as e:
        sys.exit(str(e) + " On Linux: ollama serve")
    missing = [m for m in models if not is_installed(m["tag"], have)]

    if a.pull:
        if not missing:
            print("All the models are already downloaded.")
        for m in missing:
            try:
                pull(m["tag"])
            except local_llm.LocalModelError as e:
                sys.exit(str(e))
        return
    if missing:
        sys.exit("Not downloaded yet: " + ", ".join(m["tag"] for m in missing)
                 + ". Run: python paper/agent_study/gpu_study.py --pull")

    gpu_gb = gpu_memory_gb()
    if gpu_gb is None:
        print("No NVIDIA GPU found. The models will run on the CPU and take a long time.")
    for m in models:
        if gpu_gb is not None and not fits(m, gpu_gb):
            print(f"{m['tag']} needs about {m['vram_gb']} GB and the GPUs have {gpu_gb} GB, "
                  "so part of it will run on the CPU, slower.")

    env = {**os.environ}
    env.setdefault("CLINTAB_LOCAL_CTX", DEFAULT_CTX)
    print(f"Context window: {env['CLINTAB_LOCAL_CTX']} tokens. Results: {out}", flush=True)
    run = [s for m in models for s in specs(m)]
    subprocess.run([sys.executable, RUN_STUDY, "--models", *run, "--tasks", *a.tasks,
                    "--repeats", str(a.repeats), "--out", out]
                   + (["--dictionary"] if a.dictionary else []),
                   env=env, cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
