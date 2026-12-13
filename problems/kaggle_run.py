"""Run a .mojo file on a free Kaggle NVIDIA T4 and print its output.

Used by the `kaggle-run` pixi task in each problem folder:

    pixi run kaggle-run                      # the folder's default file
    pixi run kaggle-run p09.mojo --first-case

How it works: Kaggle has no live session like Colab, so each run is a batch
job. This script wraps the .mojo source in a small Python script, pushes it as
a private Kaggle notebook with a T4 GPU and internet turned on, waits for the
run to finish, prints its log, and exits with the program's exit code. Afterwards it
deletes the notebook (run with KAGGLE_KEEP=1 to keep it).

Needs a Kaggle API key in ~/.kaggle/kaggle.json and a phone-verified Kaggle
account (internet access is required to pip install Mojo).
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

MOJO_VERSION = "1.2.0"
MAX_VERSION = "26.7.0"
ACCELERATOR = "NvidiaTeslaT4"
TIMEOUT_SECONDS = "1200"  # stop runaway (e.g. hanging) programs after 20 min
EXIT_MARKER = "__MOJO_EXIT_CODE__="

# This runs on the Kaggle machine.
RUNNER = '''\
import os, shutil, subprocess, sys
src, name, args = {source!r}, {name!r}, {args!r}
print("Installing Mojo {mojo} / MAX {max} ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "mojo=={mojo}", "max=={max}"], check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                "--format=csv,noheader"])
os.makedirs("/kaggle/working", exist_ok=True)
path = os.path.join("/kaggle/working", name)
with open(path, "w") as f:
    f.write(src)
mojo = shutil.which("mojo") or os.path.join(os.path.dirname(sys.executable), "mojo")
print("$ mojo run " + " ".join([name] + args), flush=True)
code = subprocess.run([mojo, "run", path] + args).returncode
print("{marker}" + str(code), flush=True)
'''


def active_runs(api, user):
    """Return {kernel_ref: status} for this tool's notebooks still queued/running."""
    active = {}
    try:
        kernels = api.kernels_list(mine=True, page_size=100)
    except Exception:
        return active  # the check is a convenience; never block a run on it
    for k in kernels:
        ref = getattr(k, "ref", "")
        if not ref.startswith(f"{user}/mojo-"):
            continue
        try:
            status = str(api.kernels_status(ref).status).lower().rsplit(".", 1)[-1]
        except Exception:
            continue
        if status in ("queued", "running"):
            active[ref] = status
    return active


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: kaggle_run.py FILE.mojo [program args...]")
        return 2
    mojo_file = Path(sys.argv[1]).resolve()
    prog_args = sys.argv[2:]
    if not mojo_file.is_file():
        print(f"error: {mojo_file} not found")
        return 2

    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    # One private notebook per problem folder, overwritten by each run.
    slug = f"mojo-{mojo_file.parent.name}".lower().replace("_", "-")
    kernel = f"{user}/{slug}"

    # Kaggle allows only 2 GPU batch runs at a time, and a run keeps going on
    # Kaggle after Ctrl+C here. Check for earlier runs that are still active.
    active = active_runs(api, user)
    if kernel in active:
        print(f"An earlier run of {kernel} is still {active[kernel]} on Kaggle.")
        print("Wait for it to finish, or stop it on kaggle.com (Your Work ->")
        print("the notebook -> stop the session), then run this again.")
        return 1
    for ref, status in active.items():
        print(f"Note: {ref} is still {status} on Kaggle (uses one of 2 GPU slots).")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "run.py").write_text(
            RUNNER.format(
                source=mojo_file.read_text(),
                name=mojo_file.name,
                args=prog_args,
                mojo=MOJO_VERSION,
                max=MAX_VERSION,
                marker=EXIT_MARKER,
            )
        )
        (tmp / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": kernel,
                    "title": slug,
                    "code_file": "run.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": True,
                    "dataset_sources": [],
                    "competition_sources": [],
                    "kernel_sources": [],
                }
            )
        )
        print(f"Pushing {mojo_file.name} to Kaggle as {kernel} (T4) ...")
        resp = api.kernels_push(str(tmp), timeout=TIMEOUT_SECONDS, acc=ACCELERATOR)
        error = getattr(resp, "error", None)
        if error:
            print(f"Kaggle refused the push: {error}")
            if "session count" in str(error).lower():
                print("Two GPU runs are already queued or running on your account.")
                print("Stop them on kaggle.com (Your Work -> Active Events), or wait")
                print("for them to finish, then run this again. Runs whose notebook")
                print("was deleted can still hold a slot until Kaggle ends them.")
            return 1
        url = getattr(resp, "url", None)
        if url:
            print(f"Notebook: {url}")

    print("Waiting for the run to start (a fresh machine boots each time) ...")
    exit_code = None
    last = ""
    start = time.time()
    while True:
        status = str(getattr(api.kernels_status(kernel), "status", "")).lower()
        if status != last:
            print(f"  [{time.time() - start:5.0f}s] status: {status.rsplit('.', 1)[-1]}")
            last = status
        if any(s in status for s in ("complete", "error", "cancel")):
            break
        time.sleep(10)

    log = api.kernels_logs(kernel) or ""
    try:
        events = json.loads(log)
        text = "".join(e.get("data", "") for e in events)
    except (ValueError, TypeError, AttributeError):
        text = log
    print("----- output -----")
    for line in text.splitlines():
        if line.startswith(EXIT_MARKER):
            exit_code = int(line[len(EXIT_MARKER):])
            break  # what follows is Kaggle's own notebook-export noise
        else:
            print(line)
    print("------------------")

    # The output is printed above, so the notebook on Kaggle is only a copy.
    # Deleting it keeps the account tidy and avoids opening it in the editor
    # by accident (an interactive session holds a GPU until it is stopped).
    # Set KAGGLE_KEEP=1 to keep it and look at the run on kaggle.com.
    if os.environ.get("KAGGLE_KEEP") == "1":
        print(f"Kept the notebook: https://www.kaggle.com/code/{kernel}")
    else:
        try:
            api.kernels_delete(kernel, no_confirm=True)
            print("Deleted the notebook on Kaggle (set KAGGLE_KEEP=1 to keep it).")
        except Exception as e:  # a failed cleanup should not hide the result
            print(f"Could not delete the notebook on Kaggle: {e}")

    if exit_code is None:
        print(f"The run ended with status '{last.rsplit('.', 1)[-1]}' before the program finished.")
        return 1
    print(f"mojo exited with code {exit_code}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
