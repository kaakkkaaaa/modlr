"""Run a .mojo file on a free Kaggle NVIDIA T4 and print its output.

Used by the `kaggle-run`, `kaggle-compute-sanitizer` and `kaggle-status` pixi
tasks in each problem folder:

    pixi run kaggle-run                      # the folder's default file
    pixi run kaggle-run p09.mojo --first-case
    pixi run kaggle-compute-sanitizer p09.mojo --first-case   # = --sanitize
    SANITIZER=racecheck pixi run kaggle-compute-sanitizer     # other tools
    pixi run kaggle-status                   # = kaggle_run.py --status

`--sanitize` builds the file with `mojo build` and runs the binary under
NVIDIA's compute-sanitizer. The tool comes from $SANITIZER: memcheck (the
default), racecheck, synccheck or initcheck. cuda-gdb is not offered: Mojo
1.2.0's debug builds fail on the T4, Kaggle's only GPU.

`--status` runs nothing on Kaggle. It lists this tool's runs that are still
queued or running (flagging ones that look stuck) and the GPU hours left this
week. Kaggle's API cannot stop a run, so stuck runs must be stopped on the
website.

How it works: Kaggle has no live session like Colab, so each run is a batch
job. This script wraps the .mojo source in a small Python script, pushes it as
a private Kaggle notebook with a T4 GPU and internet turned on, waits for the
run to finish, prints its log, and exits with the program's exit code.

Afterwards it deletes the notebook, which also ends its Kaggle session. That
happens on every way out, including Ctrl+C and errors, so no session is left
running on Kaggle. KAGGLE_KEEP=1 keeps the notebook of a finished run.

Needs a Kaggle API key in ~/.kaggle/kaggle.json and a phone-verified Kaggle
account (internet access is required to pip install Mojo).
"""

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

MOJO_VERSION = "1.2.0"
MAX_VERSION = "26.7.0"
ACCELERATOR = "NvidiaTeslaT4"
TIMEOUT_SECONDS = "1200"  # stop runaway (e.g. hanging) programs after 20 min
EXIT_MARKER = "__MOJO_EXIT_CODE__="
# A run normally leaves the queue within a minute or two. One still queued
# after this long is almost certainly stuck and has to be cancelled by hand.
STUCK_AFTER_MINUTES = 30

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
tool = {tool!r}
if tool is None:
    print("$ mojo run " + " ".join([name] + args), flush=True)
    code = subprocess.run([mojo, "run", path] + args).returncode
else:
    # compute-sanitizer needs a binary, so build one first.
    binary = path[:-len(".mojo")]
    print("$ mojo build " + name + " -o " + os.path.basename(binary), flush=True)
    code = subprocess.run([mojo, "build", path, "-o", binary]).returncode
    if code == 0:
        sanitizer = (shutil.which("compute-sanitizer")
                     or "/usr/local/cuda/bin/compute-sanitizer")
        # Mojo hands out buffers from one big memory pool by default, which
        # hides overruns from memcheck; 0 gives each buffer its own allocation.
        env = dict(os.environ, MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT="0")
        print("$ compute-sanitizer --tool " + tool + " "
              + " ".join(["./" + os.path.basename(binary)] + args), flush=True)
        code = subprocess.run([sanitizer, "--tool", tool, binary] + args,
                              env=env).returncode
print("{marker}" + str(code), flush=True)
'''

SANITIZER_TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")


def minutes_since(when):
    """Minutes from a Kaggle timestamp (naive datetimes are UTC) to now, or None."""
    if not isinstance(when, datetime):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - when).total_seconds() / 60


def describe_wait(minutes):
    """Format a duration such as '7 min', '19 h 4 min' or '4 d 6 h'."""
    minutes = int(minutes)
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 24 * 60:
        return f"{minutes // 60} h {minutes % 60} min"
    return f"{minutes // (24 * 60)} d {minutes % (24 * 60) // 60} h"


def active_runs(api, user):
    """Return {kernel_ref: (status, minutes since it started or None)} for this
    tool's notebooks still queued/running."""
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
            active[ref] = (status, minutes_since(getattr(k, "last_run_time", None)))
    return active


def clean_up(api, kernel, finished):
    """Delete the run's notebook so nothing is left behind on Kaggle.

    Kaggle's API cannot stop a run directly, but deleting its notebook does:
    in a test, a run deleted after 33 s used about 2.5 min of GPU time
    instead of the 15 min it was set to sleep. So if we leave before the run
    is over (Ctrl+C, an error), deleting is what stops it.

    After a finished run the notebook is only a copy of the output printed
    above; KAGGLE_KEEP=1 keeps it to look at on kaggle.com. An unfinished
    run is always deleted, so it cannot keep using GPU time.
    """
    if finished and os.environ.get("KAGGLE_KEEP") == "1":
        print(f"Kept the notebook: https://www.kaggle.com/code/{kernel}")
        return
    try:
        api.kernels_delete(kernel, no_confirm=True)
    except Exception as e:  # a failed cleanup should not hide the result
        print(f"Could not delete the notebook on Kaggle: {str(e).splitlines()[0]}")
        if not finished:
            print("If the run is still going, stop it on kaggle.com (Active Events).")
        return
    if finished:
        print("Deleted the notebook on Kaggle (set KAGGLE_KEEP=1 to keep it).")
    else:
        print("Deleted the notebook on Kaggle, which stops the unfinished run there.")


def gpu_quota(api):
    """Return Kaggle's GPU quota statistics response, or None if unavailable.

    The high-level KaggleApi has no call for this, so it goes through the
    lower-level SDK client that KaggleApi uses internally.
    """
    try:
        from kagglesdk.kernels.types.kernels_api_service import (
            ApiGetAcceleratorQuotaStatisticsRequest,
        )

        with api.build_kaggle_client() as client:
            return client.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest()
            )
    except Exception:
        return None


def hours(td):
    return f"{td.total_seconds() / 3600:.2f} h"


def show_status(api, user) -> int:
    """Print active runs (flagging stuck ones) and the weekly GPU quota."""
    active = active_runs(api, user)
    if not active:
        print("No mojo-* runs are queued or running on Kaggle.")
    else:
        print("Runs on Kaggle:")
        stuck = False
        for ref, (status, waited) in sorted(active.items()):
            since = f" for {describe_wait(waited)}" if waited is not None else ""
            line = f"  {ref.split('/', 1)[1]}: {status}{since}"
            if status == "queued" and waited is not None and waited >= STUCK_AFTER_MINUTES:
                line += "  <- probably stuck"
                stuck = True
            print(line)
            print(f"    https://www.kaggle.com/code/{ref}")
        if stuck:
            print("Stuck runs never start on their own. Stop them on kaggle.com")
            print("(Active Events, or the notebook page above -> stop the session).")

    stats = gpu_quota(api)
    if stats is None or stats.gpu_quota is None:
        print("GPU quota: not available from the Kaggle API right now.")
        return 0
    q = stats.gpu_quota
    left = q.total_time_allowed - q.time_used - q.time_reserved
    # Kaggle's "reserved" time stayed at 0 while a run was going, so it does
    # not show active runs; mention it only when Kaggle reports some.
    reserved = f", {hours(q.time_reserved)} reserved" if q.time_reserved.total_seconds() > 0 else ""
    print(
        f"GPU quota this week: {hours(q.time_used)} used{reserved}, "
        f"{hours(left)} left of {hours(q.total_time_allowed)}"
    )
    refresh = stats.quota_refresh_time
    if isinstance(refresh, datetime):
        until = -minutes_since(refresh)
        when = f" (in {describe_wait(until)})" if until > 0 else ""
        print(f"Quota resets {refresh:%Y-%m-%d %H:%M} UTC{when}")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    tool = None  # None: plain `mojo run`; otherwise a compute-sanitizer tool
    if argv[:1] == ["--sanitize"]:
        argv = argv[1:]
        tool = os.environ.get("SANITIZER", "memcheck")
        if tool not in SANITIZER_TOOLS:
            print(f"error: SANITIZER must be one of {', '.join(SANITIZER_TOOLS)}, not '{tool}'")
            return 2
    if not argv:
        print("usage: kaggle_run.py FILE.mojo [program args...]")
        print("       kaggle_run.py --sanitize FILE.mojo [program args...]")
        print("       kaggle_run.py --status")
        return 2
    if argv[0] == "--status":
        api = KaggleApi()
        api.authenticate()
        return show_status(api, api.get_config_value("username"))
    mojo_file = Path(argv[0]).resolve()
    prog_args = argv[1:]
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
        status, waited = active[kernel]
        if status == "queued" and waited is not None and waited >= STUCK_AFTER_MINUTES:
            print(f"An earlier run of {kernel} has been queued on Kaggle for {describe_wait(waited)}.")
            print("Runs normally start within a minute or two, so it is probably stuck")
            print("and will not start on its own. Cancel it on kaggle.com (Your Work ->")
            print("the notebook -> stop the session), then run this again.")
        else:
            since = f" (for {describe_wait(waited)})" if waited is not None else ""
            print(f"An earlier run of {kernel} is still {status} on Kaggle{since}.")
            print("Wait for it to finish, or stop it on kaggle.com (Your Work ->")
            print("the notebook -> stop the session), then run this again.")
        return 1
    for ref, (status, waited) in active.items():
        since = f" for {describe_wait(waited)}" if waited is not None else ""
        print(f"Note: {ref} has been {status}{since} on Kaggle (uses one of 2 GPU slots).")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "run.py").write_text(
            RUNNER.format(
                source=mojo_file.read_text(),
                name=mojo_file.name,
                args=prog_args,
                mojo=MOJO_VERSION,
                max=MAX_VERSION,
                tool=tool,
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
        what = f"under compute-sanitizer ({tool}) " if tool else ""
        print(f"Pushing {mojo_file.name} {what}to Kaggle as {kernel} (T4) ...")
        resp = api.kernels_push(str(tmp), timeout=TIMEOUT_SECONDS, acc=ACCELERATOR)
        error = getattr(resp, "error", None)
        if error:
            print(f"Kaggle refused the push: {error}")
            if "session count" in str(error).lower():
                print("Two GPU runs are already queued or running on your account.")
                print("Stop them on kaggle.com (Your Work -> Active Events), or wait")
                print("for them to finish, then run this again. A run that was just")
                print("stopped can hold its slot for a few more minutes.")
            return 1
        url = getattr(resp, "url", None)
        if url:
            print(f"Notebook: {url}")

    print("Waiting for the run to start (a fresh machine boots each time) ...")
    exit_code = None
    last = ""
    finished = False  # True once Kaggle reports the run as over
    try:
        start = time.time()
        failures = 0
        while True:
            try:
                status = str(getattr(api.kernels_status(kernel), "status", "")).lower()
                failures = 0
            except Exception as e:
                # One failed check can be a network hiccup; several in a row
                # usually mean the notebook was deleted on kaggle.com.
                failures += 1
                if failures < 3:
                    time.sleep(10)
                    continue
                print(f"Lost track of {kernel} on Kaggle: {str(e).splitlines()[0]}")
                print("Was the notebook deleted on kaggle.com?")
                return 1
            if status != last:
                print(f"  [{time.time() - start:5.0f}s] status: {status.rsplit('.', 1)[-1]}")
                last = status
            if any(s in status for s in ("complete", "error", "cancel")):
                finished = True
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
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    finally:
        # Runs on every way out: success, failure, Ctrl+C or an error.
        clean_up(api, kernel, finished)

    if exit_code is None:
        print(f"The run ended with status '{last.rsplit('.', 1)[-1]}' before the program finished.")
        return 1
    print(f"{'compute-sanitizer' if tool else 'mojo'} exited with code {exit_code}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
