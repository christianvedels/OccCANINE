"""Bounded preparation workers with persistent progress and a baseline gate."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .io import config_from, preflight, write_json


def execute_queue(tasks, directory, status_path, *, final=None, workers=2):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pending = list(tasks)
    running = []
    completed = []
    failed = []
    started = datetime.now(timezone.utc).isoformat()
    status = {}
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="8", OMP_NUM_THREADS="8")

    def save(state):
        status.update(state=state, started=started, updated=datetime.now(timezone.utc).isoformat(),
                      pending=[name for name, _ in pending],
                      running=[{"name": name, "pid": process.pid, "log": str(directory / (name + ".log"))}
                               for name, process, _ in running], completed=completed, failed=failed)
        write_json(status_path, status)

    try:
        while pending or running:
            while pending and len(running) < workers:
                name, command = pending.pop(0)
                log = (directory / (name + ".log")).open("w")
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, env=environment)
                running.append((name, process, log))
            save("preparing")
            time.sleep(1)
            active = []
            for name, process, log in running:
                code = process.poll()
                if code is None:
                    active.append((name, process, log))
                else:
                    log.close()
                    result = {"name": name, "return_code": code, "log": str(directory / (name + ".log"))}
                    (completed if code == 0 else failed).append(result)
            running = active
        if failed:
            save("preparation_failed")
            raise RuntimeError("Preparation failed; baseline was not run. Inspect the recorded task logs.")
        if final:
            name, command = final
            log = (directory / (name + ".log")).open("w")
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, env=environment)
            running = [(name, process, log)]
            save("baseline_running")
            code = process.wait()
            log.close()
            running = []
            result = {"name": name, "return_code": code, "log": str(directory / (name + ".log"))}
            (completed if code == 0 else failed).append(result)
            save("baseline_computed_unvalidated" if code == 0 else "baseline_failed")
            if code:
                raise RuntimeError("Baseline failed; inspect its recorded log.")
        else:
            save("preparation_complete")
    except BaseException:
        for _, process, log in running:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()
        raise
    return status


def run(config_path):
    config = config_from(config_path)
    preflight(config)
    prefix = [sys.executable, "-m", "Tools.ward", "--config", str(Path(config_path).resolve())]
    tasks = [(f"raw-{year}", prefix + ["prepare-raw", "--years", str(year)])
             for year in sorted(config.get("raw_sources", {}), reverse=True)]
    tasks += [(f"census-{year}", prefix + ["prepare-census", "--years", str(year)])
              for year in sorted(config["census"])]
    tasks += [("clp-links", prefix + ["prepare-links"])]
    log_directory = config["workspace"] / "logs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    execute_queue(tasks, log_directory, config["workspace"] / "results" / "job_status.json",
                  final=("baseline", prefix + ["baseline"]), workers=2)
