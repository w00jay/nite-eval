"""The real host of the intake command: commands by subprocess, the card by its lock file, llama-swap as a child.

Apart from `intake.py` so that the steps and their bars can be read, and tested with a stub, without this.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import time
from pathlib import Path

import httpx

from nite_engine.hook.launch import LoadError, load
from nite_eval import gpu_check

CLEAR_WAIT = 30.0  # seconds the card may take to show no process after the server has stopped


class Host:
    """The real host: commands by subprocess, the card by its lock file, llama-swap as a child process."""

    def __init__(self) -> None:
        self.lock: int | None = None
        self.swap: subprocess.Popen | None = None
        self.uuid: str | None = None

    def command(
        self, argv: list[str], cwd: str | None = None, env: dict | None = None, timeout: float | None = None
    ) -> tuple[int, str]:
        done = subprocess.run(
            argv, cwd=cwd, env={**os.environ, **(env or {})}, timeout=timeout, text=True, stdout=subprocess.PIPE
        )
        return done.returncode, done.stdout

    def _computing(self, uuid: str) -> list[int]:
        return [p.pid for p in gpu_check.list_compute_processes() if p.gpu_uuid == uuid]

    def take_card(self, plan: dict) -> str | None:
        """Lock the card, see it idle, start llama-swap holding the lock, wait for it. Returns what went wrong."""
        lock = Path(plan["lock"])
        lock.parent.mkdir(parents=True, exist_ok=True)
        self.lock = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + plan["lock_wait"]
        while True:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return f"card lock held: {lock} is in use by another job; not free after {plan['lock_wait']}s"
                time.sleep(5)
        self.uuid = plan["gpu_uuid"]
        if busy := self._computing(plan["gpu_uuid"]):
            return f"the card is in use: processes {busy} are computing on it"
        # the child inherits the lock, as the nightly's servers do: the card is free only once it has gone
        with Path(plan["out"], "llama-swap.log").open("w") as log:
            self.swap = subprocess.Popen(
                plan["swap"],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                pass_fds=(self.lock,),
                start_new_session=True,
            )
        Path(plan["out"], "llama-swap.pid").write_text(f"{self.swap.pid}\n")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.swap.poll() is not None:
                return f"llama-swap exited {self.swap.returncode} at start; see llama-swap.log"
            try:
                if httpx.get(plan["health"], timeout=2).status_code == 200:
                    return None
            except httpx.HTTPError:
                pass
            time.sleep(1)
        return f"llama-swap did not answer at {plan['health']} in 60s"

    def measure_fit(self, plan: dict, timeout: float) -> dict:
        """Have the server load the model, the one load of the run, and read from the driver what it took.

        `elsewhere` is every compute process on another card that was not there before the load. The headroom is
        the card's total less everything the driver counts as used on it. Both memory figures are read once, as
        the load returns: a model's use grows a little while it works, so neither is the run's peak.
        """
        uuid = plan["gpu_uuid"]
        before = {(p.pid, p.gpu_uuid) for p in gpu_check.list_compute_processes()}
        try:
            seconds = load(plan["model"], plan["base_v1"], timeout)
        except LoadError as e:
            return {"loaded": False, "error": str(e)}
        procs = gpu_check.list_compute_processes()
        card = next(g for g in gpu_check.list_gpus() if g.uuid == uuid)
        here = [p for p in procs if p.gpu_uuid == uuid]
        new = [p for p in procs if p.gpu_uuid != uuid and (p.pid, p.gpu_uuid) not in before]
        return {
            "loaded": True,
            "load_seconds": round(seconds, 1),
            "used_mib_at_load": sum(p.used_mib for p in here),
            "total_mib": card.total_mib,
            "headroom_mib": card.total_mib - card.used_mib,
            "on_card": len(here),
            "elsewhere": [{"pid": p.pid, "card": p.gpu_uuid[:12], "mib": p.used_mib} for p in new],
        }

    def release_card(self) -> str | None:
        """Stop the llama-swap this command started, by its PID, see the card clear, let the lock go.

        Returns what went wrong. llama-swap ends its log with "process exited but not StateStopping, current state:
        ready" whenever it is stopped by SIGTERM, whoever started it: it logs its child's exit before it has marked
        the child as stopping. The line is its own and says nothing went wrong, so it is not read here; what is
        checked is the thing that matters, that no process computes on the card once the server has gone.
        """
        problem = None
        if self.swap is not None and self.swap.poll() is None:
            self.swap.terminate()
            try:
                self.swap.wait(timeout=60)
            except subprocess.TimeoutExpired:
                problem = f"llama-swap (PID {self.swap.pid}) did not stop in 60s; it still holds the card's lock"
        if problem is None and self.uuid:
            deadline = time.monotonic() + CLEAR_WAIT
            while (busy := self._computing(self.uuid)) and time.monotonic() < deadline:
                time.sleep(1)
            if busy:
                problem = f"the card is not clear after the release: processes {busy} still compute on {self.uuid}"
        if self.lock is not None:
            os.close(self.lock)
            self.lock = None
        return problem
