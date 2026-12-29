"""Local-only controller for one L4 on Lightning and two GPUs on Modal.

Only an ephemeral invitation and relay access are given to the Lightning job.
The SDK and credentials are used here on the operator's computer.
"""

import contextlib
import hashlib
import json
import os
import re
import secrets
import shlex
import tarfile
import tempfile
import time
from pathlib import Path

from friends_run import card_is, check_answer, require

HERE = Path(__file__).resolve().parent
FILES = ("friends_guest.py", "friends_run.py", "worker.py", "models.json")
JOB_SECONDS = 480
CAPACITY_SECONDS = 1920
BOLT_STUDY_SECONDS = 2700
QUEUE_SECONDS = 1200
TERMINAL = {"failed", "stopped", "completed", "deleted"}


def package(binary_dir, dest):
    """Explicit file allowlist. Never send a checkout, dotfiles or user logs."""
    files = [HERE / f for f in FILES] + [binary_dir / "tendril"]
    with tarfile.open(dest, "w:gz", compresslevel=2) as archive:
        for file in files:
            require(file.is_file() and not file.is_symlink(), "missing benchmark file")
            archive.add(file, arcname=file.name, recursive=False)
    with dest.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(remote, digest, *, capacity=False, compare=False):
    # The mounted drive is shared with the teamspace. Verify a private copy
    # before extracting or executing it. No session material on the command line.
    require(bool(re.fullmatch(r"uploads/tendril-[0-9a-f]{24}\.tar\.gz", remote)), "unexpected path")
    require(bool(re.fullmatch("[a-f0-9]{64}", digest)), "invalid archive digest")
    script = f"""set -eu
umask 077
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
cp /teamspace/{remote} peer.tar.gz
echo '{digest}  peer.tar.gz' | sha256sum --check --status
tar -xzf peer.tar.gz
python3 -u friends_guest.py"""
    return f"timeout -k 5s {job_seconds(capacity, compare)}s sh -c {shlex.quote(script)}"


def job_seconds(capacity, compare):
    if capacity and compare:
        return BOLT_STUDY_SECONDS
    return CAPACITY_SECONDS if capacity or compare else JOB_SECONDS


def select_space(spaces):
    requested = os.environ.get("BENCH_TEAMSPACE")
    candidates = [space for space in spaces if not requested or space.id == requested]
    require(candidates, "service account needs Member access to a test teamspace")
    require(len(candidates) == 1, "select a test teamspace ID with BENCH_TEAMSPACE")
    return candidates[0]


def gcp_account(accounts):
    # Do not fall back to a private account or a different network when
    # Lightning's public Google Cloud compute location is unavailable.
    matches = [a for a in accounts if {"gcp", "lightning", "public"} <= set(re.findall("[a-z]+", a.name.lower()))]
    require(len(matches) == 1 and matches[0].id, "need one public Lightning GCP compute location")
    return matches[0].id


def check_cloud(member, region, confirmed_account=False, *, turn=0, vision=False):
    """An observed GCP DMI vendor or an actual GCP region is required."""
    info = member["identity"]
    require(member["index"] == 1 and info["provisioner"] == "Lightning AI"
            and card_is(info["gpu"]["name"], "L4"), "unexpected independent worker")
    if not info.get("cloud") and (confirmed_account or re.fullmatch(
            r"(?:us|northamerica|europe|asia|australia|southamerica)-[a-z]+\d+(?:-[a-z])?", region)):
        info["cloud"] = "GCP"
        info["placement_source"] = "Lightning cloud account" if confirmed_account else "Lightning region"
    else:
        info["placement_source"] = "system vendor"
    require(info.get("cloud") == "GCP", "could not confirm the worker's cloud network")
    info["region"] = region if re.fullmatch(r"[a-z]+-[a-z]+\d+(?:-[a-z])?", region) else None
    require(len(member["answers"]) == 1, "expected a single independent reply")
    check_answer(member["answers"][0], (1 + turn) % 3, vision)


def read_reply(job, cloud_id, mailbox, *, capacity=False, compare=False, vision=False):
    # Only one job. A fresh SDK log tail may include previous rounds.
    # Number each record and send one cumulative snapshot per round.
    deadline = time.monotonic() + job_seconds(capacity, compare) + (QUEUE_SECONDS if capacity or compare else 0)
    answers = []
    region = None
    errors = 0
    last_state = None
    prepared = False
    while time.monotonic() < deadline:
        if mailbox.get(block=False, partition="closed"):
            return
        try:
            job.refresh()
            state = str(job.state)
            if state != last_state and state in {"creating", "running", "pending"} | TERMINAL:
                print("Independent worker state", state, flush=True)
                last_state = state
            logs = job.logs(tail=60) if state == "running" or state in TERMINAL else ""
            errors = 0
        except Exception:  # SDK log service can lag while a job starts
            errors += 1
            if errors >= 3:
                raise
            time.sleep(3)
            continue
        for line in logs.splitlines():
            require("FRIENDS_GUEST_FAILED" not in line, "independent worker failed")
            if not prepared and re.fullmatch(r"FRIENDS_PREPARED [0-9]+ [0-9]+\.[0-9]+", line):
                prepared = True
                print("Independent worker prepared", *line.split()[1:], flush=True)
            if not line.startswith("FRIENDS_GUEST "):
                continue
            member = json.loads(line.split(" ", 1)[1])
            turn = member.pop("turn")
            require(0 <= turn <= len(answers), "missing independent round")
            if turn < len(answers):
                require(member["answers"] == [answers[turn]], "conflicting independent reply")
                continue
            account = job.cloud_account
            if region is None:
                region = ""
                if account is not None:
                    with contextlib.suppress(Exception):
                        region = account.refresh().region or ""
            check_cloud(member, region, account is not None and account.id == cloud_id,
                        turn=0 if compare else turn, vision=vision)
            answers.extend(member["answers"])
            mailbox.put(member if compare else {**member, "answers": answers.copy()}, partition="answer")
            print("Independent worker answered round", turn + 1, flush=True)
            if len(answers) == (4 if compare else (7 if capacity else 1)):
                return
        require(state not in TERMINAL, "job ended before returning a reply")
        time.sleep(3)
    raise TimeoutError("independent worker timed out")


def trial(coordinator, mailbox, binary_dir, space, jobs, cloud_id, case="", *,
          compare=False, wan=False, wan_prefetch=False):
    require(case in ("", "bolt74_iq3", "qwen4") and not (compare and (case == "qwen4" or wan)),
            "unsupported independent test")
    require(not wan or case, "WAN client requires a capacity model")
    require(not wan_prefetch or (wan and case == "bolt74_iq3"), "WAN prefetch requires a Bolt WAN host")
    capacity = bool(case)
    vision = case == "qwen4"
    name = "tendril-" + secrets.token_hex(12)
    remote = f"uploads/{name}.tar.gz"
    with tempfile.TemporaryDirectory() as work, contextlib.ExitStack() as stack:
        archive = Path(work) / "peer.tar.gz"
        digest = package(binary_dir, archive)
        space.upload_file(str(archive), remote_path=remote, progress_bar=False, cloud_account=cloud_id)
        stack.callback(space.delete_file, remote, cloud_account=cloud_id)
        # A preempted host cannot inherit the original group's connections.
        # Let exactly one allocation start model preparation.
        mailbox.put(True, partition="start")
        call = coordinator.spawn(vision, False, capacity, capacity, case, mailbox,
                                 compare=compare, wan=wan, wan_prefetch=wan_prefetch)
        job = None
        try:
            config = mailbox.get(timeout=720, partition="session")
            if config is None:
                return call.get(timeout=45)
            require(set(config) == {"relay", "auth", "invite"} and config["relay"].startswith("https://"),
                    "expected a private relay invitation")
            if capacity:
                config = {**config, "case": case}
            if wan_prefetch:
                config = {**config, "wan_prefetch": True}
            if compare:
                config = {**config, "compare": True}
            job = jobs.run(name=name, teamspace=space, cloud_account=cloud_id,
                           command=command(remote, digest, capacity=capacity, compare=compare),
                           image="python:3.12-trixie", machine="lit-l4-1", num_machines=1,
                           max_run_attempts=1, keep_minutes=0, interruptible=False,
                           secrets={"TENDRIL_ROUND": json.dumps(config)})
            print("Independent L4 job submitted", flush=True)
            read_reply(job, cloud_id, mailbox, capacity=capacity, compare=compare, vision=vision)
            result = call.get(timeout=640 if compare else 140)
        except BaseException:
            with contextlib.suppress(Exception):
                call.cancel(terminate_containers=True)
            raise
        finally:
            if job is not None:
                try:
                    job.refresh()
                    if str(job.state) not in TERMINAL:
                        job.stop()
                finally:
                    job.wait(timeout=75)
                require(str(job.state) in TERMINAL, "check independent job status")
                if job.started_at and job.stopped_at:
                    print("Lightning runtime in seconds", round((job.stopped_at - job.started_at).total_seconds(), 1))
        return result


def run_once(coordinator, mailbox, binary_dir, case="", *, compare=False, wan=False, wan_prefetch=False):
    from lightning_sdk import CloudAccount, Job, Teamspace
    # Keep the operator's API keys, job logs, and session access out of
    # exception messages and traceback locals from the provider clients.
    try:
        space = select_space(Teamspace.list())
        account = gcp_account(CloudAccount.list(teamspace=space))
        return trial(coordinator, mailbox, binary_dir, space, Job, account, case,
                     compare=compare, wan=wan, wan_prefetch=wan_prefetch)
    except Exception as exc:  # noqa: BLE001 - third-party exceptions may include access credentials
        problem = type(exc).__name__
    raise RuntimeError(f"Lightning trial incomplete ({problem}). Check teamspace access and job status.")
