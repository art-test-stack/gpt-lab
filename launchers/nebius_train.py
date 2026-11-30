"""Run single-node GPU training and stop the configured Nebius VM afterward."""

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from _launch import cache_environment, parse_launch, worker_command


def instance(vm_id, action):
    timeout = 240 if action == "start" else 60
    command = [
        "nebius", "compute", "instance", action, "--id", vm_id,
        "--format", "json", "--no-progress", "--timeout", f"{timeout}s",
    ]
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout + 10).stdout
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError(f"Nebius instance {action} failed") from None


def status(vm_id):
    try:
        return json.loads(instance(vm_id, "get"))["status"]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("Nebius returned no VM status") from None


def wait_for_ssh(vm_id, target, user):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        vm = status(vm_id)
        if vm.get("state") not in {"STARTING", "RUNNING"}:
            raise RuntimeError("Nebius VM left its startup or running state while waiting for SSH")
        if vm["state"] == "RUNNING":
            ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
            host = target
            if not host:
                for interface in vm.get("network_interfaces", []):
                    address = (interface.get("public_ip_address") or {}).get("address")
                    if address:
                        host = str(ipaddress.ip_interface(address).ip)
                        ssh.extend(["-o", f"HostKeyAlias={vm_id}", "-l", user])
                        break
            if host:
                ssh.extend(["--", host])
                try:
                    if subprocess.run([*ssh, "true"], capture_output=True, timeout=10).returncode == 0:
                        return ssh
                except subprocess.TimeoutExpired:
                    pass
        time.sleep(3)
    raise RuntimeError("Timed out waiting for SSH on the Nebius VM")


def stop_vm(vm_id):
    print("Stopping the Nebius VM", flush=True)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            state = status(vm_id).get("state")
            if state == "STOPPED":
                return
            if state != "STOPPING":
                instance(vm_id, "stop")
        except RuntimeError:
            pass
        time.sleep(3)
    raise RuntimeError("Could not confirm Nebius VM shutdown. Check its state in the Nebius console.")


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--host", help="SSH target override for the VM configured in .env")
    args, sha, train_args = parse_launch(parser)
    vm_id = os.environ.get("NEBIUS_INSTANCE_ID")
    target = args.host or os.environ.get("NEBIUS_SSH_TARGET")
    user = os.environ.get("NEBIUS_SSH_USER")
    if not vm_id or not (target or user):
        parser.error("set NEBIUS_INSTANCE_ID and either NEBIUS_SSH_TARGET or NEBIUS_SSH_USER in .env")
    if not shutil.which("nebius") or not shutil.which("ssh"):
        parser.error("nebius and ssh must be on PATH")

    cache_env = cache_environment()
    command = worker_command(sha, args.gpus, train_args, cache_from_stdin=bool(cache_env))
    cache = Path.home() / ".cache" / "gpt-lab-launchers"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = cache / (hashlib.sha256(vm_id.encode()).hexdigest() + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another local launcher is using this Nebius VM") from None
        state = status(vm_id).get("state")
        if state not in {"STOPPED", "STARTING", "RUNNING"}:
            raise RuntimeError("Nebius VM must be stopped, starting, or running")
        try:
            if state == "STOPPED":
                print("Starting the Nebius VM", flush=True)
                instance(vm_id, "start")
            ssh = wait_for_ssh(vm_id, target, user)
            if cache_env:
                return subprocess.run([*ssh, command], input=json.dumps(cache_env), text=True).returncode
            return subprocess.call([*ssh, command])
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            stop_vm(vm_id)


if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
