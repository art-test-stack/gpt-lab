"""Run single-node GPU training and stop the configured Nebius VM afterward."""

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from _launch import cache_environment, parse_launch, worker_command


IDENTITY_COMMAND = shlex.join([
    "python3", "-c",
    "from urllib.request import ProxyHandler, Request, build_opener\n"
    "request = Request('http://metadata.nebius.internal/v1/instance-data/id', headers={'Metadata': 'true'})\n"
    "with build_opener(ProxyHandler({})).open(request, timeout=4) as response:\n"
    "    print(response.read(256).decode().strip())",
])


def instance(vm_id, action, *, timeout=None):
    if timeout is None:
        timeout = 240 if action == "start" else 60
    command = [
        "nebius", "compute", "instance", action, "--id", vm_id,
        "--format", "json", "--no-progress", "--timeout", f"{timeout}s",
    ]
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout + 10).stdout
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError(f"Nebius instance {action} failed") from None


def status(vm_id, *, timeout=None):
    try:
        vm = json.loads(instance(vm_id, "get", timeout=timeout))["status"]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("Nebius returned no VM status") from None
    if not isinstance(vm, dict):
        raise RuntimeError("Nebius returned no VM status")
    return vm


def wait_for_ssh(vm_id, target, user, ssh_env):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        vm = status(vm_id)
        if vm.get("state") not in {"STARTING", "RUNNING"}:
            raise RuntimeError("Nebius VM left its startup or running state while waiting for SSH")
        if vm["state"] == "RUNNING":
            ssh = [
                "ssh", "-T", "-S", "none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                "-o", "StrictHostKeyChecking=yes", "-o", f"HostKeyAlias={vm_id}", "-o", "ForwardAgent=no",
            ]
            host = target
            if not host:
                for interface in vm.get("network_interfaces", []):
                    address = (interface.get("public_ip_address") or {}).get("address")
                    if address:
                        host = str(ipaddress.ip_interface(address).ip)
                        ssh.extend(["-l", user])
                        break
            if host:
                ssh.extend(["--", host])
                try:
                    probe = subprocess.run(
                        [*ssh, IDENTITY_COMMAND], stdin=subprocess.DEVNULL, env=ssh_env,
                        capture_output=True, timeout=10, text=True,
                    )
                except subprocess.TimeoutExpired:
                    pass
                else:
                    if probe.returncode == 0:
                        if probe.stdout.strip() != vm_id:
                            raise RuntimeError("SSH target identity does not match NEBIUS_INSTANCE_ID")
                        return ssh
        time.sleep(3)
    raise RuntimeError("Timed out verifying Nebius VM identity over SSH. Check the SSH host key and VM metadata access.")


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


def start_took_effect(vm_id):
    deadline = time.monotonic() + 15
    state = None
    while time.monotonic() < deadline:
        try:
            state = status(vm_id, timeout=5).get("state")
        except RuntimeError:
            state = None
        if state in {"STARTING", "RUNNING", "STOPPING"}:
            return True
        time.sleep(2)
    if state != "STOPPED":
        print("Could not confirm the result of Nebius VM startup. Check its state in the Nebius console.",
              file=sys.stderr)
    return False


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

    worker_env = cache_environment()
    if wandb_key := os.environ.get("WANDB_API_KEY"):
        worker_env["WANDB_API_KEY"] = wandb_key
    ssh_env = {key: value for key, value in os.environ.items() if key not in {"HF_TOKEN", "WANDB_API_KEY"}}
    command = worker_command(sha, args.gpus, train_args, extras=args.extra, environment_from_stdin=bool(worker_env))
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
        attempted_start = started = verified = False
        try:
            if state == "STOPPED":
                print("Starting the Nebius VM", flush=True)
                attempted_start = True
                instance(vm_id, "start")
                started = True
            ssh = wait_for_ssh(vm_id, target, user, ssh_env)
            verified = True
            if worker_env:
                return subprocess.run([*ssh, command], input=json.dumps(worker_env), env=ssh_env, text=True).returncode
            return subprocess.call([*ssh, command], env=ssh_env)
        finally:
            if attempted_start or verified:
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, signal.SIG_IGN)
                if started or verified or start_took_effect(vm_id):
                    stop_vm(vm_id)


if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
