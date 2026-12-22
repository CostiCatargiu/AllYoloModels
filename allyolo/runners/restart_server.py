#!/usr/bin/env python3
"""Restart a running `allyolo serve` with the same command, folder and environment, so a new version on disk takes over.

    restart_server.py <server pid>

Started detached by the live worker when the project holds a `.allyolo-restart` request (written by an update). It stops
the server (SIGTERM, then SIGKILL after 15 s), then becomes the new server in its place, writing to the same terminal when
the old one had one, else to <project>/runs/allyolo-serve.log. Linux only (it reads /proc)."""
import os
import signal
import sys
import time


def main(ppid):
    rd = lambda n: open(f"/proc/{ppid}/{n}", "rb").read()            # noqa: E731
    argv = [a.decode() for a in rd("cmdline").split(b"\0") if a]
    env = dict(x.decode().split("=", 1) for x in rd("environ").split(b"\0") if b"=" in x)
    exe = os.readlink(f"/proc/{ppid}/exe")
    cwd = os.readlink(f"/proc/{ppid}/cwd")
    try:
        out = os.readlink(f"/proc/{ppid}/fd/1")
    except OSError:
        out = ""
    if not out.startswith("/dev/pts") and not out.startswith("/dev/tty"):
        os.makedirs(os.path.join(cwd, "runs"), exist_ok=True)
        out = os.path.join(cwd, "runs", "allyolo-serve.log")
    os.kill(ppid, signal.SIGTERM)
    for i in range(150):
        try:
            os.kill(ppid, 0)
        except ProcessLookupError:
            break
        if i == 75:
            os.kill(ppid, signal.SIGKILL)
        time.sleep(0.2)
    time.sleep(1.0)                                   # let the port go
    fd = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.write(fd, b"\n[allyolo] restarting the web app with the new version\n")
    os.chdir(cwd)
    os.execve(exe, argv, env)


if __name__ == "__main__":
    main(int(sys.argv[1]))
