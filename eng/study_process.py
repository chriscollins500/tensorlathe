"""Launch research tools directly. Only argument vectors and native executables are accepted."""

import locale
import os
from asyncio.subprocess import DEVNULL, PIPE, STDOUT
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class ProcessError(Exception):
    pass


class CalledProcessError(ProcessError):
    def __init__(self, returncode, cmd, output=None, stderr=None):
        super().__init__(f"Command {cmd!r} returned non-zero exit status {returncode}.")
        self.returncode, self.cmd, self.output, self.stderr = returncode, cmd, output, stderr
        self.stdout = output


class TimeoutExpired(ProcessError):
    def __init__(self, cmd, timeout, output=None, stderr=None):
        super().__init__(f"Command {cmd!r} timed out after {timeout} seconds")
        self.cmd, self.timeout, self.output, self.stderr = cmd, timeout, output, stderr
        self.stdout = output


@dataclass(frozen=True)
class CompletedProcess:
    args: list | tuple
    returncode: int
    stdout: bytes | str | None = None
    stderr: bytes | str | None = None

    def check_returncode(self):
        if self.returncode:
            raise CalledProcessError(self.returncode, self.args, self.stdout, self.stderr)


def command_units(args):
    """Count Windows CRT quoting and UTF-16 storage without constructing a shell command."""
    total = max(len(args) - 1, 0)
    for item in args:
        arg = os.fsdecode(item)
        quoted = not arg or " " in arg or "\t" in arg
        total += len(arg.encode("utf-16-le")) // 2 + 2 * quoted
        slashes = 0
        for ch in arg:
            if ch == '"':
                total += slashes + 1
            slashes = slashes + 1 if ch == "\\" else 0
        if quoted:
            total += slashes
    return total


def _checked(args):
    if not isinstance(args, (list, tuple)) or not args:
        raise ValueError("Expected a nonempty argument vector")
    argv = [os.fsdecode(item) for item in args]
    if not argv[0] or any("\0" in item for item in argv):
        raise ValueError("Invalid executable or argument")
    tool = Path(argv[0])
    if not tool.is_absolute():
        if tool.name != argv[0] or tool.drive:
            raise ValueError("Use an absolute executable path or tool name")
        if os.name == "nt" and not tool.suffix:
            tool = tool.with_suffix(".exe")
        for item in os.get_exec_path():
            folder = Path(item)
            if folder.is_absolute() and folder != Path.cwd() and (folder / tool).is_file():
                tool = folder / tool
                break
        else:
            raise FileNotFoundError(argv[0])
    tool = tool.resolve(strict=True)
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise PermissionError(tool)
    if tool.suffix.lower() in {".cmd", ".bat"} or tool.name.lower() in {"cmd.exe", "cmd", "command.com"}:
        raise ValueError("Shell dispatch is not supported")
    if os.name == "nt" and tool.suffix.lower() != ".exe":
        raise ValueError("Expected a Windows executable")
    argv[0] = str(tool)
    if os.name == "nt" and command_units(argv) >= 32767:
        raise ValueError("Windows command line too long")
    return argv


def start(args, *, cwd=None, env=None, stdin=None, stdout=None, stderr=None, bufsize=-1,
          creationflags=0, text=False, encoding=None, errors=None):
    """Every launcher uses psutil to track the process identity across shutdown races."""
    import psutil

    if creationflags not in (0, CREATE_NO_WINDOW):
        raise ValueError("Unsupported process flags")

    class Session(psutil.Popen):
        def kill(self):
            try:
                super().kill()
            except psutil.NoSuchProcess:
                if self.poll() is None:
                    raise

        def wait(self, timeout=None):
            try:
                return super().wait(timeout)
            except psutil.TimeoutExpired as error:
                raise TimeoutExpired(args, timeout) from error

    return Session(_checked(args), cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                   bufsize=bufsize, creationflags=creationflags, text=text, encoding=encoding, errors=errors)


def _capture(args, timeout, data, **streams):
    with start(args, **streams) as child, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(child.communicate, data)
        try:
            out, err = pending.result(timeout)
        except TimeoutError as error:
            child.kill()
            out, err = pending.result()
            raise TimeoutExpired(args, timeout, out, err) from error
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
        return CompletedProcess(args, child.returncode, out, err)


def run(args, *, check=False, cwd=None, env=None, timeout=None, input=None, stdin=None, stdout=None,
        stderr=None, capture_output=False, text=False, encoding=None, errors=None, creationflags=0):
    if creationflags not in (0, CREATE_NO_WINDOW):
        raise ValueError("Unsupported process flags")
    if capture_output:
        if stdout is not None or stderr is not None:
            raise ValueError("Cannot combine capture_output with stdout or stderr")
        stdout = stderr = PIPE
    as_text = bool(text or encoding or errors)
    codec = encoding or locale.getpreferredencoding(False)
    if input is not None:
        if stdin is not None:
            raise ValueError("Cannot combine stdin and input")
        stdin = PIPE
        if as_text:
            input = input.replace("\n", os.linesep).encode(codec, errors or "strict")
        elif not isinstance(input, bytes):
            raise TypeError("Binary process input must be bytes")
    result = _capture(args, timeout, input, cwd=cwd, env=env, stdin=stdin, stdout=stdout,
                      stderr=stderr, creationflags=creationflags)
    if as_text:
        def decode(value):
            if value is None:
                return None
            return value.decode(codec, errors or "strict").replace("\r\n", "\n").replace("\r", "\n")

        result = CompletedProcess(args, result.returncode, decode(result.stdout), decode(result.stderr))
    if check:
        result.check_returncode()
    return result


def check_output(args, **options):
    return run(args, check=True, stdout=PIPE, **options).stdout


__all__ = [
    "CREATE_NO_WINDOW", "DEVNULL", "PIPE", "STDOUT", "CalledProcessError", "CompletedProcess",
    "ProcessError", "TimeoutExpired", "check_output", "command_units", "run", "start",
]
