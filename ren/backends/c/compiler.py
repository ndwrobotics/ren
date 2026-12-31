import ctypes
from functools import cache
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile

from ren.context import CACHE_DIR, CCACHE, getenv

_WINDOWS_FLAGS = ("-shared", "-O2", "-DREN_KERNEL=__declspec(dllexport)", "-x", "c", "-")


def _windows_compiler_env() -> dict[str, str]:
    # LLVM-MinGW enables the external ccache tool if CCACHE is set.
    env = os.environ.copy()
    env.pop("CCACHE", None)
    return env


def _open_windows_cached_dll(path: str, flags: int) -> int:
    assert sys.platform == "win32"
    import _winapi
    import msvcrt

    # Another worker can see the DLL before the publisher's rename closes its DELETE handle.
    FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_SHARE_DELETE = 1, 2, 4
    share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    handle = _winapi.CreateFile(path, _winapi.GENERIC_READ, share, 0, _winapi.OPEN_EXISTING, 0, 0)
    try:
        return msvcrt.open_osfhandle(handle, flags)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def _validate_windows_probe(path: Path) -> None:
    assert sys.platform == "win32"
    from _ctypes import FreeLibrary

    library = ctypes.CDLL(str(path))
    try:
        if not hasattr(library, "ren_probe"):
            raise OSError("probe DLL does not export ren_probe")
    finally:
        FreeLibrary(library._handle)


@cache
def _windows_compiler(cc: str, path: str) -> tuple[tuple[str, ...], str | None]:
    if cc:
        # Keep backslashes in quoted Windows paths while still accepting flags in CC.
        lexer = shlex.shlex(cc, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = lexer.escape = ""
        candidates = [[cc] if Path(cc).is_file() else list(lexer)]
    else:
        candidates = [["clang"], ["gcc"]]

    failures = []
    for command in candidates:
        executable = shutil.which(command[0], path=path) if command else None
        if executable is None:
            failures.append(f"{command[0] if command else 'CC'}: executable not found")
            continue
        resolved = (executable, *command[1:])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "probe.dll"
                result = subprocess.run(
                    [*resolved, *_WINDOWS_FLAGS, "-o", str(output)],
                    input=b"REN_KERNEL unsigned long long ren_probe(unsigned long long x) { return (unsigned __int128)x * x >> 64; }",
                    capture_output=True,
                    timeout=15,
                    env=_windows_compiler_env(),
                )
                if result.returncode == 0 and output.is_file():
                    _validate_windows_probe(output)
                    return resolved, None
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(f"{executable}: {exc}")
        else:
            detail = result.stderr.decode(errors="replace").strip() or "could not produce a shared library"
            failures.append(f"{executable}: {detail}")

    detail = "\n".join(failures)
    return (), f"No usable Windows C compiler. Set CC or put LLVM-MinGW Clang or MinGW-w64 GCC on PATH.\n{detail}"


class CCompiler:
    """
    Compiles C source to a shared library with the system C compiler.

    Compiled libraries are cached to disk by default. Disable with CCACHE=0.
    """

    def __init__(self) -> None:
        if sys.platform == "win32":
            command, self._error = _windows_compiler(getenv("CC", ""), os.environ.get("PATH", ""))
            self.command = list(command)
            self.args = [*self.command, *_WINDOWS_FLAGS]
            self._suffix = ".dll"
        else:
            self.command = shlex.split(getenv("CC", "cc"))
            self.args = [*self.command, "-shared", "-fPIC", "-O2", "-DREN_KERNEL=", "-x", "c", "-"]
            self._error = None
            self._suffix = ".so"

    def is_available(self) -> bool:
        if sys.platform == "win32":
            return self._error is None
        return shutil.which(self.args[0]) is not None

    def library_path(self, src: str) -> Path | None:
        if not CCACHE:
            return None
        key = "\0".join([sys.platform, platform.machine(), *self.args, src])
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return Path(CACHE_DIR.value).absolute() / f"c_{digest}{self._suffix}"

    def _compile(self, src: str, directory: str) -> Path:
        out = Path(directory) / f"kernel{self._suffix}"
        env = _windows_compiler_env() if sys.platform == "win32" else None
        result = subprocess.run([*self.args, "-o", str(out)], input=src.encode(), capture_output=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"C compilation failed:\n{result.stderr.decode()}")
        return out

    def compile(self, src: str, name: str) -> bytes:
        """Compile all entry points in the source into one shared library."""
        if self._error is not None:
            raise RuntimeError(self._error)
        return self._compile_library(src)

    @cache
    def _compile_library(self, src: str) -> bytes:
        if (path := self.library_path(src)) is None:
            with tempfile.TemporaryDirectory() as tmp:
                return self._compile(src, tmp).read_bytes()

        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                compiled = self._compile(src, tmp)
                if sys.platform == "win32":
                    try:
                        compiled.rename(path)
                    except FileExistsError:
                        pass  # Another process already published this cache entry.
                else:
                    os.replace(compiled, path)
        if sys.platform == "win32":
            with open(path, "rb", opener=_open_windows_cached_dll) as f:
                return f.read()
        return path.read_bytes()
