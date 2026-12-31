import ctypes
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import sys
import tempfile
from typing import Any

from ren.allocator import HostAllocator
from ren.backend import Backend
from ren.backends.native import kernel_argtypes
from ren.dtype import dtypes
from ren.ir.node import Node

from .renderer import renderer


@dataclass(frozen=True, slots=True)
class CProgram:
    """Call a compiled C function with buffer pointers and scalars in signature order."""

    func: Any

    def __call__(self, args: Sequence[memoryview | int]) -> None:
        status = self.func(*(arg if isinstance(arg, int) else ctypes.addressof(ctypes.c_char.from_buffer(arg)) for arg in args))
        if status:
            raise RuntimeError(f"{self.func.__name__} failed with status {status}")


class CBackend(Backend):
    device = "c"

    def __init__(self) -> None:
        self._allocator = HostAllocator()
        self._dll_cleanup = ExitStack()

    @property
    def allocator(self) -> HostAllocator:
        return self._allocator

    def synchronize(self) -> None:
        return None

    def finalize(self) -> None:
        self._dll_cleanup.close()

    @cache
    def runtime(self, body: Node) -> CProgram:
        sink, source, binary = body.src
        library = self._windows_library(source.arg, binary.arg) if sys.platform == "win32" else self._library(source.arg, binary.arg)
        func = getattr(library, sink.arg.name)
        func.argtypes = kernel_argtypes(body.arg.params)
        func.restype = ctypes.c_int if sink.dtype is dtypes.int32 else None
        return CProgram(func)

    @staticmethod
    @cache
    def _library(src: str, binary: bytes) -> ctypes.CDLL:
        if (path := renderer.compiler.library_path(src)) is not None and path.is_file():
            return ctypes.CDLL(str(path))
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            f.write(binary)
            f.flush()
            return ctypes.CDLL(f.name)

    if sys.platform == "win32":

        @cache
        def _windows_library(self, src: str, binary: bytes) -> ctypes.CDLL:
            from _ctypes import FreeLibrary

            if (path := renderer.compiler.library_path(src)) is not None and path.is_file():
                library = ctypes.CDLL(str(path))
                self._dll_cleanup.callback(FreeLibrary, library._handle)
                return library

            f = tempfile.NamedTemporaryFile(suffix=".dll", delete=False)
            path = Path(f.name)
            try:
                with f:
                    f.write(binary)
                library = ctypes.CDLL(str(path))
            except BaseException:
                path.unlink(missing_ok=True)
                raise

            # The device registry finalizes backends at interpreter shutdown.
            self._dll_cleanup.callback(path.unlink, missing_ok=True)
            self._dll_cleanup.callback(FreeLibrary, library._handle)
            return library
