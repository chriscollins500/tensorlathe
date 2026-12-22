"""Build the pinned EXL2 sources against the companion's installed Windows Torch ABI."""

import ast
import hashlib
import shutil
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def extract(archive, packages):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "e6a920bc3315dd2b8c3119f63de6de309b0f2d59babce6fb371467ece85ad9ac":
            raise ValueError("Unexpected EXL2 source archive")
    prefix = "exllamav2-0.3.2/"
    with ZipFile(archive) as bundle:
        for row in bundle.infolist():
            relative = row.filename.removeprefix(prefix)
            if row.is_dir() or not relative.startswith("exllamav2/") and relative != "LICENSE":
                continue
            if relative == "LICENSE":
                relative = "exllamav2/LICENSE"
            path = PurePosixPath(relative)
            if ".." in path.parts or ":" in relative or "\\" in relative or row.file_size > 16 << 20:
                raise ValueError("Invalid EXL2 source path")
            target = packages / path
            target.parent.mkdir(exist_ok=True, parents=True)
            original = bundle.read(row)
            data = original
            if relative == "exllamav2/exllamav2_ext/cpp/threadpool.h":
                old = b"typename std::result_of<F(Args...)>::type"
                if data.count(old) != 2:
                    raise ValueError("Unexpected EXL2 thread pool implementation")
                data = data.replace(old, b"std::invoke_result_t<F, Args...>")
            if target.is_file():
                if target.is_symlink() or target.stat().st_nlink != 1:
                    raise ValueError("Linked EXL2 build input")
                current = target.read_bytes()
                if current == data:
                    continue
                if current != original:
                    raise ValueError(f"Modified EXL2 build input: {path}")
            target.write_bytes(data)


def build(root, language, packages):
    extract(root / "exllamav2-source.zip", packages)
    sys.path[:0] = [str(packages), str(language)]
    import torch
    from torch.utils.cpp_extension import load

    if torch.__version__ != "2.13.0+cu132":
        raise RuntimeError(f"Incorrect CUDA ABI: {torch.__version__}")
    source = packages / "exllamav2"
    tree = ast.parse((source / "ext.py").read_text(encoding="utf-8"))
    sources, = [ast.literal_eval(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "sources_" for t in node.targets)]
    extension = source / "exllamav2_ext"
    working = root / "build"
    working.mkdir(exist_ok=True)
    module = load(
        name="exllamav2_ext",
        build_directory=str(working),
        sources=[str(extension / s) for s in sources],
        extra_include_paths=[str(extension), str(root / "sdk/include")],
        extra_ldflags=[f'/LIBPATH:{root / "sdk/lib/x64"}', "cublas.lib"],
        extra_cuda_cflags=["-lineinfo", "-O3", "-Xcompiler=/Zc:preprocessor"],
        extra_cflags=["/Ox"],
        verbose=True,
    )
    shutil.copyfile(module.__file__, packages / "exllamav2_ext.pyd")
    print("Built EXL2 for", torch.__version__)


if __name__ == "__main__":
    build(*(Path(arg).resolve() for arg in sys.argv[1:]))
