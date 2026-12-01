"""Time paired Python and direct C++ ABACUS grid integrals in the same process."""

import argparse
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyabacus
from pyabacus.ModuleGint import GridIntegrator, cuda_available
from pyabacus.ModuleNAO import RadialCollection


def compile_cpp(repo, library):
    installed = Path(pyabacus.__file__).parent
    libs = [installed / "ModuleGint", installed / "ModuleNAO"]
    flags = shlex.split(os.environ.get("CXXFLAGS", ""))
    if os.environ.get("MKLROOT"):
        include = Path(os.environ["MKLROOT"]) / "include"
        flags.extend(["-I" + str(include), "-I" + str(include / "fftw")])
    # The public C++ headers must match the loaded wheel, including when a
    # CUDA-enabled build is asked to benchmark the CPU implementation.
    if hasattr(ct.CDLL(str(libs[0] / "libgintpack.so")), "cudaGetDeviceCount"):
        cuda = Path(os.environ.get("CUDAToolkit_ROOT") or os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        flags.extend(["-D__CUDA", "-I" + str(cuda / "include")])
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O3", "-std=c++11", "-fPIC", "-shared", *flags,
        "-I" + str(repo / "source"), "-I" + str(repo / "source/source_base"),
        "-I" + str(repo / "source/source_base/module_container"),
        "-I" + str(repo / "python/pyabacus/src/ModuleGint"),
        str(Path(__file__).with_suffix(".cpp")),
        *("-L" + str(lib) for lib in libs),
        *("-Wl,-rpath," + str(lib) for lib in libs),
        "-lgintpack", "-lnaopack", "-o", str(library)
    ], check=True)


def check(error):
    if error:
        raise RuntimeError(error.decode(errors="replace"))


@contextmanager
def direct_cpp(repo, orbital, lattice, fractions, field, dm, device, derivatives):
    with TemporaryDirectory() as temp:
        library = Path(temp) / "benchmark_gint.so"
        compile_cpp(repo, library)
        lib = ct.CDLL(str(library))
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        handle = ct.c_void_p()
        lib.bench_create.argtypes = [ct.POINTER(ct.c_void_p), ct.c_char_p, array, array,
                                     ct.c_int, ct.c_int, ct.c_bool, array, array, ct.c_size_t, ct.c_bool]
        lib.bench_create.restype = ct.c_char_p
        run = lib.bench_run_derivatives if derivatives else lib.bench_run
        copy = lib.bench_copy_derivatives if derivatives else lib.bench_copy
        run.argtypes = [ct.c_void_p, array]
        run.restype = ct.c_char_p
        copy.argtypes = [ct.c_void_p, array, array]
        copy.restype = None
        lib.bench_destroy.argtypes = [ct.c_void_p]
        lib.bench_destroy.restype = None
        check(lib.bench_create(ct.byref(handle), os.fsencode(orbital), lattice, fractions,
                               len(fractions), field.shape[0], device == "cuda", field, dm, dm.size, derivatives))
        try:
            yield run, copy, handle
        finally:
            lib.bench_destroy(handle)


def benchmark(args):
    orbital = args.repo / "tests/PP_ORB/Si_dojo_6au_sz.orb"
    ao = RadialCollection()
    ao.build(1, [str(orbital)], "o")
    repeat = args.repeat_cell
    lattice = 7.65 * repeat * (1 - np.eye(3))
    fractions = [(np.array(cell) + d) / repeat for cell in np.ndindex((repeat,) * 3) for d in (0., .25)]
    positions = np.asarray(fractions) @ lattice
    # Pass C++ the same fractional positions computed from Cartesian input by GridIntegrator.
    native_positions = np.ascontiguousarray(positions @ np.linalg.inv(lattice))
    mesh = (args.mesh,) * 3
    grid = GridIntegrator(lattice, positions, [0] * len(positions), ao, mesh, device=args.device)
    field = ((np.arange(args.mesh**3) % 127 - 63) / 64.).reshape(mesh)
    nvalue = sum(rows * cols for _, _, _, _, rows, cols in grid.block_layout)
    dm = (np.arange(nvalue) % 19 - 9) / 16.
    direct_samples = np.empty((args.loops, 2))
    python_samples = np.empty_like(direct_samples)
    seconds = np.empty(2)
    if args.derivatives:
        names = ("dvlocal", "fvl")
        first = lambda: grid.cal_gint_dvlocal(field)
        second = lambda: grid.cal_gint_fvl(field, dm)
    else:
        names = ("vl", "rho")
        first = lambda: grid.cal_gint_vl(field)
        second = lambda: grid.cal_gint_rho(dm, symmetric=False)
    with direct_cpp(args.repo, orbital, lattice, native_positions, field, dm,
                    args.device, args.derivatives) as (run_cpp, copy_cpp, handle):
        # Each repetition pairs both paths, alternating C++/Python and Python/C++.
        # Warm-ups use the same order. Both contexts stay live for the entire run.
        for run in range(-2, args.loops):
            direct_first = run % 2 == 0
            if direct_first:
                check(run_cpp(handle, seconds))
            start = perf_counter()
            left = first()
            middle = perf_counter()
            right = second()
            end = perf_counter()
            if not direct_first:
                check(run_cpp(handle, seconds))
            if run >= 0:
                direct_samples[run] = seconds
                python_samples[run] = (middle - start, end - middle)
            if run != args.loops - 1:
                del left, right  # Release the previous outputs outside either timer.
        direct_left = np.empty_like(left)
        direct_right = np.empty_like(right)
        copy_cpp(handle, direct_left, direct_right)
        for native, result, name in zip((direct_left, direct_right), (left, right), names):
            np.testing.assert_allclose(native, result, rtol=1e-11, atol=1e-13, err_msg=name)

    print(f"Si{len(positions)} {args.mesh}³ ({args.device}), {nvalue} packed elements, "
          f"{args.loops} same-process AB/BA pairs after 2 warm-ups/path")
    if args.derivatives:
        print(f"dvlocal runs on CPU; fvl runs on {args.device}. C++ retains the three native gradient"
              " blocks and a preallocated force matrix. Only Python times packing the returned arrays.")
    for idx, name in enumerate(names):
        cpp_ms = 1000 * np.median(direct_samples[:, idx])
        py_ms = 1000 * np.median(python_samples[:, idx])
        ratios = python_samples[:, idx] / direct_samples[:, idx]
        q25, median, q75 = np.percentile(ratios, [25, 50, 75])
        print(f"{name:>3}  direct C++ {cpp_ms:.3f} ms  Python {py_ms:.3f} ms  "
              f"Python/C++ {py_ms/cpp_ms:.3f}  paired median {median:.3f} (IQR {q25:.3f}–{q75:.3f})")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--mesh", type=int, default=48)
    cli.add_argument("--loops", type=int, default=15)
    cli.add_argument("--derivatives", action="store_true", help="compare dvlocal and fvl in place of vl and rho")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--repeat-cell", type=int, default=1, help="diamond primitive-cell repeats along each axis")
    args = cli.parse_args()
    if min(args.mesh, args.loops, args.repeat_cell) < 1:
        cli.error("mesh, loop count, and cell repeat count must be positive")
    if args.device == "cuda" and not cuda_available():
        cli.error("CUDA comparison requires a CUDA-enabled wheel and a working GPU")
    benchmark(args)
