#!/usr/bin/env python3

import argparse, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
EXE = BUILD / "blutmond"


def sh(cmd, env=None):
    print(">", " ".join(map(str, cmd)))
    return subprocess.call(cmd, env=env)


def cmake(*defines):
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    args = [
        "cmake",
        "-B",
        str(BUILD),
        "-G",
        generator,
        "-DCMAKE_BUILD_TYPE=" + ("Debug" if not ARGS.release else "RelWithDebInfo"),
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DCMAKE_CXX_COMPILER=clang++",
    ]
    args += [f"-D{k}={v}" for k, v in defines]
    return sh(args)


def main():
    if ARGS.clean:
        shutil.rmtree(BUILD, ignore_errors=True)
        print("» cleaned")
        return 0

    flags = {
        "BLUTMOND_LINT": "ON" if ARGS.lint else "OFF",
        "BLUTMOND_FORMAT": "ON" if ARGS.format else "OFF",
        "BLUTMOND_IWYU": "ON" if ARGS.iwyu else "OFF",
        "BLUTMOND_CPPCHECK": "ON" if ARGS.cppcheck else "OFF",
        "BLUTMOND_ASAN": "ON" if ARGS.asan else "OFF",
        "BLUTMOND_TSAN": "ON" if ARGS.tsan else "OFF",
        "BLUTMOND_MSAN": "ON" if ARGS.msan else "OFF",
    }

    if cmake(*flags.items()) != 0:
        return 1
    if sh(["cmake", "--build", str(BUILD)]) != 0:
        return 1


    if ARGS.run:
        env = os.environ.copy()
        if ARGS.asan:
            env.setdefault("ASAN_OPTIONS", "detect_leaks=1:halt_on_error=0")
        if ARGS.tsan:
            env.setdefault("TSAN_OPTIONS", "halt_on_error=0")
        if ARGS.msan:
            env.setdefault("MSAN_OPTIONS", "halt_on_error=0")
        return sh([str(EXE)], env=env)
    return 0


p = argparse.ArgumentParser()
p.add_argument("-r", "--run", action="store_true", help="run after build")
p.add_argument("--release", action="store_true", help="RelWithDebInfo instead of Debug")
p.add_argument("--lint", action="store_true", help="clang-tidy")
p.add_argument("--format", action="store_true", help="clang-format (in-place)")
p.add_argument("--iwyu", action="store_true", help="include-what-you-use")
p.add_argument("--cppcheck", action="store_true", help="cppcheck")
p.add_argument("--asan", action="store_true", help="AddressSanitizer + UBSan")
p.add_argument("--tsan", action="store_true", help="ThreadSanitizer")
p.add_argument("--msan", action="store_true", help="MemorySanitizer")
p.add_argument("--clean", action="store_true", help="rm -rf build/")
ARGS = p.parse_args()

sys.exit(main())
