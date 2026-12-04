"""Materialize reusable binary toolchains from the pinned Nixpkgs cache."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
PIN = ("tarball+https://releases.nixos.org/nixpkgs/nixpkgs-27.05pre1133810.478c8314389e/"
       "nixexprs.tar.zst?narHash=sha256-Nk%2BeBvdls%2ByiU9jMbA5oNgWcqnMhd3heBx%2Be1hha4UI%3D")
DEFAULT = ("haxe", "clojure", "kotlin", "nasm", "gnat", "mlton", "fpc", "algol68g", "gnucobol",
           "fish", "zsh", "raku", "janet", "julia-bin", "coffeescript")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/toolchains")
    parser.add_argument("--package", action="append")
    parser.add_argument("--timeout", type=int, default=360)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.package or DEFAULT:
        out = args.out / (name + ".log")
        if out.exists() and any(Path(line).is_dir() for line in out.read_text().splitlines()
                                if line.startswith("/nix/store/")):
            print(name, "cached", flush=True)
            continue
        command = ["nix", "--extra-experimental-features", "nix-command flakes", "build", "--max-jobs", "0",
                   "--no-link", "--print-out-paths", f"{PIN}#{name}"]
        try:
            result = subprocess.run(command, capture_output=True, timeout=args.timeout)
            out.write_bytes(result.stdout + result.stderr)
            print(name, result.returncode, result.stdout.decode().strip(), flush=True)
        except subprocess.TimeoutExpired as error:
            out.write_bytes((error.stdout or b"") + (error.stderr or b"") + b"\nBinary cache request timed out.\n")
            print(name, "timeout", flush=True)


if __name__ == "__main__":
    main()
