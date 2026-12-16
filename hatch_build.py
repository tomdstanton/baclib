"""Custom Hatchling wheel build hook compiling the `baclib-core` Rust `cdylib`."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class RustSimdBuildHook(BuildHookInterface[Any]):
    """Compile `rust/Cargo.toml` in `--release` mode and bundle `_baclib-core` into platform wheels."""

    PLUGIN_NAME = "custom"

    @staticmethod
    def _lib_filenames() -> tuple[str, str]:
        match sys.platform:
            case "darwin":
                return "libbaclib_core.dylib", "_baclib_core.dylib"
            case "win32":
                return "baclib_core.dll", "_baclib_core.dll"
            case _:
                return "libbaclib_core.so", "_baclib_core.so"

    @staticmethod
    def _find_cargo() -> str:
        if found := shutil.which("cargo"):
            return found
        fallback = Path.home() / ".cargo" / "bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
        if fallback.is_file():
            return str(fallback)
        raise RuntimeError("`cargo` executable not found; install Rust (>= 1.89) to build baclib from source.")

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Build the Rust shared library and register platform wheel metadata."""
        del version
        root = Path(self.root)
        manifest = root / "rust" / "Cargo.toml"
        cargo = self._find_cargo()

        if sys.platform == "darwin":
            os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", "11.0")

        env = dict(os.environ)
        env["RUSTC_WRAPPER"] = ""
        cargo_bin = str(Path(cargo).parent)
        env["PATH"] = f"{cargo_bin}{os.pathsep}{env.get('PATH', '')}"

        # Ensure `x86_64` source builds satisfy `ensure_simd` AVX2 target-feature checks even without `.cargo/config.toml`.
        arch = platform.machine().lower()
        if (
            arch in ("x86_64", "amd64")
            and not (root / ".cargo" / "config.toml").is_file()
            and "RUSTFLAGS" not in env
            and "CARGO_BUILD_RUSTFLAGS" not in env
        ):
            env["CARGO_BUILD_RUSTFLAGS"] = "-Ctarget-cpu=x86-64-v3"

        subprocess.run([cargo, "build", "--release", "--manifest-path", str(manifest)], check=True, env=env)

        built_name, dst_name = self._lib_filenames()
        src_lib = root / "rust" / "target" / "release" / built_name
        if not src_lib.is_file():
            raise FileNotFoundError(f"Expected compiled Rust library at {src_lib}")

        dst_lib = root / "src" / "baclib" / "_native" / dst_name
        dst_lib.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_lib.with_name(f"{dst_lib.name}.tmp.{os.getpid()}")
        shutil.copy2(src_lib, tmp_dst)
        os.replace(tmp_dst, dst_lib)

        plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{plat}"
        force_inc = build_data.setdefault("force_include", {})
        force_inc[str(dst_lib)] = f"baclib/_native/{dst_name}"
