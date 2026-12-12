import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SCRIPT = SCRIPTS / "build-llama-patched.sh"
GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

# Records its arguments; `cmake --build DIR` leaves one fake binary in DIR/bin
# unless NO_BINARIES is set. `file` and `objdump` stubs call it a clean ELF; the
# `nm` stub reports the Rust kernel's symbol in it unless NO_SYMBOL is set.
STUB_CMAKE = """#!/bin/sh
echo "$*" >> "$CMAKE_LOG"
if [ "$1" = --build ] && [ -z "$NO_BINARIES" ]; then
  mkdir -p "$2/bin" && echo stub > "$2/bin/libggml-cpu.so"
fi
"""
STUB_NM = """#!/bin/sh
[ -z "$NO_SYMBOL" ] && echo "0000000000001234 t pwl_vec_dot_mxfp4_q8_0"
exit 0
"""
STUBS = {"cmake": STUB_CMAKE, "nm": STUB_NM, "nproc": "#!/bin/sh\necho 4\n",
         "file": "#!/bin/sh\necho 'ELF 64-bit LSB shared object'\n",
         "objdump": "#!/bin/sh\nexit 0\n"}

# Stands in for scripts/build-kernels.sh: logs that it ran and leaves the prelinked object.
STUB_BUILD_KERNELS = """#!/bin/sh
echo build-kernels >> "$CMAKE_LOG"
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$repo/target/release" && echo obj > "$repo/target/release/pwl_kernels.o"
"""

# A patch to the stand-in checkout below: the dispatch line in ggml.c.
HOOK_PATCH = """From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001
Subject: [PATCH] hook

---
diff --git a/ggml.c b/ggml.c
--- a/ggml.c
+++ b/ggml.c
@@ -1,2 +1,2 @@
 // type traits
-vec_dot = ggml_vec_dot_mxfp4_q8_0;
+vec_dot = pwl_vec_dot_mxfp4_q8_0;
"""
GLUE_PATCH = """diff --git a/CMakeLists.txt b/CMakeLists.txt
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -1 +1,2 @@
 project(stub)
+option(GGML_CPU_PWL_KERNELS "" OFF)
"""


def git(path, *args):
    subprocess.run(["git", "-C", str(path), *args], check=True, env={**os.environ, **GIT_ENV},
                   capture_output=True)


def fake_llama_checkout(path):
    """A minimal llama.cpp stand-in: a git repo with a CMakeLists.txt and a dispatch table."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "CMakeLists.txt").write_text("project(stub)\n")
    (path / "ggml.c").write_text("// type traits\nvec_dot = ggml_vec_dot_mxfp4_q8_0;\n")
    git(path, "init", "-q")
    git(path, "add", ".")
    git(path, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
        "commit", "-qm", "stub")


def porcelain(path):
    return subprocess.run(["git", "-C", str(path), "status", "--porcelain"], check=True,
                          env={**os.environ, **GIT_ENV}, capture_output=True, text=True).stdout


class BuildLlamaPatched(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "repo"
        shutil.copytree(SCRIPTS / "lib", self.repo / "scripts" / "lib")
        shutil.copy(SCRIPT, self.repo / "scripts" / SCRIPT.name)
        (self.repo / "scripts" / "build-kernels.sh").write_text(STUB_BUILD_KERNELS)
        (self.repo / "scripts" / "build-kernels.sh").chmod(0o755)
        (self.repo / "kernels" / "include").mkdir(parents=True)
        (self.repo / "kernels" / "include" / "pwl_kernels.h").write_text("// stub\n")
        self.patches = self.repo / "patches" / "llama.cpp"
        self.patches.mkdir(parents=True)
        (self.patches / "0001-glue.patch").write_text(GLUE_PATCH)
        (self.patches / "0002-hook.patch").write_text(HOOK_PATCH)
        self.submodule = self.repo / "third_party" / "llama.cpp"
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        for name, body in STUBS.items():
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        self.log = self.tmp / "cmake.log"
        self.env = {**os.environ, **GIT_ENV, "PATH": f"{stubs}:{os.environ['PATH']}",
                    "CMAKE_LOG": str(self.log), "HOME": str(self.tmp / "home")}
        self.env.pop("CARGO_TARGET_DIR", None)

    def run_script(self, *args):
        return subprocess.run(["bash", str(self.repo / "scripts" / SCRIPT.name), *args],
                              cwd=self.tmp, env=self.env, capture_output=True, text=True)

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def configure_words(self):
        return next(c for c in self.calls() if c.startswith("-S")).split()

    def test_patches_a_copy_of_the_submodule_and_builds_it_beside_stock(self):
        fake_llama_checkout(self.submodule)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        # The source sits beside the build dir, not in it: llama.cpp builds its own src/
        # subdirectory into <build>/src.
        build = self.repo / "build" / "llama-patched"
        src = self.repo / "build" / "llama-patched-src"
        words = self.configure_words()
        self.assertEqual(words[words.index("-S") + 1], str(src))
        self.assertEqual(words[words.index("-B") + 1], str(build))
        self.assertIn("pwl_vec_dot_mxfp4_q8_0", (src / "ggml.c").read_text())
        self.assertIn("GGML_CPU_PWL_KERNELS", (src / "CMakeLists.txt").read_text())
        # The submodule itself is untouched.
        self.assertEqual(porcelain(self.submodule), "")
        self.assertIn("ggml_vec_dot_mxfp4_q8_0", (self.submodule / "ggml.c").read_text())
        self.assertIn("Westmere-clean", r.stdout)

    def test_builds_the_crate_first_and_links_it(self):
        fake_llama_checkout(self.submodule)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.calls()[0], "build-kernels")
        words = self.configure_words()
        self.assertIn("-DGGML_CPU_PWL_KERNELS=ON", words)
        self.assertIn(f"-DGGML_CPU_PWL_KERNELS_OBJ={self.repo}/target/release/pwl_kernels.o",
                      words)
        self.assertIn(f"-DGGML_CPU_PWL_KERNELS_INCLUDE={self.repo}/kernels/include", words)

    def test_uses_the_stock_westmere_flags(self):
        fake_llama_checkout(self.submodule)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        words = self.configure_words()
        for flag in ("-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DGGML_SSE42=ON",
                     "-DGGML_AVX=OFF", "-DGGML_AVX2=OFF", "-DGGML_FMA=OFF", "-DGGML_F16C=OFF",
                     "-DGGML_BMI2=OFF"):
            self.assertIn(flag, words)

    def test_a_rerun_starts_again_from_the_pinned_commit(self):
        fake_llama_checkout(self.submodule)
        self.assertEqual(self.run_script().returncode, 0)
        src = self.repo / "build" / "llama-patched-src"
        (src / "stray.txt").write_text("left over\n")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((src / "ggml.c").read_text().count("pwl_vec_dot_mxfp4_q8_0"), 1)
        self.assertFalse((src / "stray.txt").exists())

    def test_a_submodule_bump_is_picked_up_on_rerun(self):
        fake_llama_checkout(self.submodule)
        self.assertEqual(self.run_script().returncode, 0)
        (self.submodule / "NEW").write_text("bumped\n")
        git(self.submodule, "add", "NEW")
        git(self.submodule, "-c", "user.name=t", "-c", "user.email=t@t",
            "-c", "commit.gpgsign=false", "commit", "-qm", "bump")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.repo / "build" / "llama-patched-src" / "NEW").exists())

    def test_a_patch_that_does_not_apply_fails_before_cmake(self):
        fake_llama_checkout(self.submodule)
        (self.submodule / "ggml.c").write_text("// upstream moved the table\n")
        git(self.submodule, "-c", "user.name=t", "-c", "user.email=t@t",
            "-c", "commit.gpgsign=false", "commit", "-qam", "upstream change")
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("0002-hook.patch", r.stderr)
        self.assertFalse(any(c.startswith("-S") for c in self.calls()))

    def test_no_patches_fails(self):
        fake_llama_checkout(self.submodule)
        for p in self.patches.iterdir():
            p.unlink()
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no patches", r.stderr)

    def test_a_named_build_dir_overrides_the_default(self):
        fake_llama_checkout(self.submodule)
        out = self.tmp / "out"
        r = self.run_script(str(out))
        self.assertEqual(r.returncode, 0, r.stderr)
        words = self.configure_words()
        self.assertEqual(words[words.index("-S") + 1], str(self.tmp / "out-src"))
        self.assertEqual(words[words.index("-B") + 1], str(out))

    def test_an_uninitialised_submodule_says_how_to_init_it(self):
        self.submodule.mkdir(parents=True)
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("git submodule update --init", r.stderr)
        self.assertEqual(self.calls(), [])

    def test_binaries_without_the_rust_kernel_fail(self):
        fake_llama_checkout(self.submodule)
        self.env["NO_SYMBOL"] = "1"
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pwl_vec_dot_mxfp4_q8_0", r.stderr)
        self.assertNotIn("OK", r.stdout)

    def test_a_build_with_no_binaries_fails_the_guard(self):
        fake_llama_checkout(self.submodule)
        self.env["NO_BINARIES"] = "1"
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Westmere-clean", r.stdout)


if __name__ == "__main__":
    unittest.main()
