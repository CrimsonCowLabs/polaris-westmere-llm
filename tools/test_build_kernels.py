import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"

# `cargo build` leaves target/release/libpwl_kernels.a, a stand-in archive: one
# "name content" line per member named in $MEMBERS (name=content, space-
# separated). The ar stub lists (t) and extracts (x) it. The objdump stub
# disassembles a member whose content says AVX into a vaddps; the nm stub
# reports an exported pwl_ function for a member whose content says EXPORT.
STUB_CARGO = """#!/bin/sh
echo "$*" >> "$CARGO_LOG"
out="${CARGO_TARGET_DIR:-$PWD/target}/release"
mkdir -p "$out" && rm -f "$out/libpwl_kernels.a"
[ -z "$MEMBERS" ] && exit 0
for kv in $MEMBERS; do echo "${kv%%=*} ${kv#*=}"; done > "$out/libpwl_kernels.a"
"""
STUB_AR = """#!/bin/sh
op=$1 lib=$2; shift 2
case $op in
  t) cut -d' ' -f1 "$lib" ;;
  x) for m; do grep "^$m " "$lib" | cut -d' ' -f2- > "$m"; done ;;
  *) exit 2 ;;
esac
"""
STUB_OBJDUMP = """#!/bin/sh
for f; do :; done
printf '0000000000000000 <f>:\\n   0:\\tmovss  %%xmm0,%%xmm1\\n'
grep -q AVX "$f" && printf '   4:\\tvaddps %%ymm0,%%ymm1,%%ymm2\\n'
exit 0
"""
STUB_NM = """#!/bin/sh
for f; do case $f in -*) ;; *)
  grep -q EXPORT "$f" && echo "0000000000000000 T pwl_vec_dot_stub"
  grep -q UNDEF "$f" && echo "                 U _RNvCs_std_panicking";; esac; done
exit 0
"""
# `ld -r -o OUT ... LIB` prelinks: OUT holds $PRELINKED (default: a clean object).
# `objcopy ... IN OUT` copies IN to OUT. Both log their arguments.
STUB_LD = """#!/bin/sh
echo "ld $*" >> "$CARGO_LOG"
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
echo "${PRELINKED:-clean}" > "$out"
"""
STUB_OBJCOPY = """#!/bin/sh
echo "objcopy $*" >> "$CARGO_LOG"
for a; do in=$out; out=$a; done
cp "$in" "$out"
"""
STUBS = {"cargo": STUB_CARGO, "ar": STUB_AR, "objdump": STUB_OBJDUMP, "nm": STUB_NM,
         "ld": STUB_LD, "objcopy": STUB_OBJCOPY}

CRATE = "pwl_kernels-1234.pwl_kernels.abcd-cgu.0.rcgu.o"
STD = "std-5678.std.ef01-cgu.0.rcgu.o"


class BuildKernels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "repo"
        (self.repo / "scripts" / "lib").mkdir(parents=True)
        shutil.copy(SCRIPTS / "build-kernels.sh", self.repo / "scripts")
        shutil.copy(SCRIPTS / "lib" / "westmere-scan.sh", self.repo / "scripts" / "lib")
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        for name, body in STUBS.items():
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        self.log = self.tmp / "cargo.log"
        self.env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}",
                    "CARGO_LOG": str(self.log), "HOME": str(self.tmp / "home")}
        self.env.pop("CARGO_TARGET_DIR", None)

    def run_script(self, **members):
        self.env["MEMBERS"] = " ".join(f"{k}={v}" for k, v in members.items())
        return subprocess.run(["bash", str(self.repo / "scripts" / "build-kernels.sh")],
                              cwd=self.tmp, env=self.env, capture_output=True, text=True)

    def test_a_clean_crate_passes_and_names_its_exports(self):
        r = self.run_script(**{CRATE: "EXPORT", STD: "clean"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Westmere-clean", r.stdout)
        self.assertIn("pwl_vec_dot_stub", r.stdout)
        self.assertEqual(self.log.read_text().splitlines()[0], "build --release -p pwl-kernels")

    def test_prelinks_the_exports_into_one_object_for_llama_cpp(self):
        # llama.cpp links this object, not the archive: only what the exports need, and
        # nothing global but the exports (so nothing from std can stand in for libm's).
        r = self.run_script(**{CRATE: "EXPORT", STD: "clean"})
        self.assertEqual(r.returncode, 0, r.stderr)
        obj = self.repo / "target" / "release" / "pwl_kernels.o"
        self.assertTrue(obj.exists())
        lines = self.log.read_text().splitlines()
        ld = next(l.split() for l in lines if l.startswith("ld "))
        self.assertEqual(ld[1], "-r")
        self.assertEqual(ld[ld.index("-u") + 1], "pwl_vec_dot_stub")
        self.assertEqual(ld[-1], str(self.repo / "target" / "release" / "libpwl_kernels.a"))
        objcopy = next(l.split() for l in lines if l.startswith("objcopy "))
        self.assertIn("--keep-global-symbol=pwl_vec_dot_stub", objcopy)
        self.assertEqual(objcopy[-1], str(obj))
        self.assertIn("pwl_kernels.o", r.stdout)

    def test_a_prelinked_object_that_needs_other_symbols_fails(self):
        # e.g. a panic path pulling in std: the .so would still link, and fail at load time.
        self.env["PRELINKED"] = "UNDEF"
        r = self.run_script(**{CRATE: "EXPORT", STD: "clean"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("_RNvCs_std_panicking", r.stderr)
        self.assertNotIn("Westmere-clean", r.stdout)

    def test_avx_pulled_into_the_prelinked_object_fails(self):
        self.env["PRELINKED"] = "AVX"
        r = self.run_script(**{CRATE: "EXPORT", STD: "AVX"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pwl_kernels.o", r.stderr)
        self.assertNotIn("Westmere-clean", r.stdout)

    def test_avx_in_the_crate_fails(self):
        r = self.run_script(**{CRATE: "EXPORT+AVX"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("non-Westmere", r.stderr)
        self.assertNotIn("Westmere-clean", r.stdout)

    def test_avx_in_std_is_not_the_crates(self):
        # std's CPUID-dispatched AVX2 paths are bundled in the staticlib but never run here.
        r = self.run_script(**{CRATE: "EXPORT", STD: "AVX"})
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_an_archive_without_crate_objects_fails(self):
        r = self.run_script(**{STD: "EXPORT"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no pwl_kernels objects", r.stderr)

    def test_crate_objects_without_exports_fail(self):
        r = self.run_script(**{CRATE: "clean"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no pwl_* exports", r.stderr)

    def test_no_library_fails(self):
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("libpwl_kernels.a", r.stderr)


if __name__ == "__main__":
    unittest.main()
