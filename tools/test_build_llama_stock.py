import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build-llama-stock.sh"

# Records its arguments; `cmake --build DIR` leaves one fake binary in DIR/bin
# unless NO_BINARIES is set. `file` and `objdump` stubs call it a clean ELF.
STUB_CMAKE = """#!/bin/sh
echo "$*" >> "$CMAKE_LOG"
if [ "$1" = --build ] && [ -z "$NO_BINARIES" ]; then
  mkdir -p "$2/bin" && echo stub > "$2/bin/llama-server"
fi
"""
STUBS = {"cmake": STUB_CMAKE, "nproc": "#!/bin/sh\necho 4\n",
         "file": "#!/bin/sh\necho 'ELF 64-bit LSB pie executable'\n",
         "objdump": "#!/bin/sh\nexit 0\n"}


def fake_llama_checkout(path):
    """A minimal llama.cpp stand-in: a git repo with a CMakeLists.txt."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "CMakeLists.txt").write_text("project(stub)\n")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for cmd in (["init", "-q"], ["add", "."],
                ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                 "commit", "-qm", "stub"]):
        subprocess.run(["git", "-C", str(path), *cmd], check=True, env=env)


class BuildLlamaStock(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "repo"
        (self.repo / "scripts" / "lib").mkdir(parents=True)
        shutil.copy(SCRIPT, self.repo / "scripts" / SCRIPT.name)
        shutil.copytree(SCRIPT.parent / "lib", self.repo / "scripts" / "lib", dirs_exist_ok=True)
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        for name, body in STUBS.items():
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        self.log = self.tmp / "cmake.log"
        self.env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}",
                    "CMAKE_LOG": str(self.log), "HOME": str(self.tmp / "home")}

    def run_script(self, *args):
        return subprocess.run(["bash", str(self.repo / "scripts" / SCRIPT.name), *args],
                              cwd=self.tmp, env=self.env, capture_output=True, text=True)

    def cmake_calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def configure_dirs(self):
        words = self.cmake_calls()[0].split()
        return words[words.index("-S") + 1], words[words.index("-B") + 1]

    def test_builds_the_submodule_into_the_repo_build_dir_by_default(self):
        fake_llama_checkout(self.repo / "third_party" / "llama.cpp")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.configure_dirs(),
                         (str(self.repo / "third_party" / "llama.cpp"),
                          str(self.repo / "build" / "llama-stock")))
        self.assertIn("Westmere-clean", r.stdout)

    def elsewhere(self):
        src = self.tmp / "elsewhere" / "llama.cpp"
        fake_llama_checkout(src)
        return src

    def test_a_named_tree_still_builds_into_its_own_build_dir(self):
        src = self.elsewhere()
        r = self.run_script(str(src))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.configure_dirs(), (str(src), str(src / "build")))

    def test_a_named_build_dir_overrides_the_default(self):
        src = self.elsewhere()
        r = self.run_script(str(src), str(self.tmp / "out"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.configure_dirs(), (str(src), str(self.tmp / "out")))

    def test_an_uninitialised_submodule_says_how_to_init_it(self):
        (self.repo / "third_party" / "llama.cpp").mkdir(parents=True)  # as a plain clone leaves it
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("git submodule update --init", r.stderr)
        self.assertEqual(self.cmake_calls(), [])

    def test_a_build_with_no_binaries_fails_the_guard(self):
        fake_llama_checkout(self.repo / "third_party" / "llama.cpp")
        self.env["NO_BINARIES"] = "1"
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Westmere-clean", r.stdout)


if __name__ == "__main__":
    unittest.main()
