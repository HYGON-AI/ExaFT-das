"""Exercise launcher paths with fake MPI/workers; never import a training runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[2] / "Megatron-LM/examples/llama"


class LlamaLaunchPathsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="llama-paths-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.scripts = self.root / "Megatron-LM/examples/llama"
        shutil.copytree(SCRIPTS, self.scripts)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.hostfile = self.root / "hosts"
        self.hostfile.write_text("localhost slots=1\n")
        self.env = dict(os.environ)
        for key in list(self.env):
            if key.startswith(("LLAMA_", "FTCCL_")) or key == "BASH_ENV":
                self.env.pop(key)
        self.env.update(PATH=f"{self.bin}:/usr/bin:/bin", HIP_VISIBLE_DEVICES="3,1")
        self.executable(self.bin / "mpirun", '#!/bin/bash\nwhile [[ "$1" != bash ]]; do shift; done\nexec "$@"\n')
        self.executable(self.bin / "conda", '#!/bin/bash\necho "unexpected conda activation" >&2\nexit 91\n')
        for model in ("8B", "70B", "405B"):
            self.executable(self.scripts / f"train_llama{model}.sh", '''#!/bin/bash
printf 'ENV=%s MASK=%s\n' "${LLAMA_TEST_ENV:-inherited}" "$HIP_VISIBLE_DEVICES"
printf 'LOADS=%s\n' "${LLAMA_TEST_LOADS:-0}"
printf 'ARG=%s\n' "$@"
''')

    @staticmethod
    def executable(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def launch(self, model):
        log_dir = self.scripts / "logs" / model
        self.env["LLAMA_LOG_DIR"] = str(log_dir)
        result = subprocess.run(
            ["bash", str(self.scripts / f"run_llama{model}.sh"), str(self.hostfile), "1"],
            cwd=self.root, env=self.env, capture_output=True, text=True, timeout=15,
        )
        logs = "\n".join(p.read_text() for p in log_dir.rglob("*.log"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr + logs)
        return result.stdout + result.stderr + logs

    def test_launchers_preserve_environment_without_private_site_setup(self):
        for model in ("8B", "70B", "405B"):
            with self.subTest(model=model):
                output = self.launch(model)
                self.assertIn("ENV=inherited MASK=3,1", output)
                self.assertIn("ARG=--data_path=MOCK", output)
                self.assertIn("ARG=--tokenizer_path=MOCK", output)
                self.assertNotIn("unexpected conda activation", output)

    def test_site_environment_and_input_paths_reach_workers(self):
        hook = self.root / "site.sh"
        hook.write_text('export LLAMA_TEST_ENV="site-loaded"\n'
                        'export LLAMA_TEST_LOADS=$((${LLAMA_TEST_LOADS:-0} + 1))\n')
        self.env.update(
            LLAMA_ENV_SH=str(hook), LLAMA_DATA_PATH="/dataset/train",
            LLAMA_TOKENIZER_PATH="/dataset/tokenizer",
            LLAMA_LAUNCH_WITH_BINDING="/site/binding.sh",
        )
        for model in ("8B", "70B", "405B"):
            with self.subTest(model=model):
                output = self.launch(model)
                self.assertIn("ENV=site-loaded MASK=3,1", output)
                self.assertIn("LOADS=2", output)
                self.assertIn("ARG=--data_path=/dataset/train", output)
                self.assertIn("ARG=--tokenizer_path=/dataset/tokenizer", output)
                self.assertIn("ARG=--launch_with_binding=/site/binding.sh", output)

    def test_slurm_dry_run_uses_relocated_root_and_explicit_partition(self):
        result = subprocess.run(
            ["bash", str(self.scripts / "run_ckpt_benchmark.sh"), "--dry-run",
             "--partition", "test-dcu", "--nodes", "8", "--model", "70B"],
            cwd=self.root, env=self.env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        jobs = list((self.root / "ckpt_runs").rglob("job.sbatch"))
        self.assertEqual(len(jobs), 1, result.stdout)
        job = jobs[0].read_text()
        self.assertIn("#SBATCH -p test-dcu", job)
        self.assertIn(str(self.scripts), job)
        self.assertNotIn("/public/home/", job)


if __name__ == "__main__":
    unittest.main()
