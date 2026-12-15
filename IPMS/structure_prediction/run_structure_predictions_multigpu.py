#!/usr/bin/env python3
"""Multi-GPU, multi-environment runner for the shortlisted complexes.

The runner launches one independent Af3Speed ``predict.py`` process per GPU.
Each process is masked to one physical GPU (CUDA_VISIBLE_DEVICES=<id>) and
receives ``--gpu 0`` because that GPU becomes device zero inside the process.
Model environments follow mutation_ppi/run_complex_prediction.py by default:
Boltz2/Protenix in boltz_design, OpenFold3 in openfold3, AF3 in alphafold3,
and Chai-1 in the installed Chai environment (openfold3 on this machine). Use
--python-map to provide exact interpreter paths.

This script submits jobs; it does not run during data filtering.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Tuple

from shared_structure_msa import SharedMSA, sequences


DEFAULT_ROOT = Path("./IPMS/structure_prediction")
DEFAULT_MAIN = Path("./external/Af3Speed/main")
DEFAULT_ENV = {
    "boltz": "boltz_design",
    "openfold3": "openfold3",
    "protenix": "boltz_design",  # mutation_ppi uses this for Protenix v0.5/v1
    "af3": "alphafold3",
    # Chai-1 is installed in the openfold3 environment on this machine, and
    # that environment contains the required pandera.pandas module.
    # Override with --env-map chai1=<env> on another machine.
    "chai1": "openfold3",
}
MODEL_ORDER = ("boltz", "openfold3", "protenix", "af3", "chai1")


def parse_map(text: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not text:
        return result
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected key=value in mapping, got: {item}")
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def command_string(cmd: List[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = Path(args.root).resolve()
        self.main = Path(args.main).resolve()
        self.input_root = Path(args.input_root).resolve() if args.input_root else (
            self.root / ("structure_inputs" if args.candidate_set == "strict" else "structure_inputs_ge_0.80")
        )
        self.result_root = Path(args.result_root).resolve() if args.result_root else (
            self.root / ("structure_results" if args.candidate_set == "strict" else "structure_results_ge_0.80")
        )
        self.result_root.mkdir(parents=True, exist_ok=True)
        self.logs = self.result_root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.env_map = dict(DEFAULT_ENV)
        self.env_map.update(parse_map(args.env_map))
        self.python_map = parse_map(args.python_map)
        self.gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
        if not self.gpus:
            raise ValueError("--gpus must contain at least one GPU id")
        # ``predict.py`` launches a second conda process for the local
        # ColabFold MSA search.  Do not rely only on ``PATH`` here: batch
        # schedulers often expose ``conda run`` to the parent process while
        # omitting the conda bin directory from the child environment.
        conda_arg = str(getattr(args, "conda_exe", "") or "").strip()
        self.conda = conda_arg or os.environ.get("CONDA_EXE") or shutil.which("conda")
        if self.conda:
            self.conda = str(Path(self.conda).expanduser())
        self.status_lock = threading.Lock()
        self.status_rows: List[dict] = []
        self.prepared = {}
        # Older runs may have created runtime_bin as another user (the model
        # environments are often installed under /root). Probe writability
        # and fall back to a private temporary directory instead of failing
        # before the first GPU job is submitted.
        requested_runtime = os.environ.get("AF3SPEED_RUNTIME_BIN", "").strip()
        self.runtime_bin = Path(requested_runtime).expanduser() if requested_runtime else (self.result_root / "runtime_bin")
        try:
            self.runtime_bin.mkdir(parents=True, exist_ok=True)
            probe = self.runtime_bin / ".write_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            # The directory can be writable while a stale shim file is
            # owned by another user. In that case replacing the shim would
            # still fail, so use the private fallback now.
            if any((self.runtime_bin / name).exists() and not os.access(self.runtime_bin / name, os.W_OK)
                   for name in ("conda", "run_openfold")):
                raise PermissionError(f"stale runtime shim is not writable: {self.runtime_bin}")
        except (OSError, PermissionError):
            self.runtime_bin = Path(tempfile.mkdtemp(prefix="af3speed-runtime-"))

    def interpreter_prefix(self, model: str) -> List[str]:
        """Return command prefix that runs Python in the model's environment."""
        if model in self.python_map:
            py = Path(self.python_map[model]).expanduser()
            if not py.exists() and not self.args.dry_run:
                raise FileNotFoundError(f"Python for {model} not found: {py}")
            return [str(py)]
        env = self.env_map.get(model)
        if self.conda or self.args.dry_run:
            # In dry-run mode keep the intended conda command visible even on
            # hosts where conda is not installed in the current shell.
            return [self.conda or "conda", "run", "--no-capture-output", "-n", env, "python"]
        if self.args.allow_system_python:
            return [self.args.system_python]
        raise RuntimeError(
            f"No conda executable found. Set --python-map {model}=/path/to/python3 "
            "or use --allow-system-python (not recommended for model inference)."
        )

    def prepare_openfold_shim(self) -> None:
        """Expose the run_openfold entry point expected by Af3Speed/OpenFold3."""
        target = Path(self.args.openfold3_runner).expanduser()
        if not target.exists():
            if not self.args.dry_run:
                print(f"WARNING: OpenFold3 runner not found; relying on PATH: {target}")
            return
        shim = self.runtime_bin / "run_openfold"
        shim.write_text(
            "#!/usr/bin/env bash\n"
            f"exec python {shlex.quote(str(target))} \"$@\"\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)

    def prepare_conda_shim(self) -> None:
        """Keep the outer conda executable visible to nested MSA commands.

        Af3Speed's MSA helpers invoke the literal command ``conda`` from
        inside a model environment.  ``conda run`` may replace PATH with the
        target environment's PATH, so merely exporting CONDA_EXE is not
        sufficient for older helper code.  A tiny runtime-local shim makes
        the lookup deterministic while still delegating to the exact conda
        executable selected by this launcher.
        """
        if not self.conda:
            return
        shim = self.runtime_bin / "conda"
        shim.write_text(
            "#!/usr/bin/env bash\n"
            f"exec {shlex.quote(self.conda)} \"$@\"\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)

    def env_for(self, gpu: str) -> dict:
        env = os.environ.copy()
        # Each worker sees one physical GPU as local device 0.
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Inner Af3Speed adapters must keep this physical assignment.  They
        # otherwise default to their local ``--gpu 0`` and collapse all jobs
        # onto the first card.
        env["AF3SPEED_ASSIGNED_GPU"] = str(gpu)
        env["AF3SPEED_PRECOMPUTED_MSA"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        old_path = env.get("PATH", "")
        path_parts = [str(self.runtime_bin)]
        if self.conda:
            # TC-PPI/stage2/models/msa.py invokes the literal command
            # ``conda`` from inside the model environment.  Keep the outer
            # conda executable discoverable by that nested subprocess.
            path_parts.append(str(Path(self.conda).parent))
            env["CONDA_EXE"] = self.conda
            env["AF3SPEED_CONDA_EXE"] = self.conda
        path_parts.append(old_path)
        env["PATH"] = os.pathsep.join(path_parts)
        return env

    def pair_dirs(self) -> List[Path]:
        if not self.input_root.exists():
            raise FileNotFoundError(f"Input root does not exist: {self.input_root}")
        dirs = sorted(p for p in self.input_root.glob("pair_*") if p.is_dir())
        if not dirs:
            raise FileNotFoundError(f"No pair_* directories under {self.input_root}")
        return dirs

    def model_input(self, model: str, pair_dir: Path, pair: str) -> Path:
        ext = {"boltz": "yaml", "chai1": "fasta"}.get(model, "json")
        path = pair_dir / model / f"{pair}.{ext}"
        if not path.exists():
            raise FileNotFoundError(f"Missing {model} input: {path}")
        return path

    def completed_output(self, model: str, pair: str) -> bool:
        """Return True only for an existing structural result, not a partial run."""
        if self.args.override:
            return False
        out = self.result_root / model / pair
        if not out.exists():
            return False
        # A CIF/PDB alone can be a partial write; all native predictors emit
        # at least one CIF after successful inference. Chai additionally
        # writes tensor confidence files, which distinguishes its old failed
        # MSA-only directories from completed predictions.
        has_structure = any(out.rglob("*.cif")) or any(out.rglob("*.pdb"))
        if not has_structure:
            return False
        if model == "chai1":
            return any(out.rglob("*.pt"))
        return True

    def model_command(self, model: str, pair_dir: Path, pair: str, gpu: str) -> List[str]:
        inp = self.prepared.get((model, pair), {}).get("input")
        extra_args = self.prepared.get((model, pair), {}).get("extra_args", [])
        if not inp:
            inp = str(self.model_input(model, pair_dir, pair))
        inp = Path(inp)
        # A fresh prediction subdirectory prevents native wrappers from
        # treating an interrupted, non-empty result directory as complete.
        out = self.result_root / model / pair / "prediction"
        # A killed native wrapper may have left metadata in this directory
        # without a structure. Give the retry a clean directory and retain
        # the interrupted attempt for inspection.
        if out.exists() and any(out.iterdir()) and not self.args.override:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            candidate = out.parent / f"prediction_retry_{stamp}"
            serial = 1
            while candidate.exists():
                candidate = out.parent / f"prediction_retry_{stamp}_{serial}"
                serial += 1
            out = candidate
        recycling_steps = self.args.chai_recycling_steps if model == "chai1" else self.args.recycling_steps
        sampling_steps = self.args.chai_sampling_steps if model == "chai1" else self.args.sampling_steps
        cmd = self.interpreter_prefix(model) + [
            str(self.main / "predict.py"),
            "--model", model,
            "--input", str(inp),
            "--output-dir", str(out),
            "--recycling-steps", str(recycling_steps),
            "--sampling-steps", str(sampling_steps),
            "--diffusion-samples", str(self.args.diffusion_samples),
            "--no-recycling-early-stop",
            "--gpu", "0",
        ]
        if self.args.override:
            cmd.append("--override")

        # Use the same native Af3Speed local-ColabFold MSA path as
        # mutation_ppi.  Chai-1 also has a native search_msa() implementation
        # which converts the resulting A3M files to PQT; do not pre-stage it
        # through the optional HTTP MSA server.
        # MSA is prepared once by prepare_shared_msa(); prediction must never
        # silently launch a second per-model search.
        cmd += ["--no-msa-server"]

        if model == "boltz":
            cmd += ["--boltz-model", self.args.boltz_model]
        elif model == "openfold3":
            if self.args.openfold3_checkpoint:
                cmd += ["--inference-ckpt-path", self.args.openfold3_checkpoint]
        elif model == "protenix":
            cmd += [
                "--protenix-model-name", self.args.protenix_model_name,
                "--protenix-seed", str(self.args.protenix_seed),
                "--protenix-use-msa",
            ]
        elif model == "af3":
            cmd += ["--msa-backend", self.args.af3_msa_backend]
            if self.args.af3_model_dir:
                cmd += ["--model-dir", self.args.af3_model_dir]
            if self.args.af3_run_script_path:
                cmd += ["--run-script-path", self.args.af3_run_script_path]
        elif model == "chai1":
            cmd += [
                "--seed", str(self.args.chai_seed),
            ]
        cmd += list(extra_args)
        return cmd

    def colabfold_prefix(self) -> List[str]:
        """Command prefix for one shared multimer search."""
        if self.args.colabfold_search:
            return [self.args.colabfold_search]
        if self.conda or self.args.dry_run:
            return [self.conda or "conda", "run", "--no-capture-output", "-n", self.args.colabfold_env, "colabfold_search"]
        raise RuntimeError("No conda executable for shared ColabFold; set --conda-exe or --colabfold-search")

    def prepare_shared_msa(self, models: List[str], pairs: List[Path]) -> None:
        """Build/cache one validated MSA per pair, then native model inputs."""
        cache = SharedMSA(self)
        pending = {(m, p.name) for p in pairs for m in models if not self.completed_output(m, p.name)}
        if not pending:
            print("All requested structural outputs already exist; no MSA work needed.")
            return
        work = [(p, [m for m in models if (m, p.name) in pending]) for p in pairs]
        work = [(p, ms) for p, ms in work if ms]

        def prepare_pair(item):
            index, (pair, pair_pending) = item
            gpu = self.gpus[index % len(self.gpus)]
            need_paired = "protenix" in pair_pending
            folder = cache.ensure(pair, gpu, need_paired)
            for model in pair_pending:
                output = self.result_root / model / pair.name
                output.mkdir(parents=True, exist_ok=True)
                cmd = self.interpreter_prefix(model) + [
                    str(self.root / "prepare_structure_model.py"),
                    "--main", str(self.main), "--model", model,
                    "--input", str(self.model_input(model, pair, pair.name)),
                    "--cache", str(folder), "--output", str(output),
                ]
                log = self.logs / "prepare" / model / f"{pair.name}.log"
                rc = self.run_logged(cmd, self.env_for(gpu), log, append=log.exists())
                if rc:
                    raise RuntimeError(f"MSA adapter failed for {model}/{pair.name}; see {log}")
                manifest = json.loads((output / "prepared_shared.json").read_text())
                with self.status_lock:
                    self.prepared[(model, pair.name)] = manifest

        # Search/convert independent pairs concurrently. The per-pair lock
        # still prevents two interrupted launcher processes from searching
        # the same pair twice, while four missing pairs can use four cards.
        with ThreadPoolExecutor(max_workers=min(len(self.gpus), len(work))) as pool:
            futures = [pool.submit(prepare_pair, item) for item in enumerate(work)]
            for future in futures:
                future.result()
        print(f"Prepared shared MSA adapters for {len(pending)} pending structure jobs.", flush=True)

    def run_logged(self, cmd: List[str], env: dict, log_path: Path, append: bool = False) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with log_path.open(mode, encoding="utf-8") as log:
            log.write(f"# CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')}\n")
            log.write(f"$ {command_string(cmd)}\n")
            log.flush()
            if self.args.dry_run:
                return 0
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            log.write(f"\n[return_code={proc.returncode}]\n")
            return int(proc.returncode)

    def run_job(self, model: str, pair_dir: Path, gpu: str) -> dict:
        pair = pair_dir.name
        log_path = self.logs / model / f"{pair}.log"
        started = time.time()
        try:
            if self.completed_output(model, pair):
                row = {
                    "model": model, "pair": pair, "gpu": gpu,
                    "return_code": 0, "status": "reused",
                    "seconds": 0.0, "log": str(log_path),
                    "command": "", "error": "existing structural output reused",
                }
                with self.status_lock:
                    self.status_rows.append(row)
                print(f"[reused] model={model} pair={pair} gpu={gpu}", flush=True)
                return row
            print(f"[start] model={model} pair={pair} gpu={gpu}", flush=True)
            env = self.env_for(gpu)
            cmd = self.model_command(model, pair_dir, pair, gpu)
            rc = self.run_logged(cmd, env, log_path, append=log_path.exists())
            return self.finish(model, pair, gpu, rc, started, log_path, cmd)
        except Exception as exc:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"ERROR: {exc}\n")
            return self.finish(model, pair, gpu, 99, started, log_path, error=str(exc))

    def finish(self, model: str, pair: str, gpu: str, rc: int, started: float, log: Path,
               cmd: List[str] | None = None, error: str = "") -> dict:
        row = {
            "model": model, "pair": pair, "gpu": gpu, "return_code": rc,
            "status": "ok" if rc == 0 else "failed", "seconds": round(time.time() - started, 2),
            "log": str(log), "command": command_string(cmd or []), "error": error,
        }
        with self.status_lock:
            self.status_rows.append(row)
        print(f"[{row['status']}] model={model} pair={pair} gpu={gpu} seconds={row['seconds']}")
        return row

    def run(self) -> int:
        self.prepare_openfold_shim()
        self.prepare_conda_shim()
        models = [x.strip() for x in self.args.models.split(",") if x.strip()]
        unknown = [m for m in models if m not in MODEL_ORDER]
        if unknown:
            raise ValueError(f"Unknown models: {unknown}; choose from {MODEL_ORDER}")
        pairs = self.pair_dirs()
        jobs: List[Tuple[str, Path]] = []
        for pair in pairs:
            for model in models:
                jobs.append((model, pair))
        # This is deliberately a CPU/staging phase before GPU scheduling. It
        # is the only place allowed to call ColabFold, and it creates adapter
        # inputs that all five predictors reuse.
        if not self.args.dry_run:
            self.prepare_shared_msa(models, pairs)
        elif self.args.prepare_only:
            print("[dry-run] shared MSA preparation requested")
        if self.args.prepare_only:
            return 0
        max_workers = min(self.args.max_jobs or len(self.gpus), len(self.gpus), len(jobs))
        print(f"Candidate root: {self.input_root}")
        print(f"Pairs: {len(pairs)}; models: {models}; jobs: {len(jobs)}; GPUs: {self.gpus}; workers: {max_workers}")
        if self.args.dry_run:
            for idx, (model, pair) in enumerate(jobs):
                gpu = self.gpus[idx % len(self.gpus)]
                try:
                    cmd = self.model_command(model, pair, pair.name, gpu)
                    print(f"[dry-run gpu={gpu}] {command_string(cmd)}")
                except Exception as exc:
                    print(f"[dry-run ERROR] {model}/{pair.name}: {exc}")
            return 0

        # Dynamic per-GPU scheduling: submit one job to each GPU, then give
        # the next pending job to whichever GPU becomes free first. Static
        # round-robin is badly imbalanced because OpenFold3 is much slower
        # than Boltz/AF3/Protenix.
        next_job = iter(jobs)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_gpu = {}
            for gpu in self.gpus[:max_workers]:
                try:
                    model, pair = next(next_job)
                except StopIteration:
                    break
                future_to_gpu[pool.submit(self.run_job, model, pair, gpu)] = gpu
            while future_to_gpu:
                done, _ = wait(future_to_gpu, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    gpu = future_to_gpu.pop(future)
                    try:
                        model, pair = next(next_job)
                    except StopIteration:
                        continue
                    future_to_gpu[pool.submit(self.run_job, model, pair, gpu)] = gpu
        status_path = self.result_root / "job_status.csv"
        fields = ["model", "pair", "gpu", "return_code", "status", "seconds", "log", "command", "error"]
        with status_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(self.status_rows, key=lambda x: (x["model"], x["pair"])))
        failed = sum(x["return_code"] != 0 for x in self.status_rows)
        print(f"Wrote {status_path}; completed={len(self.status_rows)} failed={failed}")
        return 1 if failed and not self.args.continue_on_error else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Af3Speed models over shortlisted phage-host pairs on multiple GPUs")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--main", default=str(DEFAULT_MAIN))
    ap.add_argument("--candidate-set", choices=["strict", "ge0.80"], default="ge0.80")
    ap.add_argument("--input-root", default="")
    ap.add_argument("--result-root", default="")
    ap.add_argument("--models", default=",".join(MODEL_ORDER), help="comma-separated: boltz,openfold3,protenix,af3,chai1")
    ap.add_argument("--gpus", default="0", help="comma-separated physical GPU IDs, e.g. 0,1,2,3")
    ap.add_argument("--max-jobs", type=int, default=0, help="concurrent jobs; default one per listed GPU")
    ap.add_argument("--env-map", default="", help="model=conda_env pairs; overrides defaults")
    ap.add_argument(
        "--conda-exe",
        default="",
        help="absolute conda executable; also used to expose conda to Af3Speed's nested MSA subprocess",
    )
    ap.add_argument("--python-map", default="", help="model=/absolute/path/python3 pairs; bypasses conda")
    ap.add_argument("--allow-system-python", action="store_true")
    ap.add_argument("--system-python", default="python3")
    ap.add_argument("--colabfold-env", default="colabfold")
    ap.add_argument("--colabfold-search", default="", help="direct colabfold_search executable (optional)")
    ap.add_argument("--shared-msa-root", default="", help="validated per-pair MSA cache")
    ap.add_argument("--msa-reuse-root", action="append", default=[], help="older result root to scan for validated MSA")
    ap.add_argument("--msa-db-root", default="./external/Af3Speed/msa/database/colabfold")
    ap.add_argument("--msa-db1", default="uniref30_2302_db")
    ap.add_argument("--msa-db3", default="colabfold_envdb_202108_db")
    ap.add_argument("--msa-threads", type=int, default=16)
    ap.add_argument(
        "--use-msa-gpu",
        action="store_true",
        help="run the local ColabFold/MMseqs MSA search on the assigned GPU",
    )
    ap.add_argument("--no-search-msa", action="store_true", help="fail if the validated shared MSA cache is missing")
    ap.add_argument("--skip-existing-msa", action="store_true", help="compatibility option; shared cache validation always skips reusable MSA")
    ap.add_argument("--override", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="prepare/reuse shared MSA and native inputs, then stop")
    ap.add_argument("--recycling-steps", type=int, default=10)
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--diffusion-samples", type=int, default=5)
    ap.add_argument("--boltz-model", default="boltz2", choices=["boltz1", "boltz2"])
    ap.add_argument("--protenix-model-name", default="protenix_base_default_v1.0.0")
    ap.add_argument("--protenix-seed", type=int, default=101)
    ap.add_argument("--af3-msa-backend", choices=["colabfold", "jackhmmer"], default="colabfold")
    ap.add_argument("--af3-model-dir", default="")
    ap.add_argument("--af3-run-script-path", default=str(DEFAULT_MAIN.parent / "alphafold3" / "run_alphafold.py"))
    ap.add_argument("--openfold3-checkpoint", default="")
    ap.add_argument("--openfold3-runner", default=str(DEFAULT_MAIN.parent / "openfold-3" / "openfold3" / "run_openfold.py"))
    ap.add_argument("--chai-recycling-steps", type=int, default=3)
    ap.add_argument("--chai-sampling-steps", type=int, default=200)
    ap.add_argument("--chai-seed", type=int, default=42)
    args = ap.parse_args()
    try:
        return Runner(args).run()
    except Exception as exc:
        ap.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
