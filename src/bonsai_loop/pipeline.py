"""
Run specs and the stage runner behind scripts/run_pipeline.py.

A run takes raw counts from one or more sources (h5ad files), builds one HVG input, and
makes two Bonsai trees from it:

- merge arm: per-batch Sanity merged by merge_batches.py (scripts/run_sanity_multibatch.py),
  then Bonsai;
- scvi arm: scVI on the raw counts with the batch as covariate, every cell decoded as the
  target batch(es) (scripts/run_scvi.py --target-batch), one Sanity fit on the decoded
  counts, then Bonsai.

Every stage writes into its own folder under the work folder and leaves a marker when it
finishes. With an S3 prefix, each finished stage is uploaded, and a later run (on any
machine) downloads finished stages instead of recomputing them; a Bonsai stage that was
cut off resumes from its last uploaded checkpoint.
"""

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"

# stage order; a stage reruns only when its marker is missing locally and on S3
STAGES = (
    "prepare",
    "merge_sanity",
    "merge_bonsai",
    "scvi_fit",
    "scvi_sanity",
    "scvi_bonsai",
)
ARM_STAGES = {
    "merge": ("merge_sanity", "merge_bonsai"),
    "scvi": ("scvi_fit", "scvi_sanity", "scvi_bonsai"),
}
BONSAI_STAGES = ("merge_bonsai", "scvi_bonsai")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Strict):
    """One h5ad of raw counts that goes into a run."""

    name: str = Field(
        description="prefix of batch and cell ids when a run has several sources"
    )
    local: Path = Field(description="path of the h5ad on the machine that uploads it")
    batch_key: str = Field(description="obs column with the batch of each cell")
    batches: list[str] | None = Field(
        None, description="batches to keep; None keeps all"
    )
    counts_layer: str | None = Field(
        None, description="layer with the raw counts; None for X"
    )
    obs_csv: Path | None = Field(
        None,
        description="csv indexed by cell id with extra obs columns (labels for plots)",
    )
    labels: dict[str, str] = Field(
        default_factory=dict,
        description="output obs column -> column of obs or obs_csv, carried into the run input",
    )
    gene_id_pattern: str | None = Field(
        None,
        description="regex with one group that pulls the shared gene id out of var_names, "
        r"e.g. '\((ENSG\d+)\)'",
    )
    gene_map: Path | None = Field(
        None,
        description="tab-separated file without header: source gene id -> shared gene id; "
        "applied after gene_id_pattern, genes without an entry are dropped",
    )
    max_cells_per_batch: int | None = Field(
        None, description="random subsample, for tests"
    )

    def input_files(self) -> list[Path]:
        """Files this source reads; each goes to S3 as inputs/<file name>."""
        return [p for p in (self.local, self.gene_map, self.obs_csv) if p is not None]


class ScviOptions(_Strict):
    target_batches: list[str] = Field(
        description="batch ids or fnmatch patterns (e.g. 'mouse:*'); with several, the "
        "decoded expression is the mean over them"
    )
    gene_likelihood: Literal["nb", "zinb", "poisson", "normal"] = "nb"
    n_latent: int = 10
    n_hidden: int = 128
    n_layers: int = 1
    max_epochs: int | None = None
    n_samples: int = Field(
        200, description="posterior draws for the generic-mode export"
    )


class RunSpec(_Strict):
    name: str
    description: str = ""
    sources: list[Source]
    n_top_genes: int = 1000
    min_cells: int = 3
    seed: int = 0
    arms: list[Literal["merge", "scvi"]] = ["merge", "scvi"]
    scvi: ScviOptions
    bonsai_zscore: float = 1.0
    instance_type: str = "c7i.8xlarge"
    volume_gb: int = 100
    max_hours: int = Field(
        24, description="the instance powers off after this many hours"
    )

    @model_validator(mode="after")
    def _unique_sources(self) -> "RunSpec":
        names = [s.name for s in self.sources]
        if len(set(names)) != len(names):
            raise ValueError(f"source names must be unique: {names}")
        return self

    def batch_id(self, source: Source, batch: str) -> str:
        """Batch id in the run input: the source batch, prefixed when there are several
        sources."""
        return batch if len(self.sources) == 1 else f"{source.name}:{batch}"


def load_spec(path: Path) -> RunSpec:
    with open(path, "rb") as f:
        return RunSpec.model_validate(tomllib.load(f))


# ---- S3 --------------------------------------------------------------------


class S3:
    """Aws CLI calls under one prefix; AWS_ENDPOINT_URL and friends point it at an
    emulator."""

    def __init__(self, prefix: str | None):
        self.prefix = prefix.rstrip("/") if prefix else None

    def _aws(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["aws", "s3", *args, "--only-show-errors"],
            check=check,
            capture_output=True,
            text=True,
        )

    def url(self, key: str) -> str:
        assert self.prefix is not None
        return f"{self.prefix}/{key}"

    def exists(self, key: str) -> bool:
        if self.prefix is None:
            return False
        return self._aws("ls", self.url(key), check=False).returncode == 0

    def get(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._aws("cp", self.url(key), str(path))

    def put(self, path: Path, key: str) -> None:
        if self.prefix is not None:
            self._aws("cp", str(path), self.url(key))

    def sync_down(self, key: str, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._aws("sync", self.url(key), str(folder))

    def sync_up(self, folder: Path, key: str) -> None:
        if self.prefix is not None and folder.exists():
            self._aws("sync", str(folder), self.url(key))


# ---- heartbeat -------------------------------------------------------------


def _tree_rss_mb(pid: int) -> int:
    """Resident memory of a process and all its descendants, from /proc."""
    children: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            status = (entry / "status").read_text()
        except OSError:
            continue
        children.setdefault(int(fields[1]), []).append(int(entry.name))
        match = re.search(r"VmRSS:\s+(\d+)", status)
        rss[int(entry.name)] = int(match.group(1)) if match else 0
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += children.get(p, [])
    return total // 1024


class Heartbeat:
    """Every interval: one line with time, stage, memory, load and disk to
    heartbeat.log, uploaded with the pipeline log; every checkpoint_every beats, the
    running Bonsai stage's folder is uploaded too, so a cut-off run can resume."""

    def __init__(
        self,
        run_dir: Path,
        s3: S3,
        key: str,
        interval: int = 60,
        checkpoint_every: int = 10,
    ):
        self.run_dir, self.s3, self.key = run_dir, s3, key
        self.interval, self.checkpoint_every = interval, checkpoint_every
        self.stage = "starting"
        self.stage_dir: Path | None = None
        self.started = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.beat()

    def beat(self) -> None:
        load = os.getloadavg()[0]
        disk = shutil.disk_usage(self.run_dir)
        line = (
            f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z | {self.stage} | "
            f"elapsed_min {(time.time() - self.started) / 60:.1f} | rss_mb {_tree_rss_mb(os.getpid())} | "
            f"load {load:.1f} | disk_free_gb {disk.free / 2**30:.0f}"
        )
        with open(self.run_dir / "heartbeat.log", "a") as f:
            f.write(line + "\n")
        try:
            for name in ("heartbeat.log", "pipeline.log"):
                if (self.run_dir / name).exists():
                    self.s3.put(self.run_dir / name, f"{self.key}/{name}")
        except (
            subprocess.CalledProcessError
        ) as error:  # a failed upload must not stop the run
            print(f"heartbeat upload failed: {error.stderr}", file=sys.stderr)

    def _loop(self) -> None:
        n = 0
        while not self._stop.wait(self.interval):
            n += 1
            self.beat()
            if (
                self.stage in BONSAI_STAGES
                and self.stage_dir is not None
                and n % self.checkpoint_every == 0
            ):
                try:
                    self.s3.sync_up(self.stage_dir, f"{self.key}/{self.stage}")
                except subprocess.CalledProcessError as error:
                    print(f"checkpoint upload failed: {error.stderr}", file=sys.stderr)


# ---- stages ----------------------------------------------------------------


def prepare_input(
    spec: RunSpec,
    inputs: dict[Path, Path],
    out: Path,
    log: Callable[[str], None] = print,
) -> None:
    """
    Raw counts of every source on shared genes, subset to the HVGs, as one h5ad.

    obs gets 'batch' (the run's batch id), 'source', 'source_batch' and the label
    columns of each source; cell ids are prefixed with the source name when there are
    several sources. HVGs: scanpy seurat_v3 on the raw counts with batch_key='batch'.
    """
    import anndata
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from scipy import sparse

    rng = np.random.default_rng(spec.seed)
    parts = []
    for source in spec.sources:
        backed = anndata.read_h5ad(inputs[source.local], backed="r")
        batches = pd.Series(backed.obs[source.batch_key]).astype(str).to_numpy()
        keep = (
            np.ones(len(batches), dtype=bool)
            if source.batches is None
            else np.isin(batches, source.batches)
        )
        missing = sorted(set(source.batches or []) - set(batches))
        if missing:
            raise ValueError(
                f"{source.name}: batches not in {source.batch_key!r}: {missing}"
            )
        if source.max_cells_per_batch is not None:
            for b in np.unique(batches[keep]):
                idx = np.flatnonzero(keep & (batches == b))
                if len(idx) > source.max_cells_per_batch:
                    keep[
                        rng.choice(
                            idx, len(idx) - source.max_cells_per_batch, replace=False
                        )
                    ] = False
        adata = backed[keep].to_memory()
        x = (
            adata.X
            if source.counts_layer is None
            else adata.layers[source.counts_layer]
        )
        x = sparse.csr_matrix(x, dtype=np.float32)
        if not np.allclose(x.data, np.rint(x.data)) or (x.data < 0).any():
            raise ValueError(f"{source.name}: the counts are not raw counts")

        genes = pd.Index(adata.var_names.astype(str))
        if source.gene_id_pattern is not None:
            genes = genes.str.extract(source.gene_id_pattern, expand=False)
        if source.gene_map is not None:
            table = pd.read_csv(
                inputs[source.gene_map], sep="\t", header=None, dtype=str
            )
            genes = pd.Index(genes.map(dict(zip(table[0], table[1]))))
        # one column per shared gene: drop unmapped genes and genes mapped more than once
        ok = genes.notna() & ~genes.duplicated(keep=False)
        x, genes = x[:, np.flatnonzero(ok)], genes[ok]

        obs = pd.DataFrame(index=adata.obs_names.astype(str))
        obs["source"] = source.name
        obs["source_batch"] = batches[keep]
        obs["batch"] = [spec.batch_id(source, b) for b in obs["source_batch"]]
        extra = pd.DataFrame(adata.obs)
        if source.obs_csv is not None:
            csv = pd.read_csv(inputs[source.obs_csv], index_col=0)
            extra = extra.join(csv, rsuffix="_csv")
        for column, from_column in source.labels.items():
            obs[column] = extra.loc[obs.index, from_column].astype(str).to_numpy()
        if len(spec.sources) > 1:
            obs.index = f"{source.name}:" + obs.index
        part = anndata.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
        parts.append(part)
        log(f"{source.name}: {part.n_obs} cells, {part.n_vars} mapped genes")

    adata = anndata.concat(parts, join="inner", merge=None)
    adata.obs = pd.concat([p.obs for p in parts]).loc[adata.obs_names]
    log(f"shared genes: {adata.n_vars}")
    sc.pp.filter_genes(adata, min_cells=spec.min_cells)
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=spec.n_top_genes,
        batch_key="batch",
        subset=True,
    )
    adata = adata[np.asarray(sparse.csr_matrix(adata.X).sum(axis=1)).ravel() > 0].copy()
    for column in adata.obs.columns:
        adata.obs[column] = adata.obs[column].astype("category")
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    log(f"{out}: {adata.n_obs} cells x {adata.n_vars} genes")
    log(adata.obs["batch"].value_counts().to_string())


def resolve_targets(spec: RunSpec, batch_ids: list[str]) -> list[str]:
    targets = []
    for pattern in spec.scvi.target_batches:
        hits = [b for b in batch_ids if fnmatch.fnmatchcase(b, pattern)]
        if not hits:
            raise ValueError(f"target {pattern!r} matches no batch of {batch_ids}")
        targets += [b for b in hits if b not in targets]
    return targets


class Pipeline:
    def __init__(
        self,
        spec: RunSpec,
        work_dir: Path,
        s3: S3,
        threads: int,
        log: Callable[[str], None] = print,
    ):
        self.spec, self.s3, self.threads, self._print = spec, s3, threads, log
        self.run_dir = work_dir / spec.name
        self.key = f"runs/{spec.name}"
        self.markers = self.run_dir / "markers"
        self.heartbeat = Heartbeat(self.run_dir, s3, self.key)

    def log(self, message: str) -> None:
        """Print and append to pipeline.log, which the heartbeat uploads."""
        self._print(message)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self.run_dir / "pipeline.log", "a") as f:
            f.write(message + "\n")

    # folders
    def stage_dir(self, stage: str) -> Path:
        return self.run_dir / stage

    @property
    def input_h5ad(self) -> Path:
        return self.stage_dir("prepare") / "input.h5ad"

    def stages(self) -> list[str]:
        wanted = {"prepare"} | {s for arm in self.spec.arms for s in ARM_STAGES[arm]}
        return [s for s in STAGES if s in wanted]

    # markers
    def done(self, stage: str) -> bool:
        if (self.markers / f"{stage}.json").exists():
            return True
        if self.s3.exists(f"{self.key}/markers/{stage}.json"):
            self.log(f"{stage}: finished on S3, downloading")
            self.s3.sync_down(f"{self.key}/{stage}", self.stage_dir(stage))
            self.s3.get(
                f"{self.key}/markers/{stage}.json", self.markers / f"{stage}.json"
            )
            return True
        return False

    def finish(self, stage: str, seconds: float) -> None:
        self.s3.sync_up(self.stage_dir(stage), f"{self.key}/{stage}")
        self.markers.mkdir(parents=True, exist_ok=True)
        marker = self.markers / f"{stage}.json"
        marker.write_text(
            json.dumps(
                {
                    "stage": stage,
                    "minutes": round(seconds / 60, 2),
                    "finished": datetime.now(timezone.utc).isoformat(),
                }
            )
        )
        # the marker goes up last, so a marker on S3 means the stage folder is complete
        self.s3.put(marker, f"{self.key}/markers/{stage}.json")

    def forget(self, stages: Sequence[str]) -> None:
        """Drop markers so these stages run again (their S3 markers too)."""
        for stage in stages:
            (self.markers / f"{stage}.json").unlink(missing_ok=True)
            if self.s3.prefix is not None:
                self.s3._aws(
                    "rm", self.s3.url(f"{self.key}/markers/{stage}.json"), check=False
                )

    # running
    def call(self, *args: str | Path, env: dict[str, str] | None = None) -> None:
        command = [sys.executable, *map(str, args)]
        self.log("$ " + " ".join(command))
        with open(self.run_dir / "pipeline.log", "a") as log_file:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=REPO_ROOT,
                env={**os.environ, **(env or {})},
            )
            assert process.stdout is not None
            for line in process.stdout:
                # progress bars rewrite one line with \r; keep their last state only
                line = line.rsplit("\r", 1)[-1]
                sys.stdout.write(line)
                log_file.write(line)
                log_file.flush()
            if process.wait() != 0:
                raise RuntimeError(
                    f"{command[1]} exited with code {process.returncode}"
                )

    def run_stage(self, stage: str) -> None:
        out = self.stage_dir(stage)
        spec = self.spec
        if stage == "prepare":
            inputs = self.fetch_inputs()
            prepare_input(spec, inputs, self.input_h5ad, log=self.log)
        elif stage == "merge_sanity":
            self.call(
                SCRIPTS / "run_sanity_multibatch.py",
                self.input_h5ad,
                "--batch-key",
                "batch",
                "--out",
                out,
                "--threads",
                str(self.threads),
                "--overwrite",
            )
        elif stage == "scvi_fit":
            import anndata

            batch_ids = sorted(
                anndata.read_h5ad(self.input_h5ad, backed="r")
                .obs["batch"]
                .astype(str)
                .unique()
            )
            targets = resolve_targets(spec, batch_ids)
            self.log(f"scVI targets: {targets}")
            args: list[str | Path] = [
                SCRIPTS / "run_scvi.py", self.input_h5ad, "--batch-key", "batch", "--target-batch", *targets,
                "--decoded-h5ad", "--out", out, "--threads", str(self.threads), "--overwrite",
                "--gene-likelihood", spec.scvi.gene_likelihood, "--n-latent", str(spec.scvi.n_latent),
                "--n-hidden", str(spec.scvi.n_hidden), "--n-layers", str(spec.scvi.n_layers),
                "--n-samples", str(spec.scvi.n_samples), "--seed", str(spec.seed),
            ]  # fmt: skip
            if spec.scvi.max_epochs is not None:
                args += ["--max-epochs", str(spec.scvi.max_epochs)]
            self.call(*args)
        elif stage == "scvi_sanity":
            self.call(
                SCRIPTS / "run_sanity.py",
                self.stage_dir("scvi_fit") / "decoded_counts.h5ad",
                "--counts",
                "layer",
                "--key",
                "scvi_decoded",
                "--allow-non-integer",
                "--out",
                out,
                "--threads",
                str(self.threads),
                "--overwrite",
            )
        elif stage in BONSAI_STAGES:
            data = (
                self.stage_dir("merge_sanity") / "bonsai_in"
                if stage == "merge_bonsai"
                else self.stage_dir("scvi_sanity")
            )
            env = {"BONSAI_THREADS": str(self.threads)}
            # a run cut off after a checkpoint upload continues from it
            if self.s3.exists(f"{self.key}/{stage}/intermediate_bonsai_trees/"):
                self.s3.sync_down(f"{self.key}/{stage}", out)
            if (out / "intermediate_bonsai_trees").exists() and any(
                (out / "intermediate_bonsai_trees").iterdir()
            ):
                self.log(f"{stage}: resuming from the last checkpoint")
                env["BONSAI_PICKUP"] = "auto"
            elif out.exists():
                shutil.rmtree(out)
            self.call(
                SCRIPTS / "run_bonsai.py", data, out, str(spec.bonsai_zscore), env=env
            )
        else:
            raise ValueError(stage)

    def fetch_inputs(self) -> dict[Path, Path]:
        """Declared input path -> readable path: the declared one when it exists here,
        otherwise a copy downloaded from S3 (inputs/<file name>)."""
        paths: dict[Path, Path] = {}
        for source in self.spec.sources:
            for local in (source.local, source.gene_map, source.obs_csv):
                if local is None:
                    continue
                if local.exists():
                    paths[local] = local
                    continue
                paths[local] = self.run_dir.parent / "_inputs" / local.name
                if not paths[local].exists():
                    self.log(f"downloading inputs/{local.name}")
                    self.s3.get(f"inputs/{local.name}", paths[local])
        return paths

    def run(self, only: list[str] | None = None) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "spec.json").write_text(self.spec.model_dump_json(indent=2))
        self.s3.put(self.run_dir / "spec.json", f"{self.key}/spec.json")
        self.heartbeat.start()
        try:
            for stage in self.stages():
                if only and stage not in only:
                    continue
                if self.done(stage):
                    self.log(f"{stage}: done, skipping")
                    continue
                self.heartbeat.stage, self.heartbeat.stage_dir = (
                    stage,
                    self.stage_dir(stage),
                )
                self.log(
                    f"===== {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {stage}"
                )
                start = time.time()
                self.run_stage(stage)
                self.finish(stage, time.time() - start)
                self.log(f"{stage}: finished in {(time.time() - start) / 60:.1f} min")
            self.heartbeat.stage = "done"
        except BaseException:
            self.heartbeat.stage = f"FAILED in {self.heartbeat.stage}"
            raise
        finally:
            self.heartbeat.stop()
