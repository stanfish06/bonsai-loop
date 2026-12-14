"""
Fit scVI on raw counts and write its posterior log expression in the folder layout
Bonsai's generic input mode reads.

Sanity gives each cell and gene a posterior mean and standard deviation of the log
transcription quotient. The scVI counterpart used here is the natural log of the decoded
expression fraction rho (``get_normalized_expression`` with library size 1), summarised
over draws from the approximate posterior: its mean and standard deviation per cell and
gene. The standard deviation covers the uncertainty of the latent state only, not the
counting noise Sanity's error bars include.

Bonsai reads the result in generic mode (``features.txt`` and
``standard_deviations.txt``, no ``--input-is-sanity-output``): the values are taken as
measurements with Gaussian errors, and Bonsai fits each gene's mean and variance itself,
so no prior is divided out.
"""

import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import numpy as np
from anndata import AnnData

GeneLikelihood = Literal["nb", "zinb", "poisson", "normal"]

_FEATURES_FILE = "features.txt"
_STDS_FILE = "standard_deviations.txt"
_ID_FILES = ("geneID.txt", "cellID.txt")
# written last, so a folder holding it is a finished export
_RUN_FILE = "scvi_run.json"


def fit_scvi(
    adata: AnnData,
    *,
    layer: str | None = None,
    batch_key: str | None = None,
    n_latent: int = 10,
    n_hidden: int = 128,
    n_layers: int = 1,
    gene_likelihood: GeneLikelihood = "nb",
    max_epochs: int | None = None,
    early_stopping: bool = True,
    seed: int = 0,
) -> Any:
    """
    Register raw counts and train an scVI model on them.

    Parameters
    ----------
    adata
        Cells x genes with raw counts in X or in ``layer``.
    layer
        Layer holding the counts; None for X.
    batch_key
        obs column of the batch; None for a single batch.
    n_latent, n_hidden, n_layers, gene_likelihood
        scVI architecture; the defaults are scVI's own except the likelihood, which is
        NB here as in Sanity's Poisson-lognormal counting model (no zero inflation).
    max_epochs
        None lets scVI pick from the cell count (400 for a few thousand cells).
    early_stopping
        Stop on the validation ELBO.
    seed
        scvi-tools seed for initialisation and the train/validation split.

    Returns
    -------
    The trained ``scvi.model.SCVI``.
    """
    import scvi

    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = scvi.model.SCVI(
        adata,
        n_latent=n_latent,
        n_hidden=n_hidden,
        n_layers=n_layers,
        gene_likelihood=gene_likelihood,
    )
    model.train(max_epochs=max_epochs, early_stopping=early_stopping)
    return model


def posterior_log_expression(
    model: Any,
    *,
    transform_batch: str | list[str] | None = None,
    n_samples: int = 200,
    cells_per_chunk: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Posterior mean and standard deviation of log rho for every cell and gene.

    Draws ``n_samples`` values of rho per cell from the approximate posterior and
    summarises their natural log. With ``transform_batch`` every cell is decoded as that
    batch, or as each of a list of batches with the results averaged. Cells are processed in chunks, so memory holds
    ``n_samples x cells_per_chunk x genes`` float32 values at a time.

    Returns
    -------
    means, stds
        float64, genes x cells (Sanity's orientation), cells in ``model.adata`` order.
    """
    if n_samples < 2:
        raise ValueError("a standard deviation needs n_samples >= 2")
    n_cells, n_genes = model.adata.n_obs, model.adata.n_vars
    means = np.empty((n_genes, n_cells), dtype=np.float64)
    stds = np.empty((n_genes, n_cells), dtype=np.float64)
    for start in range(0, n_cells, cells_per_chunk):
        indices = np.arange(start, min(start + cells_per_chunk, n_cells))
        draws = model.get_normalized_expression(
            indices=indices.tolist(),
            library_size=1,
            transform_batch=transform_batch,
            n_samples=n_samples,
            return_mean=False,
            return_numpy=True,
        )
        # draws: n_samples x cells x genes
        log_draws = np.log(np.asarray(draws, dtype=np.float64))
        means[:, indices] = log_draws.mean(axis=0).T
        stds[:, indices] = log_draws.std(axis=0, ddof=1).T
    return means, stds


def decoded_counts(
    model: Any,
    *,
    transform_batch: str | list[str] | None = None,
    n_samples: int = 25,
    cells_per_chunk: int = 1000,
) -> np.ndarray:
    """
    Decoded expression on the count scale, cells x genes float64.

    The mean over ``n_samples`` posterior draws of L * rho, with L the cell's observed
    library size (``library_size="latent"``; scVI uses the observed size by default).
    For every gene likelihood this is the decoder's mean count, the input
    scripts/run_sanity.py fits with ``--allow-non-integer``. With ``transform_batch``
    every cell is decoded as that batch (scVI's counterfactual batch correction); a list
    of batches averages the decoded expression over them.
    """
    n_cells = model.adata.n_obs
    out = np.empty((n_cells, model.adata.n_vars), dtype=np.float64)
    for start in range(0, n_cells, cells_per_chunk):
        indices = np.arange(start, min(start + cells_per_chunk, n_cells))
        out[indices] = model.get_normalized_expression(
            indices=indices.tolist(),
            library_size="latent",
            transform_batch=transform_batch,
            n_samples=n_samples,
            return_mean=True,
            return_numpy=True,
        )
    return out


def add_counting_noise(
    means: np.ndarray,
    stds: np.ndarray,
    library_sizes: np.ndarray,
    *,
    floor_at_gene_mean: bool = True,
) -> np.ndarray:
    """
    Standard deviations with the Poisson counting noise of each cell added.

    scVI's posterior sd of log rho covers the latent-state uncertainty only. A count
    n ~ Poisson(lambda) with lambda = L * exp(x) has a likelihood for x whose
    curvature at its peak is lambda, so on the log scale it adds a variance of about
    1/lambda. This is the per-cell variance Bonsai gets from Sanity once it divides
    Sanity's prior out (on the 48h data it equals 1/lambda for cells with counts,
    median ratio 1.00). The result is sqrt(sd^2 + 1/lambda).

    Parameters
    ----------
    means, stds
        genes x cells posterior mean and sd of log rho.
    library_sizes
        Total count of each cell over the same genes, the L that rho scales.
    floor_at_gene_mean
        Compute lambda from max(mean log rho of the cell, mean over cells of the
        gene), so a cell scVI decodes as almost absent (log rho down to -30) does not
        get a near-infinite variance. Sanity's prior pulls such cells to its gene mean
        in the same way.

    Returns
    -------
    genes x cells standard deviations.
    """
    means = np.asarray(means, dtype=np.float64)
    library_sizes = np.asarray(library_sizes, dtype=np.float64)
    if library_sizes.shape != (means.shape[1],) or (library_sizes <= 0).any():
        raise ValueError("library_sizes must hold one positive total per cell")
    log_rho = means
    if floor_at_gene_mean:
        log_rho = np.maximum(means, means.mean(axis=1, keepdims=True))
    expected_counts = library_sizes[None, :] * np.exp(log_rho)
    return np.sqrt(np.asarray(stds, dtype=np.float64) ** 2 + 1.0 / expected_counts)


def export_for_bonsai(
    means: np.ndarray,
    stds: np.ndarray,
    gene_ids,
    cell_ids,
    out_dir,
    *,
    run_info: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Write posterior means and standard deviations as Bonsai generic-mode input.

    The folder holds ``features.txt`` and ``standard_deviations.txt`` (genes x cells,
    tab separated, no header), ``geneID.txt`` and ``cellID.txt`` (one id per line) and
    ``scvi_run.json`` (parameters and versions). ``scripts/run_bonsai.py`` picks
    generic mode for it because it holds no ``sanity_command.txt``.

    Parameters
    ----------
    means, stds
        genes x cells, as ``posterior_log_expression`` returns them.
    gene_ids, cell_ids
        One id per row and per column.
    out_dir
        Folder to write; created if missing.
    run_info
        Extra entries for ``scvi_run.json``, e.g. the training parameters.
    overwrite
        Replace an export already in ``out_dir``.

    Returns
    -------
    The output folder.
    """
    means = np.asarray(means, dtype=np.float64)
    stds = np.asarray(stds, dtype=np.float64)
    if means.shape != stds.shape or means.ndim != 2:
        raise ValueError("means and stds must be genes x cells arrays of one shape")
    if not (np.isfinite(means).all() and np.isfinite(stds).all()):
        raise ValueError("means or stds contain non-finite values")
    if (stds <= 0).any():
        raise ValueError("stds must be positive; Bonsai divides by them")
    gene_ids = [str(gene_id) for gene_id in gene_ids]
    cell_ids = [str(cell_id) for cell_id in cell_ids]
    for name, ids, expected in (
        ("gene_ids", gene_ids, means.shape[0]),
        ("cell_ids", cell_ids, means.shape[1]),
    ):
        if len(ids) != expected or len(set(ids)) != len(ids):
            raise ValueError(f"{name} must be {expected} unique ids")

    out_dir = Path(out_dir)
    if (out_dir / "sanity_command.txt").exists():
        raise FileExistsError(
            f"{out_dir} holds Sanity output; Bonsai would read it instead"
        )
    known = [_FEATURES_FILE, _STDS_FILE, *_ID_FILES, _RUN_FILE]
    present = [name for name in known if (out_dir / name).exists()]
    if present and not overwrite:
        raise FileExistsError(
            f"{out_dir} already holds an export ({', '.join(present)}); pass overwrite=True"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / _RUN_FILE).unlink(missing_ok=True)

    # 7 significant digits keep float32 precision; sds can be far below 1e-3
    np.savetxt(out_dir / _FEATURES_FILE, means, fmt="%.7g", delimiter="\t")
    np.savetxt(out_dir / _STDS_FILE, stds, fmt="%.7g", delimiter="\t")
    (out_dir / "geneID.txt").write_text("".join(f"{gene_id}\n" for gene_id in gene_ids))
    (out_dir / "cellID.txt").write_text("".join(f"{cell_id}\n" for cell_id in cell_ids))
    info = {
        "written": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "quantity": "natural log of scVI rho (library size 1): posterior mean and sd",
        "n_genes": means.shape[0],
        "n_cells": means.shape[1],
        "scvi-tools": version("scvi-tools"),
        "torch": version("torch"),
        **(run_info or {}),
    }
    (out_dir / _RUN_FILE).write_text(json.dumps(info, indent=2) + "\n")
    return out_dir
