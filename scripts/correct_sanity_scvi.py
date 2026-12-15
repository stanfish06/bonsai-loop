"""Apply the uncertainty-weighted, paired scVI shift to Sanity log expression.

Fresh run from the project root with the scvi dependency group installed:

    run=data/pipeline/g48
    out=data/g48_sanity
    uv run --no-sync python scripts/prepare_sanity_scvi.py "$run" "$out/posterior.npz"
    uv run --no-sync python scripts/run_sanity_scvi.py "$out/posterior.npz" "$out/scvi_normal" scvi normal --target 48h-2
    uv run --no-sync python scripts/correct_sanity_scvi.py "$run" "$out/posterior.npz" "$out/scvi_normal" "$out/weighted.npz"

With an existing fit, set out to its parent and run just the last command
with a new output filename. Outputs are cell by gene
except mu (gene) and v_by_source (source_names by gene). d_delta is unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import run_sanity_scvi as train
from prepare_sanity_scvi import sanity_batches

GAP = 1e-4


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def paired_shift(data, fit, config):
    """Replay the same draws under the native label and check the target controls."""
    target = config["target"]
    with np.load(fit / "decoded.npz") as f:
        for key in ("genes", "cells", "batch"):
            np.testing.assert_array_equal(f[key], data[key])
        if f["target"] != target:
            raise ValueError("Decode and fit targets differ")
        decoded = f["ltq"].astype(np.float64)

    train.scvi.settings.seed = config["seed"]
    model, offset = train.make_model(data, config["architecture"], config["likelihood"])
    model.module.load_state_dict(
        torch.load(fit / "weights.pt", map_location="cpu", weights_only=True)
    )
    model.module.eval()
    model.is_trained_ = True
    progress = train.Progress(fit, config["epochs"])
    torch.manual_seed(config["seed"])
    native = train.decode(model, None, offset, config["draws"], progress)
    shift = decoded - native
    control = data["batch"] == target
    if not control.any() or control.all() or not np.isfinite(shift).all():
        raise ValueError("Invalid target, source, or paired shift")
    np.testing.assert_allclose(shift[control], 0, atol=1e-4)
    print("Target replay max error", np.abs(shift[control]).max(), flush=True)
    return shift


def weighted_parameters(run, data, shift, target):
    batch = data["batch"]
    sources, code = np.unique(batch, return_inverse=True)
    x = data["ltq"].astype(np.float64)
    d_delta = np.empty_like(x)
    mu = np.empty((len(sources), x.shape[1]), dtype=np.float64)
    v = np.empty_like(mu)
    batches = sanity_batches(run, batch, data["cells"], data["genes"])
    for k, (folder, ci, gi, mean, original) in enumerate(batches):
        np.testing.assert_array_equal(original.astype(np.float32), data["ltq"][ci])
        mu[k] = mean
        variance = np.loadtxt(folder / "variance.txt", ndmin=1)[gi]
        uncertainty = np.loadtxt(folder / "d_delta.txt", ndmin=2)[gi].T
        if variance.shape != mean.shape or uncertainty.shape != original.shape:
            raise ValueError(f"{folder}: Sanity uncertainty dimensions differ")
        v[k] = variance
        d_delta[ci] = uncertainty
    if not np.all(v > 0) or (mu == 0).any() or not np.isfinite(d_delta).all():
        raise ValueError("Invalid Sanity variance, mean or uncertainty")

    # Preserve the mean shift per gene in each source. Only the cell-specific
    # deviation from that shift is attenuated by the Sanity information fraction.
    for k, source in enumerate(sources):
        if source == target:
            continue
        rows = code == k
        s = shift[rows]
        average = s.mean(0)
        w = (1 - d_delta[rows] ** 2 / v[k]).clip(0, 1)
        adjusted = w * (s - average)
        x[rows] += average + (adjusted - adjusted.mean(0))

    pooled = x.mean(0)
    # Provisional assumption: preserve each source's v / mu ratio on the LTQ scale.
    variance = v * pooled / mu
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Invalid rescaled variance")
    eligible = (variance[code] - d_delta**2).min(0) >= GAP
    return dict(
        cells=data["cells"],
        genes=data["genes"],
        batch=batch,
        target=target,
        delta=x - pooled,
        mu=pooled,
        d_delta=d_delta,
        v_by_source=variance,
        source_names=sources,
        eligible=eligible,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "run", type=Path, help="Pipeline run containing merge_sanity/sanity"
    )
    parser.add_argument("posterior", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    config = json.loads((args.fit / "run.json").read_text())
    if (
        digest(args.posterior) != config["input_sha256"]
        or digest(Path(train.__file__)) != config["script_sha256"]
    ):
        raise ValueError("Posterior or training script differs from the fit")
    with np.load(args.posterior) as f:
        data = dict(f)
    if list(data["ltq"].shape) != config["shape"]:
        raise ValueError("Expected a full fit on this posterior")
    torch.set_num_threads(args.threads)
    print("Replaying native labels", config["draws"], "draws", flush=True)
    shift = paired_shift(data, args.fit, config)
    result = weighted_parameters(args.run, data, shift, config["target"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez(handle, **result)
    print(args.output, result["delta"].shape, result["eligible"].sum(), "ML genes")


if __name__ == "__main__":
    main()
