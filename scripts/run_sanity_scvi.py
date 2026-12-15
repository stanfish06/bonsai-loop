"""Train SCVI or LinearSCVI from per-sample Sanity posteriors and decode to one batch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import traceback

import anndata as ad
import numpy as np
import pandas as pd
import scvi
import torch
from lightning.pytorch import Callback
from scvi.data.fields import NumericalObsField
from scvi.module import LDVAE, VAE
from torch import nn

# Training settings match the g48 run, apart from the input and likelihood adapters.
LATENT, HIDDEN, LAYERS = 15, 128, 2
BATCH_SIZE, DRAW_CHUNK, CELL_CHUNK = 128, 20, 128
SEED, LR = 0, 1e-3
CHECKPOINT_INTERVAL = 25
HEARTBEAT_SECONDS = 30


class SignedDecoder(nn.Module):
    """Apply the scVI regression layers on LTQ scale without softmax or depth scaling."""

    def __init__(self, decoder):
        super().__init__()
        if hasattr(decoder, "factor_regressor"):
            self.regression = decoder.factor_regressor
            self.head = nn.Identity()
        else:
            self.regression = decoder.px_decoder
            self.head = decoder.px_scale_decoder[0]

    def forward(self, dispersion, z, library, *categories):
        loc = self.head(self.regression(z, *categories))
        return loc, None, loc, torch.zeros_like(loc)


class SanityInput:
    """Retain the original observed depth for NB and bypass count transforms for LTQs."""

    def _get_inference_input(self, tensors, **kwargs):
        return {
            "x": tensors["X"],
            "batch_index": tensors["batch"],
            "depth": tensors["depth"],
        }

    def _regular_inference(self, x, batch_index, depth, n_samples=1):
        # Use the stock encoders with no extra covariates or latent library.
        qz, z = self.z_encoder(
            torch.log1p(x) if self.gene_likelihood == "nb" else x, batch_index
        )
        library = depth.log()
        if n_samples > 1:
            z = self.z_encoder.z_transformation(qz.sample((n_samples,)))
            library = library.unsqueeze(0).expand(n_samples, -1, -1)
        return {"z": z, "qz": qz, "ql": None, "library": library}


class SanityVAE(SanityInput, VAE):
    pass


class SanityLDVAE(SanityInput, LDVAE):
    pass


class SanitySCVI(scvi.model.SCVI):
    _module_cls = SanityVAE


class SanityLinearSCVI(scvi.model.LinearSCVI):
    _module_cls = SanityLDVAE


def make_model(data, architecture, likelihood):
    ltq = data["ltq"]
    depth = data["depth"].astype(np.float32)
    # One common offset per gene keeps batch differences intact and is added back on decode.
    offset = ltq.mean(axis=0, dtype=np.float64).astype(np.float32)
    x = depth[:, None] * np.exp(ltq) if likelihood == "nb" else ltq - offset
    if (
        not np.isfinite(x).all()
        or not (depth > 0).all()
        or (likelihood == "nb" and x.min() <= 0)
    ):
        raise ValueError("Invalid model input")
    obs = pd.DataFrame({"batch": data["batch"], "depth": depth}, index=data["cells"])
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=data["genes"]))
    linear = architecture == "linear"
    cls = SanityLinearSCVI if linear else SanitySCVI
    cls.setup_anndata(adata, batch_key="batch")
    extra = {} if linear else {"deeply_inject_covariates": True}
    model = cls(
        adata,
        n_latent=LATENT,
        n_hidden=HIDDEN,
        n_layers=LAYERS,
        gene_likelihood=likelihood,
        use_observed_lib_size=True,
        log_variational=likelihood == "nb",
        **extra,
    )
    model.adata_manager.register_new_fields([NumericalObsField("depth", "depth")])
    if likelihood == "normal":
        model.module.decoder = SignedDecoder(model.module.decoder)
    return model, offset


def atomic_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Progress(Callback):
    def __init__(self, folder, epochs):
        self.folder = folder
        self.epochs = epochs
        self.status = {
            "phase": "setup",
            "epoch": 0,
            "pid": os.getpid(),
            "epochs": epochs,
        }
        self.started = time.monotonic()
        self.stop = threading.Event()

    def heartbeat(self):
        while not self.stop.is_set():
            self.write_status()
            self.stop.wait(HEARTBEAT_SECONDS)

    def write_status(self):
        atomic_json(
            self.folder / "status.json",
            dict(
                self.status,
                updated=time.time(),
                elapsed_s=round(time.monotonic() - self.started, 2),
            ),
        )

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        metrics = {
            k: float(v) for k, v in trainer.callback_metrics.items() if v.numel() == 1
        }
        if not all(np.isfinite(v) for v in metrics.values()):
            raise ValueError(f"Nonfinite metric at epoch {epoch}: {metrics}")
        self.status.update(epoch=epoch)
        with (self.folder / "epochs.jsonl").open("a") as f:
            print(json.dumps(dict(epoch=epoch, time=time.time(), **metrics)), file=f)
        if epoch == 1 or epoch % 10 == 0 or epoch == self.epochs:
            print(
                f"epoch {epoch}/{self.epochs} ELBO={metrics.get('elbo_train')} elapsed={time.monotonic() - self.started:.1f}s",
                flush=True,
            )
        if epoch % CHECKPOINT_INTERVAL == 0 or epoch == self.epochs:
            checkpoint = self.folder / "checkpoint.partial"
            trainer.save_checkpoint(checkpoint)
            checkpoint.replace(self.folder / "last.ckpt")


@torch.inference_mode()
def decode(model, target, offset, draws, progress):
    cells, genes = model.adata.shape
    output = np.empty((cells, genes), dtype=np.float32)
    for start in range(0, cells, CELL_CHUNK):
        idx = list(range(start, min(cells, start + CELL_CHUNK)))
        total = np.zeros((len(idx), genes), dtype=np.float64)
        for s in range(0, draws, DRAW_CHUNK):
            n = min(draws - s, DRAW_CHUNK)
            # library_size=1 yields rho for NB and the signed location for Gaussian.
            values = model.get_normalized_expression(
                indices=idx,
                transform_batch=target,
                library_size=1,
                n_samples=n,
                return_mean=True,
                return_numpy=True,
            )
            total += np.asarray(values, dtype=np.float64) * n
        mean = total / draws
        if not np.isfinite(mean).all():
            raise ValueError("Nonfinite decoded output")
        if model.module.gene_likelihood == "nb":
            if np.any(mean <= 0):
                raise ValueError("Nonpositive decoded rate")
            result = np.log(mean)
        else:
            result = mean + offset
        output[idx] = result
        progress.status.update(decoded=start + len(idx))
    return output


def run(args, progress):
    torch.set_num_threads(args.threads)
    scvi.settings.seed = SEED
    with np.load(args.input, allow_pickle=False) as bundle:
        if str(bundle["source"]) != "per-batch Sanity mu + delta":
            raise ValueError("Expected per-batch Sanity posterior")
        data = {key: bundle[key] for key in ("ltq", "batch", "cells", "genes", "depth")}
    if args.target not in data["batch"] or len(np.unique(data["batch"])) < 2:
        raise ValueError("Need a known target and multiple batches")
    if args.smoke:
        ids = np.concatenate(
            [np.flatnonzero(data["batch"] == b)[:256] for b in np.unique(data["batch"])]
        )
        for key in ("ltq", "batch", "cells", "depth"):
            data[key] = data[key][ids]
    config = dict(
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        source="Sanity mu + delta",
        shape=list(data["ltq"].shape),
        target=args.target,
        architecture=args.arch,
        likelihood=args.likelihood,
        seed=SEED,
        lr=LR,
        latent=LATENT,
        hidden=HIDDEN,
        layers=LAYERS,
        epochs=args.epochs,
        draws=args.draws,
        batch_size=BATCH_SIZE,
        scvi=scvi.__version__,
        torch=str(torch.__version__),
        scale="N_c * exp(mu + delta)"
        if args.likelihood == "nb"
        else "gene-centered mu + delta",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    out = args.out
    if args.resume:
        if json.loads((out / "run.json").read_text()) != config:
            raise ValueError("Resume configuration differs")
    else:
        atomic_json(out / "run.json", config)
    print(json.dumps(config), flush=True)
    model, offset = make_model(data, args.arch, args.likelihood)
    progress.status.update(phase="training")
    weights = out / "weights.pt"
    if args.resume and not weights.exists():
        # Save only the epoch records covered by the checkpoint in the active history.
        state = torch.load(out / "last.ckpt", map_location="cpu", weights_only=False)
        completed = state["epoch"] + 1
        progress.status.update(epoch=completed)
        history = out / "epochs.jsonl"
        archived = out / f"epochs-before-resume-{time.time_ns()}.jsonl"
        records = history.read_bytes().splitlines(keepends=True)
        archived.write_bytes(b"".join(records))
        restored = out / "epochs.partial"
        restored.write_bytes(b"".join(records[:completed]))
        restored.replace(history)
        if completed == args.epochs:
            params = {
                k.removeprefix("module."): v
                for k, v in state["state_dict"].items()
                if k.startswith("module.")
            }
            model.module.load_state_dict(params)
            torch.save(model.module.state_dict(), out / "weights.partial")
            (out / "weights.partial").replace(weights)
    if args.resume and weights.exists():
        model.module.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        model.is_trained_ = True
    else:
        model.train(
            max_epochs=args.epochs,
            early_stopping=False,
            accelerator="cpu",
            devices=1,
            batch_size=BATCH_SIZE,
            plan_kwargs={"lr": LR},
            check_val_every_n_epoch=1,
            callbacks=[progress],
            enable_progress_bar=False,
            default_root_dir=str(out),
            ckpt_path=str(out / "last.ckpt") if args.resume else None,
        )
        if progress.status["epoch"] != args.epochs:
            raise RuntimeError("Training stopped early")
        torch.save(model.module.state_dict(), out / "weights.partial")
        (out / "weights.partial").replace(weights)
    model.module.eval()
    progress.status.update(phase="decoding", epoch=args.epochs)
    torch.manual_seed(SEED)
    corrected = decode(model, args.target, offset, args.draws, progress)
    if not np.isfinite(corrected).all() or np.any(corrected.std(axis=0) == 0):
        raise ValueError("Nonfinite or constant gene in decoded LTQ")
    with (out / "decoded.partial").open("wb") as f:
        np.savez(
            f,
            ltq=corrected,
            genes=data["genes"],
            cells=data["cells"],
            batch=data["batch"],
            target=args.target,
            offset=offset,
        )
    (out / "decoded.partial").replace(out / "decoded.npz")
    progress.status.update(phase="done")
    print("Decoded", corrected.shape, "as", args.target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arch", choices=["scvi", "linear"])
    parser.add_argument("likelihood", choices=["nb", "normal"])
    parser.add_argument("--target", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.draws = 2, 4
    if args.resume and (
        not (args.out / "last.ckpt").exists() or (args.out / "decoded.npz").exists()
    ):
        parser.error("Resume requires an incomplete fit with a valid checkpoint")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    progress = Progress(args.out, args.epochs)
    worker = threading.Thread(target=progress.heartbeat, daemon=True)
    worker.start()
    try:
        run(args, progress)
    except BaseException:
        progress.status.update(phase="failed", error=traceback.format_exc()[-1800:])
        raise
    finally:
        progress.stop.set()
        worker.join()
        progress.write_status()
