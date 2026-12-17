import time
import logging
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_sparse import SparseTensor
from tqdm import tqdm

from .model import Model, Encoder
from .sampler import NeighborSampler
from .utils import setup_seed, load_data, get_positivePairs, clustering_st



def _setup(args, device=None):
    seed = args.seed if args.seed is not None else random.randint(0, 2**12 - 1)
    setup_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logging.info(f"Seed: {seed}; device: {device}")
    return seed, device


def run(args):
    """Legacy H5AD-based entry point; return AnnData as before."""
    load_start = time.time()
    seed, device = _setup(args)
    # Load data and graph structure
    x, edge_index, y, adata, n_classes, expr = load_data(
        data_path=args.data_path,
        dataset=args.dataset,
        phenoLabels=getattr(args, "phenoLabels", None),
        nicheLabels=getattr(args, "nicheLabels", None),
        embedding_type=args.embedding_type,
        radius=args.radius,
        k_neighborhood=args.k_neighborhood,
        hvg=args.hvg,
        n_hvg=args.n_hvg,
        multi_slice=getattr(args, "multi_slice", False),
        connectivity_key=getattr(args, "connectivity_key", "spatial"),
        embedding_key=getattr(args, "embedding_key", None),
    )


    # Keep the original similarity modality even if the encoder is overridden.
    similarity_features = expr if args.embedding_type == "pheno_expr" else x
    encoder_embedding_key = getattr(args, "encoder_embedding_key", None)
    if encoder_embedding_key is not None:
        x = _load_encoder_embedding(adata, encoder_embedding_key, x.shape[0])
        logging.info(f"Encoder features: adata.obsm[{encoder_embedding_key!r}], shape={tuple(x.shape)}")


    load_end = time.time()
    logging.info(
        f"loading_time: {load_end-load_start:.2f}s"
    )


    result = _train_core(args, x, edge_index, similarity_features, seed, device, 8)
    z_all = torch.from_numpy(result["embeddings"])
    adata.obsm["CellNiche"] = result["embeddings"]

    # Clustering and metrics
    if args.metrics:
        if n_classes <= 1:
            logging.warning(
                "metrics=True but no valid nicheLabels were provided. "
                "Skip clustering metric calculation."
            )
        else:
            adata, metrics = clustering_st(adata, n_classes, z_all, y, refine=args.refine)
            logging.info(f"Clustering metrics: {metrics}")

    # Save results
    if args.save:
        os.makedirs(args.save_path, exist_ok=True)
        output_file = f"{args.save_path}/{args.dataset}_emb_{args.embedding_type}.h5ad"
        adata.write_h5ad(output_file)
        logging.info(f"Saved embeddings to {output_file}")

    return adata

def run_prepared(args, *, encoder_features, edge_index, similarity_features=None,
                 device=None, num_workers=8):
    """Train from aligned arrays, without loading or returning AnnData.

    The caller supplies the final graph and independent numerical features.
    Returns CPU embeddings, per-step losses and training metadata.
    """
    seed, device = _setup(args, device)
    return _train_core(args, encoder_features, edge_index, similarity_features,
                       seed, device, num_workers)


def _train_core(args, x, edge_index, similarity_features, seed, device, num_workers):
    same_features = similarity_features is x
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    if x.ndim != 2 or x.shape[1] == 0 or not torch.isfinite(x).all():
        raise ValueError("Encoder features must be a finite nonempty 2D matrix")
    n = x.shape[0]
    if args.strategy == "freq":
        similarity_features = None
    else:
        if similarity_features is None:
            raise ValueError("Molecular similarity features are required")
        similarity_features = x if same_features else torch.as_tensor(
            similarity_features, dtype=torch.float32, device=device)
        if (similarity_features.ndim != 2 or similarity_features.shape[0] != n
                or similarity_features.shape[1] == 0 or not torch.isfinite(similarity_features).all()):
            raise ValueError("Invalid molecular similarity features")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    edge_index = torch.as_tensor(edge_index, device="cpu")
    if (edge_index.ndim != 2 or edge_index.shape[0] != 2
            or edge_index.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected integer edge_index with shape (2, E)")
    edge_index = edge_index.long()
    if (n < 2 or edge_index.numel() == 0 or edge_index.min() < 0
            or edge_index.max() >= n):
        raise ValueError("Empty or out-of-bounds spatial graph")
    if (torch.bincount(edge_index[0], minlength=n) == 0).any():
        raise ValueError("CellNiche random walks require every cell to have an outgoing edge")
    if not isinstance(args.size, (tuple, list)) or len(args.size) < 2 or len(args.size) != len(args.hidden_channels):
        raise ValueError("CellNiche requires matching sampler sizes and hidden layers (at least two)")
    if args.batch_size > n:
        raise ValueError("Training loader is empty; reduce batch_size")
    use_epochs = args.epochs is not None and args.epochs > 0
    use_steps = args.max_steps is not None and args.max_steps > 0
    if use_epochs == use_steps:
        raise ValueError("Specify exactly one positive training limit: epochs or max_steps")
    # Build sparse adjacency tensor
    adj = SparseTensor(
        row=edge_index[0],
        col=edge_index[1],
        value=torch.ones(edge_index.shape[1]),
        sparse_sizes=(x.shape[0], x.shape[0]),
    )

    # Create NeighborSampler loaders
    train_loader = NeighborSampler(
        edge_index,
        adj,
        is_train=True,
        node_idx=None,
        wt=args.wt,
        wl=args.wl,
        p=args.p,
        q=args.q,
        sizes=args.size,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        num_nodes=n,
    )
    test_loader = NeighborSampler(
        edge_index,
        adj,
        is_train=False,
        node_idx=None,
        sizes=args.size,
        batch_size=args.batch_size*4,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        num_nodes=n,
    )

    # Initialize encoder and model
    encoder = Encoder(
        in_channels=x.shape[1],
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
        negative_slope=args.negative_slope,
    ).to(device)
    model = Model(
        encoder=encoder,
        decoder_hidden=args.decoder,
        project_hidden=args.projection,
        tau=getattr(args, "tau", 0.5),
        use_weight=args.use_weight,
        pos_weight_strategy=args.pos_weight_strategy,
        neg_weight_strategy=args.neg_weight_strategy,
    ).to(device)
    # logging.info(f"Model architecture:\n{model}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )


    # The same optimization and sampled inference used by the legacy entry point.
    train_start = time.time()
    history = []
    step = 0
    epoch = 0
    if len(train_loader) == 0:
        raise ValueError("Training loader is empty; reduce batch_size or check input data.")
    while (epoch < args.epochs if use_epochs else step < args.max_steps):
        epoch += 1
        model.train()
        for (bs, n_id, adjs), adj_batch, *rest, batch in train_loader:
            adjs = [adj.to(device) for adj in adjs]
            adj_batch = adj_batch.to(device)
            features = None
            if args.strategy != "freq":
                features = _select_batch_features(similarity_features, n_id, bs, adj_batch, batch)
            pos_mask = get_positivePairs(adj_batch, features, strategy=args.strategy)
            if pos_mask.nnz() == 0:
                raise ValueError(f"No positive pairs at step {step + 1}; inspect graph and strategy")
            optimizer.zero_grad()
            z, proj_z, rec_expr, target_expr = model(x[n_id], adjs=adjs)
            z = F.normalize(z, p=2, dim=1)
            proj_z = F.normalize(proj_z, p=2, dim=1)
            contrast_loss, recon_loss = model.compute_loss(z, pos_mask, proj_z, rec_expr, target=target_expr)
            loss = 0.8 * contrast_loss + 0.2 * recon_loss if args.decoder else contrast_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite CellNiche loss at step {step + 1}")
            loss.backward()
            optimizer.step()
            step += 1
            row = dict(step=step, epoch=epoch, loss=float(loss.detach().cpu()),
                       contrast_loss=float(contrast_loss.detach().cpu()),
                       recon_loss=float(recon_loss.detach().cpu()), n_positive_pairs=int(pos_mask.nnz()))
            history.append(row)
            if args.verbose:
                logging.info(f"Epoch {epoch} Step {step:04d} contrast_loss={row['contrast_loss']:.4f}, recon_loss={row['recon_loss']:.4f}")
            if use_steps and step >= args.max_steps:
                break
    training_seconds = time.time() - train_start
    logging.info(f"Training completed in {training_seconds:.2f}s ({step} optimizer steps)")
    inference_start = time.time()
    model.eval()
    z_all = torch.zeros((n, args.hidden_channels[-1]), device="cpu")
    seen = torch.zeros(n, dtype=torch.bool)
    with torch.no_grad():
        for (bs, n_id, adjs), _, batch in tqdm(test_loader, desc="Inference", disable=not args.verbose):
            if batch.numel() != bs or not torch.equal(n_id[:bs], batch):
                raise ValueError("Inference target IDs do not match sampler prefix")
            adjs = [adj.to(device) for adj in adjs]
            z, _, _, _ = model(x[n_id], adjs=adjs)
            z_all[batch] = z.detach().cpu().float()
            seen[batch] = True
    if not seen.all():
        raise RuntimeError("CellNiche inference did not cover every cell")
    z_all = F.normalize(z_all, p=2, dim=1)
    if not torch.isfinite(z_all).all():
        raise FloatingPointError("Nonfinite CellNiche embeddings")
    return dict(embeddings=z_all.numpy(), history=history,
                metadata=dict(seed=seed, device=str(device), num_workers=num_workers,
                              optimizer_steps=step, epochs_started=epoch,
                              training_seconds=training_seconds,
                              inference_seconds=time.time() - inference_start,
                              effective_temperature=float(F.softplus(model.loss_fn.temperature).detach().cpu())))


def _select_batch_features(features, n_id, bs, adj_batch, batch):
    """Align molecular features with the target cells of the positive-pair mask."""

    if tuple(adj_batch.sparse_sizes()) != (bs, bs):
        raise ValueError(
            "Positive-pair adjacency does not match target batch size"
        )

    if batch.numel() != bs or not torch.equal(n_id[:bs], batch):
        raise ValueError(
            "Sampler target IDs do not match the prefix of n_id"
        )
    return features[batch.to(features.device)]

def _load_encoder_embedding(adata, key, expected_rows):
    """Read a dense, cell-aligned encoder feature matrix from AnnData.obsm."""
    if key not in adata.obsm:
        raise ValueError(f"Encoder embedding {key!r} not found in adata.obsm")

    values = np.asarray(adata.obsm[key], dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != expected_rows or values.shape[1] == 0:
        raise ValueError(f"Encoder embedding {key!r} must have shape (n_cells, n_features)")
    if not np.isfinite(values).all():
        raise ValueError(f"Encoder embedding {key!r} contains nonfinite values")
    return torch.as_tensor(values, dtype=torch.float32)
