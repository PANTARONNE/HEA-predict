from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.loader import DataLoader

from hamModel.hea.models.backbone import HEAEnergyModel
from hamModel.hea.utils.config import load_config
from coordModel.coordhea.data.dataset import CoordSlabDataset
from coordModel.coordhea.data.normalize import CoordStandardizer
from coordModel.coordhea.data.slab_reader import discover_slabs
from coordModel.coordhea.models.backbone import CoordEnergyModel


ROOT = Path(__file__).resolve().parents[2] / "datasets" / "HamN_p1"
CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "train_cv.yaml")
HAM_CFG = load_config(Path(__file__).resolve().parents[2] / "hamModel" / "configs" / "finetune.yaml")
HAM_GRAPH_CFG = load_config(
    Path(__file__).resolve().parents[1] / "configs" / "train_cv_ham_graph.yaml"
)


def _small_dataset(count=2):
    dataset = CoordSlabDataset(discover_slabs(ROOT, True)[:count], CFG)
    standardizer = CoordStandardizer.fit(dataset.graphs, CFG["normalize"])
    dataset.set_standardizer(standardizer)
    return dataset, standardizer


def test_parameter_count_matches_hamiltonian_model():
    coordinate = CoordEnergyModel(CFG)
    hamiltonian = HEAEnergyModel(HAM_CFG)
    coordinate_count = sum(parameter.numel() for parameter in coordinate.parameters())
    hamiltonian_count = sum(parameter.numel() for parameter in hamiltonian.parameters())
    assert coordinate_count == hamiltonian_count


def test_shared_graph_comparison_config_matches_hamiltonian_training_protocol():
    assert HAM_CFG["graph"]["tau_H_quantile"] == 0.0
    assert HAM_GRAPH_CFG["graph"]["tau_H_quantile"] == 0.0
    assert HAM_GRAPH_CFG["optim"]["epochs"] == HAM_CFG["optim"]["epochs"]
    assert HAM_GRAPH_CFG["supervised"]["backbone_lr"] == HAM_CFG["finetune"]["backbone_lr"]
    assert HAM_GRAPH_CFG["supervised"]["head_lr"] == HAM_CFG["finetune"]["head_lr"]


def test_batch_anchor_indices_and_forward():
    dataset, _ = _small_dataset(3)
    batch = next(iter(DataLoader(dataset, batch_size=3, shuffle=False)))
    assert batch.site_anchor_index.max() < batch.x.size(0)
    assert int(batch.num_sites.sum()) == batch.site_anchor_index.size(0)
    output = CoordEnergyModel(CFG)(batch)
    assert output.shape == batch.y.shape
    assert torch.isfinite(output).all()


def test_tiny_subset_can_overfit():
    dataset, standardizer = _small_dataset(2)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    torch.manual_seed(0)
    model = CoordEnergyModel(CFG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(400):
        for batch in loader:
            optimizer.zero_grad()
            prediction = model(batch)
            loss = torch.nn.functional.mse_loss(prediction, batch.y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        prediction_eV = standardizer.inverse_energy(model(batch).numpy())
    target_eV = batch.y_raw.numpy()
    mae = np.abs(prediction_eV - target_eV).mean()
    assert mae < 0.4 * target_eV.std(), f"overfit MAE {mae:.4f} eV"
