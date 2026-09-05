import torch

from finguard.explain import feature_saliency, neighbour_risk
from finguard.features import combined_features
from finguard.model import GraphSAGE, focal_loss


def _toy_graph(n=40, f=12):
    torch.manual_seed(0)
    x = torch.randn(n, f)
    src = torch.arange(n)
    dst = (src + 1) % n
    edge_index = torch.stack([src, dst])
    return x, edge_index


def test_forward_and_proba():
    x, edge_index = _toy_graph()
    model = GraphSAGE(x.shape[1], hidden_dim=16)
    logits = model(x, edge_index)
    assert logits.shape == (x.shape[0],)
    p = model.predict_proba(x, edge_index)
    assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0


def test_focal_loss_is_scalar_and_positive():
    x, edge_index = _toy_graph()
    model = GraphSAGE(x.shape[1], hidden_dim=16)
    y = (torch.rand(x.shape[0]) < 0.2).float()
    loss = focal_loss(model(x, edge_index), y)
    assert loss.ndim == 0 and loss.item() > 0


def test_combined_features_appends_tag_columns():
    x, edge_index = _toy_graph(f=10)
    out, tags = combined_features(x, edge_index)
    assert out.shape[1] == 10 + len(tags)


def test_explanations_run():
    x, edge_index = _toy_graph()
    model = GraphSAGE(x.shape[1], hidden_dim=16)
    sal = feature_saliency(model, x, edge_index, node=3, k=4)
    assert len(sal) == 4
    nb = neighbour_risk(edge_index.numpy(), torch.rand(x.shape[0]).numpy(), node=3)
    assert all(0.0 <= s <= 1.0 for _, s in nb)
