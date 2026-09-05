import numpy as np

from finguard.features import TAGS, graph_tags, tags_to_matrix


def test_reciprocal_and_cycle_tags():
    # 0 <-> 1 reciprocal pair; 2 -> 3 -> 4 -> 2 triangle
    edges = np.array([[0, 1, 2, 3, 4], [1, 0, 3, 4, 2]])
    tags = graph_tags(edges, num_nodes=5)

    assert tags["reciprocal"][0] and tags["reciprocal"][1]
    assert not tags["reciprocal"][2]
    assert tags["short_cycle"][2] and tags["short_cycle"][3] and tags["short_cycle"][4]


def test_fan_in_tag_fires_on_hub():
    # 20 sources all pay node 0
    src = list(range(1, 21))
    dst = [0] * 20
    tags = graph_tags(np.array([src, dst]), num_nodes=21)
    assert tags["fan_in"][0]
    assert not tags["fan_in"][5]


def test_tags_to_matrix_shape():
    edges = np.array([[0, 1], [1, 0]])
    m = tags_to_matrix(graph_tags(edges, 2))
    assert m.shape == (2, len(TAGS))
    assert m.dtype == np.float32
