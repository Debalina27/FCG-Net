"""DGraphFin: users, emergency-contact network, labels and the official split."""
import numpy as np
import pandas as pd

from . import network as N
from .config import data_file


def load_dgraph():
    """Returns (X, y, A, split, edge_type_counts).

    y: 1 = fraud, 0 = normal, -1 = background user (in the network, not scored).
    split: 'train' / 'validation' / 'test' for labelled users, '' for the rest.
    """
    z = np.load(data_file("dgraphfin.npz"))
    x = z["x"].astype(np.float32)
    x[x == -1] = np.nan                      # -1 marks a missing value in DGraphFin
    X = pd.DataFrame(x, columns=[f"x{k}" for k in range(x.shape[1])])
    raw = z["y"]
    y = np.where(raw == 1, 1, np.where(raw == 0, 0, -1))
    n = len(y)
    split = np.full(n, "", dtype=object)
    split[z["train_mask"]] = "train"
    split[z["valid_mask"]] = "validation"
    split[z["test_mask"]] = "test"
    ei, et = z["edge_index"], z["edge_type"]
    A = N.graph_from_edges(ei[:, 0], ei[:, 1], n)
    # number of contacts of each kind (in or out)
    counts = np.zeros((n, int(et.max()) + 1), dtype=np.float32)
    np.add.at(counts, (ei[:, 0], et), 1)
    np.add.at(counts, (ei[:, 1], et), 1)
    E = pd.DataFrame(counts, columns=[f"contacts_type{k}" for k in range(counts.shape[1])])
    E["out_contacts"] = np.bincount(ei[:, 0], minlength=n)
    E["in_contacts"] = np.bincount(ei[:, 1], minlength=n)
    E["background_neighbours"] = N.binary(A) @ (y == -1).astype(float)
    return X, y, A, split, E
