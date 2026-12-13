"""Complex network part (CNA): build the network and compute node features.

All graph maths uses scipy sparse matrices, so it also runs on large graphs
(Elliptic++ has about 0.8 million nodes) in a normal laptop or Colab.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp


def graph_from_edges(src, dst, n, weights=None):
    """Undirected graph as a sparse matrix. Self-loops removed, repeated edges merged."""
    src, dst = np.asarray(src), np.asarray(dst)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)[keep]
    A = sp.coo_matrix((np.r_[w, w], (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    A.sum_duplicates()
    return A


def project_shared_entities(node_idx, entity_idx, n_nodes, max_share=50):
    """Connect two nodes when they share an entity (device, card, email+address ...).

    This is the FCG-Net network formation rule. Entities shared by more than
    `max_share` nodes are dropped, the same way the paper drops banks: a
    hub that thousands of people use says nothing about a personal link.
    Edge weight = number of shared entities.
    """
    node_idx, entity_idx = np.asarray(node_idx), np.asarray(entity_idx)
    pairs = pd.DataFrame({"n": node_idx, "e": entity_idx}).drop_duplicates()
    size = pairs.groupby("e").n.transform("size")
    pairs = pairs[(size >= 2) & (size <= max_share)]
    ecode = pd.factorize(pairs.e)[0]
    B = sp.csr_matrix((np.ones(len(pairs)), (pairs.n.values, ecode)),
                      shape=(n_nodes, ecode.max() + 1 if len(ecode) else 0))
    A = (B @ B.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def binary(A):
    B = A.copy().tocsr()
    B.data[:] = 1.0
    return B


def triangles(A, block=4000):
    """Number of triangles through each node, computed in row blocks to save memory."""
    B = binary(A)
    n = B.shape[0]
    tri = np.zeros(n)
    for s in range(0, n, block):
        rows = B[s:s + block]
        tri[s:s + block] = np.asarray((rows @ B).multiply(rows).sum(axis=1)).ravel() / 2
    return tri


def pagerank(A, alpha=0.85, tol=1e-10, max_iter=200):
    """PageRank on the (weighted) undirected graph by power iteration."""
    n = A.shape[0]
    out = np.asarray(A.sum(axis=1)).ravel()
    dangling = out == 0
    inv = np.where(dangling, 0, 1 / np.where(dangling, 1, out))
    P = sp.diags(inv) @ A
    r = np.full(n, 1 / n)
    for _ in range(max_iter):
        r_new = alpha * (P.T @ r + r[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return r / r.sum()


def cna_features(A, fraud_train=None, known_train=None):
    """CNA features for every node.

    degree      number of neighbours
    clustering  share of a node's neighbour pairs that are also linked
    density     density of the node's ego network (node + its neighbours)
    pagerank    importance in the network
    nfr         neighbour fraud ratio: share of neighbours that are known fraud
                cases. Only TRAINING labels are used, so validation and test
                labels never leak in.
    """
    B = binary(A)
    deg = np.asarray(B.sum(axis=1)).ravel()
    tri = triangles(B)
    pairs = deg * (deg - 1) / 2
    clustering = np.where(pairs > 0, tri / np.where(pairs > 0, pairs, 1), 0.0)
    ego_pairs = (deg + 1) * deg / 2
    density = np.where(deg > 0, (tri + deg) / np.where(deg > 0, ego_pairs, 1), 0.0)
    F = pd.DataFrame({"degree": deg, "clustering": clustering, "density": density,
                      "pagerank": pagerank(A)})
    if fraud_train is not None:
        f = np.asarray(fraud_train, float)
        F["nfr"] = np.where(deg > 0, (B @ f) / np.where(deg > 0, deg, 1), 0.0)
        if known_train is not None:
            F["n_known_nbrs"] = B @ np.asarray(known_train, float)
    return F


def describe(A):
    """Short summary of a network."""
    B = binary(A)
    deg = np.asarray(B.sum(axis=1)).ravel()
    return {"nodes": int(B.shape[0]), "edges": int(B.nnz // 2),
            "mean_degree": round(float(deg.mean()), 2),
            "isolated_nodes": int((deg == 0).sum())}
