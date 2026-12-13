"""FCG-Net on real data.

Each part of the model learns from the real dataset that has its data:
  - FCS / ATS (credit score)            -> Home Credit, Lending Club
  - Network features + FRS (fraud risk) -> DGraphFin, IEEE-CIS
  - Trust Completion + GTS (trust)      -> Bitcoin OTC, Bitcoin Alpha
FCG = w1 * (FCS or ATS) + w2 * GTS + w3 * (1 - FRS);  Score = 300 + 600 * FCG.
"""
from . import common, config, credit, dgraph, graph, ieeecis, network, trust  # noqa: F401
