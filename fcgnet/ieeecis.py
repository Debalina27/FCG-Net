"""IEEE-CIS: card accounts, account features, and the shared-item network."""
import numpy as np
import pandas as pd

from . import network as N
from .config import data_file


def _txt(c):
    """Column as text, with missing values written as 'nan' (keeps pandas 2 and 3 the same)."""
    return c.astype(object).where(c.notna(), "nan").astype(str)


def load_ieeecis():
    """Transactions grouped into accounts. Returns (accounts, transactions)."""
    t = pd.read_csv(data_file("ieeecis_transactions.csv.gz"))
    day = t.TransactionDT // 86400
    t["account"] = _txt(t.card1) + "_" + _txt(t.addr1) + "_" + _txt(day - t.D1)
    codes, uniq = pd.factorize(t.account)
    t["node"] = codes
    # shared items
    t["item_device"] = _txt(t.DeviceInfo) + "|" + _txt(t.id_30) + "|" + _txt(t.id_31) + "|" + _txt(t.id_33)
    t.loc[t.DeviceInfo.isna() & t.id_31.isna(), "item_device"] = np.nan
    t["item_card"] = _txt(t.card1) + "|" + _txt(t.card2) + "|" + _txt(t.card3) + "|" + _txt(t.card5)
    t["item_email_addr"] = _txt(t.P_emaildomain) + "|" + _txt(t.addr1)
    t.loc[t.P_emaildomain.isna() | t.addr1.isna(), "item_email_addr"] = np.nan

    num = ["TransactionAmt", "dist1"] + [f"C{k}" for k in range(1, 15)] + ["D2", "D3", "D4", "D10", "D11", "D15"]
    g = t.groupby("node")
    acc = g[num].mean()
    acc.columns = [f"mean_{c}" for c in acc.columns]
    acc["n_transactions"] = g.size()
    acc["max_amount"] = g.TransactionAmt.max()
    acc["first_time"] = g.TransactionDT.min()
    acc["active_days"] = (g.TransactionDT.max() - g.TransactionDT.min()) / 86400
    for k in range(1, 10):
        acc[f"share_M{k}_true"] = (t[f"M{k}"] == "T").groupby(t.node).mean()
    acc["share_mobile"] = (t.DeviceType == "mobile").groupby(t.node).mean()
    acc["share_has_identity"] = t.DeviceType.notna().groupby(t.node).mean()
    for c in ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]:
        acc[f"main_{c}"] = g[c].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan).astype("category")
    acc["fraud"] = g.isFraud.max().astype(int)
    acc = acc.reset_index(drop=True)
    return acc, t


ITEMS_ALL = ("item_device", "item_card", "item_email_addr")


def build_network(t, n_accounts, max_share=50, items=ITEMS_ALL):
    """Accounts linked when they share an item: device, card details, or email + address.

    `items` chooses which item types form links; items used by more than `max_share`
    accounts are left out.
    """
    parts = []
    for col in items:
        s = t.dropna(subset=[col])
        parts.append(pd.DataFrame({"n": s.node.values, "e": col + ":" + s[col].values}))
    p = pd.concat(parts, ignore_index=True)
    return N.project_shared_entities(p.n.values, p.e.values, n_accounts, max_share=max_share)
