"""Paths and global settings. Works in Jupyter and in Google Colab."""
import os
import sys

SEED = 42


def in_colab():
    return "google.colab" in sys.modules


def project_dir():
    """Folder that holds fcgnet/, notebooks/ and data/.

    In Colab, put the project folder on Google Drive at MyDrive/FCG-Net-Real,
    or set the environment variable FCG_PROJECT to its path.
    """
    if "FCG_PROJECT" in os.environ:
        return os.environ["FCG_PROJECT"]
    if in_colab():
        return "/content/drive/MyDrive/FCG-Net-Real"
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data_file(name):
    """Find a dataset file. Unzip FCG-Net_Real_Datasets.zip into the data/ folder."""
    root = os.path.join(project_dir(), "data")
    for sub in ["FCG-Net_Real_Datasets", "real", ""]:
        p = os.path.join(root, sub, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"{name} not found. Unzip FCG-Net_Real_Datasets.zip into {root} (see README.md).")


def out_path(*parts):
    d = os.path.join(project_dir(), "outputs")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, *parts)
