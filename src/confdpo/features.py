"""Simple per-substitution features used as baselines.

Hydropathy: Kyte-Doolittle. Volume: Zamyatnin residue volumes (cubic Angstrom).
Charge: net side-chain charge near pH 7 (His taken as +0.1). Features are
mutant minus wild type. BLOSUM62 is the substitution score itself.
"""
import numpy as np
import pandas as pd

__all__ = ["HYDROPATHY", "VOLUME", "CHARGE", "substitution_features"]

HYDROPATHY = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
                  L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOLUME = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2,
              I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8,
              Y=193.6, V=140.0)
CHARGE = {aa: 0.0 for aa in HYDROPATHY} | dict(D=-1.0, E=-1.0, K=1.0, R=1.0, H=0.1)


def substitution_features(wt_aa, mut_aa) -> pd.DataFrame:
    from Bio.Align import substitution_matrices

    b = substitution_matrices.load("BLOSUM62")
    wt, mut = list(wt_aa), list(mut_aa)
    return pd.DataFrame({
        "d_hydropathy": [HYDROPATHY[m] - HYDROPATHY[w] for w, m in zip(wt, mut)],
        "d_volume": [VOLUME[m] - VOLUME[w] for w, m in zip(wt, mut)],
        "d_charge": [CHARGE[m] - CHARGE[w] for w, m in zip(wt, mut)],
        "blosum62": [b[w][m] for w, m in zip(wt, mut)],
    })
