"""Frozen ESM-IF1 / ProteinDPO site features for every variant (no training).

For each backbone and each protomer (others as context) one teacher-forced pass over the
WILD-TYPE sequence gives the full 20-way distribution at every position; averaged over
protomers it yields, at the mutated position: log p(wt), log p(mut) and the entropy, in the
prefusion and the postfusion structure. Writes results/part1_v2/site_<init>.csv.
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.dataset import DataSpec, load_dataset
from confdpo.scoring import _tokenize, encode_structure, prepare_structure
from confdpo.trainer import TrainConfig, load_model

AA = "ACDEFGHIKLMNPQRSTVWY"


@torch.no_grad()
def site_logprobs(model, alphabet, seq, struct, device):
    enc = encode_structure(model, alphabet, struct.coords, device)
    tokens = _tokenize(alphabet, seq, device)
    logits, _ = model.decoder(tokens[:, :-1], encoder_out=enc)       # (1, C, T)
    lp = F.log_softmax(logits[0].float(), dim=0)
    return lp[[alphabet.get_idx(a) for a in AA]].T.cpu().numpy()      # (T, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rsvf_data.yaml")
    ap.add_argument("--phase1", default="results/phase1_v2")
    ap.add_argument("--out", default="results/part1_v2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--weights-dir", default="weights")
    a = ap.parse_args()
    ds = load_dataset(DataSpec.from_yaml(a.spec))
    f = pd.read_csv(os.path.join(a.phase1, "clean.csv"))
    slot = {int(r): i for i, r in enumerate(ds.grid)}
    for init in ("vanilla", "proteindpo"):
        cfg = TrainConfig(init=init, device=a.device,
                          vanilla_weights=os.path.join(a.weights_dir, "esm_if1_gvp4_t16_142M_UR50.pt"),
                          dpo_weights=os.path.join(a.weights_dir, "paired_weights.pt"))
        model, alphabet = load_model(cfg); model.eval()
        lp = {"pre": [], "post": []}
        for t in ds.protomers:
            pre, post = ds.structure_inputs(t, context=True)
            lp["pre"].append(site_logprobs(model, alphabet, ds.wt_seq, pre, a.device))
            lp["post"].append(site_logprobs(model, alphabet, ds.wt_seq, post, a.device))
        lp = {k: np.mean(v, axis=0) for k, v in lp.items()}
        rows = []
        for v, wt, mut, pos in zip(f["variant"], f["wt_aa"], f["mut_aa"], f["position"]):
            i, w, m = slot[int(pos)], AA.index(wt), AA.index(mut)
            row = {"variant": v}
            for k in ("pre", "post"):
                p = lp[k][i]; q = np.exp(p - np.logaddexp.reduce(p))   # renormalise over the 20 amino acids
                row[f"lp_{k}_wt"], row[f"lp_{k}_mut"] = p[w], p[m]
                row[f"ent_{k}"] = float(-(q * np.log(q + 1e-12)).sum())
            rows.append(row)
        out = pd.DataFrame(rows)
        print(f"[{init}] {len(out)} variants; finite: {np.isfinite(out.drop(columns='variant')).all().all()}", flush=True)
        out.to_csv(os.path.join(a.out, f"site_{init}.csv"), index=False)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
