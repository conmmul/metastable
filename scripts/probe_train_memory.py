"""Peak GPU memory and step time of ConformationDPOTrainer.train_step on a
synthetic trimer, per protomer length. Answers whether the frozen-encoder
default makes full-size fusion-protein trimers trainable on one 24 GB card."""
import argparse, sys, time
import numpy as np, torch

sys.path.insert(0, "src")
from confdpo.pairs import Example
from confdpo.scoring import StructureInputs
from confdpo.trainer import ConformationDPOTrainer, TrainConfig, load_model


def trimer(L, turn_deg):
    import math
    r, rise, turn = 2.3, 1.5, math.radians(turn_deg)
    def chain(off):
        th = np.arange(L) * turn
        ca = np.stack([r*np.cos(th), r*np.sin(th) + off, np.arange(L)*rise], -1)
        return np.stack([ca + [.45, -.75, -1.], ca, ca + [-.45, .75, 1.]], 1).astype(np.float32)
    pad = np.full((10, 3, 3), np.nan, np.float32)
    return np.concatenate([chain(0), pad, chain(14), pad, chain(28)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--lengths", type=int, nargs="+", default=[500, 1000, 1500])
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--scope", default="decoder")
    ap.add_argument("--noise", type=float, default=0.1)
    a = ap.parse_args()
    cfg = TrainConfig(device=a.device, init="vanilla", train_scope=a.scope, noise_sigma=a.noise,
                      vanilla_weights="/home/cmm8727/metastable/weights/esm_if1_gvp4_t16_142M_UR50.pt",
                      lr=1e-7)
    model, alphabet = load_model(cfg)
    print(f"scope={a.scope} noise={a.noise} pairs/step={a.pairs}")
    print(f"{'protomer':>9} {'peak GiB':>9} {'s/step':>8}  note")
    for L in a.lengths:
        grid = list(range(1, L + 1))
        pre = StructureInputs(trimer(L, 100.0), L, grid, "pre")
        post = StructureInputs(trimer(L, 92.0), L, grid, "post")
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(a.device)
        try:
            t = ConformationDPOTrainer(cfg, model, alphabet, pre, post, np.ones(L, bool))
            rng = np.random.default_rng(0)
            base = "".join("ACDEFGHIKLMNPQRSTVWY"[i % 20] for i in range(L))
            seqs = [base[:i] + "W" + base[i+1:] for i in range(2 * a.pairs)]
            t.precompute_reference(seqs)
            exs = [Example((seqs[2*i], seqs[2*i+1]), (1.0, 0.0)) for i in range(a.pairs)]
            t.train_step(exs, rng); torch.cuda.synchronize(a.device)
            t0 = time.time(); t.train_step(exs, rng); torch.cuda.synchronize(a.device)
            dt = time.time() - t0
            print(f"{L:>9} {torch.cuda.max_memory_allocated(a.device)/2**30:>9.2f} {dt:>8.2f}")
            del t
        except torch.cuda.OutOfMemoryError:
            print(f"{L:>9} {'OOM':>9}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
