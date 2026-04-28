"""Quick CPU smoke test."""
import sys, json
sys.path.insert(0, "demo")
from pymatgen.core import Structure
from gat_model import load_checkpoint, predict_per_atom

samples = json.load(open("demo/showcase_samples.json"))["samples"]
base = load_checkpoint("saved_models/transfer_learning_gat/scratch_fold0.pt", "cpu")
ours = load_checkpoint("saved_models/transfer_learning_gat/finetune_fold0.pt", "cpu")

for s in samples[:3]:
    struct = Structure.from_str(s["cif"], fmt="cif")
    pb = predict_per_atom(base, struct, "cpu")
    po = predict_per_atom(ours, struct, "cpu")
    print(f"{s['formula']:10s}  baseline={pb:+.4f} (expect {s['pred_baseline_per_atom']:+.4f})  "
          f"ours={po:+.4f} (expect {s['pred_ours_per_atom']:+.4f})  truth={s['true_per_atom']:+.4f}")
