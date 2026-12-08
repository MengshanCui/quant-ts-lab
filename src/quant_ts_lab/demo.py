"""Forward-only synthetic audit: python -m quant_ts_lab.demo."""
import json
import torch
from .model import CSRankV2CNNLSTM, VARIANTS, prediction_outputs

def main():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(31)
    x = torch.randn(4, 60, 5, generator=g)
    report = []
    for variant in VARIANTS:
        torch.manual_seed(17)
        model = CSRankV2CNNLSTM(variant, seed=17).eval()
        with torch.no_grad():
            out = prediction_outputs(model(x))
            enc = model.encode(x)
        report.append({"variant": variant,
                       "parameters": model.architecture_manifest()["total_parameters"],
                       "probability_shape": list(out["p_up"].shape),
                       "rank_score_shape": list(out["pred_rank_score"].shape),
                       "readout_dim": model.head_dim,
                       "attention_sums": None if enc["attention"] is None else
                           enc["attention"].sum(dim=1).flatten().tolist()})
    print(json.dumps({"input": "synthetic", "training_performed": False,
                      "predictive_performance_measured": False, "models": report}, indent=2))

if __name__ == "__main__":
    main()
