import unittest
from pathlib import Path
import pandas as pd
import torch
from quant_ts_lab.model import CSRankV2CNNLSTM, VARIANTS, prediction_outputs
from quant_ts_lab.targets import rank_complete_dates

torch.set_num_threads(1)

class ModelContractTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(3, 60, 5, generator=torch.Generator().manual_seed(8))

    def make(self, variant):
        torch.manual_seed(17)
        return CSRankV2CNNLSTM(variant, seed=17).eval()

    def test_all_variants_shapes_and_parameter_counts(self):
        counts = [46786, 46914, 49026, 49154]
        for variant, count in zip(VARIANTS, counts):
            with self.subTest(variant=variant), torch.no_grad():
                model = self.make(variant)
                self.assertEqual(model.architecture_manifest()["total_parameters"], count)
                self.assertFalse(model.architecture_manifest()["full_qlib_alstm_reproduction"])
                out = prediction_outputs(model(self.x))
                self.assertEqual(tuple(out["p_up"].shape), (3,))
                self.assertTrue(torch.isfinite(out["pred_rank_score"]).all())
                self.assertTrue(((out["p_up"] >= 0) & (out["p_up"] <= 1)).all())
                self.assertEqual(out["pred_rank_score"].dtype, torch.float64)

    def test_attention_is_normalized_over_time_and_readout_order(self):
        for variant in ("attention", "combined"):
            model = self.make(variant)
            with torch.no_grad():
                enc = model.encode(self.x)
            self.assertEqual(tuple(enc["attention"].shape), (3, 30, 1))
            torch.testing.assert_close(enc["attention"].sum(1), torch.ones(3, 1))
            torch.testing.assert_close(enc["shared_pre_dropout"][:, :64], enc["last_hidden"])
            torch.testing.assert_close(enc["shared_pre_dropout"][:, 64:], enc["pooled"])

    def test_extra_attention_initialization_preserves_global_rng(self):
        self.make("original")
        baseline = torch.random.get_rng_state()
        self.make("attention")
        self.assertTrue(torch.equal(baseline, torch.random.get_rng_state()))
        original, combined = self.make("original"), self.make("combined")
        for name, value in original.encoder.state_dict().items():
            torch.testing.assert_close(value, combined.encoder.state_dict()[name])

    def test_layernorm_does_not_mix_samples(self):
        model = self.make("combined")
        with torch.no_grad():
            single = model(self.x[:1]); batch = model(self.x)
        for key in single:
            torch.testing.assert_close(single[key], batch[key][:1], atol=1e-6, rtol=1e-5)

    def test_reject_invalid_inputs_and_outputs(self):
        model = self.make("original")
        for x in (torch.zeros(0, 60, 5), torch.zeros(2, 59, 5),
                  torch.zeros(2, 60, 5, dtype=torch.long), torch.full((2, 60, 5), float("nan"))):
            with self.assertRaises(ValueError): model(x)
        with self.assertRaises(ValueError): CSRankV2CNNLSTM("other")
        with self.assertRaises(ValueError): prediction_outputs({"up_logit": torch.ones(2), "label2_score": torch.ones(1)})

class LabelContractTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.read_csv(Path(__file__).parents[1] / "examples/synthetic_labels.csv")

    def test_full_date_ties_unknowns_and_raw_direction(self):
        out, coverage = rank_complete_dates(self.frame, complete_date_groups=True)
        torch.testing.assert_close(torch.tensor(out.y_score[:3].to_numpy()),
                                   torch.tensor([3.46*(1/3-.5), 3.46*(2.5/3-.5), 3.46*(2.5/3-.5)], dtype=torch.float64))
        self.assertTrue(pd.isna(out.y_score.iloc[3]))
        self.assertEqual(coverage.score_known_count.iloc[0], 3)
        self.assertEqual(out.up_label.iloc[0], 1)  # Positive raw return can have negative rank.
        self.assertLess(out.y_score.iloc[0], 0)
        pd.testing.assert_series_equal(out.actual_gross, self.frame.actual_gross)

    def test_degenerate_cross_section_does_not_invent_rank_order(self):
        f = self.frame.iloc[:3].copy(); f.actual_gross = .01
        out, _ = rank_complete_dates(f, complete_date_groups=True)
        self.assertFalse(out.score_known.any())
        self.assertTrue(out.y_score.isna().all())

    def test_reject_incomplete_groups_and_final_test(self):
        with self.assertRaises(ValueError): rank_complete_dates(self.frame)
        f = self.frame.copy(); f.role = "final_test"
        with self.assertRaises(PermissionError): rank_complete_dates(f, complete_date_groups=True)
        f = self.frame.copy(); f.loc[0, "up_label"] = 0
        with self.assertRaises(ValueError): rank_complete_dates(f, complete_date_groups=True)
        f = self.frame.copy(); f.loc[0, "actual_gross"] = float("inf")
        with self.assertRaises(ValueError): rank_complete_dates(f, complete_date_groups=True)

if __name__ == "__main__": unittest.main()
