"""Fast PyCharm checks for the saved nine-input review. No training or test scoring."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/week10_f0/v1"

class Review(unittest.TestCase):
    def test_model_inputs(self):
        protocol=json.loads((Path(__file__).with_name("protocol_config.json")).read_text())
        names=protocol["scope"]["raw_predictor_allowlist"]
        self.assertEqual(len(set(names)),9)
        self.assertEqual({"Highest_Certificate_Obtained","Field_of_Study","Weight"}.intersection(names),set())
        self.assertFalse(protocol["holdout_access"])
        self.assertEqual(len(protocol["partitions"]["inner_splits"]),18)

    def test_public_results(self):
        nb=json.loads((ROOT/"notebook/week10_f0_baselines.ipynb").read_text())
        code=[c for c in nb["cells"] if c["cell_type"]=="code"]
        self.assertGreater(len(code),0)
        self.assertTrue(all(c["execution_count"] for c in code))
        self.assertFalse(any(o["output_type"]=="error" for c in code for o in c["outputs"]))
        self.assertTrue((OUT/"public/linear_log_gain.png").is_file())
        self.assertFalse(any(q.name.endswith("_oof.csv") for q in (OUT/"public").iterdir()))

    @unittest.skipUnless((OUT/"private/development_only.csv").is_file(),"Local development archive required")
    def test_saved_metrics(self):
        from week10_f0.verify import validate
        self.assertTrue(validate())

if __name__=="__main__":
    unittest.main()
