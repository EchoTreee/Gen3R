from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "train_geo_adapter_iggt.py"


class Stage1ValidateOnlySourceTest(unittest.TestCase):
    def test_validate_only_uses_trainer_validate_instead_of_fit(self):
        source = SOURCE.read_text()
        self.assertIn("--validate_only", source)
        self.assertIn("trainer.validate(model)", source)
        validate_branch = source.split("if args.validate_only:", 1)[1].split("trainer.fit", 1)[0]
        self.assertIn("trainer.validate(model)", validate_branch)

    def test_validation_metrics_path_argument_exists(self):
        source = SOURCE.read_text()
        self.assertIn("--validation_metrics_path", source)


if __name__ == "__main__":
    unittest.main()
