from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "train_dit_iggt.py"


class Stage2DatasetRootsSourceTest(unittest.TestCase):
    def test_dataset_roots_argument_exists(self):
        source = SOURCE.read_text()
        self.assertIn("--dataset_roots", source)
        self.assertIn("create_dataset_config_from_roots", source)

    def test_stage2_uses_dataset_roots_before_train_data_dir(self):
        source = SOURCE.read_text()
        branch = source.split("if args.dataset_roots:", 1)[1].split("train_dataset = BalancedDatasetWithResizeCrop", 1)[0]
        self.assertIn("create_dataset_config_from_roots(args.dataset_roots)", branch)
        self.assertIn("else:", branch)
        self.assertIn("create_dataset_config(args)", branch)

    def test_validation_resolves_dataset_root_paths(self):
        source = SOURCE.read_text()
        self.assertIn("load_extracted_videos(test_videos_path, data_root=ds_root)", source)
        self.assertIn("load_cameras(test_cameras_path, data_root=ds_root)", source)

    def test_decode_iggt_tokens_unpacks_part_head_tuple(self):
        source = SOURCE.read_text()
        self.assertIn("part_feat, _ = iggt.part_head", source)

    def test_stage2_can_skip_point_cloud_validation_writes(self):
        source = SOURCE.read_text()
        self.assertIn("--skip_point_cloud_val", source)
        self.assertIn("if not args.skip_point_cloud_val", source)

    def test_stage2_validation_handles_part_feat_tuple_and_tensorboard_logging(self):
        source = SOURCE.read_text()
        self.assertIn("sample.part_feat[0] if isinstance(sample.part_feat, tuple)", source)
        self.assertIn("accelerator.log({\"val/part_feat_cos_sim\": cos_sim_val}", source)
        self.assertIn("getattr(wandb, 'run', None) is not None", source)

    def test_stage2_gate_can_skip_duplicate_epoch_validation_and_pipeline_save(self):
        source = SOURCE.read_text()
        self.assertIn("--skip_epoch_end_validation", source)
        self.assertIn("--skip_final_pipeline_save", source)
        self.assertIn("if not args.skip_epoch_end_validation", source)
        self.assertIn("if not args.skip_final_pipeline_save", source)


if __name__ == "__main__":
    unittest.main()
