"""A failed artifact index write must preserve the previous durable record."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nocturne.artifacts.schema import ArtifactMetadata, ArtifactRegistry


class RegistryWriteTests(unittest.TestCase):
    def metadata(self, artifact_id):
        return ArtifactMetadata(
            artifact_id=artifact_id, artifact_type="figure",
            dataset_name="synthetic", split_name="test", model_name="model",
            file_path="figure.svg",
        )

    def test_failed_serialization_preserves_index_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            reg = ArtifactRegistry(directory)
            reg.register(self.metadata("original"))
            previous = reg.index_file.read_bytes()

            def fail_after_partial_write(records, stream, **kwargs):
                stream.write('[{"partial":')
                raise OSError("simulated write failure")

            with patch("nocturne.artifacts.schema.json.dump", fail_after_partial_write):
                with self.assertRaises(OSError):
                    reg.register(self.metadata("new"))
            self.assertEqual(reg.index_file.read_bytes(), previous)
            self.assertIsNotNone(reg.get_artifact("original"))
            self.assertIsNone(reg.get_artifact("new"))
            self.assertEqual(list(Path(directory).iterdir()), [reg.index_file])
            reg.register(self.metadata("new"))
            self.assertEqual(len(reg.list_artifacts()), 2)

    def test_replace_failure_preserves_previous_index(self):
        with tempfile.TemporaryDirectory() as directory:
            reg = ArtifactRegistry(directory)
            reg.register(self.metadata("original"))
            previous = reg.index_file.read_bytes()
            with patch("pathlib.Path.replace", side_effect=OSError("permission denied")):
                with self.assertRaises(OSError):
                    reg.register(self.metadata("new"))
            self.assertEqual(reg.index_file.read_bytes(), previous)
            self.assertEqual(list(Path(directory).iterdir()), [reg.index_file])


if __name__ == "__main__":
    unittest.main()
