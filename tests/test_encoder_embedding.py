import unittest
from types import SimpleNamespace

import numpy as np
import torch

from cellniche.trainer import _load_encoder_embedding


class EncoderEmbeddingTest(unittest.TestCase):
    def test_valid_embedding(self):
        values = np.arange(12).reshape(4, 3)
        adata = SimpleNamespace(obsm={"X_codex": values})
        actual = _load_encoder_embedding(adata, "X_codex", 4)
        torch.testing.assert_close(actual, torch.tensor(values, dtype=torch.float32))

    def test_missing_key(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            _load_encoder_embedding(SimpleNamespace(obsm={}), "X_codex", 4)

    def test_wrong_row_count(self):
        adata = SimpleNamespace(obsm={"X_codex": np.zeros((3, 2))})
        with self.assertRaisesRegex(ValueError, "shape"):
            _load_encoder_embedding(adata, "X_codex", 4)

    def test_nonfinite_values(self):
        adata = SimpleNamespace(obsm={"X_codex": np.array([[1, np.nan]])})
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            _load_encoder_embedding(adata, "X_codex", 1)
            