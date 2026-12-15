import unittest

import torch
from torch_sparse import SparseTensor

from cellniche.trainer import _select_batch_features


class BatchFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.features = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        self.batch = torch.tensor([4, 1, 5])
        self.n_id = torch.tensor([4, 1, 5, 0, 2, 3])
        self.adj = SparseTensor(
            row=torch.tensor([0, 1]), col=torch.tensor([1, 2]),
            sparse_sizes=(3, 3),
        )
    def test_noncontiguous_target_ids(self):
        actual = _select_batch_features(self.features, self.n_id, 3, self.adj, self.batch)
        torch.testing.assert_close(actual, self.features[[4, 1, 5]])
        self.assertFalse(torch.equal(actual, self.features[:3]))

    def test_reject_mismatched_order(self):
        with self.assertRaisesRegex(ValueError, "target IDs"):
            _select_batch_features(self.features, self.n_id, 3, self.adj, self.batch.flip(0))

    def test_reject_mismatched_shape(self):
        with self.assertRaisesRegex(ValueError, "adjacency"):
            _select_batch_features(self.features, self.n_id, 2, self.adj, self.batch)


if __name__ == "__main__":
    unittest.main()