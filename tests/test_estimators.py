import unittest
from analysis.checks import deterministic_tests


class EstimatorIdentities(unittest.TestCase):
    def test_paper_identities(self):
        for name, passed in deterministic_tests().itertuples(index=False, name=None):
            with self.subTest(identity=name):
                self.assertTrue(passed)
