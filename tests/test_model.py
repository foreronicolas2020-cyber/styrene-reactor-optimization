import unittest
import numpy as np
from model import Parameters, simulate, validate

class ReactorTests(unittest.TestCase):
    def test_reference_and_balance(self):
        for T,expected in [(800,0.89415),(930,1.93167),(1100,1.64612)]:
            res=simulate(Parameters(inlet_temperature=T))
            validate(res)
            self.assertAlmostEqual(1000*res["flows"][1,-1],expected,places=4)
            self.assertAlmostEqual(res["heat_duty"][-1],0,places=8)
            self.assertTrue(np.isnan(res["selectivity"][0]))
    def test_heated(self):
        res=simulate(Parameters(inlet_temperature=744.54,steam_ratio=20,ua=100/60))
        validate(res)
        self.assertAlmostEqual(1000*res["flows"][1,-1],2.61736,places=4)
        self.assertGreater(res["heat_duty"][-1],0)
        self.assertGreater(res["temperature"][-1],res["temperature"][0])

if __name__ == "__main__":
    unittest.main()
