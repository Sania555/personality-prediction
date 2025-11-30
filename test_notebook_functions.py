import unittest
import pickle
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore", message="numpy.dtype size changed")
warnings.filterwarnings("ignore", message="numpy.ufunc size changed")


class TestPersonalityModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
       
        cls.df = pd.read_csv(
            "data-final-cleaned.csv",
            sep="\t",
            header=0            
        )

        
        assert cls.df.shape[1] == 50, f"Expected 50 columns, got {cls.df.shape[1]}"

        # Train the KMeans model
        cls.model = KMeans(n_clusters=5, random_state=42)
        cls.model.fit(cls.df)

    def test_data_shape(self):
        
        self.assertEqual(self.df.shape[1], 50)

    def test_cluster_output_range(self):
        
        labels = self.model.predict(self.df[:10])
        for lbl in labels:
            self.assertIn(lbl, [0,1,2,3,4])

    def test_model_save_and_reload(self):
       
        pickle.dump(self.model, open("temp_model.pkl", "wb"))
        loaded = pickle.load(open("temp_model.pkl", "rb"))
        orig = self.model.predict(self.df[:5])
        new = loaded.predict(self.df[:5])
        np.testing.assert_array_equal(orig, new)

    def test_extreme_inputs(self):
        low = pd.DataFrame([[1]*50], dtype=float)
        high = pd.DataFrame([[5]*50], dtype=float)
        for df_case in (low, high):
            lbl = self.model.predict(df_case)[0]
            self.assertIn(lbl, [0,1,2,3,4])

    def test_average_input(self):
        """Model handles average input of 3s."""
        avg = pd.DataFrame([[3]*50], dtype=float)
        lbl = self.model.predict(avg)[0]
        self.assertIn(lbl, [0,1,2,3,4])

if __name__ == "__main__":
    unittest.main(verbosity=2)
