# tests/test_pipeline.py

import unittest
import pandas as pd
from src.data_preprocessing import clean_data
from src.feature_engineering import create_date_features

class TestPipeline(unittest.TestCase):

    def test_clean_data(self):
        """Test the data cleaning function."""
        data = {'col1': [1, 2, None], 'date': ['2021-01-01', '2021-01-02', '2021-01-03']}
        df = pd.DataFrame(data)
        cleaned_df = clean_data(df.copy())
        self.assertFalse(cleaned_df.isnull().values.any())

    def test_create_date_features(self):
        """Test the date feature creation function."""
        data = {'date': pd.to_datetime(['2021-01-01'])}
        df = pd.DataFrame(data)
        featured_df = create_date_features(df.copy())
        self.assertIn('year', featured_df.columns)
        self.assertIn('month', featured_df.columns)
        self.assertIn('day', featured_df.columns)

if __name__ == '__main__':
    unittest.main()
