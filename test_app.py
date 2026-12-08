import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from app import create_app, FIELDS
from train import ROOT, train


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temp.name)
        cls.metrics = train(output=cls.output)
        cls.client = create_app(cls.output / 'crop_model.joblib').test_client()
        row = pd.read_csv(ROOT / 'data' / 'Crop_recommendation.csv').iloc[0]
        cls.valid = {name: str(row[name]) for name, *_ in FIELDS}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_training_outputs_and_metrics(self):
        self.assertTrue((self.output / 'crop_model.joblib').exists())
        self.assertTrue((self.output / 'metrics.json').exists())
        self.assertTrue((self.output / 'confusion_matrix.csv').exists())
        self.assertEqual(sum(map(sum, self.metrics['confusion_matrix'])), self.metrics['test_rows'])
        self.assertGreaterEqual(self.metrics['accuracy'], 0)
        self.assertLessEqual(self.metrics['accuracy'], 1)
        self.assertEqual(len(joblib.load(self.output / 'crop_model.joblib')['features']), 7)

    def test_pages_and_prediction(self):
        for path in ('/', '/predict', '/about', '/static/style.css', '/static/app.js'):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            response.close()
        response = self.client.post('/predict', data=self.valid)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'RECOMMENDED CROP', response.data)
        self.assertIn(b'MODEL CONFIDENCE', response.data)

    def test_invalid_values(self):
        for field, value in [('N', ''), ('P', 'oops'), ('K', 'nan'), ('humidity', '101'), ('ph', '-1'), ('rainfall', 'inf')]:
            data = dict(self.valid, **{field: value})
            response = self.client.post('/predict', data=data)
            self.assertEqual(response.status_code, 400, field)
            self.assertIn(b'Enter a finite number', response.data)

    def test_outside_training_range_warning(self):
        response = self.client.post('/predict', data=dict(self.valid, N='9999'))
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Outside training range', response.data)

    def test_every_field_is_required_and_validated(self):
        for name, _, _, minimum, maximum, _ in FIELDS:
            with self.subTest(field=name, case='missing'):
                data = dict(self.valid)
                del data[name]
                self.assertEqual(self.client.post('/predict', data=data).status_code, 400)
            for invalid in ('not-a-number', 'NaN', 'Infinity', str(minimum - 1), str(maximum + 1)):
                with self.subTest(field=name, value=invalid):
                    response = self.client.post('/predict', data=dict(self.valid, **{name: invalid}))
                    self.assertEqual(response.status_code, 400)
            for boundary in (minimum, maximum):
                with self.subTest(field=name, boundary=boundary):
                    self.assertEqual(self.client.post('/predict', data=dict(self.valid, **{name: str(boundary)})).status_code, 200)

    def test_output_escaping_and_home_metrics(self):
        response = self.client.post('/predict', data=dict(self.valid, N='<script>alert(1)</script>'))
        self.assertEqual(response.status_code, 400)
        self.assertNotIn(b'<script>alert(1)</script>', response.data)
        home = self.client.get('/')
        self.assertIn(b'TEST ACCURACY', home.data)
        self.assertIn(f"{self.metrics['accuracy'] * 100:.1f}%".encode(), home.data)

    def test_corrupt_model(self):
        path = self.output / 'corrupt.joblib'
        path.write_bytes(b'not a model')
        client = create_app(path).test_client()
        response = client.post('/predict', data=self.valid)
        self.assertEqual(response.status_code, 503)
        self.assertIn(b'Model unavailable or incompatible', response.data)

    def test_missing_model(self):
        client = create_app(self.output / 'missing.joblib').test_client()
        self.assertEqual(client.post('/predict', data=self.valid).status_code, 503)

if __name__ == '__main__':
    unittest.main()
