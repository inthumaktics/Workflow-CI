# SMSML - Workflow CI

Repository ini berisi implementasi Continuous Integration
untuk proses training model K-Means menggunakan MLflow.

## Teknologi
- Python 3.12
- MLflow 2.19.0
- Scikit-learn
- Pandas
- NumPy
- GitHub Actions

## Menjalankan MLflow Project

```bash
pip install -r requirements.txt
mlflow run . --env-manager=local