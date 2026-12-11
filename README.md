# Traffic Forecasting — Group 12

Zhifeng Zhao, Noah Bakayou, Anthony Oraha, Lakshmi Narasimha Yashwanth Gummalla, and Preston Huynh.

[Final report](CS549_Group12_Traffic_Forecasting_Report.pdf)

We organized our work into seven notebooks, starting with EDA and simple baselines, then comparing neural networks and improving the GRU.

```text
notebooks/
  01_eda.ipynb
  02_persistence.ipynb
  03_ridge.ipynb
  04_gru.ipynb
  05_lstm.ipynb
  06_transformer.ipynb
  07_gru_improvement.ipynb

outputs/gru_improvement/
  speeds_only.pt
  time_of_day.pt
  weekend.pt
  time_and_weekend.pt
  sensor_identity.pt
  all_features.pt

predict_final_gru.py
submission.csv
CS549_Group12_Traffic_Forecasting_Report.pdf
```

Our final model is **`all_features.pt`**. It uses past speeds, time of day, weekend status, and sensor identity. Its validation MAE is **3.0799 mph**.

The other five checkpoints are our GRU feature experiments. The earlier models’ results and graphs are saved in their notebooks, but their weights were not saved.

## Setup

Run these commands from the repository folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-eda-lock.txt
```

Open the notebooks and select `.venv` as the Python kernel. Run the cells in order.

Notebook 07 loads the saved checkpoints. To train a variant again, remove its checkpoint before running it.

## Final predictions

Run:

```bash
.venv/bin/python predict_final_gru.py --project-dir .
```

This loads our final GRU, checks its validation results, and creates `submission.csv` for the leaderboard assignment. We also included the CSV in the repository.
