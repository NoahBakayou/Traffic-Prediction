"""Load notebook 07's selected checkpoint and create the leaderboard CSV.

Run with the project's virtual environment:
  .venv/bin/python /path/to/predict_final_gru.py --project-dir /path/to/project
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn


class GRUForecast(nn.Module):
    def __init__(self, sensor_count, horizon):
        super().__init__()
        self.gru = nn.GRU(input_size=12, hidden_size=32, batch_first=True)
        self.output = nn.Linear(32, horizon)
        self.sensor_embedding = nn.Embedding(sensor_count, 8)

    def forward(self, x, sensor_indices):
        identity = self.sensor_embedding(sensor_indices)
        identity = identity[:, None, :].expand(-1, x.shape[1], -1)
        x = torch.cat((x, identity), dim=2)
        _, hidden = self.gru(x)
        return self.output(hidden[-1])


def predict(split, checkpoint, model):
    assert split['sensor_ids'].tolist() == checkpoint['sensor_ids']
    rows, sensors = np.nonzero(split['valid_mask'])
    x = split['X'][rows, :, sensors]
    x = torch.from_numpy(((x - checkpoint['mean']) / checkpoint['std'])[:, :, None])
    assert torch.isfinite(x).all()
    offsets = np.arange(1 - checkpoint['history_length'], 1) * np.timedelta64(5, 'm')
    times = pd.DatetimeIndex((split['timestamps'][:, None] + offsets).ravel())
    angle = 2 * np.pi * (times.hour * 60 + times.minute) / (24 * 60)
    calendar = np.stack([np.sin(angle), np.cos(angle), times.day_of_week >= 5], axis=1)
    calendar = torch.from_numpy(calendar.reshape(len(split['X']), 12, 3).astype(np.float32))
    values = []
    with torch.no_grad():
        for batch in torch.arange(len(rows)).split(checkpoint['batch_size']):
            inputs = torch.cat((x[batch], calendar[rows[batch.numpy()]]), dim=2)
            values.append(model(inputs, torch.from_numpy(sensors[batch.numpy()])).numpy())
    values = np.concatenate(values) * checkpoint['std'] + checkpoint['mean']
    predictions = np.full((len(split['X']), checkpoint['horizon'], len(split['sensor_ids'])),
                          np.nan, dtype=np.float32)
    predictions[rows, :, sensors] = values
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('submission.csv'))
    args = parser.parse_args()
    project = args.project_dir.resolve()
    sys.path.insert(0, str(project))
    from starter_code.load_data import load_split, DATA_DIR
    from starter_code.create_submission import build_submission, _validate
    from evaluation.metrics import compute_all_metrics

    torch.set_num_threads(4)
    path = args.checkpoint or project / 'outputs/gru_improvement/all_features.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    assert checkpoint['hidden_size'] == 32 and checkpoint['sensor_embedding_size'] == 8
    assert checkpoint['feature_indices'] == [0, 1, 2] and checkpoint['use_sensor']
    model = GRUForecast(len(checkpoint['sensor_ids']), checkpoint['horizon'])
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    validation = load_split('validation')
    val_predictions = predict(validation, checkpoint, model)
    mask = np.broadcast_to(validation['valid_mask'][:, None, :], validation['Y'].shape)
    metrics = compute_all_metrics(validation['Y'][mask], val_predictions[mask])
    for key in metrics:
        assert np.isclose(metrics[key], checkpoint['metrics'][key], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(val_predictions[mask], checkpoint['validation_predictions'].numpy()[mask],
                               atol=1e-4, rtol=1e-5)
    print('Selected checkpoint validation results reproduced:', metrics, flush=True)

    test = load_split('test_features')
    test_predictions = predict(test, checkpoint, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_submission(test_predictions, out_path=args.output)
    written = pd.read_csv(args.output)
    template = pd.read_csv(DATA_DIR / 'sample_submission.csv')
    _validate(written, template)
    assert written['Id'].is_unique
    print('Saved CSV reloaded and independently checked.', flush=True)
    print('Prediction range (mph):', written.Prediction.min(), written.Prediction.max())
    print('Output:', args.output.resolve())


if __name__ == '__main__':
    main()
