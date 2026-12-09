"""Train the VW-38 autoencoder and export validation and test anomaly scores."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader


class Autoencoder(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(num_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, num_features),
        )

    def forward(self, features):
        return self.decoder(self.encoder(features))

    @torch.no_grad()
    def reconstruction_errors(self, features):
        return (self(features) - features).square().mean(dim=1)


class AutoencoderModel:
    def fit(self, X, y=None):
        """Train on normal rows. When y is omitted, X must already be normal."""
        positions = np.arange(len(X))
        if y is not None:
            labels = np.asarray(y)
            if labels.shape != (len(X),) or not np.isin(labels, [0, 1]).all():
                raise ValueError("Provide one binary fraud label per row.")
            positions = np.flatnonzero(labels == 0)

        if not len(positions):
            raise ValueError("Training needs at least one normal transaction.")

        if len(positions) > 100_000:
            positions = np.random.default_rng(42).choice(
                positions, size=100_000, replace=False
            )

        normal = X.iloc[positions]
        self.feature_columns = X.columns.tolist()
        scaler = StandardScaler().fit(normal)
        self.mean, self.scale = scaler.mean_, scaler.scale_
        train_x = self._tensor(normal)

        torch.manual_seed(42)
        self.network = Autoencoder(len(self.feature_columns))
        optimizer = torch.optim.Adam(self.network.parameters(), lr=0.001)
        loss_function = nn.MSELoss()
        batches = DataLoader(train_x, batch_size=1024, shuffle=True)

        self.network.train()
        for epoch in range(10):
            total_loss = 0.0
            for batch in batches:
                optimizer.zero_grad()
                loss = loss_function(self.network(batch), batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)
            print(f"Epoch {epoch + 1:02d}: loss {total_loss / len(train_x):.6f}")

        self.network.eval()
        errors = self.network.reconstruction_errors(train_x)
        if not torch.isfinite(errors).all():
            raise ValueError("Training produced non-finite reconstruction errors.")
        self.reference_error = max(errors.median().item(), 1e-8)
        print(f"Trained on {len(train_x):,} normal rows.")
        return self

    def _tensor(self, X):
        standardized = (X.to_numpy(dtype=np.float64) - self.mean) / self.scale
        return torch.as_tensor(standardized, dtype=torch.float32)

    def predict_score(self, X):
        if X.columns.tolist() != self.feature_columns:
            raise ValueError("Scoring columns must match the training columns.")

        scores = np.empty(len(X), dtype=np.float64)
        for start in range(0, len(X), 8192):
            batch = self._tensor(X.iloc[start:start + 8192])
            errors = self.network.reconstruction_errors(batch).double()
            scores[start:start + len(batch)] = (
                errors / (errors + self.reference_error)
            ).numpy()

        if not ((0 <= scores) & (scores <= 1)).all():
            raise ValueError("Expected finite scores between 0 and 1.")
        return scores

    def save(self, path):
        torch.save({
            "feature_columns": self.feature_columns,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "reference_error": self.reference_error,
            "weights": self.network.state_dict(),
        }, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.feature_columns = checkpoint["feature_columns"]
        model.mean = np.asarray(checkpoint["mean"])
        model.scale = np.asarray(checkpoint["scale"])
        model.reference_error = checkpoint["reference_error"]
        model.network = Autoencoder(len(model.feature_columns))
        model.network.load_state_dict(checkpoint["weights"])
        model.network.eval()
        return model


def load_features(split):
    rows = pd.read_parquet(f"data/processed/features_{split}.parquet")
    ids = rows["txn_id"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError(f"{split} needs unique, non-null transaction IDs.")
    if "isFraud" in rows or "isFlaggedFraud" in rows:
        raise ValueError(f"{split} feature file contains fraud labels or flags.")
    return rows


def load_labels(split, txn_ids):
    labels = pd.read_parquet(
        f"data/processed/{split}.parquet", columns=["txn_id", "isFraud"]
    ).set_index("txn_id")["isFraud"]
    if not labels.index.is_unique or len(labels) != len(txn_ids):
        raise ValueError(f"{split} transaction IDs and labels do not match.")

    aligned = labels.reindex(txn_ids)
    if aligned.isna().any():
        raise ValueError(f"At least one {split} transaction is missing a label.")
    return aligned.to_numpy()


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    training = load_features("train")
    training_labels = load_labels("train", training["txn_id"])
    X_train = training.drop(columns="txn_id")
    model = AutoencoderModel().fit(X_train, training_labels)

    model_path = Path("models_saved/autoencoder.pt")
    model_path.parent.mkdir(exist_ok=True)
    model.save(model_path)

    reloaded = AutoencoderModel.load(model_path)
    example = X_train.head(5)
    np.testing.assert_allclose(
        model.predict_score(example), reloaded.predict_score(example)
    )
    print("Reloaded model matched the original on five rows.")
    del training, X_train, example, training_labels

    Path("predictions").mkdir(exist_ok=True)
    for split in ("val", "test"):
        rows = load_features(split)
        scores = reloaded.predict_score(rows.drop(columns="txn_id"))

        if split == "val":
            validation_labels = load_labels("val", rows["txn_id"])
            average_precision = average_precision_score(validation_labels, scores)
            print(f"Validation average precision: {average_precision:.6f}")

        output = Path(f"predictions/autoencoder_{split}.csv")
        pd.DataFrame({"txn_id": rows["txn_id"], "score": scores}).to_csv(
            output, index=False
        )
        print(f"Saved {len(rows):,} predictions to {output}")


if __name__ == "__main__":
    main()