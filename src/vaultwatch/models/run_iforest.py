"""VW-37: Train Isolation Forest on the full VaultWatch features.

Read the engineered feature files from data/processed/. Match the
training fraud labels from train.parquet to the feature rows by txn_id.
IsolationForestModel.fit() uses those labels to train only on normal
transactions. The model receives the feature columns as inputs.

Save the fitted model to models_saved/iforest.joblib and confirm that
reloading it reproduces the same scores on five example rows.

Score every validation and test transaction. Write txn_id and score to
predictions/iforest_val.csv and predictions/iforest_test.csv.
Higher scores mean more unusual transactions.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from iforest import IsolationForestModel


PROCESSED = Path("data/processed")
PREDICTIONS = Path("predictions")

#checks if every transaction is valid, unique ID, and blocks fraud labels from being in the features
def load_features(split): 
    rows = pd.read_parquet(PROCESSED / f"features_{split}.parquet")
    ids = rows["txn_id"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError(f"{split} features must have unique, non-nulla txn_id vlues.")
    if "isFraud" in rows or "isFlaggedFraud" in rows:
        raise ValueError(f"{split} feature file contains fraud labels or flags.")
    return rows

#takes validation and test rows, makes sure the columns match what the model expeects, and predicts the anomaly score 
def score_split(model, rows, feature_columns):
    if rows.columns.drop("txn_id").tolist() != feature_columns:
        raise ValueError("Scoring columns differ from the training columns.")

    scores = pd.Series(model.predict_score(rows[feature_columns]))
    if not scores.between(0, 1).all():
        raise ValueError("Expected finite anomaly scores between 0 and 1.")
    return pd.DataFrame({"txn_id": rows["txn_id"].to_numpy(), "score": scores})


def main():

    #training the model on normal data only, and aligns the fraud label with the id, then passes them to model.fit 
    #to train the model, then saves the model and reloads it to make sure it works, then scores the validation and 
    #test sets and saves the predictions, AGAIN ONLY NORMLA TRASACTIONS, LEARNING EVERYDAY BEHAVIOUR, SO IT CAN SPOT ANOMALIES
    #when it scores validation later, it will use every transaction in those splits, including fraud. 
    training = load_features("train")
    feature_columns = training.columns.drop("txn_id").tolist()

    labels_by_id = pd.read_parquet(
        PROCESSED / "train.parquet", columns=["txn_id", "isFraud"]
    ).set_index("txn_id")["isFraud"]
    if not labels_by_id.index.is_unique:
        raise ValueError("Training label IDs must be unique.")

    training_labels = labels_by_id.reindex(training["txn_id"]) #
    if len(labels_by_id) != len(training) or training_labels.isna().any():
        raise ValueError("Training feature IDs and fraud labels do not match.")

    model = IsolationForestModel()
    model.fit(training[feature_columns], training_labels.to_numpy())
    print(f"Trained on {(training_labels == 0).sum():,} normal rows.")


    # saves the trained model to disk, then it  reloads it and tests it against the original model
    model_path = Path("models_saved/iforest.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    reloaded = IsolationForestModel.load(model_path)
    example = training[feature_columns].head(5)
    np.testing.assert_allclose(
        model.predict_score(example), reloaded.predict_score(example)
    )
    del training, labels_by_id, training_labels

    # runs through val and test splits, generates anomaly score for each transaction, and saves the results to disk
    PREDICTIONS.mkdir(exist_ok=True)
    for split in ("val", "test"):
        predictions = score_split(reloaded, load_features(split), feature_columns)
        output = PREDICTIONS / f"iforest_{split}.csv"
        predictions.to_csv(output, index=False)
        print(f"Saved {len(predictions):,} predictions to {output}")


if __name__ == "__main__":
    main()