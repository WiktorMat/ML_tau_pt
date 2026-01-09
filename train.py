import os
import argparse

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

from tensorflow import keras

from higgs_dna.normalizing_flows.inputs import prepare_inputs, split_data, scale_data
from higgs_dna.normalizing_flows.model import build_model
from higgs_dna.normalizing_flows.evaluate import evaluate


def train(
    *,
    data_path: str,
    scalers_path: str = "scalers.pkl",
    model_path: str = "model.keras",
    epochs: int = 100,
    batch_size: int = 128,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
):
    df_input, df_output = prepare_inputs(data_path)
    (train_input, train_output), (val_input, val_output), (test_input, test_output) = split_data(
        df_input, df_output, train_frac=train_frac, val_frac=val_frac
    )

    (train_x, val_x, test_x, train_y, val_y, test_y, x_scaler, y_scaler) = scale_data(
        train_input,
        val_input,
        test_input,
        train_output,
        val_output,
        test_output,
        save_path=scalers_path,
    )

    model = build_model(train_input.shape[1], train_output.shape[1])

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_x,
        train_y,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(val_x, val_y),
        callbacks=callbacks,
    )

    model.save(model_path)
    evaluate(model_path, scalers_path, test_input, test_output, history.history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NN model and evaluate on test split")
    parser.add_argument("--data-path", required=True, help="Parquet file or directory with parquet files")
    parser.add_argument("--scalers-path", default="scalers.pkl", help="Output path for scalers (.pkl)")
    parser.add_argument("--model-path", default="model.keras", help="Output path for model (.keras)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--train-frac", type=float, default=0.8, help="Training fraction")
    parser.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction")
    args = parser.parse_args()

    train(
        data_path=args.data_path,
        scalers_path=args.scalers_path,
        model_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )