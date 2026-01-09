import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
import logging
import argparse
from tensorflow import keras
import awkward as ak
import numpy as np
import pandas as pd
import vector
from higgs_dna.normalizing_flows.inputs import INPUTS, load_scalers, prepare_inputs, split_data, return_column, permute_column
from higgs_dna.normalizing_flows.evaluation_plots import (
    plot_histogram_comparison,
    plot_resolution,
    plot_loss_history,
)

vector.register_awkward()

logger = logging.getLogger(__name__)


def prepare_nn_inputs_from_pairs(
    pairs: ak.Array,
    default_decaymode_value: int | float = 0,
    required_inputs: list[str] | None = None,
) -> ak.Array:
    """
    Ensure all neural-network INPUT fields exist at top-level of a pairs awkward array.

    This extracts kinematics and charge for each visible decay product from
    `pairs['obj_1']` and `pairs['obj_2']`, computes `m_vis` if missing, and
    fills `decayModePNet_2` from `obj_2.decayModePNet` when available or with a
    safe default otherwise.

    Parameters
    ----------
    pairs : ak.Array
        Awkward array with at least fields `obj_1` and `obj_2`, each record
        containing `pt`, `eta`, `phi`, `mass`, and (ideally) `charge`.
    default_decaymode_value : int | float, optional
        Fallback value for `decayModePNet_2` when not present, by default 0.
    required_inputs : list[str] | None, optional
        Specific set of inputs to ensure. If None, uses global INPUTS.

    Returns
    -------
    ak.Array
        New awkward array with the required input fields available at top-level.

    Raises
    ------
    ValueError
        If `obj_1` or `obj_2` are missing and inputs cannot be prepared.
    """

    req = INPUTS if required_inputs is None else required_inputs

    # Quick exit if everything is already present
    missing_now = [c for c in req if c not in pairs.fields]
    if not missing_now:
        return pairs

    # Need objects to derive inputs
    if "obj_1" not in pairs.fields or "obj_2" not in pairs.fields:
        raise ValueError("Cannot prepare inputs: missing 'obj_1' and/or 'obj_2' in pairs array")

    out = pairs

    # Helper to get attribute or a zero-like fallback
    def _get_or_default(obj, name, like_field):
        if name in obj.fields:
            return obj[name]
        # create zeros with the same structure as a known numeric field
        return ak.zeros_like(like_field)

    # Derive 1st leg features
    obj1 = out["obj_1"]
    if "pt_1" not in out.fields:
        out = ak.with_field(out, obj1.pt, "pt_1")
    if "eta_1" not in out.fields:
        out = ak.with_field(out, obj1.eta, "eta_1")
    if "phi_1" not in out.fields:
        out = ak.with_field(out, obj1.phi, "phi_1")
    if "mass_1" not in out.fields:
        out = ak.with_field(out, obj1.mass, "mass_1")
    if "charge_1" not in out.fields:
        charge1 = _get_or_default(obj1, "charge", obj1.pt)
        out = ak.with_field(out, charge1, "charge_1")

    # Derive 2nd leg features
    obj2 = out["obj_2"]
    if "pt_2" not in out.fields:
        out = ak.with_field(out, obj2.pt, "pt_2")
    if "eta_2" not in out.fields:
        out = ak.with_field(out, obj2.eta, "eta_2")
    if "phi_2" not in out.fields:
        out = ak.with_field(out, obj2.phi, "phi_2")
    if "mass_2" not in out.fields:
        out = ak.with_field(out, obj2.mass, "mass_2")
    if "charge_2" not in out.fields:
        charge2 = _get_or_default(obj2, "charge", obj2.pt)
        out = ak.with_field(out, charge2, "charge_2")

    # Visible invariant mass
    if "m_vis" not in out.fields:
        v1 = ak.zip({
            "pt": out["pt_1"],
            "eta": out["eta_1"],
            "phi": out["phi_1"],
            "mass": out["mass_1"],
        }, with_name="Momentum4D")
        v2 = ak.zip({
            "pt": out["pt_2"],
            "eta": out["eta_2"],
            "phi": out["phi_2"],
            "mass": out["mass_2"],
        }, with_name="Momentum4D")
        out = ak.with_field(out, (v1 + v2).mass, "m_vis")

    # decayModePNet_2 (optional; fill if missing)
    if "decayModePNet_2" not in out.fields:
        dm2 = obj2["decayModePNet"] if "decayModePNet" in obj2.fields else None
        if dm2 is None:
            dm2 = ak.full_like(out["pt_2"], default_decaymode_value)
        out = ak.with_field(out, dm2, "decayModePNet_2")

    return out

def predict_denormalized(model_path, scalers_path, X_raw):
    x_scaler, y_scaler = load_scalers(scalers_path)
    X_arr = np.asarray(X_raw)
    X_scaled = x_scaler.transform(X_arr)

    model = keras.models.load_model(model_path, compile=False)
    preds_scaled = model.predict(X_scaled)
    preds_raw = y_scaler.inverse_transform(preds_scaled)
    return preds_raw, X_scaled, preds_scaled


def evaluate(model_path, scalers_path, X_test_raw, y_test_raw, history=None, reco_df = None):
    preds_raw, _, _ = predict_denormalized(model_path, scalers_path, X_test_raw)

    y_arr = np.asarray(y_test_raw)
    preds_arr = np.asarray(preds_raw)

    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if preds_arr.ndim == 1:
        preds_arr = preds_arr.reshape(-1, 1)
    
    n_dims = preds_arr.shape[1]

    # Histogram pred vs true na jednym wykresie
    for dim_idx in range(n_dims):
        plot_histogram_comparison(y_arr, preds_arr, dim_idx, bins=30, range_vals=(0, 180))

    # Resolution plots for each output: (pt_true - pt_reco) / pt_true
    for dim_idx in range(n_dims):
        plot_resolution(y_arr, preds_arr, dim_idx, bins=60, reco_df = reco_df)

    # Loss history
    if history:
        plot_loss_history(history)

    return preds_arr

def evaluate_training_resolution(model_path, scalers_path, X_train_raw, y_train_raw, reco_df = None):
    """Compute resolution histograms on training data."""
    
    preds_raw, _, _ = predict_denormalized(model_path, scalers_path, X_train_raw)

    y_arr = np.asarray(y_train_raw)
    preds_arr = np.asarray(preds_raw)

    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if preds_arr.ndim == 1:
        preds_arr = preds_arr.reshape(-1, 1)

    n_dims = preds_arr.shape[1]

    for dim_idx in range(n_dims):
        plot_resolution(
            y_arr, preds_arr, dim_idx,
            bins=60,
            output_path=f"plots/training_resolution_dim{dim_idx}.png",
            reco_df = reco_df
        )


def predict_on_awkward(
    pairs: ak.Array,
    model_path: str,
    scalers_path: str,
    output_name: str = "DeepMTT_pt_2",
):
    """
    Run NN prediction on an awkward array and attach result as a new field.

    Parameters
    ----------
    pairs : ak.Array
        Awkward array with fields matching INPUTS
    model_path : str
        Path to trained keras model (.keras)
    scalers_path : str
        Path to saved scalers (.pkl)
    output_name : str
        Name of the new field added to the awkward array

    Returns
    -------
    ak.Array
        Awkward array with added prediction field
    """

    logger.debug("Predicting pT of taus with neural network")

    # ------------------------------------------------------------
    # 1. Ensure/Extract inputs from awkward array
    # ------------------------------------------------------------
    missing = [c for c in INPUTS if c not in pairs.fields]
    if missing:
        pairs = prepare_nn_inputs_from_pairs(pairs)
        # re-check after preparation
        missing = [c for c in INPUTS if c not in pairs.fields]
        if missing:
            raise ValueError(f"Missing required input fields in awkward array after preparation: {missing}")

    # build 2D numpy array [n_events, n_features]
    X = np.column_stack([ak.to_numpy(pairs[c]) for c in INPUTS])

    # ------------------------------------------------------------
    # 2. Scale inputs
    # ------------------------------------------------------------
    x_scaler, y_scaler = load_scalers(scalers_path)
    X_scaled = x_scaler.transform(X)

    # ------------------------------------------------------------
    # 3. Load model and predict
    # ------------------------------------------------------------
    model = keras.models.load_model(model_path, compile=False)
    y_pred_scaled = model.predict(X_scaled, verbose=0)

    # ensure shape (N, 1)
    if y_pred_scaled.ndim == 1:
        y_pred_scaled = y_pred_scaled.reshape(-1, 1)

    # inverse scaling
    y_pred = y_scaler.inverse_transform(y_pred_scaled)[:, 0]

    # ------------------------------------------------------------
    # 4. Attach prediction back to awkward array
    # ------------------------------------------------------------
    pairs_out = ak.with_field(pairs, y_pred, output_name)

    return pairs_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NN model on parquet inputs")
    parser.add_argument("--data-path", required=True, help="Parquet file or directory with parquet files")
    parser.add_argument("--model-path", default="model.keras", help="Path to trained Keras model (.keras)")
    parser.add_argument("--scalers-path", default="scalers.pkl", help="Path to saved scalers (.pkl)")
    parser.add_argument("--train-frac", type=float, default=0.8, help="Training fraction")
    parser.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction")
    args = parser.parse_args()

    df_input, df_output = prepare_inputs(args.data_path)
    (train_input, train_output), (val_input, val_output), (test_input, test_output) = split_data(
        df_input, df_output, train_frac=args.train_frac, val_frac=args.val_frac
    )
    # train_input = permute_column(train_input, "pt_2")

    pt_fastMTT = return_column(args.data_path)
    pt_fastMTT_TRAIN, pt_fastMTT_VAL, pt_fastMTT_TEST = np.split(
        pt_fastMTT.reset_index(drop=True),
        [len(train_input), len(train_input) + len(val_input)]
    )
    
    evaluate_training_resolution(args.model_path, args.scalers_path, train_input, train_output, reco_df=pt_fastMTT_TRAIN)
    
    evaluate(args.model_path, args.scalers_path, test_input, test_output, reco_df=pt_fastMTT_TEST)