import pandas as pd
import matplotlib.pyplot as plt
import sys
import numpy as np
import os
import glob
from joblib import dump, load
import argparse

try:
    import uproot
except ImportError:
    uproot = None
    print("Warning: uproot not installed, .root files will not be supported.")

def read_parquet(path: str):
    """Read data from a parquet file or all parquet files in a folder"""
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.parquet"))
        if not files:
            raise FileNotFoundError(f"No .parquet files found in directory: {path}")
        df_list = [pd.read_parquet(f) for f in files]
        df = pd.concat(df_list, ignore_index=True)
    else:
        df = pd.read_parquet(path)
    
    print("\n--- Data Preview (parquet) ---")
    print(df.head())
    print("\n--- Columns ---")
    print(df.columns.tolist())

    return df

def read_root(path: str, tree_name: str = None):
    """Read data from ROOT file"""
    if uproot is None:
        raise ImportError("uproot is required to read ROOT files.")

    with uproot.open(path) as f:
        if tree_name is None:
            # pick first tree-like object
            keys = [k for k in f.keys() if f[k].classname.startswith("TTree")]
            if not keys:
                raise ValueError("No TTree found in the ROOT file.")
            tree_name = keys[0]

        tree = f[tree_name]
        df = tree.arrays(library="pd")

    print("\n--- Data Preview (root) ---")
    print(df.head())
    print("\n--- Columns ---")
    print(df.columns.tolist())

    return df

def selection(df):
    return (
    (df['pt_1'] > 25)
    & (df['pt_2'] > 20)
    & (abs(df['eta_1']) < 2.4)
    & (abs(df['eta_2']) < 2.3)
    # & ((df['eta_2'] > -1.5) & (df['eta_2'] < -0.2) & (df['phi_2'] > -1.1) & (df['phi_2'] < -0.9))
    # & (df["decayMode_2"] == 1)
    # & (df["decayModePNet_2"] == 10)
    & (df["idDeepTau2018v2p5VSjet_2"] >= 5)
    & (df["idDeepTau2018v2p5VSe_2"] >= 2)
    & (df["idDeepTau2018v2p5VSmu_2"] >= 4)
    & (df["iso_1"] < 0.15)
    & (abs(df['ip_LengthSig_1']) > 1)
    # & (df['genPart_pt_2'] < 70)
    # & (((df['FastMTT_pt_2_constraint'] - df['genPart_pt_2'])/df['genPart_pt_2']).abs() < 1)
)

INPUTS = ['charge_1', 'pt_1', 'eta_1', 'phi_1', 'mass_1',
'charge_2', 'pt_2', 'eta_2', 'phi_2', 'mass_2',
'm_vis', 'met_pt', 'met_phi', 'met_covXX', 'met_covXY', 'met_covYY',
'FastMTT_pt_2_constraint',
"decayModePNet_2",
# 'pi_pt_2', 'pi_eta_2', 'pi_phi_2', 'pi_mass_2',
# 'pi2_pt_2', 'pi2_eta_2', 'pi2_phi_2', 'pi2_mass_2',
# 'pi3_pt_2', 'pi3_eta_2', 'pi3_phi_2', 'pi3_mass_2',
# 'pi0_pt_2', 'pi0_eta_2', 'pi0_phi_2', 'pi0_mass_2',
# 'has_pi_2', 'has_pi0_2', 'has_pi2_2', 'has_pi3_2',
# 'hasRefitSV_2',
# 'PV_x', 'PV_y', 'PV_z', 'sv_x_2', 'sv_y_2', 'sv_z_2',
'ip_x_2', 'ip_y_2', 'ip_z_2', 'ip_LengthSig_2']
# OUTPUTS = ['genPart_pt_1', 'genPart_eta_1', 'genPart_phi_1', 'genPart_pt_2', 'genPart_eta_2', 'genPart_phi_2']
OUTPUTS = ['genPart_pt_2']

def select_columns(df, columns_list = INPUTS):
    cols = [c for c in columns_list if c in df.columns]
    return df[cols].copy()

def mask_particles(df):
    """
    Zero-out tau decay product and SV features according to decayModePNet_2
    and hasRefitSV_2.
    """
    df = df.copy()

    # -------------------
    # Charged pions
    # -------------------
    pi1_cols = ['pi_pt_2',  'pi_eta_2',  'pi_phi_2',  'pi_mass_2']
    pi2_cols = ['pi2_pt_2', 'pi2_eta_2', 'pi2_phi_2', 'pi2_mass_2']
    pi3_cols = ['pi3_pt_2', 'pi3_eta_2', 'pi3_phi_2', 'pi3_mass_2']

    # Neutral pion
    pi0_cols = ['pi0_pt_2', 'pi0_eta_2', 'pi0_phi_2', 'pi0_mass_2']

    # -------------------
    # Secondary vertex
    # -------------------
    sv_cols = ['sv_x_2', 'sv_y_2', 'sv_z_2']

    # --- dm = 0 → only pi1 ---
    mask_dm0 = df['decayModePNet_2'] == 0
    for col in pi0_cols + pi2_cols + pi3_cols:
        if col in df.columns:
            df.loc[mask_dm0, col] = 0.0

    # --- dm = 1,2 → pi1 + pi0 ---
    mask_dm1 = df['decayModePNet_2'].isin([1, 2])
    for col in pi2_cols + pi3_cols:
        if col in df.columns:
            df.loc[mask_dm1, col] = 0.0

    # --- dm = 10 → pi1 + pi2 + pi3 ---
    mask_dm10 = df['decayModePNet_2'] == 10
    for col in pi0_cols:
        if col in df.columns:
            df.loc[mask_dm10, col] = 0.0

    # --- dm = 11 → all (keep everything) ---
    # nothing to do

    # --- other / invalid modes → zero everything ---
    mask_invalid = ~df['decayModePNet_2'].isin([0, 1, 2, 10, 11])
    for col in pi1_cols + pi0_cols + pi2_cols + pi3_cols:
        if col in df.columns:
            df.loc[mask_invalid, col] = 0.0

    # -------------------
    # Secondary vertex masking
    # -------------------
    mask_no_sv = df['hasRefitSV_2'] == 0
    for col in sv_cols:
        if col in df.columns:
            df.loc[mask_no_sv, col] = 0.0

    return df

def add_particle_presence_flags(df):
    """
    Add binary flags indicating whether a given tau decay product is present.
    Presence is defined as pt > 0.
    """
    df = df.copy()

    df["has_pi_2"]  = (df["pi_pt_2"]  > 0).astype(np.float32)
    df["has_pi0_2"] = (df["pi0_pt_2"] > 0).astype(np.float32)
    df["has_pi2_2"] = (df["pi2_pt_2"] > 0).astype(np.float32)
    df["has_pi3_2"] = (df["pi3_pt_2"] > 0).astype(np.float32)

    return df

def prepare_inputs(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet" or os.path.isdir(path):
        df = read_parquet(path)
    else:
        print(f"Unsupported file extension: {ext}")
        print(path)
        sys.exit(1)

    df = df[selection(df)].copy()
    
    print(f"\n✅ After selection: {len(df)} events remain.\n")
    
    # df = mask_particles(df)
    # df = add_particle_presence_flags(df)
    df = df[df[INPUTS + OUTPUTS].notnull().all(axis=1)].copy()

    print(f"\n✅ After selection: {len(df)} events remain.\n")

    df_input = select_columns(df, INPUTS)
    print("\n--- Selected Input Columns ---")
    print(df_input.head())

    df_output = select_columns(df, OUTPUTS)
    print("\n--- Selected Output Columns ---")
    print(df_output.head())

    return df_input, df_output

def permute_column(df, col, seed=None):
    df = df.copy()

    rng = np.random.default_rng(seed)
    df[col] = rng.permutation(df[col].values)

    return df

COMPARE_COLUMNS = ['FastMTT_pt_2_constraint']
def return_column(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet" or os.path.isdir(path):
        df = read_parquet(path)
    else:
        print(f"Unsupported file extension: {ext}")
        print(path)
        sys.exit(1)

    df = df[selection(df)].copy()
    return df[COMPARE_COLUMNS]
    
def split_data(df_input, df_output, train_frac=0.8, val_frac=0.1):
    total_events = len(df_input)
    train_end = int(total_events * train_frac)
    val_end = int(total_events * (train_frac + val_frac))

    df_input_train = df_input.iloc[:train_end].reset_index(drop=True)
    df_output_train = df_output.iloc[:train_end].reset_index(drop=True)

    df_input_val = df_input.iloc[train_end:val_end].reset_index(drop=True)
    df_output_val = df_output.iloc[train_end:val_end].reset_index(drop=True)

    df_input_test = df_input.iloc[val_end:].reset_index(drop=True)
    df_output_test = df_output.iloc[val_end:].reset_index(drop=True)

    print(f"Training set: {len(df_input_train)} events")
    print(f"Validation set: {len(df_input_val)} events")
    print(f"Test set: {len(df_input_test)} events")

    return (df_input_train, df_output_train), (df_input_val, df_output_val), (df_input_test, df_output_test)

from sklearn.preprocessing import StandardScaler
def scale_data(train_in, val_in, test_in, train_out, val_out, test_out, save_path=None):
    x_scaler = StandardScaler().fit(train_in)
    y_scaler = StandardScaler().fit(train_out)

    if save_path:
        dump({"x_scaler": x_scaler, "y_scaler": y_scaler}, save_path)

    return (
        x_scaler.transform(train_in),
        x_scaler.transform(val_in),
        x_scaler.transform(test_in),
        y_scaler.transform(train_out),
        y_scaler.transform(val_out),
        y_scaler.transform(test_out),
        x_scaler,
        y_scaler,
    )


def load_scalers(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Scaler file not found: {path}")
    scalers = load(path)
    return scalers.get("x_scaler"), scalers.get("y_scaler")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare NN inputs from parquet")
    parser.add_argument("path", help="Parquet file or directory with parquet files")
    args = parser.parse_args()
    prepare_inputs(args.path)