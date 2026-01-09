import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

from tensorflow import keras

def build_model(input_dim, output_dim):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l1_l2(l1=2e-6, l2=8e-5)),
        keras.layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l1_l2(l1=2e-6, l2=8e-5)),
        keras.layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l1_l2(l1=2e-6, l2=8e-5)),
        keras.layers.Dense(output_dim)
    ])
    
    model.compile(
    optimizer="adam",
    # loss=keras.losses.Huber(delta=1.0),
    loss = 'mae',
    metrics=[
        # keras.metrics.Huber(name="huber", delta=1.0),
        # keras.metrics.MeanAbsoluteError(name="mae"),
        keras.metrics.MeanSquaredError(name="mse")
    ],
)
    return model

