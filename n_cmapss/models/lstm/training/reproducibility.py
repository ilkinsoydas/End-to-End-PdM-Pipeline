"""TensorFlow run and model initialization controls."""
import tensorflow as tf


def enable_determinism():
    tf.config.experimental.enable_op_determinism()


def reset_seed(seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
