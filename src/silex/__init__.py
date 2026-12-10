"""silex: model architecture, training, evaluation, and data generation for
the Silex dispersion-curve-to-soil-profile Transformer.

keras is prepared as sigpipe's Silex prepares it, before anything in this
package imports keras (prepare_keras): its backend torch unless KERAS_BACKEND
names another, and TensorFlow stood in for where none is installed. The device
keras runs on is the scripts' choice (silex.device).
"""

from sigpipe.algorithms.inversion.dispersion.petro.keras_backend import prepare_keras

prepare_keras()
