"""A Silex model evaluated on a dataset, and a network trained on one, saved and loaded as a
Silex model: the bundled model, on columns drawn as its card's generation says."""

from pathlib import Path

import pytest
from sigpipe.algorithms.inversion.dispersion.petro.catalog import MODEL_FILES
from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel

from silex.data import load_dataset
from silex.evaluation import evaluate
from silex.generation import Split, generate_samples, save_dataset
from silex.network import Architecture, build_network
from silex.training import train

MODEL = Path(__file__).parents[1] / "models" / "[202407170928]"


@pytest.fixture(scope="module")
def bundled() -> SilexModel:
    return SilexModel.load(MODEL)


@pytest.fixture(scope="module")
def dataset_folder(bundled: SilexModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    generation = bundled.card.generation.replace(model_count=4)
    folder = tmp_path_factory.mktemp("dataset")
    split = Split(validation_sample_count=1, test_sample_count=1)
    save_dataset(generate_samples(generation, seed=0), generation, split, folder)
    return folder


def test_a_model_is_evaluated_on_a_dataset(bundled: SilexModel, dataset_folder: Path) -> None:
    card = bundled.card
    dataset = load_dataset(
        dataset_folder,
        bundled.vocabulary,
        card.min_frequency_hz,
        card.max_frequency_hz,
        card.min_velocity_m_per_s,
        card.max_velocity_m_per_s,
    )

    result = evaluate(bundled, dataset)

    # Each sample's every step compared, a word of its vocabulary each.
    sample_count = dataset.word_indices.shape[0]
    assert result.accuracies.shape == (sample_count,)
    assert int(result.confusion_matrix.sum()) == sample_count * len(
        bundled.vocabulary.forbidden_indices
    )
    assert 0 <= result.accuracy <= 1
    assert set(result.precisions_by_word) == set(bundled.vocabulary.words)


def test_a_trained_network_is_saved_and_loaded_as_a_silex_model(
    bundled: SilexModel, dataset_folder: Path, tmp_path: Path
) -> None:
    card, vocabulary = bundled.card.replace(name="trained"), bundled.vocabulary
    dataset = load_dataset(
        dataset_folder,
        vocabulary,
        card.min_frequency_hz,
        card.max_frequency_hz,
        card.min_velocity_m_per_s,
        card.max_velocity_m_per_s,
    )
    network = build_network(
        Architecture(
            frequency_count=card.frequencies_hz.size,
            sequence_length=len(vocabulary.forbidden_indices) + 1,
            word_count=len(vocabulary.words),
            encoder_embedding_size=8,
            decoder_embedding_size=8,
            intermediate_size=16,
            head_count=2,
            encoder_layer_count=1,
            decoder_layer_count=1,
        )
    )

    result = train(network, dataset, epoch_count=1, batch_size=2)
    SilexModel(network=network, card=card, vocabulary=vocabulary).save(tmp_path / card.name)
    loaded = SilexModel.load(tmp_path / card.name)

    assert result.epoch_count == 1 and len(result.history["loss"]) == 1
    assert sorted(path.name for path in (tmp_path / card.name).iterdir()) == sorted(MODEL_FILES)
    assert loaded.card.model_dump_json() == card.model_dump_json()
    inputs = dataset.scaled_velocities[0, :, 0]
    assert loaded.decode(inputs) == SilexModel(
        network=network, card=card, vocabulary=vocabulary
    ).decode(inputs)
