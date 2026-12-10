"""A Silex model evaluated on a dataset, and a network trained on one, saved and loaded as a
Silex model: the paper's model (its one home models/[202407170928]), on columns drawn as its
card's generation says."""

from pathlib import Path

import pytest
from sigpipe.algorithms.inversion.dispersion.petro.catalog import MODEL_FILES
from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel

from silex.data import Noise, load_dataset
from silex.evaluation import evaluate, plot_accuracies, plot_confusion_matrix
from silex.generation import Split, generate_samples, save_dataset
from silex.network import Architecture, build_network
from silex.training import TrainingResult, train

MODEL = Path(__file__).parents[1] / "models" / "[202407170928]"


@pytest.fixture(scope="module")
def paper_model() -> SilexModel:
    return SilexModel.load(MODEL)


@pytest.fixture(scope="module")
def dataset_folder(paper_model: SilexModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    generation = paper_model.card.generation.replace(model_count=4)
    folder = tmp_path_factory.mktemp("dataset")
    split = Split(validation_sample_count=1, test_sample_count=1)
    save_dataset(generate_samples(generation, seed=0), generation, split, folder)
    return folder


def test_a_model_is_evaluated_on_a_dataset(paper_model: SilexModel, dataset_folder: Path) -> None:
    dataset = load_dataset(dataset_folder, paper_model.card, paper_model.vocabulary)

    result = evaluate(paper_model, dataset)

    # Each sample's every step compared, a word of its vocabulary each.
    sample_count = dataset.word_indices.shape[0]
    assert result.accuracies.shape == (sample_count,)
    assert int(result.confusion_matrix.sum()) == sample_count * len(
        paper_model.vocabulary.forbidden_indices
    )
    assert 0 <= result.accuracy <= 1
    assert set(result.precisions_by_word) == set(paper_model.vocabulary.words)
    # Its figures: each sample's accuracy, and the confusion matrix with its colour bar.
    assert len(plot_accuracies(result).axes) == 1
    assert len(plot_confusion_matrix(result, paper_model.vocabulary).axes) == 2


def test_a_trained_network_is_saved_and_loaded_as_a_silex_model(
    paper_model: SilexModel, dataset_folder: Path, tmp_path: Path
) -> None:
    card, vocabulary = paper_model.card.replace(name="trained"), paper_model.vocabulary
    noise = Noise(standard_deviation=0.01, seed=0)
    dataset = load_dataset(dataset_folder, card, vocabulary, noise)
    network = build_network(
        Architecture(
            frequency_count=card.frequencies_hz.size,
            sequence_length=vocabulary.sequence_length,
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

    # Its history and its curves' noise saved beside the model, as the scripts save them.
    result.save(tmp_path / "training.json")
    assert TrainingResult.load(tmp_path / "training.json") == result
    assert result.epoch_count == 1 and len(result.history["loss"]) == 1 and result.noise == noise
    assert sorted(path.name for path in (tmp_path / card.name).iterdir()) == sorted(MODEL_FILES)
    assert loaded.card.model_dump_json() == card.model_dump_json()
    inputs = dataset.scaled_velocities[0, :, 0]
    assert loaded.decode(inputs) == SilexModel(
        network=network, card=card, vocabulary=vocabulary
    ).decode(inputs)
