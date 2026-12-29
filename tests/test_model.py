"""Train, export and run a tiny model from start to finish, without downloads."""

import json

import pytest
from helpers import example, write_jsonl

from recap_punct import ModelNotFoundError, Restorer
from recap_punct.cli import main

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("onnxscript")

SENTENCES = ["we like tea", "well they left", "are you ready", "the train is late today"]


def tiny_pretrained():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import ElectraConfig, ElectraModel

    from recap_punct.encoding import SpecialIds

    words = sorted({word for sentence in SENTENCES for word in sentence.split()})
    vocab = {piece: i for i, piece in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *words])}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    config = ElectraConfig(
        vocab_size=len(vocab),
        embedding_size=32,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return ElectraModel(config), tokenizer, SpecialIds(cls=2, sep=3, pad=0)


def talk(video, count):
    marks = [{}, {0: "COMMA"}, {2: "QUESTION"}, {}]
    return [example(video, n, SENTENCES[n % 4], marks[n % 4]) for n in range(count)]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from recap_punct.export import export
    from recap_punct.train import TrainConfig, train

    folder = tmp_path_factory.mktemp("model")
    torch.manual_seed(0)
    config = TrainConfig(max_length=40, epochs=12, batch_size=8, learning_rate=1e-2)
    history = train(
        talk("a", 240),
        talk("b", 40),
        folder / "checkpoint",
        config,
        pretrained=tiny_pretrained(),
        log=lambda line: None,
    )
    assert max(row["selection"] for row in history) > 0.95
    assert max(row["utterances"]["casing"] for row in history) > 0.6  # no word is in all capitals
    export(folder / "checkpoint", folder / "full", name="tiny", data_license="MIT", quantize=False)
    return export(folder / "checkpoint", folder / "onnx", name="tiny", data_license="MIT")


def test_restores_text(model_dir):
    restorer = Restorer(model_dir)
    assert restorer("well they left") == "Well, they left."
    assert restorer("are you ready") == "Are you ready?"
    assert restorer("") == ""
    assert restorer("\n -- \n") == "\n -- \n"


def test_long_text_is_split_without_losing_words(model_dir):
    text = " ".join(SENTENCES * 50)
    restored = Restorer(model_dir)(text)
    assert restored.lower().replace(".", "").replace(",", "").replace("?", "") == text


def test_batching_does_not_change_the_labels(model_dir):
    restorer = Restorer(model_dir.parent / "full")  # 8-bit rounding depends on the batch
    texts = [sentence.split() for sentence in SENTENCES] + [(" ".join(SENTENCES * 9)).split()]
    assert restorer.label_words(texts) == [restorer.label_words([words])[0] for words in texts]


def test_very_long_word(model_dir):
    word = "x" * 5000
    assert Restorer(model_dir)(word).lower().startswith(word)


def test_command_line(model_dir, tmp_path, capsys):
    source = tmp_path / "in.txt"
    source.write_text("we like tea\n", encoding="utf-8")
    assert main(["restore", "--file", str(source), "--model", str(model_dir)]) == 0
    assert capsys.readouterr().out == "We like tea.\n"
    data = write_jsonl(tmp_path / "data.jsonl", talk("c", 12))
    report = tmp_path / "report.json"
    arguments = ["--system", f"recap={model_dir}", "--resamples", "100", "--json", str(report)]
    assert main(["benchmark", "--data", str(data), *arguments]) == 0
    assert "| tiny |" in capsys.readouterr().out
    assert json.loads(report.read_text())["utterances"]["examples"] == 12


def test_learning_from_a_teacher_and_from_recogniser_errors(model_dir, tmp_path, capsys):
    from recap_punct.corpus import Corpus
    from recap_punct.train import TrainConfig, train

    captions, taught = tmp_path / "captions.npz", tmp_path / "taught.npz"
    Corpus.from_texts([(" ".join(SENTENCES * 40)).split()]).save(captions)
    checkpoint = model_dir.parent / "checkpoint"
    assert main(["teach", str(checkpoint), "--captions", str(captions), "--out", str(taught)]) == 0
    assert "560 words" in capsys.readouterr().out
    labelled = Corpus.load(taught)
    assert labelled.ends.sum() == 160
    sounds = tmp_path / "cmudict.dict"
    sounds.write_text("tea T IY1\nthey DH EY1\nthe DH AH0\nwe W IY1\n")
    history = train(
        talk("a", 160),
        talk("b", 40),
        tmp_path / "student",
        TrainConfig(max_length=40, epochs=8, batch_size=8, learning_rate=1e-2, errors=True),
        taught=labelled,
        teacher=checkpoint,
        pronunciations=sounds,
        pretrained=tiny_pretrained(),
        log=lambda line: None,
    )
    assert max(row["selection"] for row in history) > 0.9


def test_overlapping_videos_are_refused(tmp_path):
    from recap_punct.train import TrainConfig, train

    with pytest.raises(ValueError, match="both the training and the validation"):
        train(
            talk("a", 4), talk("a", 4), tmp_path / "x", TrainConfig(), pretrained=tiny_pretrained()
        )


def test_missing_model(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RECAP_PUNCT_MODEL", raising=False)
    with pytest.raises(ModelNotFoundError, match="missing model.onnx"):
        Restorer(tmp_path)
    monkeypatch.setattr("recap_punct.download.URL", tmp_path.as_uri())
    monkeypatch.setenv("RECAP_PUNCT_CACHE", str(tmp_path / "cache"))
    assert main(["restore", "hello"]) == 1
    assert "could not download the model" in capsys.readouterr().err
