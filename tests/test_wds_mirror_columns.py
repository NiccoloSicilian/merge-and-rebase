"""The ``clip-benchmark/wds_*`` mirrors (``data/vision_loaders.py``): shard member names are renamed onto the
loader's ``image``/``label`` contract, the ImageNet-1k mirror gets real classnames rather than stringified
indices, and ``ImageNet1KWds`` resolves prompt templates."""

from __future__ import annotations

import io

import pytest
from datasets import Dataset, Features, Value
from datasets import Image as HFImage
from PIL import Image as PILImage

from merge_and_rebase.data.templates import get_templates, imagenet_template
from merge_and_rebase.data.vision_loaders import (
    _fix_special_dataset_columns,
    _imagenet1k_classnames,
)
from merge_and_rebase.eval.datasets.vision8_14_20 import _vision_spec


def _wds_split(image_column: str = "jpg", label_column: str = "cls") -> Dataset:
    """A split shaped like the mirrors: an image member, an int label, and webdataset bookkeeping."""

    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8)).save(buffer, format="JPEG")
    return Dataset.from_dict(
        {
            label_column: [0, 1],
            image_column: [buffer.getvalue()] * 2,
            "__key__": ["s0000000", "s0000001"],
            "__url__": ["hf://x/0.tar"] * 2,
        },
        features=Features(
            {
                label_column: Value("int64"),
                image_column: HFImage(),
                "__key__": Value("string"),
                "__url__": Value("string"),
            }
        ),
    )


def test_imagenet1k_mirror_is_renamed_onto_the_loader_contract() -> None:
    """Regression: the rename used to be hardcoded to FER2013, so this split raised ``KeyError: 'image'``."""

    fixed = _fix_special_dataset_columns("clip-benchmark/wds_imagenet1k", {"test": _wds_split()})

    assert set(fixed["test"].column_names) == {"image", "label"}
    row = fixed["test"][0]
    assert isinstance(row["image"], PILImage.Image)
    assert row["label"] == 0


def test_fer2013_mirror_still_works() -> None:
    fixed = _fix_special_dataset_columns("clip-benchmark/wds_fer2013", {"test": _wds_split()})

    assert set(fixed["test"].column_names) == {"image", "label"}


@pytest.mark.parametrize("image_column", ["jpg", "jpeg", "png", "webp", "img"])
def test_any_shard_extension_is_detected(image_column: str) -> None:
    """The family writes whichever extension the shards were built with; a new mirror needs no new branch."""

    fixed = _fix_special_dataset_columns("clip-benchmark/wds_other", {"test": _wds_split(image_column)})

    assert set(fixed["test"].column_names) == {"image", "label"}


def test_columns_already_named_correctly_are_left_alone() -> None:
    fixed = _fix_special_dataset_columns(
        "clip-benchmark/wds_already_fine", {"test": _wds_split("image", "label")}
    )

    assert set(fixed["test"].column_names) == {"image", "label"}


def test_a_mirror_with_no_recognizable_image_column_says_so() -> None:
    split = Dataset.from_dict({"cls": [0], "blob": [b"x"]})

    with pytest.raises(ValueError, match="no image column"):
        _fix_special_dataset_columns("clip-benchmark/wds_weird", {"test": split})


def test_non_mirror_datasets_are_untouched() -> None:
    split = _wds_split()

    fixed = _fix_special_dataset_columns("tanganke/cifar10", {"test": split})

    assert fixed["test"].column_names == split.column_names


def test_imagenet1k_classnames_are_the_real_names_in_index_order() -> None:
    """``cls`` is a plain int64, not a ClassLabel, so without an override the zero-shot head would be
    built from the strings "0".."999" -- wrong accuracy, and no error to say so."""

    names = _imagenet1k_classnames()

    assert len(names) == 1000
    assert names[0] == "tench"
    assert names[1] == "goldfish"
    assert not any(name.isdigit() for name in names)


def test_imagenet1kwds_resolves_templates() -> None:
    """Regression: the task was absent from the template map, so ``get_templates`` asserted."""

    assert get_templates("ImageNet1KWds") is imagenet_template


def test_the_mirror_task_still_points_at_the_ungated_repo() -> None:
    hf_path, hf_config, split_map = _vision_spec("ImageNet1KWds")

    assert hf_path == "clip-benchmark/wds_imagenet1k"
    assert hf_config is None
    assert split_map == {"train": "test", "test": "test"}
