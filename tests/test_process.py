# Copyright (c) 2026 Stéphane Brunner

import io
import os
import re
import shutil
import subprocess
from typing import Any

import anyio
import cv2
import nbformat
import numpy as np
import pikepdf
import pytest
import skimage.color
import skimage.io
from anyio import Path
from c2cwsgiutils.acceptance.image import check_image, check_image_file
from nbconvert.preprocessors import ExecutePreprocessor
from PIL import Image
from ruamel.yaml.main import YAML

from scan_to_paperless import add_code, process, process_utils

REGENERATE = False


def load_image(image_name) -> None:
    return cv2.imread(str(Path(__file__).parent / image_name))


def test_should_not_commit() -> None:
    assert REGENERATE is False


def test_detect_background_color() -> None:
    image = np.zeros((4, 10, 3), dtype=np.uint8)
    image[:, :3] = (10, 20, 30)
    image[:, 3:] = (250, 251, 252)
    mask = np.zeros((4, 10), dtype=np.uint8)
    mask[:, 3:] = 255

    assert process_utils.detect_background_color(image, mask) == (250, 251, 252)
    assert process_utils.detect_background_color(image, np.zeros_like(mask)) == (250, 251, 252)
    assert process_utils.detect_background_color(image) == (250, 251, 252)


@pytest.mark.asyncio
async def test_background_color_per_image() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)
    config = {
        "args": {"background_color": [1, 2, 3]},
        "images_config": {"image.png": {"background_color": [4, 5, 6]}},
    }

    context = process_utils.Context(config, {})
    context.image = image
    context.image_name = "image.png"
    assert context.get_background_color() == (4, 5, 6)

    del config["images_config"]["image.png"]["background_color"]
    context = process_utils.Context(config, {})
    context.image = image
    context.image_name = "image.png"
    assert context.get_background_color() == (1, 2, 3)

    del config["args"]["background_color"]
    context = process_utils.Context(config, {})
    context.image = image
    context.image_name = "image.png"
    assert context.get_background_color() == (10, 20, 30)
    assert config["images_config"]["image.png"]["background_color"] == [10, 20, 30]

    context = process_utils.Context(config, {})
    context.image = np.zeros((2, 2, 3), dtype=np.uint8)
    context.image_name = "image.png"
    assert context.get_background_color() == (10, 20, 30)


@pytest.mark.asyncio
async def test_autorotate_disabled() -> None:
    config = {"args": {"auto_rotate": {"enabled": False}}}
    context = process_utils.Context(config, {})
    context.image = np.zeros((2, 3, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.autorotate(context)

    assert config["images_config"]["image.png"]["auto_rotate_angle"] is None
    assert config["images_status"]["image.png"]["autorotate"] == {
        "angle_from": "none",
        "applied_angle": None,
        "status": "disabled",
        "orientation_in_degrees": None,
        "rotate": None,
        "orientation_confidence": None,
        "script": None,
        "script_confidence": None,
    }
    assert context.image.shape[:2] == (2, 3)


@pytest.mark.asyncio
async def test_autorotate_manual() -> None:
    config = {
        "args": {},
        "images_config": {"image.png": {"auto_rotate_angle": 90}},
    }
    context = process_utils.Context(config, {})
    context.image = np.zeros((2, 3, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.autorotate(context)

    assert config["images_status"]["image.png"]["autorotate"] == {
        "angle_from": "manual",
        "applied_angle": 90.0,
        "status": "ok",
        "orientation_in_degrees": None,
        "rotate": None,
        "orientation_confidence": None,
        "script": None,
        "script_confidence": None,
    }
    assert config["images_config"]["image.png"]["auto_rotate_angle"] == 90
    assert context.image.shape[:2] == (3, 2)


class _FakeTesseractProcess:
    def __init__(self, returncode: int, stdout: bytes) -> None:
        self.returncode = returncode
        self.stdout = stdout

    async def communicate(self) -> tuple[bytes, bytes]:
        return self.stdout, b""


@pytest.mark.asyncio
async def test_autorotate_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    osd_output = (
        b"Page number: 0\n"
        b"Orientation in degrees: 270\n"
        b"Rotate: 90\n"
        b"Orientation confidence: 3.85\n"
        b"Script: Latin\n"
        b"Script confidence: 4.21\n"
    )

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeTesseractProcess:
        assert args[0] == "tesseract"
        assert args[2:] == ("-", "--psm", "0", "-l", "osd")
        return _FakeTesseractProcess(0, osd_output)

    monkeypatch.setattr(process.asyncio, "create_subprocess_exec", fake_exec)

    config = {"args": {}}
    context = process_utils.Context(config, {})
    context.image = np.zeros((2, 3, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.autorotate(context)

    assert config["images_status"]["image.png"]["autorotate"] == {
        "angle_from": "detected",
        "applied_angle": 270.0,
        "status": "ok",
        "orientation_in_degrees": 270.0,
        "rotate": 90.0,
        "orientation_confidence": 3.85,
        "script": "Latin",
        "script_confidence": 4.21,
    }
    assert config["images_config"]["image.png"]["auto_rotate_angle"] == 270.0
    assert context.image.shape[:2] == (3, 2)


@pytest.mark.asyncio
async def test_autorotate_no_text(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeTesseractProcess:
        return _FakeTesseractProcess(1, b"")

    monkeypatch.setattr(process.asyncio, "create_subprocess_exec", fake_exec)

    config = {"args": {}}
    context = process_utils.Context(config, {})
    context.image = np.zeros((2, 3, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.autorotate(context)

    assert config["images_status"]["image.png"]["autorotate"] == {
        "angle_from": "none",
        "applied_angle": None,
        "status": "no_text",
        "orientation_in_degrees": None,
        "rotate": None,
        "orientation_confidence": None,
        "script": None,
        "script_confidence": None,
    }
    assert config["images_config"]["image.png"]["auto_rotate_angle"] is None
    assert context.image.shape[:2] == (2, 3)


def test_parse_tesseract_osd() -> None:
    osd = process._parse_tesseract_osd(
        "Page number: 0\n"
        "Orientation in degrees: 90\n"
        "Rotate: 270\n"
        "Orientation confidence: 1.5\n"
        "Script: Latin\n"
        "Script confidence: 2.5\n",
    )
    assert osd["Orientation in degrees"] == "90"
    assert process._osd_float(osd, "Orientation in degrees") == 90.0
    assert process._osd_float(osd, "Rotate") == 270.0
    assert process._osd_float(osd, "Orientation confidence") == 1.5
    assert osd["Script"] == "Latin"
    assert process._osd_float(osd, "Script confidence") == 2.5
    assert process._osd_float(osd, "Script") is None
    assert process._osd_float(osd, "Missing") is None


@pytest.mark.asyncio
async def test_deskew_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_determine_skew(
        image: np.ndarray[Any, np.dtype[np.uint8]], **kwargs: Any
    ) -> tuple[float | None, list[tuple[str, np.ndarray[Any, np.dtype[np.uint8]]]]]:
        return -1.5, []

    monkeypatch.setattr(process, "determine_skew_debug_images", fake_determine_skew)

    config = {"args": {}}
    context = process_utils.Context(config, {})
    context.image = np.zeros((10, 10, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.deskew(context)

    assert config["images_config"]["image.png"]["angle"] == -1.5
    deskew_status = config["images_status"]["image.png"]["deskew"]
    assert deskew_status["angle_from"] == "detected"
    assert deskew_status["detected_angle"] == -1.5
    assert deskew_status["applied_angle"] == -1.5


@pytest.mark.asyncio
async def test_deskew_not_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_determine_skew(
        image: np.ndarray[Any, np.dtype[np.uint8]], **kwargs: Any
    ) -> tuple[float | None, list[tuple[str, np.ndarray[Any, np.dtype[np.uint8]]]]]:
        return None, []

    monkeypatch.setattr(process, "determine_skew_debug_images", fake_determine_skew)

    config = {"args": {}}
    context = process_utils.Context(config, {})
    context.image = np.zeros((10, 10, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.deskew(context)

    assert config["images_config"]["image.png"]["angle"] is None
    deskew_status = config["images_status"]["image.png"]["deskew"]
    assert deskew_status["angle_from"] == "none"
    assert deskew_status["detected_angle"] is None
    assert deskew_status["applied_angle"] is None


@pytest.mark.asyncio
async def test_deskew_manual(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_determine_skew(
        image: np.ndarray[Any, np.dtype[np.uint8]], **kwargs: Any
    ) -> tuple[float | None, list[tuple[str, np.ndarray[Any, np.dtype[np.uint8]]]]]:
        msg = "The skew should not be detected"
        raise AssertionError(msg)

    monkeypatch.setattr(process, "determine_skew_debug_images", fake_determine_skew)

    config = {"args": {}, "images_config": {"image.png": {"angle": 2.5}}}
    context = process_utils.Context(config, {})
    context.image = np.zeros((10, 10, 3), dtype=np.uint8)
    context.image_name = "image.png"

    await process.deskew(context)

    assert config["images_config"]["image.png"]["angle"] == 2.5
    deskew_status = config["images_status"]["image.png"]["deskew"]
    assert deskew_status["angle_from"] == "manual"
    assert deskew_status["applied_angle"] == 2.5


def test_update_config_moves_images_status() -> None:
    config = {
        "args": {},
        "images_config": {
            "image.png": {
                "angle": 1.2,
                "status": {"size": [10, 20]},
            },
        },
    }

    process._update_config(config)

    assert config["images_status"]["image.png"]["size"] == [10, 20]
    assert config["images_config"]["image.png"]["angle"] == 1.2
    assert "status" not in config["images_config"]["image.png"]


@pytest.mark.parametrize(
    ("auto_mask", "auto_cut"),
    [(None, None), (False, True), (True, False)],
)
def test_update_config_scalar_auto_mask_cut(auto_mask: bool | None, auto_cut: bool | None) -> None:
    config = {"args": {"auto_mask": auto_mask, "auto_cut": auto_cut}}

    process._update_config(config)

    assert config["args"]["mask"] == {"enabled": bool(auto_mask)}
    assert config["args"]["cut"] == {"enabled": bool(auto_cut)}
    assert "auto_mask" not in config["args"]
    assert "auto_cut" not in config["args"]


def test_update_config_dict_auto_mask_migration() -> None:
    config = {
        "args": {
            "auto_mask": {"lower_hsv_color": [0, 0, 250]},
            "auto_cut": {"upper_hsv_color": [255, 10, 255]},
        },
    }

    process._update_config(config)

    assert config["args"]["mask"]["auto_mask"]["lower_hsv_color"] == [0, 0, 250]
    assert config["args"]["cut"]["auto_mask"]["upper_hsv_color"] == [255, 10, 255]


# @pytest.mark.skip(reason="for test")
def test_find_lines() -> None:
    lines = process.find_lines(load_image("limit-lines-1.png"), vertical=True, config={})
    assert 1821 in [line[0] for line in lines]


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_find_limit_contour() -> None:
    context = process_utils.Context({"args": {}}, {})
    context.image = load_image("limit-contour-1.png")
    contours = await process.find_contours(context.image, context, "limit", {})
    limits = process.find_limit_contour(context.image, vertical=True, contours=contours)
    assert limits == [1589]


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_crop() -> None:
    image = load_image("image-1.png")
    root_folder = Path("/results/crop")
    await root_folder.mkdir(parents=True, exist_ok=True)
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.crop_image(image, 100, 0, 100, 300, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "crop-1.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.crop_image(image, 0, 100, 300, 100, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "crop-2.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(
            process_utils.crop_image(image, 100, -100, 100, 200, (255, 255, 255)),
            cv2.COLOR_BGR2RGB,
        ),
        str(Path(__file__).parent / "crop-3.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(
            process_utils.crop_image(image, -100, 100, 200, 100, (255, 255, 255)),
            cv2.COLOR_BGR2RGB,
        ),
        str(Path(__file__).parent / "crop-4.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.crop_image(image, 100, 200, 100, 200, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "crop-5.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.crop_image(image, 200, 100, 200, 100, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "crop-6.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_rotate() -> None:
    image = load_image("image-1.png")
    root_folder = Path("/results/rotate")
    await root_folder.mkdir(parents=True, exist_ok=True)
    image = process_utils.crop_image(image, 0, 50, 300, 200, (255, 255, 255))
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.rotate_image(image, 10, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "rotate-1.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.rotate_image(image, -10, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "rotate-2.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.rotate_image(image, 90, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "rotate-3.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.rotate_image(image, -90, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "rotate-4.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.rotate_image(image, 270, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "rotate-4.expected.png"),
        generate_expected_image=REGENERATE,
    )
    check_image(
        str(root_folder),
        cv2.cvtColor(process_utils.rotate_image(image, 180, (255, 255, 255)), cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "rotate-5.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


def init_test() -> None:
    os.environ["PROGRESS"] = "FALSE"
    os.environ["TIME"] = "TRUE"
    os.environ["SCAN_CODES_FOLDER"] = "/results"
    shutil.copyfile(str(Path(__file__).parent / "mask.png"), "/results/mask.png")


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("type_", "limit", "cut_white"),
    [
        pytest.param(
            "lines",
            {"name": "VL2", "type": "line detection", "value": 979, "vertical": True, "margin": 0},
            240,
            id="lines",
        ),
        pytest.param(
            "contour",
            {"name": "VC0", "type": "contour detection", "value": 864, "vertical": True, "margin": 0},
            200,
            id="contour",
        ),
    ],
)
async def test_assisted_split_full(type_, limit, cut_white) -> None:
    init_test()
    #    os.environ['PROGRESS'] = 'TRUE'
    root_folder = Path(f"/results/assisted-split-full-{type_}")
    await root_folder.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        str(Path(__file__).parent / f"limit-{type_}-all-1.png"),
        str(root_folder / "image-1.png"),
    )
    config = {
        "args": {
            "assisted_split": True,
            "tesseract": {
                "enabled": False,
            },
            "deskew": {
                "num_angles": 179,
            },
            "crop": {"contour": {"threshold_block_size": 20, "threshold_value_c": 20}},
            "cut_white": cut_white,
            "auto_rotate": {"enabled": False},
        },
    }
    step = {
        "sources": ["image-1.png"],
    }
    config_file_name = str(root_folder / "config.yaml")
    print("Starting transform")
    step = await process.transform(config, step, config_file_name, root_folder)
    print("End of transform")
    assert step["name"] == "split"
    images = step["sources"]
    assert len(images) == 1
    assert Path(images[0]).name == Path(config["assisted_split"][0]["image"]).name
    print(f"Compare '{images[0]}' with expected image 'assisted-split-{type_}-1.expected.png'.")
    check_image_file(
        str(root_folder),
        images[0],
        str(Path(__file__).parent / f"assisted-split-{type_}-1.expected.png"),
        generate_expected_image=REGENERATE,
    )
    limits = [item for item in config["assisted_split"][0]["limits"] if item["vertical"]]
    assert not [item for item in limits if item["name"] == "C"], "We shouldn't have center limit"
    limits = [item for item in limits if item["name"] == limit["name"]]
    assert limits == [limit], limits
    config["assisted_split"][0]["limits"] = limits
    print("Starting split")
    step = await process.split(config, step, root_folder)
    print("End of split")
    assert len(step["sources"]) == 2
    assert step["name"] == "finalize"
    print(f"Compare '{step['sources'][0]}' with expected image 'assisted-split-{type_}-3.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][0],
        str(Path(__file__).parent / f"assisted-split-{type_}-3.expected.png"),
        generate_expected_image=REGENERATE,
    )
    print(f"Compare '{step['sources'][1]}' with expected image 'assisted-split-{type_}-4.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][1],
        str(Path(__file__).parent / f"assisted-split-{type_}-4.expected.png"),
        generate_expected_image=REGENERATE,
    )
    print("Starting finalize")
    await process.finalize(config, step, root_folder)
    print("End of finalize")
    pdfinfo = process.output(
        ["pdfinfo", str(Path("/results") / f"{root_folder.name}.pdf")],
    ).split("\n")
    regex = re.compile(r"([a-zA-Z ]+): +(.*)")
    pdfinfo = [regex.match(e) for e in pdfinfo]
    pdfinfo = dict([e.groups() for e in pdfinfo if e is not None])
    assert pdfinfo["Pages"] == "2"
    await process.call(
        [
            "gm",
            "convert",
            str(Path("/results") / f"{root_folder.name}.pdf"),
            "+adjoin",
            str(Path("/results") / f"{root_folder.name}.png"),
        ],
    )
    print(
        f"Compare '{Path('/results') / f'{root_folder.name}.png'!s}' with expected image 'assisted-split-{type_}-5.expected.png'.",
    )
    check_image_file(
        str(root_folder),
        str(Path("/results") / f"{root_folder.name}.png"),
        str(Path(__file__).parent / f"assisted-split-{type_}-5.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_assisted_split_join_full() -> None:
    init_test()
    #    os.environ['PROGRESS'] = 'TRUE'
    root_folder = Path("/results/assisted-split-join-full")
    await root_folder.mkdir(parents=True, exist_ok=True)

    for number in (1, 2):
        shutil.copyfile(
            str(Path(__file__).parent / f"split-join-{number}.png"),
            str(root_folder / f"image-{number}.png"),
        )

    config = {
        "args": {
            "assisted_split": True,
            "level": {"value": True},
            "tesseract": {"enabled": False},
            "deskew": {"num_angles": 179},
        },
        "destination": str(root_folder / "final.pdf"),
    }
    step = {
        "sources": ["image-1.png", "image-2.png"],
    }
    config_file_name = root_folder / "config.yaml"
    step = await process.transform(config, step, str(config_file_name), root_folder)
    assert step["name"] == "split"
    images = step["sources"]
    assert len(images) == 2
    assert Path(images[0]).name == Path(config["assisted_split"][0]["image"]).name
    for number, elements in enumerate(
        [
            ({"value": 738, "vertical": True, "margin": 0}, ["-", "1.2"]),
            ({"value": 3300, "vertical": True, "margin": 0}, ["1.1", "-"]),
        ],
    ):
        limit, destinations = elements
        config["assisted_split"][number]["limits"] = [limit]
        config["assisted_split"][number]["destinations"] = destinations
    step = await process.split(config, step, root_folder)
    assert step["name"] == "finalize"
    assert len(step["sources"]) == 1
    print(f"Compare '{step['sources'][0]}' with expected image 'assisted-split-join-1.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][0],
        str(Path(__file__).parent / "assisted-split-join-1.expected.png"),
        generate_expected_image=REGENERATE,
    )

    await process.finalize(config, step, root_folder)
    pdfinfo = process.output(
        ["pdfinfo", str(Path("/results") / f"{root_folder.name}.pdf")],
    ).split("\n")
    regex = re.compile(r"([a-zA-Z ]+): +(.*)")
    pdfinfo = [regex.match(e) for e in pdfinfo]
    pdfinfo = dict([e.groups() for e in pdfinfo if e is not None])
    assert pdfinfo["Pages"] == "1"
    await process.call(
        [
            "gm",
            "convert",
            str(Path("/results") / f"{root_folder.name}.pdf"),
            "+adjoin",
            str(Path("/results") / f"{root_folder.name}.png"),
        ],
    )
    print(
        f"Compare '{Path('/results') / f'{root_folder.name}.png'!s}' with expected image 'assisted-split-join-2.expected.png'.",
    )
    check_image_file(
        str(root_folder),
        str(Path("/results") / f"{root_folder.name}.png"),
        str(Path(__file__).parent / "assisted-split-join-2.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_assisted_split_booth() -> None:
    init_test()
    #    os.environ['PROGRESS'] = 'TRUE'
    root_folder = Path("/results/assisted-split-booth")
    await root_folder.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        str(Path(__file__).parent / "image-1.png"),
        str(root_folder / "image-1.png"),
    )

    config = {
        "args": {
            "assisted_split": True,
            "level": {"value": False},
            "crop": {
                "enabled": False,
            },
            "tesseract": {
                "enabled": False,
            },
        },
        "destination": str(root_folder / "final.pdf"),
        "assisted_split": [
            {
                "image": str(root_folder / "image-1.png"),
                "source": str(Path(__file__).parent / "image-1.png"),
                "limits": [
                    {"value": 150, "vertical": True, "margin": 0},
                    {"value": 150, "vertical": False, "margin": 0},
                ],
                "destinations": ["1", "2", "3", "4"],
            },
        ],
    }
    step = {
        "name": "split",
        "sources": ["image-1.png"],
    }
    step = await process.split(config, step, root_folder)
    assert step["name"] == "finalize"
    assert len(step["sources"]) == 4
    print(f"Compare '{step['sources'][0]}' with expected image 'assisted-split-booth-1.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][0],
        str(Path(__file__).parent / "assisted-split-booth-1.expected.png"),
        generate_expected_image=REGENERATE,
    )
    print(f"Compare '{step['sources'][1]}' with expected image 'assisted-split-booth-2.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][1],
        str(Path(__file__).parent / "assisted-split-booth-2.expected.png"),
        generate_expected_image=REGENERATE,
    )
    print(f"Compare '{step['sources'][2]}' with expected image 'assisted-split-booth-3.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][2],
        str(Path(__file__).parent / "assisted-split-booth-3.expected.png"),
        generate_expected_image=REGENERATE,
    )
    print(f"Compare '{step['sources'][3]}' with expected image 'assisted-split-booth-4.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][3],
        str(Path(__file__).parent / "assisted-split-booth-4.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
@pytest.mark.parametrize("progress", ["FALSE", "TRUE"])
async def test_full(progress) -> None:
    init_test()
    os.environ["PROGRESS"] = progress
    root_folder = Path(f"/results/full-{progress}")
    await root_folder.mkdir(parents=True, exist_ok=True)
    config = {
        "args": {"level": {"value": 15}, "cut_white": 200},
        "images": [str(Path(__file__).parent / "all-1.png")],
    }
    step = {"sources": [str(Path(__file__).parent / "all-1.png")]}
    step = await process.transform(config, step, "/tmp/test-config.yaml", root_folder)  # noqa: S108

    image_config = config["images_config"]["all-1.png"]
    image_status = config["images_status"]["all-1.png"]
    assert image_config["background_color"] == [255, 255, 255]
    assert "angle" in image_config
    assert "auto_rotate_angle" in image_config
    assert len(image_status["size"]) == 2
    assert image_status["size"][0] > 0
    assert image_status["size"][1] > 0
    assert len(image_status["histogram"]["text"]) == 32
    assert image_status["histogram"]["current"]["cut_white"] == 200
    assert "cut_black" in image_status["histogram"]["suggested"]
    assert "page_white" in image_status["auto_mask_hsv"]["suggestions"]
    assert "deskew" in image_status

    assert len(step["sources"]) == 1
    print(f"Compare '{step['sources'][0]}' with expected image 'all-1.expected.png'.")
    check_image_file(
        str(root_folder),
        step["sources"][0],
        str(Path(__file__).parent / "all-1.expected.png"),
        generate_expected_image=REGENERATE,
    )

    if progress == "TRUE":
        assert await (root_folder / "1-level/all-1.png").exists()
    else:
        assert not await (root_folder / "1-level").exists()

    assert step["name"] == "finalize"
    await process.finalize(config, step, root_folder)

    pdf_filename = str(Path("/results") / f"{root_folder.name}.pdf")

    creator_scan_tp_paperless_re = re.compile(r"^Scan to Paperless 1.[0-9]+.[0-9]+\+[0-9]+$")
    creator_tesseract_re = re.compile(r"^Tesseract [0-9]+.[0-9]+.[0-9]+$")
    with pikepdf.open(pdf_filename) as pdf_, pdf_.open_metadata() as meta:
        creator = meta["{http://purl.org/dc/elements/1.1/}creator"]
        assert len(creator) == 2, creator
        assert creator_scan_tp_paperless_re.match(creator[0]), creator
        assert creator_tesseract_re.match(creator[1]), creator

    pdfinfo = process.output(["pdfinfo", pdf_filename]).split("\n")
    regex = re.compile(r"([a-zA-Z ]+): +(.*)")
    pdfinfo = [regex.match(e) for e in pdfinfo]
    pdfinfo = dict([e.groups() for e in pdfinfo if e is not None])
    assert pdfinfo["Pages"] == "1"
    await process.call(
        [
            "gm",
            "convert",
            str(Path("/results") / f"{root_folder.name}.pdf"),
            "+adjoin",
            str(Path("/results") / f"{root_folder.name}.png"),
        ],
    )
    print(
        f"Compare '{Path('/results') / f'{root_folder.name}.png'!s}' with expected image 'all-2.expected.png'.",
    )
    check_image_file(
        str(root_folder),
        str(Path("/results") / f"{root_folder.name}.png"),
        str(Path(__file__).parent / "all-2.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_credit_card_full() -> None:
    init_test()
    #    os.environ['PROGRESS'] = 'TRUE'
    root_folder = Path("/results/credit-card")
    await root_folder.mkdir(parents=True, exist_ok=True)
    config = {
        "args": {
            "append_credit_card": True,
            "deskew": {"num_angles": 179},
            "cut_white": 200,
            "mask": {"auto_mask": {"sam3": {"enabled": False}}},
            "auto_rotate": {"enabled": False},
        },
    }
    step = {
        "sources": [
            str(Path(__file__).parent / "credit-card-1.png"),
            str(Path(__file__).parent / "credit-card-2.png"),
        ],
    }
    step = await process.transform(config, step, "/tmp/test-config.yaml", root_folder)  # noqa: S108
    assert len(step["sources"]) == 2
    assert step["name"] == "finalize"
    await process.finalize(config, step, root_folder)
    pdfinfo = process.output(
        ["pdfinfo", str(Path("/results") / f"{root_folder.name}.pdf")],
    ).split("\n")
    regex = re.compile(r"([a-zA-Z ]+): +(.*)")
    pdfinfo = [regex.match(e) for e in pdfinfo]
    pdfinfo = dict([e.groups() for e in pdfinfo if e is not None])
    assert pdfinfo["Pages"] == "1"
    await process.call(
        [
            "gm",
            "convert",
            str(Path("/results") / f"{root_folder.name}.pdf"),
            "+adjoin",
            str(Path("/results") / f"{root_folder.name}.png"),
        ],
    )
    print(
        f"Compare '{Path('/results') / f'{root_folder.name}.png'!s}' with expected image 'credit-card-1.expected.png'.",
    )
    check_image_file(
        str(root_folder),
        str(Path("/results") / f"{root_folder.name}.png"),
        str(Path(__file__).parent / "credit-card-1.expected.png"),
        generate_expected_image=REGENERATE,
    )
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_empty() -> None:
    init_test()
    #    os.environ['PROGRESS'] = 'TRUE'
    root_folder = Path("/results/empty")
    await root_folder.mkdir(parents=True, exist_ok=True)
    config = {
        "args": {
            "level": {"value": True},
            "mask": {"auto_mask": {"sam3": {"enabled": False}}},
        },
    }
    step = {
        "sources": [
            str(Path(__file__).parent / "empty.png"),
        ],
    }
    step = await process.transform(config, step, "/tmp/test-config.yaml", root_folder)  # noqa: S108
    assert len(step["sources"]) == 0
    assert step["name"] == "finalize"
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_not_empty_spaced_lines() -> None:
    """Test that a page with spaced-out lines detected as separate boxes is not empty."""
    init_test()
    root_folder = Path("/results/spaced-lines")
    await root_folder.mkdir(parents=True, exist_ok=True)
    image = np.full((3508, 2480, 3), 255, dtype=np.uint8)
    for line in range(10):
        y = 400 + line * 300
        image[y : y + 20, 200:800] = 0
    source_path = root_folder / "source.png"
    assert cv2.imwrite(str(source_path), image)
    config = {
        "args": {
            "level": {"value": True},
            "mask": {"auto_mask": {"sam3": {"enabled": False}}},
        },
    }
    step = {"sources": [str(source_path)]}
    step = await process.transform(config, step, "/tmp/test-config.yaml", root_folder)  # noqa: S108
    assert len(step["sources"]) == 1
    assert step["name"] == "finalize"
    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
@pytest.mark.flaky(reruns=1)
@pytest.mark.parametrize(
    ("test", "args"),
    [pytest.param("600", {"dpi": 600, "deskew": {"num_angles": 179}}, id="600")],
)
async def test_custom_process(test: str, args: dict[str, Any]) -> None:
    init_test()
    root_folder = Path("/results/600")
    await root_folder.mkdir(parents=True, exist_ok=True)
    config = {"args": args}
    step = {"sources": [str(Path(__file__).parent / f"{test}.png")]}
    step = await process.transform(config, step, "/tmp/test-config.yaml", root_folder)  # noqa: S108
    assert len(step["sources"]) == 1
    try:
        print(f"Compare '{step['sources'][0]}' with expected image '{test}.expected.png'.")
        check_image_file(
            str(root_folder),
            step["sources"][0],
            str(Path(__file__).parent / f"{test}.expected.png"),
            generate_expected_image=REGENERATE,
        )
    except ValueError:
        print(f"Compare '{step['sources'][0]}' with expected image '{test}-bis.expected.png'.")
        check_image_file(
            str(root_folder),
            step["sources"][0],
            str(Path(__file__).parent / f"{test}-bis.expected.png"),
            generate_expected_image=REGENERATE,
        )

    shutil.rmtree(root_folder)


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["qrcode", "qrbill", "qrbill2"])
async def test_qr_code(name) -> None:
    init_test()
    await add_code.add_codes(Path(__file__).parent / f"{name}.pdf", Path(f"/results/{name}.pdf"))
    root_folder = Path("/results/qrcode")
    for page in range(2):
        subprocess.run(  # noqa: S603, ASYNC221
            [  # noqa: S607
                "gm",
                "convert",
                "-density",
                "150",
                f"/results/{name}.pdf[{page}]",
                f"/results/{name}-{page}.png",
            ],
            check=True,
        )

    for page in range(2):
        image = skimage.io.imread(f"/results/{name}-{page}.png")
        if len(image.shape) == 2:
            image = skimage.color.gray2rgb(image)

        check_image(
            str(root_folder),
            image,
            str(Path(__file__).parent / f"{name}-{page}.expected.png"),
            generate_expected_image=REGENERATE,
        )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_qr_code_metadata() -> None:
    init_test()
    await add_code.add_codes(Path(__file__).parent / "qrbill.pdf", Path("/results/qrbill.pdf"))

    with pikepdf.open("/results/qrbill.pdf") as pdf:

        def as_text(value: object) -> str:
            if isinstance(value, pikepdf.Array):
                return "".join(str(item) for item in value)

            return str(value)

        for k, v in {
            "/Title": "qrbill",
            "/CreationDate": "D:20220720213803",
            "/ModDate": "D:20220720213803",
            "/Producer": "GraphicsMagick 1.3.38 2022-03-26 Q16 http://www.GraphicsMagick.org/",
        }.items():
            assert as_text(pdf.docinfo[k]) == v
        with pdf.open_metadata() as meta:
            assert (
                meta.get("{http://purl.org/dc/elements/1.1/}description") == """QR code [0]
SPC
0200
1
CH3908704016075473007
K
Robert Schneider AG
Rue du Lac 1268
2501 Biel


CH







5923.50
CHF
K
Pia-Maria Rutschmann-Schnyder
Grosse Marktgasse 28
9400 Rorschach


CH
SCOR
RF9720200227JS
20200227JS- - """
                """
EPD

"""
            )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_multi_code() -> None:
    init_test()
    await add_code.add_codes(
        Path(__file__).parent / "qrbill-multi.pdf",
        Path("/results/qrbill-multi.pdf"),
    )
    root_folder = Path("/results/qrcode")
    for page in range(3):
        subprocess.run(  # noqa: S603, ASYNC221
            [  # noqa: S607
                "gm",
                "convert",
                "-density",
                "150",
                f"/results/qrbill-multi.pdf[{page}]",
                f"/results/qrbill-multi-{page}.png",
            ],
            check=True,
        )
    for page in range(3):
        image = skimage.io.imread(f"/results/qrbill-multi-{page}.png")
        if len(image.shape) == 2:
            image = skimage.color.gray2rgb(image)

        check_image(
            str(root_folder),
            image,
            str(Path(__file__).parent / f"qrbill-multi-{page}.expected.png"),
            generate_expected_image=REGENERATE,
        )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_tiff_jupyter() -> None:
    init_test()
    root_folder = Path("/results/tiff")
    source_folder = root_folder / "source"
    await source_folder.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        str(Path(__file__).parent / "image-1.tiff"),
        str(source_folder / "image-1.tiff"),
    )

    config = {
        "args": {},
        "destination": str(root_folder / "final.pdf"),
    }
    step = {
        "sources": ["source/image-1.tiff"],
    }
    config_file_name = str(root_folder / "config.yaml")
    step = await process.transform(config, step, config_file_name, root_folder)
    assert step["sources"] == ["/results/tiff/image-1.png"]
    tiff_files = [path async for path in root_folder.rglob("*.tiff")]
    assert tiff_files == [root_folder / "source/image-1.tiff"]

    nb = nbformat.reads(
        await Path("/results/tiff/jupyter/jupyter.ipynb").read_text(encoding="utf-8"),
        as_version=4,
    )
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": "/results/tiff/jupyter/"}})


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
@pytest.mark.flaky(reruns=3, only_rerun="ValueError")
@pytest.mark.parametrize(
    ("name", "config"),
    [
        pytest.param("default", {"sam3": {"enabled": False}}, id="default"),
        pytest.param(
            "inverse",
            {
                "lower_hsv_color": [0, 0, 108],
                "upper_hsv_color": [255, 10, 148],
                "inverse_mask": True,
                "de_noise_size": 20,
                "sam3": {"enabled": False},
            },
            id="inverse",
        ),
        pytest.param(
            "no-morphology",
            {"de_noise_morphology": False, "de_noise_size": 20, "sam3": {"enabled": False}},
            id="no-morphology",
        ),
        pytest.param(
            "inverse-no-morphology",
            {
                "lower_hsv_color": [0, 0, 108],
                "upper_hsv_color": [255, 10, 148],
                "inverse_mask": True,
                "de_noise_morphology": False,
                "de_noise_size": 20,
                "sam3": {"enabled": False},
            },
            id="inverse-no-morphology",
        ),
    ],
)
async def test_auto_mask(config, name) -> None:
    init_test()
    context = process_utils.Context({"args": {"mask": {"auto_mask": config}}}, {})
    context.image = cv2.imread(str(Path(__file__).parent / "auto-mask-source.png"))
    await context.init_mask()
    check_image(
        "/results/",
        cv2.cvtColor(context.mask, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / f"auto_mask-{name}.expected.png"),
        generate_expected_image=REGENERATE,
    )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_auto_mask_combine() -> None:
    init_test()
    context = process_utils.Context({"args": {"mask": {"auto_mask": {"sam3": {"enabled": False}}}}}, {})
    context.image = cv2.imread(str(Path(__file__).parent / "auto-mask-source.png"))
    context.root_folder = Path(__file__).parent / "auto-mask-other"
    context.image_name = "image.png"
    await context.init_mask()
    check_image(
        "/results/",
        cv2.cvtColor(context.mask, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "auto_mask_combine.expected.png"),
        generate_expected_image=REGENERATE,
    )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_auto_cut() -> None:
    init_test()
    context = process_utils.Context(
        {"args": {"cut": {"auto_mask": {"sam3": {"enabled": False}}}, "background_color": [255, 0, 0]}}, {}
    )
    context.image = cv2.imread(str(Path(__file__).parent / "auto-mask-source.png"))
    await context.do_initial_cut()
    check_image(
        "/results/",
        cv2.cvtColor(context.image, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "auto_cut.expected.png"),
        generate_expected_image=REGENERATE,
    )


@pytest.mark.asyncio
async def test_auto_cut_background_color() -> None:
    image = np.full((100, 100, 3), (128, 128, 128), dtype=np.uint8)
    image[25:75, 25:75] = (255, 255, 255)
    config = {
        "args": {
            "cut": {
                "auto_mask": {
                    "sam3": {"enabled": False},
                    "de_noise_size": 5,
                    "buffer_size": 5,
                },
            },
        },
    }
    context = process_utils.Context(config, {})
    context.image = image
    context.image_name = "image.png"

    await context.do_initial_cut()

    # The background color is detected from the paper (the kept area), not from the cut area
    assert config["images_config"]["image.png"]["background_color"] == [255, 255, 255]
    assert context.image[0, 0].tolist() == [255, 255, 255]
    assert context.image[50, 50].tolist() == [255, 255, 255]


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_sam3_page_mask() -> None:
    """Test SAM3 mask generation on a synthetic page image."""
    pytest.importorskip("transformers")
    init_test()
    context = process_utils.Context(
        {
            "args": {
                "mask": {
                    "auto_mask": {
                        "sam3": {
                            "enabled": True,
                        },
                    },
                },
            },
        },
        {},
    )
    context.image = cv2.imread(str(Path(__file__).parent / "sam-page.png"))
    assert context.image is not None
    await context.init_mask()
    assert context.mask is not None
    check_image(
        "/results/",
        cv2.cvtColor(context.mask, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "sam-page.expected.png"),
        generate_expected_image=REGENERATE,
    )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_sam3_ticket_mask() -> None:
    """Test SAM3 mask generation on a synthetic ticket image."""
    pytest.importorskip("transformers")
    init_test()
    context = process_utils.Context(
        {
            "args": {
                "mask": {
                    "auto_mask": {
                        "sam3": {
                            "enabled": True,
                        },
                    },
                },
            },
        },
        {},
    )
    context.image = cv2.imread(str(Path(__file__).parent / "sam-ticket.png"))
    assert context.image is not None
    await context.init_mask()
    assert context.mask is not None
    check_image(
        "/results/",
        cv2.cvtColor(context.mask, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "sam-ticket.expected.png"),
        generate_expected_image=REGENERATE,
    )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_sam3_cut() -> None:
    """Test SAM3 cut mask generation."""
    pytest.importorskip("transformers")
    init_test()
    context = process_utils.Context(
        {
            "args": {
                "cut": {
                    "enabled": True,
                    "auto_mask": {
                        "sam3": {
                            "enabled": True,
                        },
                    },
                },
                "background_color": [255, 0, 0],
            },
        },
        {},
    )
    context.image = cv2.imread(str(Path(__file__).parent / "sam-page.png"))
    assert context.image is not None
    await context.do_initial_cut()
    check_image(
        "/results/",
        cv2.cvtColor(context.image, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "sam-page.cut.expected.png"),
        generate_expected_image=REGENERATE,
    )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_color_cut() -> None:
    init_test()
    context = process_utils.Context({"args": {"cut_white": 200}}, {})
    context.image = cv2.imread(str(Path(__file__).parent / "white-cut.png"))
    await process.color_cut(context)
    cv2.imwrite("/results/white-cut.actual.png", context.image)
    check_image(
        "/results/",
        cv2.cvtColor(context.image, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "white-cut.expected.png"),
        generate_expected_image=REGENERATE,
    )


@pytest.mark.asyncio
async def test_fold() -> None:
    init_test()
    image = cv2.imread(str(Path(__file__).parent / "fold-anonymized.png"))
    assert image is not None
    detection = process_utils.detect_fold(image, None, {}, px_per_mm=9.45)
    assert detection is not None
    corrected = process_utils.remove_fold(image, detection, None, {}, px_per_mm=9.45)
    check_image(
        "/results/",
        cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB),
        str(Path(__file__).parent / "fold-anonymized.expected.png"),
        generate_expected_image=REGENERATE,
    )


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_histogram() -> None:
    init_test()
    context = process_utils.Context(
        {
            "args": {
                "level": {"value": True, "min": 10, "max": 90},
                "cut_black": 20,
                "cut_white": 200,
            },
        },
        {},
    )
    context.image = cv2.imread(str(Path(__file__).parent / "limit-contour-all-1.png"))
    context.image_name = "histogram.png"
    context.root_folder = Path("/tmp")  # noqa: S108
    await process.histogram(context)
    print("Compare '/results/histogram/histogram.png' with expected image 'histogram.expected.png'.")
    check_image_file(
        "/results/histogram/",
        str(Path("/tmp") / "histogram" / "histogram.png"),  # noqa: S108
        str(Path(__file__).parent / "histogram.expected.png"),
        generate_expected_image=REGENERATE,
    )
    print("Compare '/results/histogram/log-histogram.png' with expected image 'histogram-log.expected.png'.")
    check_image_file(
        "/results/histogram/",
        str(Path("/tmp") / "histogram" / "log-histogram.png"),  # noqa: S108
        str(Path(__file__).parent / "histogram-log.expected.png"),
        generate_expected_image=REGENERATE,
    )


@pytest.mark.asyncio
async def test_ensure_scan_agents_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_file = Path(process.__file__).parent / "AGENTS.md"
    source_content = await source_file.read_text(encoding="utf-8")

    destination_folder = Path(str(tmp_path))
    monkeypatch.setenv("SCAN_SOURCE_FOLDER", str(destination_folder))

    destination_file = destination_folder / "AGENTS.md"
    assert not await destination_file.exists()

    await process.ensure_scan_agents_file()

    assert await destination_file.exists()
    assert await destination_file.read_text(encoding="utf-8") == source_content


@pytest.mark.asyncio
async def test_ensure_scan_agents_file_overwrite(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_file = Path(process.__file__).parent / "AGENTS.md"
    source_content = await source_file.read_text(encoding="utf-8")

    destination_folder = Path(str(tmp_path))
    monkeypatch.setenv("SCAN_SOURCE_FOLDER", str(destination_folder))

    destination_file = destination_folder / "AGENTS.md"
    await destination_file.write_text("old content", encoding="utf-8")

    await process.ensure_scan_agents_file()

    assert await destination_file.read_text(encoding="utf-8") == source_content


@pytest.mark.asyncio
async def test_external_decorator_with_dither() -> None:
    """Test the external decorator with the dither function (if gm is available)."""
    init_test()

    # Check if gm (GraphicsMagick) is available
    if shutil.which("gm") is None:
        pytest.skip("GraphicsMagick (gm) not available - skipping dither test")

    # Test with dither enabled
    context = process_utils.Context(
        {
            "args": {
                "dither": {"enabled": True},
            },
        },
        {},
    )
    context.image = cv2.imread(str(Path(__file__).parent / "image-1.png"))
    context.image_name = "test_dither.png"
    context.root_folder = Path("/tmp")  # noqa: S108

    # Call dither function - it's wrapped by @Process so returns None
    result = await process.dither(context)

    # The @Process wrapper returns None but may update context.image
    assert result is None
    # The image should have been processed (could be same or different)
    assert context.image is not None

    # Test with dither disabled - should return early
    context_disabled = process_utils.Context(
        {
            "args": {
                "dither": {"enabled": False},
            },
        },
        {},
    )
    context_disabled.image = cv2.imread(str(Path(__file__).parent / "image-1.png"))
    result_disabled = await process.dither(context_disabled)
    # When disabled, dither should return None (and not process the image)
    assert result_disabled is None


@pytest.mark.asyncio
async def test_external_decorator_empty_output() -> None:
    """Test the external decorator when the external tool doesn't create output."""

    # Create a dummy external function that deletes the destination file
    @process.external
    async def dummy_no_output(context: process_utils.Context, source: str, destination: str) -> None:
        """Dummy function that removes the destination file to simulate missing output."""
        # Delete the destination file to trigger FileNotFoundError path
        await anyio.Path(destination).unlink()

    context = process_utils.Context({"args": {}}, {})
    context.image = cv2.imread(str(Path(__file__).parent / "image-1.png"))

    # Call the dummy function - should return None when no output is created
    result = await dummy_no_output(context)
    assert result is None


@pytest.mark.asyncio
async def test_external_decorator_empty_file() -> None:
    """Test the external decorator when the external tool creates an empty file."""

    # Create a dummy external function that creates an empty file
    @process.external
    async def dummy_empty_file(context: process_utils.Context, source: str, destination: str) -> None:
        """Dummy function that creates an empty file."""
        async with await anyio.open_file(destination, "wb") as _:
            # Write nothing - create empty file
            pass

    context = process_utils.Context({"args": {}}, {})
    context.image = cv2.imread(str(Path(__file__).parent / "image-1.png"))

    # Call the dummy function - should return None when empty file is created
    result = await dummy_empty_file(context)
    assert result is None


@pytest.mark.asyncio
async def test_external_decorator_valid_output() -> None:
    """Test the external decorator with a valid external tool that produces output."""

    # Create a dummy external function that copies the source to destination
    @process.external
    async def dummy_copy(context: process_utils.Context, source: str, destination: str) -> None:
        """Dummy function that copies source to destination."""
        async with await anyio.open_file(source, "rb") as src:
            content = await src.read()
        async with await anyio.open_file(destination, "wb") as dst:
            await dst.write(content)

    context = process_utils.Context({"args": {}}, {})
    context.image = cv2.imread(str(Path(__file__).parent / "image-1.png"))

    # Call the dummy function - should return a valid decoded image
    result = await dummy_copy(context)
    assert result is not None
    assert isinstance(result, type(context.image))  # Should be same type as input (numpy array)
    assert result.shape == context.image.shape  # Should have same dimensions


# @pytest.mark.skip(reason="for test")
@pytest.mark.asyncio
async def test_draw_mask_overlay() -> None:
    """Test the draw_mask_overlay function."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:, :] = [255, 255, 255]
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 255

    overlay = process.draw_mask_overlay(image, mask)

    assert overlay.shape == image.shape
    assert overlay.dtype == image.dtype

    # Pixel inside mask should differ from original due to green overlay
    assert not np.array_equal(overlay[50, 50], image[50, 50])
    # Pixel outside mask should remain unchanged
    assert np.array_equal(overlay[0, 0], image[0, 0])


def test_get_sam_test_overlay_mask() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 255

    assert np.array_equal(process.get_sam_test_overlay_mask(mask, inverse=False), mask)

    inverse = process.get_sam_test_overlay_mask(mask, inverse=True)
    assert inverse[3, 3] == 0
    assert inverse[0, 0] == 255


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("test_name", "test_config"),
    [
        pytest.param("page", {"prompt": "document"}, id="page"),
        pytest.param("ticket", {"prompt": "receipt", "threshold": 0.3}, id="ticket"),
    ],
)
async def test_sam_test(test_name: str, test_config: dict[str, Any]) -> None:
    """Test SAM test configuration execution with cache."""
    pytest.importorskip("transformers")
    init_test()
    root_folder = Path("/tmp/sam-test-output")  # noqa: S108
    if await root_folder.exists():
        shutil.rmtree(str(root_folder))

    context = process_utils.Context(
        {"args": {"sam_test": {test_name: test_config}}},
        {},
        root_folder=root_folder,
    )
    context.image = cv2.imread(str(Path(__file__).parent / "sam-page.png"))
    assert context.image is not None
    context.image_name = "sam-page.png"

    sam_test_configs = context.config["args"].get("sam_test", {})
    for sam_test_name, sam_test_cfg in sam_test_configs.items():
        if not sam_test_cfg.get("enabled", True):
            continue
        prompt = sam_test_cfg.get("prompt", "document")
        threshold = sam_test_cfg.get("threshold", 0.5)
        scale = sam_test_cfg.get("scale", 4)
        subfolder = process_utils.get_sam3_test_cache_subfolder(
            sam_test_name,
            (prompt, scale, threshold),
        )

        await process_utils.save_sam3_test_metadata(
            root_folder,
            subfolder,
            sam_test_name,
            sam_test_cfg,
            output_folder=root_folder / sam_test_name,
        )

        # First run: run inference and save to cache
        image_rgb = cv2.cvtColor(context.image, cv2.COLOR_BGR2RGB)
        mask = await anyio.to_thread.run_sync(
            process_utils.run_sam3_inference,
            Image.fromarray(image_rgb, mode="RGB"),
            prompt,
            threshold,
            scale,
        )

        await process_utils.save_sam3_cache(
            root_folder,
            context.image_name,
            prompt,
            scale,
            threshold,
            mask,
            subfolder=subfolder,
        )

        # Verify cache files exist
        mask_path, yaml_path = process_utils.get_sam3_cache_paths(
            root_folder,
            context.image_name,
            subfolder,
        )
        assert await mask_path.exists()
        assert await yaml_path.exists()
        metadata_path = root_folder / "sam3" / subfolder / "test.yaml"
        assert await metadata_path.exists()
        output_metadata_path = root_folder / sam_test_name / "test.yaml"
        assert await output_metadata_path.exists()

        # Verify can load from cache
        loaded_mask = await process_utils.load_sam3_cache(
            root_folder,
            context.image_name,
            prompt,
            scale,
            threshold,
            image_size=(int(context.image.shape[0]), int(context.image.shape[1])),
            subfolder=subfolder,
        )
        assert loaded_mask is not None
        assert np.array_equal(mask, loaded_mask)

        # Verify cache miss when the image size changed
        resized_cache = await process_utils.load_sam3_cache(
            root_folder,
            context.image_name,
            prompt,
            scale,
            threshold,
            image_size=(1, 1),
            subfolder=subfolder,
        )
        assert resized_cache is None

        # Generate and save overlay (original behavior)
        overlay = process.draw_mask_overlay(context.image, mask)

        dest_folder = root_folder / sam_test_name
        await dest_folder.mkdir(parents=True, exist_ok=True)
        success, buffer = cv2.imencode(".png", overlay)
        assert success
        file_path = dest_folder / context.image_name
        async with await anyio.open_file(str(file_path), "wb") as f:
            await f.write(buffer.tobytes())

        assert await file_path.exists()
        # Check alpha channel is not present (BGR image)
        assert overlay.shape[2] == 3

        # Verify cache miss with different params
        different_cache = await process_utils.load_sam3_cache(
            root_folder,
            context.image_name,
            "different_prompt",
            scale,
            threshold,
            subfolder=subfolder,
        )
        assert different_cache is None

        # Verify cache miss with different scale
        different_scale = await process_utils.load_sam3_cache(
            root_folder,
            context.image_name,
            prompt,
            2.0,
            threshold,
            subfolder=subfolder,
        )
        assert different_scale is None

        # Verify cache miss with different threshold
        different_threshold = await process_utils.load_sam3_cache(
            root_folder,
            context.image_name,
            prompt,
            scale,
            0.9,
            subfolder=subfolder,
        )
        assert different_threshold is None

    shutil.rmtree(str(root_folder))


@pytest.mark.asyncio
async def test_sam3_cache_size(tmp_path) -> None:
    root_folder = Path(str(tmp_path))
    mask = np.zeros((10, 20), dtype=np.uint8)
    await process_utils.save_sam3_cache(root_folder, "image.png", "document", 1.0, 0.5, mask)

    loaded_mask = await process_utils.load_sam3_cache(
        root_folder,
        "image.png",
        "document",
        1.0,
        0.5,
        image_size=(10, 20),
    )
    assert loaded_mask is not None

    resized_mask = await process_utils.load_sam3_cache(
        root_folder,
        "image.png",
        "document",
        1.0,
        0.5,
        image_size=(11, 20),
    )
    assert resized_mask is None

    mask_path, yaml_path = process_utils.get_sam3_cache_paths(root_folder, "image.png")
    assert mask_path == root_folder / "sam3" / "image.png"
    yaml = YAML(typ="safe")
    meta = yaml.load(await yaml_path.read_text(encoding="utf-8"))
    del meta["size"]
    yaml_dump = YAML()
    buffer = io.StringIO()
    yaml_dump.dump(meta, buffer)
    await yaml_path.write_text(buffer.getvalue(), encoding="utf-8")

    legacy_resized_mask = await process_utils.load_sam3_cache(
        root_folder,
        "image.png",
        "document",
        1.0,
        0.5,
        image_size=(11, 20),
    )
    assert legacy_resized_mask is None

    legacy_mask = await process_utils.load_sam3_cache(
        root_folder,
        "image.png",
        "document",
        1.0,
        0.5,
        image_size=(10, 20),
    )
    assert legacy_mask is not None


@pytest.mark.asyncio
async def test_sam3_cache_per_sam_test(tmp_path) -> None:
    """Test that each SAM test has its own cache subfolder."""
    root_folder = Path(str(tmp_path))
    page_mask = np.full((10, 20), 255, dtype=np.uint8)
    crease_mask = np.zeros((10, 20), dtype=np.uint8)
    crease_mask[5, :] = 255

    page_subfolder = process_utils.get_sam3_test_cache_subfolder("page", ("document", 1.0, 0.5))
    crease_subfolder = process_utils.get_sam3_test_cache_subfolder("fold", ("crease", 1.0, 0.3))
    other_crease_subfolder = process_utils.get_sam3_test_cache_subfolder("fold", ("crease", 1.0, 0.5))
    assert crease_subfolder != other_crease_subfolder

    await process_utils.save_sam3_cache(
        root_folder,
        "image.png",
        "document",
        1.0,
        0.5,
        page_mask,
        subfolder=page_subfolder,
    )
    await process_utils.save_sam3_cache(
        root_folder,
        "image.png",
        "crease",
        1.0,
        0.3,
        crease_mask,
        subfolder=crease_subfolder,
    )
    await process_utils.save_sam3_test_metadata(
        root_folder,
        page_subfolder,
        "page",
        {"prompt": "document", "scale": 1, "threshold": 0.5},
    )
    await process_utils.save_sam3_test_metadata(
        root_folder,
        crease_subfolder,
        "fold",
        {"prompt": "crease", "scale": 1, "threshold": 0.3, "inverse_mask": True},
    )

    page_paths = process_utils.get_sam3_cache_paths(root_folder, "image.png", page_subfolder)
    crease_paths = process_utils.get_sam3_cache_paths(root_folder, "image.png", crease_subfolder)
    assert page_paths[0] != crease_paths[0]
    assert page_paths[0] == root_folder / "sam3" / page_subfolder / "image.png"
    assert await page_paths[0].exists()
    assert await page_paths[1].exists()
    assert await crease_paths[0].exists()
    assert await crease_paths[1].exists()

    auto_mask_path, auto_yaml_path = process_utils.get_sam3_cache_paths(root_folder, "image.png")
    assert auto_mask_path == root_folder / "sam3" / "image.png"
    assert auto_yaml_path == root_folder / "sam3" / "image.yaml"

    assert np.array_equal(
        await process_utils.load_sam3_cache(
            root_folder,
            "image.png",
            "document",
            1.0,
            0.5,
            subfolder=page_subfolder,
        ),
        page_mask,
    )
    assert np.array_equal(
        await process_utils.load_sam3_cache(
            root_folder,
            "image.png",
            "crease",
            1.0,
            0.3,
            subfolder=crease_subfolder,
        ),
        crease_mask,
    )
    assert (
        await process_utils.load_sam3_cache(
            root_folder,
            "image.png",
            "document",
            1.0,
            0.5,
            subfolder=crease_subfolder,
        )
        is None
    )

    page_metadata = YAML(typ="safe").load(
        await (root_folder / "sam3" / page_subfolder / "test.yaml").read_text(encoding="utf-8"),
    )
    assert page_metadata["name"] == "page"
    assert page_metadata["prompt"] == "document"

    fold_metadata = YAML(typ="safe").load(
        await (root_folder / "sam3" / crease_subfolder / "test.yaml").read_text(encoding="utf-8"),
    )
    assert fold_metadata["name"] == "fold"
    assert fold_metadata["inverse_mask"] is True
