# Copyright (c) 2018-2026, Stéphane Brunner

"""Add the QRCode and the BarCodes to a PDF in an additional page."""

import argparse
import asyncio
import io
import logging
import math
import os
import random
from typing import TypedDict, cast

import anyio
import cv2
import numpy as np
import pikepdf
import polygon_math
import zxingcpp
from anyio import Path
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pyzbar import pyzbar
from reportlab.lib.colors import Color
from reportlab.pdfgen import canvas
from weasyprint import CSS, HTML

_LOG = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = 500000000

_BACKGROUND_COLOR = Color(1, 1, 1, 0.7)
_FOREGROUND_COLOR = Color(0, 0, 0, 0.7)

if "CODE_COLOR_BACKGROUND" in os.environ:
    _BACKGROUND_COLOR = Color(*[float(c) for c in os.environ["CODE_COLOR_BACKGROUND"].split(",")])
if "CODE_COLOR_FOREGROUND" in os.environ:
    _FOREGROUND_COLOR = Color(*[float(c) for c in os.environ["CODE_COLOR_FOREGROUND"].split(",")])


class _FoundCode(TypedDict):
    data: str
    type: str
    geometry: list[tuple[float, float]] | None


class _Code(TypedDict):
    pos: int
    type: str
    data: str


class _AllCodes(TypedDict):
    pages: set[int]
    pos: int


class _PageCode(TypedDict):
    pos: int
    geometry: list[tuple[int | float, int | float]]


def _point(
    point: tuple[int | float, int | float],
    deg_angle: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    assert -90 <= deg_angle <= 90
    angle = math.radians(deg_angle)
    diff_x = 0.0
    diff_y = 0.0
    if deg_angle < 0:
        diff_y = width * math.sin(-angle)
    else:
        diff_x = height * math.sin(angle)
    x = point[0] - diff_x
    y = point[1] - diff_y
    return (
        x * math.cos(angle) + y * math.sin(angle),
        -x * math.sin(angle) + y * math.cos(angle),
    )


def _add_code(
    alpha: float,
    width: int,
    height: int,
    page: int,
    all_codes: list[_Code],
    added_codes: dict[str, _AllCodes],
    codes: list[_PageCode],
    founds: list[_FoundCode],
) -> None:
    for found in founds:
        data = found["data"]
        if data not in added_codes:
            pos = len(all_codes)
            added_codes[data] = {"pages": set(), "pos": pos}
            all_codes.append(
                {
                    "type": found["type"],
                    "pos": pos,
                    "data": data,
                },
            )

    filtered_founds = [
        f for f in founds if f["geometry"] is not None and page not in added_codes[f["data"]]["pages"]
    ]
    for found in filtered_founds:
        bbox = found["geometry"]
        assert bbox is not None
        added_codes[data]["pages"].add(page)
        codes.append(
            {
                "pos": added_codes[found["data"]]["pos"],
                "geometry": [_point(p, alpha, width, height) for p in bbox],
            },
        )


async def _get_bar_codes_with_open_cv(
    image: Path,
    alpha: float,
    page: int,
    width: int,
    height: int,
    all_codes: list[_Code] | None = None,
    added_codes: dict[str, _AllCodes] | None = None,
) -> list[_PageCode]:
    if added_codes is None:
        added_codes = {}
    if all_codes is None:
        all_codes = []
    codes: list[_PageCode] = []

    async with await image.open("rb") as f:
        img_bytes = await f.read()
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    decoded_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if decoded_image is not None:
        try:
            detector = cv2.barcode.BarcodeDetector()  # pylint: disable=c-extension-no-member
            retval, decoded_info, decoded_type, points = detector.detectAndDecode(decoded_image)  # type: ignore[misc]
            if retval:
                if os.environ.get("PROGRESS", "FALSE") == "TRUE":
                    base_path = image.parent
                    filename = ".".join(image.name.split(".")[:-1])
                    suffix = random.randint(0, 1000)  # noqa: S311  # nosec
                    for bbox_index, bbox in enumerate(points):
                        dest_filename = base_path / f"{filename}-qrcode-{page}-{suffix}-{bbox_index}.png"
                        bbox_x = [p[0] for p in bbox]
                        bbox_y = [p[1] for p in bbox]
                        cropped = decoded_image[
                            math.floor(min(bbox_y)) : math.ceil(max(bbox_y)),
                            math.floor(min(bbox_x)) : math.ceil(max(bbox_x)),
                        ]
                        success, buf = cv2.imencode(".png", cropped)
                        if success:
                            async with await dest_filename.open("wb") as dest_file:
                                await dest_file.write(buf.tobytes())
                        else:
                            _LOG.warning("Failed to encode cropped barcode image for %s", dest_filename)
                founds: list[_FoundCode] = []
                for index, data in enumerate(decoded_info):
                    bbox = points[index]
                    type_ = decoded_type[index]
                    founds.append(
                        {
                            "data": data,
                            "type": type_[0] + type_[1:].lower(),
                            "geometry": bbox,
                        },
                    )

                _add_code(alpha, width, height, page, all_codes, added_codes, codes, founds)
        except Exception:  # noqa: BLE001
            _LOG.warning("Open CV barcode decoder not available")

    return codes


async def _get_qr_codes_with_open_cv(
    image: Path,
    alpha: float,
    page: int,
    width: int,
    height: int,
    all_codes: list[_Code] | None = None,
    added_codes: dict[str, _AllCodes] | None = None,
) -> list[_PageCode]:
    if added_codes is None:
        added_codes = {}
    if all_codes is None:
        all_codes = []
    codes: list[_PageCode] = []

    try:
        detector = cv2.QRCodeDetector()
        async with await image.open("rb") as f:
            img_bytes = await f.read()
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        decoded_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if decoded_image is not None:
            retval, decoded_info, points, straight_qr_code = detector.detectAndDecodeMulti(decoded_image)
            if retval:
                if os.environ.get("PROGRESS", "FALSE") == "TRUE":
                    base_path = image.parent
                    filename = ".".join(image.name.split(".")[:-1])
                    suffix = random.randint(0, 1000)  # noqa: S311 # nosec
                    for img_index, img in enumerate(straight_qr_code):
                        dest_filename = (
                            base_path / f"{filename}-qrcode-straight-{page}-{suffix}-{img_index}.png"
                        )
                        success, buf = cv2.imencode(".png", img)
                        if success:
                            async with await dest_filename.open("wb") as dest_file:
                                await dest_file.write(buf.tobytes())
                        else:
                            _LOG.warning("Failed to encode straight QR code image for %s", dest_filename)
                    for bbox_index, bbox in enumerate(points):
                        dest_filename = base_path / f"{filename}-qrcode-{page}-{suffix}-{bbox_index}.png"
                        bbox_x = [p[0] for p in bbox]
                        bbox_y = [p[1] for p in bbox]
                        cropped = decoded_image[
                            math.floor(min(bbox_y)) : math.ceil(max(bbox_y)),
                            math.floor(min(bbox_x)) : math.ceil(max(bbox_x)),
                        ]
                        success, buf = cv2.imencode(".png", cropped)
                        if success:
                            async with await dest_filename.open("wb") as dest_file:
                                await dest_file.write(buf.tobytes())
                        else:
                            _LOG.warning("Failed to encode cropped QR code image for %s", dest_filename)

                founds: list[_FoundCode] = []
                for index, data in enumerate(decoded_info):
                    if points[index] is not None and not data:
                        bbox = points[index]
                        detector = cv2.wechat_qrcode_WeChatQRCode()  # type: ignore[attr-defined]
                        try:
                            transformed_bbox = [(p[0], p[1]) for p in bbox]
                            bbox_x, bbox_y = (
                                [x for x, _ in transformed_bbox],
                                [y for _, y in transformed_bbox],
                            )
                            retvals = detector.detectAndDecode(
                                decoded_image[
                                    (math.floor(min(bbox_y))) : (math.ceil(max(bbox_y))),
                                    (math.floor(min(bbox_x))) : (math.ceil(max(bbox_x))),
                                ],
                            )
                            founds.extend(
                                [
                                    {"data": retvals_data, "type": "QR code", "geometry": points[index]}
                                    for retvals_data in retvals[0]
                                ],
                            )
                        except UnicodeDecodeError as exception:
                            _LOG.warning("Open CV WeChat QR code decoder error: %s", str(exception))
                    else:
                        founds.append(
                            {
                                "data": data,
                                "type": "QR code",
                                "geometry": points[index],
                            },
                        )
                _add_code(alpha, width, height, page, all_codes, added_codes, codes, founds)
    except Exception:  # pylint: disable=broad-except # noqa: BLE001
        _LOG.exception("Open CV QR code decoder not available")

    return codes


async def _get_codes_with_open_cv_we_chat(
    image: Path,
    alpha: float,
    page: int,
    width: int,
    height: int,
    all_codes: list[_Code] | None = None,
    added_codes: dict[str, _AllCodes] | None = None,
) -> list[_PageCode]:
    if added_codes is None:
        added_codes = {}
    if all_codes is None:
        all_codes = []
    codes: list[_PageCode] = []

    async with await image.open("rb") as f:
        img_bytes = await f.read()
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    decoded_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if decoded_image is not None:
        detector = cv2.wechat_qrcode_WeChatQRCode()  # type: ignore[attr-defined]
        try:
            retval, points = detector.detectAndDecode(decoded_image)
            del points
            founds: list[_FoundCode] = []
            for index, data in enumerate(retval):
                del index
                founds.append(
                    {
                        "data": data,
                        "type": "QR code",
                        # In current version of wechat_qrcode, the bounding box are not correct
                        "geometry": None,
                    },
                )
            _add_code(alpha, width, height, page, all_codes, added_codes, codes, founds)
        except UnicodeDecodeError as exception:
            _LOG.warning("Open CV WeChat QR code decoder error: %s", str(exception))

    return codes


async def _get_codes_with_zxing(
    image: Path,
    alpha: float,
    page: int,
    width: int,
    height: int,
    all_codes: list[_Code] | None = None,
    added_codes: dict[str, _AllCodes] | None = None,
) -> list[_PageCode]:
    if added_codes is None:
        added_codes = {}
    if all_codes is None:
        all_codes = []
    codes: list[_PageCode] = []

    async with await image.open("rb") as f:
        img_bytes = await f.read()
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    decoded_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if decoded_image is not None:
        founds: list[_FoundCode] = [
            {
                "data": result.text,
                "type": "QR code" if result.format.name == "QRCode" else result.format.name,
                "geometry": [
                    (result.position.top_left.x, result.position.top_left.y),
                    (result.position.top_right.x, result.position.top_right.y),
                    (result.position.bottom_right.x, result.position.bottom_right.y),
                    (result.position.bottom_left.x, result.position.bottom_left.y),
                ],
            }
            for result in zxingcpp.read_barcodes(decoded_image)  # pylint: disable=c-extension-no-member
        ]

        _add_code(alpha, width, height, page, all_codes, added_codes, codes, founds)

    return codes


async def _get_codes_with_z_bar(
    image: str,
    alpha: float,
    page: int,
    width: int,
    height: int,
    all_codes: list[_Code] | None = None,
    added_codes: dict[str, _AllCodes] | None = None,
) -> list[_PageCode]:
    if added_codes is None:
        added_codes = {}
    if all_codes is None:
        all_codes = []
    codes: list[_PageCode] = []

    image_path = Path(image)
    async with await image_path.open("rb") as f:
        img_bytes = await f.read()
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    founds: list[_FoundCode] = [
        {
            "data": output.data.decode().replace("\\n", "\n"),
            "type": "QR code" if output.type == "QRCODE" else output.type[0] + output.type[1:].lower(),
            "geometry": output.polygon,
        }
        for output in pyzbar.decode(img)
    ]
    _add_code(alpha, width, height, page, all_codes, added_codes, codes, founds)

    return codes


def _is_rectangular(geometry: list[tuple[float, float]]) -> bool:
    """Is the geometry an oriented rectangle."""
    if len(geometry) != 4:
        return False
    polygon = polygon_math.polygon(geometry)
    wrong_angles = [a for a in polygon.Angles if not (80 < a < 100)]
    return not wrong_angles


async def add_codes(
    input_filename: Path,
    output_filename: str,
    dpi: float = 200,
    pdf_dpi: float = 72,
    font_size: float = 16,
    font_name: str = "Helvetica-Bold",
    margin_left: float = 2,
    margin_top: float = 0,
) -> None:
    """Add the QRCode and the BarCodes to a PDF in an additional page."""
    # Codes information to create the new page
    all_codes: list[_Code] = []
    # Codes information about the already found codes
    added_codes: dict[str, _AllCodes] = {}

    async with await input_filename.open("rb") as input_file:
        existing_pdf = PdfReader(io.BytesIO(await input_file.read()))
        metadata = {**existing_pdf.metadata} if existing_pdf.metadata is not None else {}
        output_pdf = PdfWriter()
        for index, page in enumerate(existing_pdf.pages):
            _LOG.info("Processing page %s", index + 1)
            # Get the QR code from the page
            async with anyio.NamedTemporaryFile(suffix=f"-{index}.png") as image_file:
                image = Path(cast("str", image_file.name))
                proc = await asyncio.create_subprocess_exec(
                    "gm",
                    "convert",
                    "-density",
                    str(dpi),
                    f"{input_filename}[{index}]",
                    str(image),
                )
                await proc.wait()
                async with await image.open("rb") as img_file:
                    img_bytes = await img_file.read()
                img0 = Image.open(io.BytesIO(img_bytes))

                # Codes information to add the mask and number on the page
                codes: list[_PageCode] = []
                codes += await _get_codes_with_zxing(
                    image,
                    0,
                    index,
                    img0.width,
                    img0.height,
                    all_codes,
                    added_codes,
                )
                codes += await _get_bar_codes_with_open_cv(
                    image,
                    0,
                    index,
                    img0.width,
                    img0.height,
                    all_codes,
                    added_codes,
                )
                codes += await _get_qr_codes_with_open_cv(
                    image,
                    0,
                    index,
                    img0.width,
                    img0.height,
                    all_codes,
                    added_codes,
                )
                codes += await _get_codes_with_open_cv_we_chat(
                    image,
                    0,
                    index,
                    img0.width,
                    img0.height,
                    all_codes,
                    added_codes,
                )

                codes = [code for code in codes if _is_rectangular(code["geometry"])]

                if codes:
                    packet = io.BytesIO()
                    can = canvas.Canvas(
                        packet,
                        pagesize=(page.mediabox.width, page.mediabox.height),
                        bottomup=False,
                    )
                    for code in codes:
                        can.setFillColor(_BACKGROUND_COLOR)
                        path = can.beginPath()
                        path.moveTo(
                            code["geometry"][0][0] / dpi * pdf_dpi,
                            code["geometry"][0][1] / dpi * pdf_dpi,
                        )
                        for point in code["geometry"][1:]:
                            path.lineTo(point[0] / dpi * pdf_dpi, point[1] / dpi * pdf_dpi)
                        path.close()
                        can.drawPath(path, stroke=0, fill=1)

                        can.setFillColor(_FOREGROUND_COLOR)
                        can.setFont(font_name, font_size)
                        can.drawString(
                            min(p[0] for p in code["geometry"]) / dpi * pdf_dpi + margin_left,
                            min(p[1] for p in code["geometry"]) / dpi * pdf_dpi + font_size + 0 + margin_top,
                            str(code["pos"]),
                        )

                    can.save()
                    # Move to the beginning of the StringIO buffer
                    packet.seek(0)

                    # Create a new PDF with Reportlab
                    new_pdf = PdfReader(packet)

                    # pypdf 7 requires the page to be attached to the writer before merging
                    output_pdf.add_page(page).merge_page(new_pdf.pages[0])
                else:
                    output_pdf.add_page(page)

        if all_codes:
            _LOG.info("%s codes found, create the additional page", len(all_codes))
            async with (
                anyio.NamedTemporaryFile(suffix=".pdf") as dest_1,
                anyio.NamedTemporaryFile(suffix=".pdf") as dest_2,
            ):
                assert isinstance(dest_1.name, str)
                assert isinstance(dest_2.name, str)

                # Finally, write "output" to a real file
                output_stream = io.BytesIO()
                output_pdf.write(output_stream)
                async with await Path(dest_1.name).open("wb") as dest_1_file:
                    await dest_1_file.write(output_stream.getvalue())

                for code_ in all_codes:
                    data = code_["data"].split("\r\n")
                    if len(data) == 1:
                        data = data[0].split("\n")
                    data = [d or "|" for d in data]
                    code_["data_formatted"] = "<br />".join(data)  # type: ignore[typeddict-unknown-key]
                sections = [
                    f"<h2>{code_['type']} [{code_['pos']}]</h2><p>{code_['data_formatted']}</p>"  # type: ignore[typeddict-item]
                    for code_ in all_codes
                ]

                html = HTML(
                    string=f"""<html>
                <head>
                    <meta charset="utf-8">
                </head>
                <body>
                    <section id="heading">
                        <p>QR code and Barcode</p>
                    </section>
                    {"<hr />".join(sections)}
                </body>
                </html>""",
                )

                css = CSS(string="@page { size: A4; margin: 1.5cm } p { font-size: 5pt; font-family: sans; }")

                pdf_buffer = io.BytesIO()
                html.write_pdf(target=pdf_buffer, stylesheets=[css])
                pdf_buffer.seek(0)
                async with await Path(dest_2.name).open("wb") as dest_2_file:
                    await dest_2_file.write(pdf_buffer.getvalue())
                proc = await asyncio.create_subprocess_exec(
                    "pdftk",
                    dest_1.name,
                    dest_2.name,
                    "output",
                    output_filename,
                    "compress",
                )
                await proc.wait()

                if metadata:
                    async with await Path(output_filename).open("rb") as output_file:
                        output_bytes = io.BytesIO(await output_file.read())
                    with pikepdf.open(output_bytes) as pdf:
                        with pdf.open_metadata() as meta:
                            formatted_codes = "\n-\n".join(
                                [f"{code_['type']} [{code_['pos']}]\n{code_['data']}" for code_ in all_codes],
                            )
                            if meta.get("{http://purl.org/dc/elements/1.1/}description"):
                                meta["{http://purl.org/dc/elements/1.1/}description"] += (
                                    "\n-\n" + formatted_codes
                                )
                            else:
                                meta["{http://purl.org/dc/elements/1.1/}description"] = formatted_codes
                        for key, value in metadata.items():
                            pdf.docinfo[key] = value
                        pdf.docinfo["/Codes"] = "\n-\n".join(
                            [f"{code_['type']} [{code_['pos']}]\n{code_['data']}" for code_ in all_codes],
                        )
                        pdf.save(str(output_filename))
        else:
            _LOG.info("No codes found, copy the input file")
            proc = await asyncio.create_subprocess_exec(
                "cp",
                str(input_filename),
                str(output_filename),
            )
            await proc.wait()
            assert proc.returncode == 0


async def aio_main() -> None:
    """Add the QRCode and the BarCodes to a PDF in an additional page."""
    arg_parser = argparse.ArgumentParser("Add the QRCode and the BarCodes to a PDF in an additional page")
    arg_parser.add_argument(
        "--dpi",
        help="The DPI used in the intermediate image to detect the QR code and the BarCode",
        type=int,
        default=300,
    )
    arg_parser.add_argument("--pdf-dpi", help="The DPI used in the PDF", type=int, default=72)
    arg_parser.add_argument(
        "--font-size",
        help="The font size used in the PDF to add the number",
        type=int,
        default=10,
    )
    arg_parser.add_argument(
        "--margin-left",
        help="The margin left used in the PDF to add the number",
        type=int,
        default=2,
    )
    arg_parser.add_argument(
        "--margin-top",
        help="The margin top used in the PDF to add the number",
        type=int,
        default=0,
    )
    arg_parser.add_argument("input_filename", help="The input PDF filename")
    arg_parser.add_argument("output_filename", help="The output PDF filename")
    args = arg_parser.parse_args()

    await add_codes(
        args.input_filename,
        args.output_filename,
        args.dpi,
        args.pdf_dpi,
        args.font_size,
        args.margin_left,
        args.margin_top,
    )


def main() -> None:
    """Add the QRCode and the BarCodes to a PDF in an additional page."""
    asyncio.run(aio_main())
