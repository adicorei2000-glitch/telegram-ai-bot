"""Local Tesseract OCR for uploaded images and scanned PDF pages."""
from __future__ import annotations

from io import BytesIO
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from PIL import Image, ImageOps


TESSDATA_DIR = Path(__file__).resolve().parent / "models" / "tessdata"
MAX_OCR_PIXELS = 40_000_000
MAX_OCR_PDF_PAGES = 20
MAX_OCR_SECONDS = 120
_TESSERACT_TIMEOUT_SECONDS = 30

_LANGUAGE_CODES = {
    "uz": ("uzb", "uzb_cyrl", "eng"),
    "en": ("eng",),
    "ko": ("kor", "eng"),
}


class OCRError(RuntimeError):
    """An expected OCR setup or processing error safe to show to users."""


def _engine_and_languages(language: str) -> tuple[str, str]:
    executable = shutil.which("tesseract")
    if executable is None:
        raise OCRError(
            "Lokal OCR dasturi topilmadi. Egaga xabar bering."
        )

    codes = _LANGUAGE_CODES.get(language, _LANGUAGE_CODES["uz"])
    missing = [
        code for code in codes
        if not (TESSDATA_DIR / f"{code}.traineddata").is_file()
    ]
    if missing:
        raise OCRError(
            "OCR til modellari topilmadi: "
            + ", ".join(missing)
            + ". Egaga xabar bering."
        )
    return executable, "+".join(codes)


def _prepare_png(image: Image.Image) -> bytes:
    try:
        width, height = image.size
        if width <= 0 or height <= 0 or width * height > MAX_OCR_PIXELS:
            raise OCRError(
                "Rasm juda katta. 40 megapikseldan kichik rasm yuboring."
            )
        image = ImageOps.exif_transpose(image)
        image = ImageOps.autocontrast(ImageOps.grayscale(image))
        if max(image.size) < 1200:
            scale = min(
                2.0,
                math.sqrt(MAX_OCR_PIXELS / (image.width * image.height)),
            )
            if scale > 1:
                image = image.resize(
                    (
                        round(image.width * scale),
                        round(image.height * scale),
                    ),
                    Image.Resampling.LANCZOS,
                )

        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()
    except OCRError:
        raise
    except Exception as error:
        raise OCRError("Rasmni OCR uchun tayyorlay olmadim.") from error


def _recognize_png(
    executable: str,
    language_codes: str,
    png_bytes: bytes,
) -> str:
    safe_env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE")
        if key in os.environ
    }
    safe_env["OMP_THREAD_LIMIT"] = "2"
    try:
        result = subprocess.run(
            [
                executable,
                "stdin",
                "stdout",
                "--tessdata-dir",
                str(TESSDATA_DIR),
                "--oem",
                "1",
                "--psm",
                "3",
                "-l",
                language_codes,
            ],
            input=png_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_TESSERACT_TIMEOUT_SECONDS,
            check=False,
            env=safe_env,
        )
    except subprocess.TimeoutExpired as error:
        raise OCRError("OCR 30 soniyada tugamadi. Aniqroq rasm yuboring.") from error
    except OSError as error:
        raise OCRError("Lokal OCR dasturini ishga tushira olmadim.") from error

    if result.returncode != 0:
        raise OCRError("Rasmdan matn ajratishda xatolik yuz berdi.")
    return result.stdout.decode("utf-8", errors="replace").strip()


def ocr_image(image_bytes: bytes, language: str = "uz") -> str:
    """Read text from an uploaded image without sending the image to an API."""
    executable, language_codes = _engine_and_languages(language)
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            png_bytes = _prepare_png(source)
    except OCRError:
        raise
    except Exception as error:
        raise OCRError("Rasm formati buzilgan yoki qo'llanmaydi.") from error
    return _recognize_png(executable, language_codes, png_bytes)


def ocr_pdf_pages(
    pdf_bytes: bytes,
    page_indexes: list[int],
    language: str = "uz",
) -> dict[int, str]:
    """OCR selected PDF pages, stopping at safe page and time limits."""
    indexes = page_indexes[:MAX_OCR_PDF_PAGES]
    if not indexes:
        return {}

    executable, language_codes = _engine_and_languages(language)
    try:
        import pypdfium2 as pdfium
    except ImportError as error:
        raise OCRError("PDF OCR renderer topilmadi.") from error

    try:
        document = pdfium.PdfDocument(pdf_bytes)
    except Exception as error:
        raise OCRError("PDF sahifasini OCR uchun ocholmadim.") from error

    recognized: dict[int, str] = {}
    started = time.monotonic()
    try:
        for index in indexes:
            if time.monotonic() - started >= MAX_OCR_SECONDS:
                break

            page = document[index]
            try:
                width, height = page.get_size()
                if width <= 0 or height <= 0:
                    continue
                scale = min(
                    2.0,
                    math.sqrt(MAX_OCR_PIXELS / (width * height)),
                )
                image = page.render(scale=scale).to_pil()
                png_bytes = _prepare_png(image)
            except Exception as error:
                if isinstance(error, OCRError):
                    raise
                raise OCRError(
                    f"PDF sahifasi {index + 1}ni rasmga aylantira olmadim."
                ) from error
            finally:
                page.close()

            recognized[index] = _recognize_png(
                executable,
                language_codes,
                png_bytes,
            )
    finally:
        document.close()

    return recognized