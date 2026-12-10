from io import BytesIO
from pathlib import Path
import zipfile

from docx import Document
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pypdf import PdfReader

from local_ocr import (
    MAX_OCR_PDF_PAGES,
    OCRError,
    ocr_image,
    ocr_pdf_pages,
)


MAX_TEXT_CHARS = 40_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ARCHIVE_FILES = 10_000
MAX_EXCEL_CELLS = 40_000
MAX_EXCEL_SHEETS = 50
MAX_PDF_PAGES = 100
MAX_POWERPOINT_SLIDES = 200

SUPPORTED_EXTENSIONS = (
    ".pdf",
    ".docx",
    ".xlsx",
    ".xlsm",
    ".pptx",
    ".csv",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
)


class DocumentReadError(ValueError):
    pass


class _TextCollector:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.length = 0
        self.truncated = False

    def add(self, value: object) -> bool:
        text = str(value).strip()
        if not text:
            return True

        separator = 1 if self.parts else 0
        available = MAX_TEXT_CHARS - self.length - separator
        if available <= 0:
            self.truncated = True
            return False

        if len(text) > available:
            self.parts.append(text[:available])
            self.length += available + separator
            self.truncated = True
            return False

        self.parts.append(text)
        self.length += len(text) + separator
        return True

    def finish(self) -> str:
        result = "\n".join(self.parts)
        if self.truncated:
            result += (
                "\n\n[Hujjat matnining faqat dastlabki "
                f"{MAX_TEXT_CHARS:,} belgisi olindi.]"
            )
        return result.strip()


def _check_office_archive(data: bytes) -> None:
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ARCHIVE_FILES:
                raise DocumentReadError("Office faylida juda ko'p ichki element bor.")
            expanded_size = sum(entry.file_size for entry in entries)
            if expanded_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise DocumentReadError(
                    "Office fayli ochilganda juda katta bo'ladi; "
                    "kichikroq fayl yuboring."
                )
    except zipfile.BadZipFile as error:
        raise DocumentReadError("Office fayli buzilgan yoki yaroqsiz.") from error


def _read_pdf(data: bytes, language: str = "uz") -> str:
    reader = PdfReader(BytesIO(data), strict=False)
    if reader.is_encrypted:
        raise DocumentReadError(
            "Parol bilan himoyalangan PDF'ni hozircha o'qiy olmayman."
        )

    page_count = len(reader.pages)
    page_limit = min(page_count, MAX_PDF_PAGES)
    page_texts = [
        reader.pages[index].extract_text() or ""
        for index in range(page_limit)
    ]
    scanned_pages = [
        index for index, page_text in enumerate(page_texts)
        if not page_text.strip()
    ]

    ocr_texts: dict[int, str] = {}
    ocr_error: OCRError | None = None
    if scanned_pages:
        try:
            ocr_texts = ocr_pdf_pages(data, scanned_pages, language)
        except OCRError as error:
            if not any(page_text.strip() for page_text in page_texts):
                raise DocumentReadError(str(error)) from error
            ocr_error = error

    collector = _TextCollector()
    for index, native_text in enumerate(page_texts):
        page_text = native_text.strip() or ocr_texts.get(index, "").strip()
        if not page_text:
            continue
        if not collector.add(f"[PDF sahifa {index + 1}]"):
            break
        if not collector.add(page_text):
            break

    if (
        page_count > MAX_PDF_PAGES
        or len(scanned_pages) > MAX_OCR_PDF_PAGES
        or len(ocr_texts) < min(len(scanned_pages), MAX_OCR_PDF_PAGES)
        or ocr_error is not None
    ):
        collector.truncated = True
    if ocr_error is not None and collector.parts:
        collector.add("[Ba'zi skaner sahifalaridan matn olinmadi.]")

    text = collector.finish()
    if not text:
        raise DocumentReadError(
            "PDF ichidan matn topilmadi. Skan sifati past bo'lsa, "
            "aniqroq PDF yoki sahifa rasmini yuboring."
        )
    return text


def _read_image(data: bytes, language: str = "uz") -> str:
    try:
        extracted_text = ocr_image(data, language)
    except OCRError as error:
        raise DocumentReadError(str(error)) from error

    collector = _TextCollector()
    collector.add(extracted_text)
    text = collector.finish()
    if not text:
        raise DocumentReadError(
            "Rasm ichidan matn topilmadi. Matn aniq ko'rinadigan rasm yuboring."
        )
    return text


def _read_docx(data: bytes) -> str:
    document = Document(BytesIO(data))
    collector = _TextCollector()

    for block in document.iter_inner_content():
        if hasattr(block, "rows"):
            for row in block.rows:
                row_text = " | ".join(
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                )
                if row_text and not collector.add(row_text):
                    break
        else:
            if not collector.add(getattr(block, "text", "")):
                break
        if collector.truncated:
            break

    text = collector.finish()
    if not text:
        raise DocumentReadError("Word faylidan matn topilmadi.")
    return text


def _read_excel(data: bytes) -> str:
    workbook = load_workbook(
        BytesIO(data),
        read_only=True,
        data_only=True,
        keep_links=False,
    )
    collector = _TextCollector()
    cells_seen = 0

    try:
        for sheet_index, sheet in enumerate(workbook.worksheets):
            if sheet_index >= MAX_EXCEL_SHEETS:
                collector.truncated = True
                break

            if not collector.add(f"[Varaq: {sheet.title}]"):
                break

            remaining = MAX_EXCEL_CELLS - cells_seen
            if remaining <= 0:
                collector.truncated = True
                break

            max_rows = max(1, sheet.max_row or 1)
            max_columns = max(1, sheet.max_column or 1)
            allowed_columns = min(max_columns, remaining)
            allowed_rows = min(max_rows, max(1, remaining // allowed_columns))
            dimensions_truncated = (
                allowed_rows * allowed_columns < max_rows * max_columns
            )

            for row_number, row in enumerate(
                sheet.iter_rows(
                    min_row=1,
                    max_row=allowed_rows,
                    max_col=allowed_columns,
                ),
                start=1,
            ):
                values = []
                for column_number, cell in enumerate(row, start=1):
                    cells_seen += 1
                    if cell.value is not None:
                        coordinate = (
                            f"{get_column_letter(column_number)}{row_number}"
                        )
                        values.append(f"{coordinate}: {cell.value}")
                if values and not collector.add(" | ".join(values)):
                    break
                if collector.truncated:
                    break

            if collector.truncated:
                break
            if dimensions_truncated:
                collector.truncated = True
                break
    finally:
        workbook.close()

    text = collector.finish()
    if not text:
        raise DocumentReadError("Excel faylidan matn yoki qiymat topilmadi.")
    return text


def _read_powerpoint(data: bytes) -> str:
    presentation = Presentation(BytesIO(data))
    collector = _TextCollector()

    for slide_index, slide in enumerate(presentation.slides):
        if slide_index >= MAX_POWERPOINT_SLIDES:
            collector.truncated = True
            break

        slide_collector = _TextCollector()
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells) and not slide_collector.add(" | ".join(cells)):
                        break
            elif getattr(shape, "has_text_frame", False):
                if not slide_collector.add(shape.text):
                    break
            if slide_collector.truncated:
                break

        slide_text = slide_collector.finish()
        if slide_text:
            if not collector.add(f"[Slayd {slide_index + 1}]"):
                break
            if not collector.add(slide_text):
                break
        if slide_collector.truncated:
            collector.truncated = True
            break

    text = collector.finish()
    if not text:
        raise DocumentReadError("PowerPoint faylidan matn topilmadi.")
    return text


def _read_plain_text(extension: str, data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        if extension != ".csv":
            raise DocumentReadError(
                "Matn fayli UTF-8 formatida emas; UTF-8 qilib saqlab yuboring."
            )
        text = data.decode("cp1252", errors="replace")

    collector = _TextCollector()
    collector.add(text)
    result = collector.finish()
    if not result:
        raise DocumentReadError("Fayl bo'sh.")
    return result


def extract_document(
    filename: str,
    data: bytes,
    language: str = "uz",
) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise DocumentReadError(
            f"Bu format qo'llanmaydi. Hozircha: {supported}"
        )

    if extension in (".docx", ".xlsx", ".xlsm", ".pptx"):
        _check_office_archive(data)

    if extension == ".pdf":
        return _read_pdf(data, language)
    if extension in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        return _read_image(data, language)
    if extension == ".docx":
        return _read_docx(data)
    if extension in (".xlsx", ".xlsm"):
        return _read_excel(data)
    if extension == ".pptx":
        return _read_powerpoint(data)
    return _read_plain_text(extension, data)
