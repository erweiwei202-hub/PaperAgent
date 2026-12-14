"""从单栏或双栏论文 PDF 中提取并规范化文本。"""

import unicodedata
from pathlib import Path


def _classify_block(block: tuple, mid_x: float, tolerance: float = 5.0) -> str:
    """判断文本块属于左栏、右栏还是通栏。"""
    x0, x1 = block[0], block[2]
    if x1 <= mid_x + tolerance:
        return "left"
    if x0 >= mid_x - tolerance:
        return "right"
    return "full"


def ordered_text_blocks(page):
    """以通栏标题为分界，按从上到下的顺序读取各栏。"""
    mid_x = page.rect.width / 2
    text_blocks = sorted(
        (b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()),
        key=lambda b: b[1],
    )
    bands: list[list[tuple[str, tuple]]] = []
    current: list[tuple[str, tuple]] = []
    for block in text_blocks:
        column = _classify_block(block, mid_x)
        if column == "full":
            if current:
                bands.append(current)
                current = []
            bands.append([("full", block)])
        else:
            current.append((column, block))
    if current:
        bands.append(current)

    # 先读左栏再读右栏，避免交错拼接两栏中的句子。
    blocks = []
    for band in bands:
        for wanted in ("full", "left", "right"):
            blocks.extend(block for column, block in band if column == wanted)
    return blocks


def _order_page_text(page) -> str:
    return "\n".join(block[4] for block in ordered_text_blocks(page))


def extract_text_from_pdf(pdf_path: Path) -> str:
    """提取页面文本，并将 ﬁ 等连字规范化为 fi 等普通字符。"""
    import pymupdf

    with pymupdf.open(pdf_path) as document:
        text = "\n".join(_order_page_text(page) for page in document)
    return unicodedata.normalize("NFKC", text)
