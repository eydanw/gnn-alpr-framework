"""
Rank existing KP embeddings against one learning object's text.

Lệnh:
    python src/offline_worker/models/rank_Io.py --text "<Tóm tắt nội dung LO>"
    python src/offline_worker/models/rank_Io.py --pdf <tên_file>.pdf
"""

import argparse
import csv
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from transformers import PreTrainedTokenizerBase


MODEL_NAME = "BAAI/bge-m3"
EXPECTED_DIMENSIONS = 1024
CHUNK_TOKENS = 1024
CHUNK_OVERLAP_TOKENS = 128
OCR_TEXT_THRESHOLD = 100
OCR_DPI = 300
TOP_CHUNK_SCORES = 3


def configure_tessdata_prefix() -> Optional[Path]:
    candidates = []
    configured_prefix = os.getenv("TESSDATA_PREFIX")
    if configured_prefix:
        configured_path = Path(configured_prefix)
        candidates.extend([configured_path, configured_path / "tessdata"])

    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        candidates.append(
            Path(local_app_data) / "Tesseract-OCR" / "tessdata"
        )

    for program_files in (
        os.getenv("ProgramFiles", r"C:\Program Files"),
        os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ):
        candidates.append(Path(program_files) / "Tesseract-OCR" / "tessdata")

    tesseract_executable = shutil.which("tesseract")
    if tesseract_executable:
        candidates.append(Path(tesseract_executable).resolve().parent / "tessdata")

    for candidate in candidates:
        if (candidate / "eng.traineddata").is_file():
            os.environ["TESSDATA_PREFIX"] = str(candidate)
            return candidate
    return None


def rank_kps(
    lo_embeddings: np.ndarray,
    kp_records: List[Dict],
    top_k: int,
) -> List[Dict]:
    if not kp_records:
        raise ValueError("Neo4j không có KP nào chứa embedding hợp lệ.")
    if top_k < 1:
        raise ValueError("--top-k phải lớn hơn 0.")

    kp_embeddings = np.asarray(
        [record["embedding"] for record in kp_records],
        dtype=np.float32,
    )
    lo_embeddings = np.asarray(lo_embeddings, dtype=np.float32)
    if lo_embeddings.ndim == 1:
        lo_embeddings = lo_embeddings.reshape(1, -1)
    if kp_embeddings.ndim != 2 or kp_embeddings.shape[1] != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"Embedding KP phải có {EXPECTED_DIMENSIONS} chiều; "
            f"nhận được shape {kp_embeddings.shape}."
        )
    if lo_embeddings.ndim != 2 or lo_embeddings.shape[1] != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"Embedding LO phải có shape (n, {EXPECTED_DIMENSIONS}); "
            f"nhận được {lo_embeddings.shape}."
        )

    kp_norms = np.linalg.norm(kp_embeddings, axis=1, keepdims=True)
    if np.any(kp_norms == 0):
        raise ValueError("Phát hiện embedding KP toàn 0; hãy tạo lại embedding.")
    kp_embeddings = kp_embeddings / kp_norms

    lo_norms = np.linalg.norm(lo_embeddings, axis=1, keepdims=True)
    if np.any(lo_norms == 0):
        raise ValueError("Phát hiện embedding LO toàn 0; không thể tính cosine similarity.")
    lo_embeddings = lo_embeddings / lo_norms

    chunk_scores = kp_embeddings @ lo_embeddings.T
    top_chunk_count = min(TOP_CHUNK_SCORES, chunk_scores.shape[1])
    scores = np.sort(chunk_scores, axis=1)[:, -top_chunk_count:].mean(axis=1)
    order = np.argsort(-scores, kind="stable")[: min(top_k, len(kp_records))]
    return [
        {
            "rank": rank,
            "kp_id": str(kp_records[index]["kp_id"]),
            "title": str(kp_records[index]["title"] or ""),
            "score": float(scores[index]),
        }
        for rank, index in enumerate(order, start=1)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tính và in top KP phù hợp nhất với nội dung một LO."
    )
    text_source = parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument(
        "--text",
        help="Nội dung LO, có thể ghép tiêu đề, mô tả và nội dung chính.",
    )
    text_source.add_argument(
        "--pdf",
        type=Path,
        help="Đường dẫn PDF; các trang scan sẽ được OCR tự động khi cần.",
    )
    parser.add_argument(
        "--ocr-languages",
        default="eng+vie",
        help="Ngôn ngữ Tesseract OCR, ví dụ eng, vie hoặc eng+vie (mặc định: eng+vie).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        help="Nếu cung cấp, lưu danh sách đã xếp hạng ra CSV.",
    )
    return parser.parse_args()


def extract_pdf_text(pdf_path: Path, ocr_languages: str) -> str:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file PDF: {pdf_path}")

    tessdata_dir = configure_tessdata_prefix()
    import fitz

    with fitz.open(pdf_path) as document:
        if document.needs_pass:
            raise ValueError(
                f"PDF được bảo vệ bằng mật khẩu: {pdf_path}. "
                "Hãy giải mã PDF trước khi chạy."
            )

        pages = []
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            page_images = page.get_images(full=True)
            needs_full_ocr = (
                len(page_text) < OCR_TEXT_THRESHOLD
                and not page_images
                and bool(page.get_drawings())
            )
            if page_images or needs_full_ocr:
                if tessdata_dir is None:
                    raise RuntimeError(
                        "Không tìm thấy Tesseract tessdata. Cài Tesseract cùng "
                        "dữ liệu ngôn ngữ và đặt TESSDATA_PREFIX."
                    )
                missing_languages = [
                    language
                    for language in ocr_languages.split("+")
                    if not (tessdata_dir / f"{language}.traineddata").is_file()
                ]
                if missing_languages:
                    raise RuntimeError(
                        "Thiếu dữ liệu Tesseract cho ngôn ngữ: "
                        f"{', '.join(missing_languages)} trong {tessdata_dir}."
                    )
                try:
                    text_page = page.get_textpage_ocr(
                        language=ocr_languages,
                        dpi=OCR_DPI,
                        full=needs_full_ocr,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"OCR trang {page_number} thất bại với ngôn ngữ "
                        f"'{ocr_languages}'. Kiểm tra cài đặt Tesseract và dữ "
                        "liệu ngôn ngữ."
                    ) from exc
                page_text = page.get_text("text", textpage=text_page).strip()
            if page_text:
                pages.append(page_text)
    return "\n".join(pages).strip()


def chunk_text(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
) -> List[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    special_token_count = tokenizer.num_special_tokens_to_add(pair=False)
    token_limit = min(CHUNK_TOKENS, max_seq_length - special_token_count)
    if token_limit < 1:
        raise ValueError(
            f"Độ dài đầu vào tối đa của model không hợp lệ: {max_seq_length}."
        )

    overlap = min(CHUNK_OVERLAP_TOKENS, token_limit // 5)
    step = token_limit - overlap
    chunks = []
    for start in range(0, len(token_ids), step):
        chunk = tokenizer.decode(
            token_ids[start : start + token_limit],
            skip_special_tokens=True,
        ).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def main() -> None:
    args = parse_args()
    load_dotenv()

    if args.pdf:
        lo_text = extract_pdf_text(args.pdf, args.ocr_languages)
        if not lo_text:
            raise ValueError(
                f"Không trích xuất được văn bản từ PDF: {args.pdf}. "
                "PDF có thể rỗng, chỉ chứa nội dung không phải văn bản, "
                "hoặc cần OCR với ngôn ngữ phù hợp."
            )
    else:
        lo_text = args.text.strip()
    if not lo_text:
        raise ValueError("Nội dung LO không được để trống.")

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password123")

    print(f"Đang tải mô hình {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    lo_chunks = chunk_text(lo_text, model.tokenizer, model.max_seq_length)
    if not lo_chunks:
        raise ValueError("Không tạo được đoạn văn bản để embedding.")
    lo_embeddings = model.encode(
        lo_chunks,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    if lo_embeddings.ndim == 1:
        lo_embeddings = lo_embeddings.reshape(1, -1)
    if lo_embeddings.ndim != 2 or lo_embeddings.shape[1] != EXPECTED_DIMENSIONS:
        raise RuntimeError(
            f"{MODEL_NAME} phải tạo các vector {EXPECTED_DIMENSIONS} chiều, "
            f"nhận được {lo_embeddings.shape}."
        )
    print(f"Đã chia nội dung thành {len(lo_chunks)} đoạn để tạo embedding.")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session() as session:
            kp_records = [
                dict(record)
                for record in session.run(
                    """
                    MATCH (kp:KP)
                    WHERE kp.embedding IS NOT NULL
                      AND size(kp.embedding) = $dimensions
                    RETURN kp.kp_id AS kp_id,
                           coalesce(kp.title, kp.normalized_name, kp.kp_id) AS title,
                           kp.embedding AS embedding
                    ORDER BY kp.kp_id
                    """,
                    dimensions=EXPECTED_DIMENSIONS,
                )
            ]
    finally:
        driver.close()

    results = rank_kps(lo_embeddings, kp_records, args.top_k)
    print(f"\nTop {len(results)} KP phù hợp theo cosine similarity:")
    print(f"{'Rank':>4}  {'Score':>7}  {'KP ID':36}  Tên KP")
    for result in results:
        print(
            f"{result['rank']:>4}  {result['score']:>7.4f}  "
            f"{result['kp_id']:36}  {result['title']}"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=["rank", "kp_id", "title", "score"],
            )
            writer.writeheader()
            writer.writerows(results)
        print(f"\nĐã lưu danh sách xếp hạng: {args.out}")


if __name__ == "__main__":
    main()
