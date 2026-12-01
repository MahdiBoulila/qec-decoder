#!/usr/bin/env python3
"""Batch PDF text extraction pipeline.

Scans a directory for PDF files, extracts text from each one, and produces:
- A JSON manifest with per-PDF metadata and extracted text
- Individual markdown files per PDF
- A combined summary of all extracted content

Uses pdfplumber for layout-aware extraction and pypdf for metadata.
Requires: venv-pdf (pypdf, pdfplumber)

Usage:
    python pdf_extract.py /path/to/pdfs [--out output_dir] [--min-size 100]
    python pdf_extract.py /path/to/pdfs --combine       # combine all into one file
    python pdf_extract.py --list-venvs                  # show available venvs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def find_venv(venv_path: str) -> Optional[str]:
    """Find the python executable in a venv, returning the full path."""
    candidates = [
        Path(venv_path) / "bin" / "python",
        Path(venv_path) / "Scripts" / "python",  # Windows
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def extract_with_pdfplumber(pdf_path: Path) -> dict:
    """Extract text using pdfplumber (layout-aware)."""
    import pdfplumber

    result = {
        "total_pages": 0,
        "total_chars": 0,
        "pages": [],
        "full_text": "",
        "errors": [],
    }

    try:
        with pdfplumber.open(pdf_path) as pdf:
            result["total_pages"] = len(pdf.pages)
            full_parts = []

            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                page_dicts = page.extract_words() or []

                result["pages"].append({
                    "page_number": i + 1,
                    "char_count": len(page_text),
                    "word_count": len(page_dicts),
                    "text": page_text,
                })
                full_parts.append(page_text)

            result["total_chars"] = sum(p["char_count"] for p in result["pages"])
            result["full_text"] = "\n\n".join(full_parts)

    except Exception as e:
        result["errors"].append(f"pdfplumber error: {e}")

    return result


def extract_with_pypdf(pdf_path: Path) -> dict:
    """Extract text using pypdf (metadata + text)."""
    import pypdf

    result = {
        "metadata": {},
        "total_pages": 0,
        "total_chars": 0,
        "pages": [],
        "full_text": "",
        "errors": [],
    }

    try:
        reader = pypdf.PdfReader(str(pdf_path))
        result["total_pages"] = len(reader.pages)

        # Extract metadata
        meta = reader.metadata
        if meta:
            for key in ("/Title", "/Author", "/Subject", "/Creator", "/Producer"):
                val = meta.get(key)
                if val:
                    clean_key = key.lstrip("/")
                    result["metadata"][clean_key] = str(val)

        # Extract text page by page
        full_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            result["pages"].append({
                "page_number": i + 1,
                "char_count": len(page_text),
                "text": page_text,
            })
            full_parts.append(page_text)

        result["total_chars"] = sum(p["char_count"] for p in result["pages"])
        result["full_text"] = "\n\n".join(full_parts)

    except Exception as e:
        result["errors"].append(f"pypdf error: {e}")

    return result


def extract_pdf(pdf_path: Path) -> dict:
    """Extract text from a single PDF using both engines, preferring pdfplumber."""
    start = time.time()

    pdf_result = extract_with_pdfplumber(pdf_path)
    pypdf_result = extract_with_pypdf(pdf_path)

    elapsed = round(time.time() - start, 2)

    # Prefer pdfplumber text (layout-aware), pypdf for metadata
    preferred_text = pdf_result["full_text"] or pypdf_result["full_text"]

    # Build combined metadata
    metadata = {}
    metadata.update(pypdf_result.get("metadata", {}))
    metadata["file_size"] = pdf_path.stat().st_size
    metadata["file_size_human"] = _human_size(metadata["file_size"])
    metadata["file_modified"] = datetime.fromtimestamp(
        pdf_path.stat().st_mtime, tz=timezone.utc
    ).isoformat()

    return {
        "file": str(pdf_path.name),
        "path": str(pdf_path),
        "metadata": metadata,
        "pdfplumber": {
            "total_pages": pdf_result["total_pages"],
            "total_chars": pdf_result["total_chars"],
            "errors": pdf_result["errors"],
        },
        "pypdf": {
            "total_pages": pypdf_result["total_pages"],
            "total_chars": pypdf_result["total_chars"],
            "errors": pypdf_result["errors"],
        },
        "extraction": {
            "preferred_engine": "pdfplumber" if pdf_result["full_text"] else "pypdf",
            "total_chars": len(preferred_text),
            "elapsed_seconds": elapsed,
        },
        "text": preferred_text,
        "pages": pdf_result["pages"] or pypdf_result["pages"],
    }


def _human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def write_markdown(pdf_result: dict, output_dir: Path) -> Path:
    """Write a single PDF extraction as a markdown file."""
    title = pdf_result["metadata"].get("Title", pdf_result["file"].replace(".pdf", ""))
    safe_title = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title)
    md_path = output_dir / f"{safe_title}.md"

    lines = [
        f"# {title}",
        "",
        "## Source",
        f"- File: `{pdf_result['file']}`",
        f"- Path: `{pdf_result['path']}`",
        f"- Pages: {pdf_result['pdfplumber']['total_pages']}",
        f"- Extracted characters: {pdf_result['extraction']['total_chars']}",
        f"- Engine: {pdf_result['extraction']['preferred_engine']}",
        f"- Extracted: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]

    # Additional metadata
    meta_lines = []
    for key in ("Author", "Subject", "Creator", "Producer"):
        if pdf_result["metadata"].get(key):
            meta_lines.append(f"- {key}: {pdf_result['metadata'][key]}")
    if meta_lines:
        lines.extend(["## Metadata", *meta_lines, ""])

    # Pages (as sections to keep structure)
    for page in pdf_result.get("pages", []):
        text = page.get("text", "").strip()
        if text:
            lines.extend([
                f"## Page {page['page_number']}",
                "",
                text,
                "",
            ])
        else:
            lines.append(f"## Page {page['page_number']}: (empty)")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def write_combined(all_results: list[dict], output_dir: Path) -> Path:
    """Write all extractions as a single combined markdown file."""
    combined_path = output_dir / "ALL_EXTRACTED.md"
    lines = ["# PDF Batch Extraction — Combined", ""]
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"Total files: {len(all_results)}")
    total_chars = sum(r["extraction"]["total_chars"] for r in all_results)
    lines.append(f"Total characters extracted: {total_chars:,}")
    lines.append("")
    lines.append("---")
    lines.append("")

    for r in all_results:
        lines.extend([
            f"## {r['file']}",
            "",
            f"Pages: {r['pdfplumber']['total_pages']}",
            f"Characters: {r['extraction']['total_chars']}",
            f"Engine: {r['extraction']['preferred_engine']}",
            "",
            r.get("text", "(no text extracted)"),
            "",
            "---",
            "",
        ])

    combined_path.write_text("\n".join(lines), encoding="utf-8")
    return combined_path


def build_manifest(all_results: list[dict]) -> dict:
    """Build a JSON manifest summary."""
    return {
        "generated": datetime.now(timezone.utc).isoformat(),
        "total_files": len(all_results),
        "total_chars_extracted": sum(r["extraction"]["total_chars"] for r in all_results),
        "files": [
            {
                "file": r["file"],
                "pages": r["pdfplumber"]["total_pages"],
                "chars": r["extraction"]["total_chars"],
                "engine": r["extraction"]["preferred_engine"],
                "metadata": r["metadata"],
            }
            for r in all_results
        ],
    }


def scan_pdfs(directory: Path) -> list[Path]:
    """Find all PDF files in a directory (non-recursive)."""
    return sorted(directory.glob("*.pdf"))


def run_pipeline(
    input_dir: str,
    output_dir: str,
    min_size: int = 0,
    combine: bool = False,
    recursive: bool = False,
) -> dict:
    """Run the full batch extraction pipeline.

    Args:
        input_dir: Directory containing PDFs.
        output_dir: Directory for extracted outputs.
        min_size: Skip PDFs smaller than this byte threshold.
        combine: Write all text into a single combined markdown file.
        recursive: Recurse into subdirectories.

    Returns:
        Manifest dict with summary statistics.
    """
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    if not in_path.exists():
        print(f"Error: input directory not found: {input_dir}")
        sys.exit(1)

    # Find PDFs
    if recursive:
        pdfs = sorted(in_path.rglob("*.pdf"))
    else:
        pdfs = in_path.glob("*.pdf")

    pdfs = [p for p in pdfs if p.is_file()]

    if min_size > 0:
        pdfs = [p for p in pdfs if p.stat().st_size >= min_size]

    if not pdfs:
        print(f"No PDFs found in {input_dir}")
        return {}

    print(f"Found {len(pdfs)} PDF(s) in {input_dir}")

    # Create output directory
    out_path.mkdir(parents=True, exist_ok=True)

    # Extract each PDF
    results = []
    for i, pdf in enumerate(pdfs, 1):
        print(f"  [{i}/{len(pdfs)}] {pdf.name} ... ", end="", flush=True)
        try:
            result = extract_pdf(pdf)
            if result["extraction"]["total_chars"] == 0:
                print("EMPTY")
            else:
                write_markdown(result, out_path)
                if combine:
                    # Also add to combined collection
                    pass
                print(f"{result['extraction']['total_chars']} chars ({result['extraction']['preferred_engine']})")
            results.append(result)
        except Exception as e:
            print(f"ERROR: {e}")

    # Write manifest
    manifest = build_manifest(results)
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest: {manifest_path}")

    if combine:
        combined = write_combined(results, out_path)
        print(f"Combined: {combined}")

    print(f"\nDone. {len(results)} PDF(s) processed, "
          f"{manifest['total_chars_extracted']:,} total characters.")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Batch PDF text extraction pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract PDFs from a directory
  python pdf_extract.py ~/Documents/papers

  # Combine all into one file
  python pdf_extract.py ~/Documents/papers --combine

  # Skip tiny PDFs (<1KB)
  python pdf_extract.py ~/Downloads --min-size 1024

  # Recursive extraction
  python pdf_extract.py ~/papers --recursive

  # Custom output directory
  python pdf_extract.py ~/papers --out ~/papers_extracted
        """,
    )
    parser.add_argument("input_dir", help="Directory containing PDFs")
    parser.add_argument("--out", "-o", default=None,
                        help="Output directory (default: input_dir/extracted)")
    parser.add_argument("--min-size", type=int, default=0,
                        help="Skip PDFs smaller than N bytes")
    parser.add_argument("--combine", action="store_true",
                        help="Combine all extractions into ONE markdown file")
    parser.add_argument("--recursive", "-r", action="store_true",
                        help="Recurse into subdirectories")
    parser.add_argument("--json-only", action="store_true",
                        help="Only write manifest.json, no markdown files")
    parser.add_argument("--venv", default=None,
                        help="Path to venv-pdf virtual environment")

    args = parser.parse_args()

    # Check for venv-pdf
    venv_pdf = args.venv or "/home/delicious/.openclaw/workspace/venv-pdf"
    if not os.path.isdir(venv_pdf):
        print(f"Warning: venv at {venv_pdf} not found, using system python")
    else:
        # Ensure the venv's Python can find the modules
        sys.path.insert(0, os.path.join(venv_pdf, "lib", "python3.14", "site-packages"))

    output_dir = args.out or str(Path(args.input_dir) / "extracted")

    manifest = run_pipeline(
        input_dir=args.input_dir,
        output_dir=output_dir,
        min_size=args.min_size,
        combine=args.combine,
        recursive=args.recursive,
    )

    if manifest and args.json_only:
        # Read and print just the manifest
        manifest_path = Path(output_dir) / "manifest.json"
        print(f"\n{manifest_path.read_text()}")


if __name__ == "__main__":
    main()
