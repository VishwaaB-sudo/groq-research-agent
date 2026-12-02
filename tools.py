from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool


OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "research_outputs"


def save_research_report(
    text_content: str,
    html_content: str,
    filename: str = "research_report",
) -> str:
    """Save readable text and color-styled HTML research reports."""
    safe_stem = Path(filename).name
    if not safe_stem or safe_stem in {".", ".."}:
        raise ValueError("A valid output filename is required.")
    safe_stem = Path(safe_stem).stem
    if not safe_stem:
        raise ValueError("A valid output filename is required.")

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    text_path = OUTPUT_DIRECTORY / f"{safe_stem}.txt"
    html_path = OUTPUT_DIRECTORY / f"{safe_stem}.html"
    if text_path.exists() or html_path.exists():
        timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_stem = f"{safe_stem}_{timestamp_suffix}"
        text_path = OUTPUT_DIRECTORY / f"{safe_stem}.txt"
        html_path = OUTPUT_DIRECTORY / f"{safe_stem}.html"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with text_path.open("x", encoding="utf-8") as text_file:
        text_file.write(
            f"--- Research Output ---\n"
            f"Timestamp: {timestamp}\n\n"
            f"{text_content}\n"
        )
    with html_path.open("x", encoding="utf-8") as html_file:
        html_file.write(html_content)
    return f"TXT: {text_path}\nHTML: {html_path}"


save_tool = tool("save_research_report")(save_research_report)
