import argparse
import html
import json
import re
import sys
from datetime import datetime
from textwrap import fill

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

from tools import save_tool


DEFAULT_QUERY = "What is the capital of India?"
SAVE_REQUEST_PATTERN = re.compile(
    r"\b(?:save|store|write)\s+(?:(?:the|this|that|my|your)\s+)?"
    r"(?:file|document|txt|text|content|answer|result|response|report|research|it|this)\b",
    re.IGNORECASE,
)


class ResearchResponse(BaseModel):
    topic: str = Field(description="The topic being researched")
    summary: list[str] = Field(
        description=(
            "A list of distinct, contextual answer points; each item is a "
            "complete readable paragraph"
        ),
        min_length=1,
    )
    sources: list[str] = Field(
        description="Exact search-result URLs that directly support the summary"
    )
    tools_used: list[str] = Field(description="Tools used for this answer")


output_parser = PydanticOutputParser(pydantic_object=ResearchResponse)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an evidence-first research assistant.
            Use the provided web search results to verify factual claims.
            Prefer official, primary, academic, or established reference
            sources. Treat forums, ads, and user-generated pages cautiously.
            Do not claim that all results are reputable or agree unless you
            have checked each one. Organize the summary into 3–6 short,
            contextual points when the topic supports them; use fewer for
            simple questions. Each point must cover one distinct aspect and
            read as a complete sentence or brief paragraph. Never return the
            whole answer as one long paragraph. Keep the answer focused and
            avoid unsupported details. In sources, include only exact URLs
            from the results that directly support your summary. Distinguish
            uncertainty and never invent facts, quotations, or citations.
            Return only the requested structured format.
            {format_instructions}
            """,
        ),
        (
            "human",
            "Research question: {query}\n\nWeb search results:\n{search_results}",
        ),
    ]
).partial(format_instructions=output_parser.get_format_instructions())


def prepare_research_request(query: str) -> tuple[str, bool]:
    match = SAVE_REQUEST_PATTERN.search(query)
    if not match:
        return query, False

    research_query = query[: match.start()]
    research_query = re.sub(
        r"\b(?:and\s+also|and|also|then|please)\s*$",
        "",
        research_query,
        flags=re.IGNORECASE,
    )
    return research_query.strip(" \t,.;:-"), True


def clean_summary(summary: str) -> str:
    summary = re.sub(r"\*\*(.+?)\*\*", r"\1", summary)
    summary = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", summary)
    summary = re.sub(r"`([^`]+)`", r"\1", summary)
    return summary.strip()


def format_text_report(result: ResearchResponse) -> str:
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    sources = result.sources or ["No source URLs were returned."]
    tools_used = result.tools_used or ["None"]
    answer_points = [
        fill(
            clean_summary(point),
            width=88,
            initial_indent=f"{index}. ",
            subsequent_indent="   ",
        )
        for index, point in enumerate(result.summary, start=1)
    ]
    lines = [
        "RESEARCH REPORT",
        "===============",
        f"Topic: {result.topic}",
        f"Generated: {generated_at}",
        "",
        "ANSWER",
        "------",
        *[line for point in answer_points for line in (point, "")],
        "SOURCES",
        "-------",
        *[f"{index}. {source}" for index, source in enumerate(sources, start=1)],
        "",
        "TOOLS USED",
        "----------",
        *[f"- {tool_name}" for tool_name in tools_used],
        "",
    ]
    return "\n".join(lines)


def format_html_report(result: ResearchResponse) -> str:
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    summary_items = []
    for point in result.summary:
        escaped = html.escape(point.strip())
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
        escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
        summary_items.append(f"<li>{escaped.replace(chr(10), '<br>')}</li>")

    source_items = "\n".join(
        f'<li><a href="{html.escape(source, quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">{html.escape(source)}</a></li>'
        for source in result.sources
    ) or "<li>No source URLs were returned.</li>"
    tool_items = "\n".join(
        f"<li>{html.escape(tool_name)}</li>" for tool_name in result.tools_used
    ) or "<li>None</li>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Research report: {html.escape(result.topic)}</title>
  <style>
    :root {{ color-scheme: dark; font-family: Segoe UI, Arial, sans-serif; }}
    body {{ margin: 0; background: #0b1220; color: #e5e7eb; line-height: 1.65; }}
    main {{ max-width: 900px; margin: 36px auto; padding: 32px; }}
    h1 {{ color: #c4b5fd; margin-bottom: 4px; }}
    h2 {{ margin-top: 0; }}
    .meta {{ color: #94a3b8; margin-top: 0; }}
    section {{ margin-top: 24px; padding: 22px 26px; border-radius: 12px; }}
    .answer {{ background: #10251f; border-left: 5px solid #34d399; }}
    .answer h2 {{ color: #6ee7b7; }}
    .answer-points li {{ margin: 14px 0; padding-left: 4px; }}
    .sources {{ background: #1d2033; border-left: 5px solid #fbbf24; }}
    .sources h2 {{ color: #fcd34d; }}
    .sources a {{ color: #7dd3fc; overflow-wrap: anywhere; }}
    .sources a:hover {{ color: #bae6fd; }}
    .tools {{ background: #172033; border-left: 5px solid #818cf8; }}
    .tools h2 {{ color: #a5b4fc; }}
    li {{ margin: 8px 0; }}
    code {{ color: #a7f3d0; }}
  </style>
</head>
<body>
  <main>
    <h1>Research report</h1>
    <p class="meta"><strong>Topic:</strong> {html.escape(result.topic)}<br>
    <strong>Generated:</strong> {html.escape(generated_at)}</p>
    <section class="answer">
      <h2>Answer</h2>
      <ol class="answer-points">{''.join(summary_items)}</ol>
    </section>
    <section class="sources">
      <h2>Sources and links</h2>
      <ol>{source_items}</ol>
    </section>
    <section class="tools">
      <h2>Tools used</h2>
      <ul>{tool_items}</ul>
    </section>
  </main>
</body>
</html>
"""


def print_console_report(result: ResearchResponse) -> None:
    if not sys.stdout.isatty():
        print(format_text_report(result))
        return

    reset = "\033[0m"
    print(f"\033[1;35mRESEARCH REPORT{reset}")
    print(f"\033[1mTopic:\033[0m {result.topic}")
    print()
    print(f"\033[1;32mANSWER{reset}")
    for index, point in enumerate(result.summary, start=1):
        formatted_point = fill(
            clean_summary(point),
            width=88,
            initial_indent=f"{index}. ",
            subsequent_indent="   ",
        )
        print(f"\033[92m{formatted_point}{reset}")
        print()
    print()
    print(f"\033[1;33mSOURCES{reset}")
    for index, source in enumerate(result.sources, start=1):
        print(f"{index}. \033[4;94m{source}{reset}")
    print()
    print(f"\033[1;36mTOOLS USED{reset}")
    for tool_name in result.tools_used:
        print(f"- {tool_name}")


def filename_for_topic(topic: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", topic).strip("_")[:60]
    if not slug:
        slug = "research"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{slug}_{timestamp}"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research a question with Groq and Tavily.")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save a readable .txt report and color-styled .html report.",
    )
    parser.add_argument("query", nargs="*", help="Research question")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    args = parse_arguments()
    query = " ".join(args.query).strip()
    if not query:
        if sys.stdin.isatty():
            query = input("Research question: ").strip()
        else:
            query = DEFAULT_QUERY
            print(f"No question supplied; using default: {query}", file=sys.stderr)
    if not query:
        raise SystemExit("A research question is required.")

    query, save_requested = prepare_research_request(query)
    if not query:
        raise SystemExit("Please include a research question before asking to save it.")

    model = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        max_retries=2,
    )
    search_tool = TavilySearch(max_results=5)

    try:
        search_response = search_tool.invoke(query)
        if not isinstance(search_response, dict):
            raise TypeError("Tavily returned an unexpected response format.")

        search_results = search_response.get("results")
        if not isinstance(search_results, list):
            raise TypeError("Tavily response did not contain a results list.")
        if not search_results:
            raise SystemExit("Tavily returned no search results.")

        available_sources = list(
            dict.fromkeys(
                item["url"]
                for item in search_results
                if isinstance(item, dict)
                and isinstance(item.get("url"), str)
                and item["url"].startswith(("https://", "http://"))
            )
        )
        search_text = json.dumps(search_results, indent=2, ensure_ascii=False)
        chain = prompt | model | output_parser
        result = chain.invoke({"query": query, "search_results": search_text})
        sources = [
            source for source in dict.fromkeys(result.sources)
            if source in available_sources
        ]
        if not sources:
            raise ValueError(
                "The model did not cite a source URL from Tavily's results."
            )
        result = result.model_copy(
            update={"sources": sources, "tools_used": ["tavily_search"]}
        )

        print_console_report(result)

        if not save_requested and not args.save and sys.stdin.isatty():
            answer = input("Save this report as a .txt file? [y/N]: ").strip().casefold()
            save_requested = answer in {"y", "yes"} or bool(
                re.search(r"\bsave\b", answer)
            )

        if save_requested or args.save:
            report_text = format_text_report(result)
            report_html = format_html_report(result)
            saved_path = save_tool.invoke(
                {
                    "text_content": report_text,
                    "html_content": report_html,
                    "filename": filename_for_topic(result.topic),
                }
            )
            print(f"Saved research outputs:\n{saved_path}", file=sys.stderr)
    except RateLimitError:
        raise SystemExit(
            "Groq API rate limit exceeded. Check your Groq API quota and try again."
        ) from None


if __name__ == "__main__":
    main()
