"""Resolve generated numeric citations only against the current turn's evidence."""

import re

from src.models import EvidenceRef


# Leave code samples alone. Replace a model-provided Markdown target, if any,
# rather than treating it as the destination for a numbered source.
_MARKUP = re.compile(
    r"```[\s\S]*?```|`[^`\n]*`|"
    r"\[(?P<labels>\s*\d[\d\s,;–-]*)\](?:\([^()\n]*\))?|"
    r"【(?P<unicode_labels>\s*\d[\d\s,;–-]*)(?:†[^】]*)?】"
)


def resolve_citations(answer: str, refs: list[EvidenceRef]) -> str:
    found = False

    def replace(match: re.Match) -> str:
        nonlocal found
        labels = match["labels"] or match["unicode_labels"]
        if labels is None:
            return match.group()
        found = True
        links = []
        for label in re.split("[,;]", labels):
            label = label.strip()
            bounds = re.fullmatch(r"(\d{1,9})(?:\s*[-–]\s*(\d{1,9}))?", label)
            if bounds:
                start = int(bounds[1])
                end = int(bounds[2] or bounds[1])
                if 1 <= start <= end <= len(refs):
                    for number in range(start, end + 1):
                        url = refs[number - 1].source_url
                        links.append(f"[{number}](<{url}>)" if url else f"[{number}]")
                    continue
            links.append(f"**[invalid source: {label}]**")
        return " ".join(links)

    checked = _MARKUP.sub(replace, answer)
    if refs and not found:
        checked += "\n\n*No numbered source was cited in this answer.*"
    return checked
