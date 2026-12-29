#!/usr/bin/env python3
"""Local ChatGPT export -> exact Markdown answer/feedback pairs.

Python 3.10+; standard library only. Nothing is sent to a network.
Accepts a ChatGPT export ZIP, an extracted conversations*.json file, or
a directory containing conversations*.json files. Keeps only the selected
public conversation branch and the requested range.

Example (PowerShell or Bash):
    python extract_chat_ard.py export.zip --start "Понимаю. Ты предлагаешь" --out ard-export

Use --start-file for a long literal search phrase, --end for an optional
last user feedback, --include-prefix for the preceding public messages
(separate JSON, not pairs), and --help for branch/ambiguity options.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from typing import Any, Iterator
import zipfile


class ExportError(Exception):
    """Expected, actionable input or selection error."""


@dataclass
class Entry:
    role: str
    message_id: str
    node_id: str
    parts: list[str]
    nontext_parts: int
    created: Any = None

    @property
    def text(self) -> str:
        # Comparison only: the original list of parts is kept unchanged.
        return "\n\n".join(self.parts)

    def json_record(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "message_id": self.message_id,
            "node_id": self.node_id,
            "create_time": self.created,
            "parts": self.parts,
            "part_sha256": [digest(p.encode("utf-8")) for p in self.parts],
            "nontext_parts_omitted": self.nontext_parts,
        }


@dataclass
class Match:
    member: str
    conversation_id: str
    title: str
    leaf: str
    branch_kind: str
    entries: list[Entry]
    search_start: int


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def is_conversation_file(name: str) -> bool:
    # Standard file and numbered variants, e.g. conversations-001.json.
    return re.fullmatch(r"conversations(?:[-_]?\d+)?\.json", PurePosixPath(name).name, re.I) is not None


def unpack_conversations(data: Any, source: str) -> Iterator[dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("mapping"), dict):
        items = [data]
    elif isinstance(data, dict) and isinstance(data.get("conversations"), list):
        items = data["conversations"]
    elif isinstance(data, list):
        items = data
    else:
        raise ExportError(f"Unrecognized conversation JSON structure in {source}.")
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("mapping"), dict):
            raise ExportError(f"Unexpected conversation record in {source} (mapping missing).")
        yield item


def conversations(source: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    if source.is_dir():
        files = sorted(p for p in source.rglob("*.json") if is_conversation_file(p.name))
        if not files:
            raise ExportError("No conversations*.json files found in the directory.")
        for p in files:
            label = str(p.relative_to(source))
            with p.open("r", encoding="utf-8-sig") as f:
                for conv in unpack_conversations(json.load(f), label):
                    yield label, conv
    elif source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            members = sorted(
                (i for i in z.infolist() if not i.is_dir() and is_conversation_file(i.filename)),
                key=lambda i: i.filename,
            )
            if not members:
                raise ExportError("No conversations*.json files found inside the ZIP.")
            for member in members:
                # Read only actual JSON members. Never extract the personal data ZIP.
                data = json.loads(z.read(member))
                for conv in unpack_conversations(data, member.filename):
                    yield member.filename, conv
                del data
    elif source.is_file():
        with source.open("r", encoding="utf-8-sig") as f:
            for conv in unpack_conversations(json.load(f), source.name):
                yield source.name, conv
    else:
        raise ExportError(f"Input not found: {source}")


def nodes(conv: dict[str, Any]) -> dict[str, Any]:
    return conv["mapping"]


def leaves(mapping: dict[str, Any]) -> list[str]:
    # Use parent links, not unreliable mapping insertion order or timestamps.
    parents = {n.get("parent") for n in mapping.values() if isinstance(n, dict)}
    return sorted(k for k in mapping if k not in parents)


def branches(conv: dict[str, Any], args: argparse.Namespace) -> list[tuple[str, str]]:
    m = nodes(conv)
    current = conv.get("current_node")
    if args.leaf:
        return [(args.leaf, "explicit_leaf")] if args.leaf in m else []
    if args.all_branches:
        result = [(leaf, "current" if leaf == current else "alternative") for leaf in leaves(m)]
        if current in m and current not in {x[0] for x in result}:
            result.insert(0, (current, "current"))
        return result
    if isinstance(current, str) and current in m:
        return [(current, "current")]
    candidates = leaves(m)
    if len(candidates) == 1:
        return [(candidates[0], "only_leaf")]
    # Do not silently choose an edited/regenerated answer. Search all such
    # branches and require explicit selection if more than one matches.
    return [(leaf, "unconfirmed_leaf") for leaf in candidates]


def branch_chain(conv: dict[str, Any], leaf: str) -> list[tuple[str, dict[str, Any]]]:
    m = nodes(conv)
    result: list[tuple[str, dict[str, Any]]] = []
    visited: set[str] = set()
    key: str | None = leaf
    while key is not None:
        if not isinstance(key, str) or key in visited or key not in m:
            raise ExportError(f"Invalid/cyclic parent chain at node {key!r}.")
        visited.add(key)
        node = m[key]
        if not isinstance(node, dict):
            raise ExportError(f"Invalid conversation node {key!r}.")
        result.append((key, node))
        key = node.get("parent")
    return list(reversed(result))


def visible_entry(node_id: str, node: dict[str, Any]) -> Entry | None:
    message = node.get("message")
    if not isinstance(message, dict):
        return None
    author = message.get("author") or {}
    role = author.get("role")
    if role not in {"user", "assistant"}:
        return None
    metadata = message.get("metadata") or {}
    if any(metadata.get(k) for k in (
        "is_visually_hidden_from_conversation", "is_hidden",
        "is_user_system_message", "is_system_message"
    )):
        return None
    if message.get("recipient") not in (None, "", "all"):
        return None

    channel = message.get("channel")
    # Legacy exports often have no channel field. In a newer export,
    # only public final assistant text is allowed, never analysis/tools.
    if role == "assistant" and channel not in (None, "", "final"):
        return None
    if role == "user" and channel == "analysis":
        return None

    content = message.get("content") or {}
    kind = content.get("content_type")
    if kind not in {"text", "multimodal_text"}:
        # Custom instructions, internal contexts, tool calls and private
        # reasoning are NOT public chat text. An unknown explicitly final
        # format is flagged as omitted, without exporting its payload.
        if role == "assistant" and channel == "final" and kind not in {
            "thoughts", "reasoning_recap", "execution_output", "user_editable_context"
        }:
            return Entry(role, str(message.get("id") or node_id), node_id, [], 1, message.get("create_time"))
        return None
    values = content.get("parts")
    if not isinstance(values, list):
        values = [content["text"]] if isinstance(content.get("text"), str) else [None]
    parts: list[str] = []
    omitted = 0
    for part in values:
        if isinstance(part, str):
            parts.append(part)
        elif (
            isinstance(part, dict)
            and part.get("content_type") in {"text", "input_text", "output_text"}
            and isinstance(part.get("text"), str)
        ):
            parts.append(part["text"])
        else:
            # Image/file/audio/etc: do not copy private pointers or claim
            # that these non-textual assets were recovered.
            omitted += 1
    if not parts and not omitted:
        return None
    return Entry(role, str(message.get("id") or node_id), node_id, parts, omitted, message.get("create_time"))


def get_entries(conv: dict[str, Any], leaf: str) -> list[Entry]:
    entries = []
    for nid, node in branch_chain(conv, leaf):
        entry = visible_entry(nid, node)
        if entry is not None:
            entries.append(entry)
    return entries


def answer_runs(entries: list[Entry]) -> Iterator[tuple[int, int]]:
    i = 0
    while i < len(entries):
        if entries[i].role != "assistant":
            i += 1
            continue
        j = i + 1
        while j < len(entries) and entries[j].role == "assistant":
            j += 1
        yield i, j
        i = j


def search(source: Path, start: str, args: argparse.Namespace) -> list[Match]:
    found = []
    invalid: list[str] = []
    for member, conv in conversations(source):
        cid = str(conv.get("conversation_id") or conv.get("id") or "")
        if args.conversation_id and args.conversation_id != cid:
            continue
        title = str(conv.get("title") or "(untitled)")
        for leaf, kind in branches(conv, args):
            try:
                entries = get_entries(conv, leaf)
            except ExportError as exc:
                invalid.append(f"{cid or title}: {exc}")
                continue
            for i, j in answer_runs(entries):
                # Search full answer, including streamed final chunks. No
                # text is normalized; literal substring matching only.
                candidates = [e.text for e in entries[i:j]]
                if start in "".join(candidates) or start in "\n\n".join(candidates):
                    found.append(Match(member, cid, title, leaf, kind, entries, i))
    if invalid:
        print(f"Warning: {len(invalid)} malformed branch(es) skipped.", file=sys.stderr)
        if args.conversation_id or args.leaf:
            for item in invalid[:5]:
                print(f"  {item}", file=sys.stderr)
    return found


def select(matches: list[Match], args: argparse.Namespace) -> Match:
    if not matches:
        raise ExportError(
            "Start phrase not found in public assistant answers. Try a shorter "
            "exact fragment without Markdown markers, or --all-branches."
        )
    if args.match is not None:
        if not (1 <= args.match <= len(matches)):
            raise ExportError(f"--match must be between 1 and {len(matches)}.")
        return matches[args.match - 1]
    if len(matches) == 1:
        return matches[0]
    print("Several matching answers/branches. No output written.", file=sys.stderr)
    for i, m in enumerate(matches, start=1):
        print(
            f"  {i}: {m.title!r} | conversation={m.conversation_id or '?'} "
            f"| branch={m.branch_kind}:{m.leaf} | first_message={m.entries[m.search_start].message_id}",
            file=sys.stderr,
        )
    raise ExportError("Repeat the command with --match NUMBER (or --conversation-id / --leaf).")


def stop_index(entries: list[Entry], start: int, end: str | None) -> int:
    if end is None:
        return len(entries)
    hits = [i for i in range(start, len(entries)) if entries[i].role == "user" and end in entries[i].text]
    if len(hits) != 1:
        raise ExportError(f"--end must match exactly one subsequent user message; found {len(hits)}.")
    return hits[0] + 1


def pair_groups(entries: list[Entry]) -> Iterator[tuple[list[Entry], list[Entry]]]:
    # Group successive public assistant messages, followed by successive
    # user messages. Never collapse user wording or reorder by timestamps.
    i = 0
    while i < len(entries):
        if entries[i].role != "assistant":
            raise ExportError("Selected range has a user message before its assistant answer.")
        j = i + 1
        while j < len(entries) and entries[j].role == "assistant":
            j += 1
        k = j
        while k < len(entries) and entries[k].role == "user":
            k += 1
        yield entries[i:j], entries[j:k]
        i = k


def markdown_message(e: Entry, label: str, n: int, offset: int) -> tuple[bytes, list[dict[str, Any]]]:
    # Headers/separators are outside original content. Offsets and hashes
    # allow the exact payload bytes to be recovered even if a message itself
    # contains similar headings or trailing newlines.
    buf = bytearray(f"## {label} {n}\n\n".encode("utf-8"))
    spans = []
    for i, part in enumerate(e.parts, start=1):
        if len(e.parts) > 1:
            buf.extend(f"### Часть {i}\n\n".encode("utf-8"))
        raw = part.encode("utf-8")
        spans.append({
            "message_id": e.message_id,
            "part": i,
            "byte_offset": offset + len(buf),
            "byte_length": len(raw),
            "sha256": digest(raw),
        })
        buf.extend(raw)
        buf.extend(b"\n\n")
    if e.nontext_parts:
        buf.extend(
            f"[Примечание экспортера: пропущено нетекстовых частей: {e.nontext_parts}.]\n\n".encode("utf-8")
        )
    return bytes(buf), spans


def write_output(out: Path, match: Match, start_phrase: str, args: argparse.Namespace) -> dict[str, Any]:
    end = stop_index(match.entries, match.search_start, args.end)
    selected = match.entries[match.search_start:end]
    groups = list(pair_groups(selected))
    if out.exists():
        raise ExportError(f"Output already exists: {out}. Choose a new directory; nothing overwritten.")
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(prefix=".chat-ard-", dir=out.parent) as tmp:
        staged = Path(tmp) / "output"
        staged.mkdir()
        (staged / "pairs").mkdir()
        for index, (answers, feedback) in enumerate(groups, start=1):
            filename = f"pairs/{index:04d}.md"
            buf = bytearray(f"# Пара {index:04d}\n\n".encode("utf-8"))
            spans = []
            for label, sequence in (("Ответ ассистента", answers), ("Комментарий пользователя", feedback)):
                for n, entry in enumerate(sequence, start=1):
                    payload, payload_spans = markdown_message(entry, label, n, len(buf))
                    buf.extend(payload)
                    spans.extend(payload_spans)
            if not feedback:
                buf.extend("[Примечание экспортера: последующий комментарий в выбранном диапазоне отсутствует.]\n".encode("utf-8"))
            data = bytes(buf)
            # Verify every textual payload before accepting the file.
            for span in spans:
                piece = data[span["byte_offset"]:span["byte_offset"] + span["byte_length"]]
                if digest(piece) != span["sha256"]:
                    raise ExportError(f"Payload verification failed: {filename}.")
            (staged / filename).write_bytes(data)
            records.append({
                "file": filename,
                "sha256": digest(data),
                "assistant_message_ids": [e.message_id for e in answers],
                "user_message_ids": [e.message_id for e in feedback],
                "feedback_present": bool(feedback),
                "message_spans": spans,
            })
        write_json(staged / "messages.json", [e.json_record() for e in selected])
        prefix_file = None
        if args.include_prefix:
            prefix_file = "preceding-messages.json"
            write_json(staged / prefix_file, [e.json_record() for e in match.entries[:match.search_start]])
        manifest = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_member": match.member,
            "conversation_id": match.conversation_id,
            "conversation_title": match.title,
            "branch_leaf": match.leaf,
            "branch_selection": match.branch_kind,
            "start_phrase": start_phrase,
            "end_feedback_phrase": args.end,
            "message_count": len(selected),
            "pair_count": len(records),
            "pairs_with_feedback": sum(x["feedback_present"] for x in records),
            "nontext_parts_omitted": sum(e.nontext_parts for e in selected),
            "raw_selected_public_text": "messages.json",
            "raw_selected_public_text_sha256": digest((staged / "messages.json").read_bytes()),
            "preceding_public_text": prefix_file,
            "preceding_public_text_sha256": digest((staged / prefix_file).read_bytes()) if prefix_file else None,
            "pairs": records,
            "scope_note": (
                "Exact UTF-8 message-part text from the chosen exported branch; "
                "role/part headings and separators are exporter-added. "
                "Hidden instructions, analysis, tool activity and non-text assets "
                "are not exported. Completeness refers to this supplied export only."
            ),
        }
        write_json(staged / "manifest.json", manifest)
        if out.exists():
            raise ExportError(f"Output appeared during export: {out}. Nothing overwritten.")
        staged.rename(out)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="ChatGPT export ZIP, conversations JSON file, or extracted directory")
    starts = p.add_mutually_exclusive_group(required=True)
    starts.add_argument("--start", help="Exact literal substring of the starting assistant answer")
    starts.add_argument("--start-file", type=Path, help="UTF-8 file containing the exact start phrase")
    p.add_argument("--end", help="Optional exact substring of the last user feedback (inclusive)")
    p.add_argument("--out", type=Path, default=Path("ard-export"), help="New output directory (must not exist)")
    p.add_argument("--include-prefix", action="store_true", help="Save earlier public messages of the selected branch separately for category summary")
    p.add_argument("--conversation-id", help="Restrict search to one exported conversation ID")
    p.add_argument("--match", type=int, help="Select one of the numbered matches if ambiguous")
    branch = p.add_mutually_exclusive_group()
    branch.add_argument("--all-branches", action="store_true", help="Search all conversation branches, including edited/regenerated alternatives")
    branch.add_argument("--leaf", help="Select a particular mapping node/branch by node ID")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        phrase = args.start if args.start is not None else args.start_file.read_text(encoding="utf-8-sig").rstrip("\r\n")
        if not phrase or not phrase.strip():
            raise ExportError("Start phrase is empty.")
        if args.end is not None and not args.end.strip():
            raise ExportError("End phrase is empty.")
        if not args.source.exists():
            raise ExportError(f"Input not found: {args.source}")
        match = select(search(args.source, phrase, args), args)
        manifest = write_output(args.out, match, phrase, args)
        print(f"Conversation: {manifest['conversation_title']}")
        print(f"Branch: {manifest['branch_selection']} ({manifest['branch_leaf']})")
        print(f"Exported pairs: {manifest['pair_count']} ({manifest['pairs_with_feedback']} with feedback)")
        print(f"Public messages: {manifest['message_count']}")
        if manifest["nontext_parts_omitted"]:
            print(f"Warning: omitted non-text parts: {manifest['nontext_parts_omitted']}")
        print(f"Output: {args.out.resolve()}")
        return 0
    except (ExportError, OSError, UnicodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
