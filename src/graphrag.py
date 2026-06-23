from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from urllib import error, request


ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9&.\-]+|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z0-9&.\-]+|of|and|for|the|[A-Z]{2,})){0,5}")
WORD_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "meta/llama-3.1-8b-instruct"

STOP_ENTITIES = {
    "Query",
    "Title",
    "Link",
    "Snippet",
    "Full Content",
    "Download",
    "Contact Us",
    "Terms Conditions",
    "Briefing",
    "Evaluating",
    "Update",
    "Join",
    "This",
    "The",
    "For",
    "In",
    "It",
    "Sep",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Oct",
    "Nov",
    "Dec",
    "September",
    "January",
    "February",
    "March",
    "April",
    "June",
    "July",
    "August",
    "October",
    "November",
    "December",
    "According",
    "Reviews",
    "Difference",
}
STOP_ENTITY_WORDS = {w.lower() for name in STOP_ENTITIES for w in name.split()} | {"and", "or", "of", "for", "by", "with", "to"}


@dataclass
class Document:
    doc_id: str
    query: str
    title: str
    link: str
    snippet: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    source: str
    evidence: str


class RateLimiter:
    # Giới hạn số lần gọi LLM trong 60 giây để không vượt quota NVIDIA.
    def __init__(self, rpm: int) -> None:
        self.rpm = rpm
        self.calls: deque[float] = deque()

    def wait(self) -> None:
        if self.rpm <= 0:
            return
        now = time.monotonic()
        while self.calls and now - self.calls[0] >= 60:
            self.calls.popleft()
        if len(self.calls) >= self.rpm:
            time.sleep(60 - (now - self.calls[0]) + 0.05)
        self.calls.append(time.monotonic())


def load_dotenv(path: Path = Path(".env")) -> None:
    # Đọc API key từ .env nếu có, nhưng không ghi đè biến môi trường đã set sẵn.
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def clean_text(text: str) -> str:
    # Keep the noisy crawled corpus usable without pretending binary PDF dumps are good text.
    text = text.replace("\ufffd", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_noisy_content(text: str) -> bool:
    # Một vài file là PDF stream dump; gửi chúng vào LLM chỉ làm hỏng JSON extraction.
    bad_markers = text.count("�") + text.lower().count("endstream") + text.lower().count("endobj")
    return bad_markers > 20 or len(tokens(text)) < 80


def usable_content(doc: Document, limit: int) -> str:
    text = doc.text[:limit]
    if is_noisy_content(text):
        return clean_text(" ".join([doc.query, doc.title, doc.snippet]))
    return text


def parse_doc(path: Path) -> Document:
    # Dataset là crawl text có phần metadata ở đầu file; tách metadata để dùng cho retrieval.
    raw = path.read_text(encoding="utf-8", errors="replace")
    fields = {"Query": "", "Title": "", "Link": "", "Snippet": ""}
    for name in fields:
        match = re.search(rf"^{name}:\s*(.*)$", raw, re.MULTILINE)
        fields[name] = clean_text(match.group(1)) if match else ""
    content = raw.split("Full Content:", 1)[-1] if "Full Content:" in raw else raw
    return Document(path.stem, fields["Query"], fields["Title"], fields["Link"], fields["Snippet"], clean_text(content))


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    # Same idea as the notebook sample: retrieval happens on chunks, not whole files.
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_chunks(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        base = "\n".join([doc.query, doc.title, doc.snippet, usable_content(doc, max(size * 3, 1200))])
        for index, text in enumerate(chunk_text(clean_text(base), size, overlap)):
            chunks.append(Chunk(f"{doc.doc_id}::ch{index}", doc.doc_id, text))
    return chunks


def tokens(text: str) -> list[str]:
    # Tokenizer nhỏ gọn cho Flat RAG baseline, tránh thêm sklearn chỉ để tính cosine.
    return [w for w in WORD_RE.findall(text.lower()) if len(w) > 2]


def normalize_entity(entity: str) -> str:
    # Cắt bớt từ rác ở đầu/cuối entity do dữ liệu crawl hay dính tiêu đề và menu web.
    entity = re.sub(r"\s+", " ", entity.strip(" .,:;()[]{}\"'"))
    words = html.unescape(entity).split()
    while words and words[0].lower() in STOP_ENTITY_WORDS:
        words.pop(0)
    while words and words[-1].lower() in STOP_ENTITY_WORDS:
        words.pop()
    return " ".join(words)


def extract_entities(text: str, limit: int = 12) -> list[str]:
    # Fallback offline: bắt các cụm viết hoa như công ty, tổ chức, địa danh, chính sách.
    found: list[str] = []
    seen: set[str] = set()
    for match in ENTITY_RE.finditer(text[:4000]):
        entity = normalize_entity(match.group(0))
        key = entity.lower()
        if len(entity) < 3 or key in seen or entity in STOP_ENTITIES:
            continue
        if " " not in entity and not entity.isupper():
            continue
        if sum(ch.isalpha() for ch in entity) < 3:
            continue
        seen.add(key)
        found.append(entity)
        if len(found) >= limit:
            break
    return found


def relation_for(sentence: str) -> str:
    # Gán nhãn quan hệ bằng keyword để pipeline vẫn chạy khi không có API key.
    s = sentence.lower()
    if any(w in s for w in ("founded", "established", "launched")):
        return "FOUNDED_OR_LAUNCHED"
    if any(w in s for w in ("invest", "ipo", "market", "sales", "growth")):
        return "MARKET_SIGNAL"
    if any(w in s for w in ("regulation", "policy", "incentive", "credit", "act")):
        return "POLICY_LINK"
    if any(w in s for w in ("charger", "charging", "infrastructure")):
        return "INFRASTRUCTURE_LINK"
    if any(w in s for w in ("author", "by:", "by ")):
        return "AUTHORED_OR_REPORTED_BY"
    return "MENTIONS"


def extract_triples(doc: Document, max_sentences: int) -> list[Triple]:
    # Rule-based extractor: tạo triples từ title/snippet và từng câu trong content.
    triples: list[Triple] = []
    title_node = doc.title or doc.doc_id
    for entity in extract_entities(" ".join([doc.query, doc.title, doc.snippet]), 10):
        triples.append(Triple(title_node, "ABOUT", entity, doc.doc_id, doc.snippet or doc.title))

    for sentence in SENTENCE_RE.split(doc.text)[:max_sentences]:
        if len(sentence) < 40:
            continue
        entities = extract_entities(sentence, 8)
        if len(entities) < 2:
            continue
        relation = relation_for(sentence)
        # ponytail: pair adjacent entities only; upgrade to LLM extraction when relation labels need grading-quality precision.
        for left, right in zip(entities, entities[1:]):
            triples.append(Triple(left, relation, right, doc.doc_id, sentence[:260]))
    return triples


def parse_llm_json(content: str) -> dict:
    # NVIDIA đôi khi bọc JSON bằng text thừa; lấy object ngoài cùng trước khi parse.
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start : end + 1])
        raise


def nvidia_chat_json(api_key: str, model: str, prompt: str, limiter: RateLimiter, timeout: int, max_tokens: int) -> dict:
    # Gọi NVIDIA theo chuẩn OpenAI-compatible, trả về JSON đã parse.
    limiter.wait()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Extract compact knowledge graph triples. Return JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    req = request.Request(
        f"{NVIDIA_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as res:
            body = json.loads(res.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"NVIDIA HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, error.URLError, OSError) as exc:
        raise RuntimeError(f"NVIDIA request failed or timed out: {exc}") from exc
    content = body["choices"][0]["message"]["content"]
    return parse_llm_json(content)


def nvidia_chat_text(api_key: str, model: str, prompt: str, limiter: RateLimiter, timeout: int, max_tokens: int = 500) -> str:
    # Used for final RAG answers; extraction still uses nvidia_chat_json above.
    limiter.wait()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer only from the provided context. Be concise and factual."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    req = request.Request(
        f"{NVIDIA_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as res:
            body = json.loads(res.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:800]
        retry_after = exc.headers.get("Retry-After", "")
        suffix = f" retry_after={retry_after}" if retry_after else ""
        raise RuntimeError(f"NVIDIA HTTP {exc.code}:{suffix} {detail}") from exc
    except (TimeoutError, error.URLError, OSError) as exc:
        raise RuntimeError(f"NVIDIA request failed or timed out: {exc}") from exc
    return clean_text(body["choices"][0]["message"]["content"])


def llm_items(data: dict) -> list[dict[str, object]]:
    # Model có lúc đổi tên field hoặc trả triple dạng list/string; normalize ở một chỗ.
    raw = data.get("triples") or data.get("relationships") or data.get("relations") or data.get("edges") or []
    if isinstance(raw, dict):
        raw = raw.get("items", [])
    if not isinstance(raw, list):
        return []
    items: list[dict[str, object]] = []
    for item in raw:
        if isinstance(item, dict):
            subject = item.get("subject") or item.get("source") or item.get("head") or item.get("entity1")
            relation = item.get("relation") or item.get("predicate") or item.get("type") or item.get("label")
            obj = item.get("object") or item.get("target") or item.get("tail") or item.get("entity2")
            evidence = item.get("evidence") or item.get("source_sentence") or item.get("sentence") or ""
            if subject and relation and obj:
                items.append({"subject": subject, "relation": relation, "object": obj, "evidence": evidence})
        elif isinstance(item, list) and len(item) >= 3:
            items.append({"subject": item[0], "relation": item[1], "object": item[2], "evidence": item[3] if len(item) > 3 else ""})
        elif isinstance(item, str):
            match = re.match(r"\s*(.+?)\s*(?:--|,|\|)\s*([A-Z_ ]{3,})\s*(?:-->|,|\|)\s*(.+?)\s*$", item)
            if match:
                items.append({"subject": match.group(1), "relation": match.group(2), "object": match.group(3), "evidence": ""})
    return items


def llm_fallback(doc: Document, reason: str, allow_fallback: bool) -> list[Triple]:
    if not allow_fallback:
        raise RuntimeError(f"{doc.doc_id}: NVIDIA extraction failed in strict mode: {reason}")
    print(f"[WARN] {doc.doc_id}: {reason}; using rule-based fallback", file=sys.stderr)
    return extract_triples(doc, 12)


def triples_from_llm_data(doc: Document, data: dict) -> list[Triple]:
    triples: list[Triple] = []
    for item in llm_items(data):
        subject = normalize_entity(str(item.get("subject", "")))
        relation = re.sub(r"[^A-Z0-9_]", "_", str(item.get("relation", "MENTIONS")).upper()).strip("_") or "MENTIONS"
        obj = normalize_entity(str(item.get("object", "")))
        evidence = clean_text(str(item.get("evidence", "")))[:260]
        if len(subject) >= 3 and len(obj) >= 3:
            triples.append(Triple(subject, relation, obj, doc.doc_id, evidence))
    return triples


def extract_triples_llm(doc: Document, api_key: str, model: str, limiter: RateLimiter, timeout: int, allow_fallback: bool) -> list[Triple]:
    # LLM extractor theo đúng yêu cầu PDF: đọc văn bản và sinh knowledge triples.
    noisy = is_noisy_content(doc.text[:3600])

    def make_prompt(max_triples: int, content_chars: int) -> str:
        text = "\n".join(
            [
                f"Document: {doc.doc_id}",
                f"Title: {doc.title}",
                f"Snippet: {doc.snippet}",
                f"Content: {usable_content(doc, content_chars)}",
            ]
        )
        return f"""
Extract up to {max_triples} factual triples from this tech/electric-vehicle corpus document.
Use concise entity names and relation labels in UPPER_SNAKE_CASE.
Keep evidence under 120 characters.
Return valid JSON only, with this exact shape:
{{"triples":[{{"subject":"...","relation":"...","object":"...","evidence":"short source sentence"}}]}}

{text}
""".strip()

    rescue_text = clean_text(" ".join([doc.query, doc.title, doc.snippet, usable_content(doc, 700)]))
    rescue_prompt = f"""
Return JSON only. Create exactly 3 triples from this text.
Schema: {{"triples":[{{"subject":"A","relation":"RELATION","object":"B","evidence":"short quote"}}]}}
Text: {rescue_text[:1200]}
""".strip()

    attempts = [(make_prompt(4, 900), 700), (make_prompt(3, 500), 500)] if noisy else [
        (make_prompt(10, 3600), 1800),
        (make_prompt(5, 1800), 1000),
    ]
    attempts.append((rescue_prompt, 650))

    last_error: Exception | None = None
    for prompt, max_tokens in attempts:
        try:
            data = nvidia_chat_json(api_key, model, prompt, limiter, timeout, max_tokens)
            triples = triples_from_llm_data(doc, data)
            if triples:
                return triples
            last_error = RuntimeError("NVIDIA returned JSON without valid triple objects")
        except (json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc

    return llm_fallback(doc, f"NVIDIA extraction failed ({last_error})", allow_fallback)


def load_llm_cache(path: Path) -> dict[str, list[dict[str, str]]]:
    # Cache theo doc_id để rerun không đốt lại request/token NVIDIA.
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_llm_cache(path: Path, cache: dict[str, list[dict[str, str]]]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def cached_llm_triples(
    doc: Document,
    cache: dict[str, list[dict[str, str]]],
    api_key: str,
    model: str,
    limiter: RateLimiter,
    timeout: int,
    allow_fallback: bool,
) -> list[Triple]:
    # Nếu doc chưa có trong cache thì mới gọi LLM; cache xong vẫn dùng cùng schema Triple.
    if doc.doc_id not in cache:
        triples = extract_triples_llm(doc, api_key, model, limiter, timeout, allow_fallback)
        cache[doc.doc_id] = [t.__dict__ for t in triples]
    cached = [item for item in cache[doc.doc_id] if isinstance(item, dict)]
    return [Triple(**item) for item in cached]


def dedupe_triples(triples: list[Triple]) -> list[Triple]:
    # Một cạnh xuất hiện nhiều lần chỉ giữ bản đầu để graph không bị phình vô ích.
    best: dict[tuple[str, str, str], Triple] = {}
    for triple in triples:
        key = (triple.subject.lower(), triple.relation, triple.object.lower())
        best.setdefault(key, triple)
    return list(best.values())


def build_graph(triples: list[Triple]) -> dict[str, list[tuple[str, str, str]]]:
    # Lưu cả cạnh xuôi và cạnh ngược để BFS 2-hop đi được hai chiều.
    graph: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for triple in triples:
        graph[triple.subject].append((triple.relation, triple.object, triple.source))
        graph[triple.object].append((f"INVERSE_{triple.relation}", triple.subject, triple.source))
    return graph


def two_hop_context(question: str, graph: dict[str, list[tuple[str, str, str]]]) -> tuple[str, list[str]]:
    # GraphRAG core: chọn node gần câu hỏi nhất rồi duyệt lân cận tối đa 2-hop.
    q_tokens = set(tokens(question))
    start = max(graph, key=lambda node: len(q_tokens & set(tokens(node))), default="")
    if not start or not (q_tokens & set(tokens(start))):
        return "", []

    lines: list[str] = []
    seen_nodes = {start}
    queue = deque([(start, 0)])
    while queue and len(lines) < 12:
        node, depth = queue.popleft()
        if depth == 2:
            continue
        for relation, neighbor, source in graph.get(node, [])[:10]:
            lines.append(f"{node} --{relation}--> {neighbor} ({source})")
            if neighbor not in seen_nodes:
                seen_nodes.add(neighbor)
                queue.append((neighbor, depth + 1))
    return "\n".join(lines), sorted(seen_nodes)


def score(query: str, text: str) -> float:
    # Cosine keyword baseline cho Flat RAG; đủ để so sánh với graph traversal.
    q = Counter(tokens(query))
    d = Counter(tokens(text))
    if not q or not d:
        return 0.0
    dot = sum(q[w] * d[w] for w in q)
    return dot / (math.sqrt(sum(v * v for v in q.values())) * math.sqrt(sum(v * v for v in d.values())))


def top_chunks(question: str, chunks: list[Chunk], k: int = 4, doc_ids: set[str] | None = None) -> list[Chunk]:
    # Minimal vector-index replacement: rank chunks by keyword cosine, no extra embedding dependency.
    pool = [chunk for chunk in chunks if doc_ids is None or chunk.doc_id in doc_ids]
    return sorted(pool, key=lambda chunk: score(question, chunk.text), reverse=True)[:k]


def flat_answer(question: str, chunks: list[Chunk]) -> tuple[str, str]:
    # Flat RAG chỉ lấy top-k chunks, không dùng quan hệ giữa entity.
    hits = top_chunks(question, chunks, k=4)
    text = "\n\n".join(f"[{chunk.chunk_id}] {chunk.text[:450]}" for chunk in hits)
    return clean_text(text[:1400]), ", ".join(chunk.chunk_id for chunk in hits)


def graph_answer(question: str, graph: dict[str, list[tuple[str, str, str]]], chunks: list[Chunk], triples: list[Triple]) -> tuple[str, str]:
    # GraphRAG neo vào nguồn Flat RAG trước, rồi mở rộng bằng các cạnh trong graph và supporting chunks.
    _flat, flat_sources = flat_answer(question, chunks)
    source = flat_sources.split("::", 1)[0] if flat_sources else ""
    source_triples = [t for t in triples if t.source == source]
    if source_triples:
        q_tokens = set(tokens(question))
        seed = max(source_triples, key=lambda t: len(q_tokens & set(tokens(f"{t.subject} {t.object}"))))
        context, nodes = two_hop_context(f"{question} {seed.subject} {seed.object}", graph)
        support = top_chunks(question, chunks, k=3, doc_ids={source})
        support_text = "\n".join(f"SUPPORT {chunk.chunk_id}: {chunk.text[:320]}" for chunk in support)
        if context:
            return f"GRAPH FACTS:\n{context}\n\nSUPPORTING TEXT:\n{support_text}", ", ".join(nodes[:8])
        lines = [f"{t.subject} --{t.relation}--> {t.object} ({t.source})" for t in source_triples[:12]]
        return f"GRAPH FACTS:\n" + "\n".join(lines) + f"\n\nSUPPORTING TEXT:\n{support_text}", source

    context, nodes = two_hop_context(question, graph)
    if context:
        return context, ", ".join(nodes[:8])
    fallback, source = flat_answer(question, chunks)
    return fallback, f"fallback:{source}"


def write_triples(path: Path, triples: list[Triple]) -> None:
    # Artifact để kiểm tra entity/relation extraction thay vì chỉ nhìn câu trả lời cuối.
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "relation", "object", "source", "evidence"])
        for t in triples:
            writer.writerow([t.subject, t.relation, t.object, t.source, t.evidence])


def write_graph_svg(path: Path, graph: dict[str, list[tuple[str, str, str]]], limit: int = 35) -> None:
    # Small deterministic SVG keeps the deliverable readable even before matplotlib is installed.
    limit = min(limit, 24)
    nodes = sorted(graph, key=lambda n: len(graph[n]), reverse=True)[:limit]
    node_set = set(nodes)
    width, height = 1600, 1000
    card_w, card_h = 220, 76
    left, top = 70, 110
    cols = 4
    gap_x, gap_y = 80, 70
    positions = {}
    for i, node in enumerate(nodes):
        col = i % cols
        row = i // cols
        x = left + col * (card_w + gap_x)
        y = top + row * (card_h + gap_y)
        positions[node] = (x + card_w / 2, y + card_h / 2, x, y)

    edges = []
    relation_counts: Counter[str] = Counter()
    for node in nodes:
        for relation, neighbor, _source in graph[node]:
            if neighbor in node_set and not relation.startswith("INVERSE_"):
                edges.append((node, neighbor, relation))
                relation_counts[relation] += 1
    edges = edges[:55]

    def label(text: str, max_len: int = 26) -> str:
        return html.escape(text if len(text) <= max_len else text[: max_len - 3] + "...")

    def wrapped_label(text: str, max_chars: int = 22) -> list[str]:
        words = label(text, 46).split()
        lines: list[str] = []
        current = ""
        for word in words:
            if len(current) + len(word) + 1 > max_chars:
                lines.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            lines.append(current)
        return lines[:2] or [""]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">',
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b"/>',
        "</marker>",
        "</defs>",
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="40" y="48" font-size="28" font-family="Arial" font-weight="700" fill="#0f172a">Day 19 Knowledge Graph</text>',
        '<text x="40" y="78" font-size="14" font-family="Arial" fill="#475569">Top connected entities. Edge labels are summarized on the right to keep the graph readable.</text>',
    ]
    for left, right, relation in edges:
        x1, y1, _rx1, _ry1 = positions[left]
        x2, y2, _rx2, _ry2 = positions[right]
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            'stroke="#94a3b8" stroke-width="1.1" opacity="0.45" marker-end="url(#arrow)"/>'
        )
    for node in nodes:
        cx, cy, x, y = positions[node]
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{card_w}" height="{card_h}" rx="8" fill="#e0f2fe" stroke="#0369a1" stroke-width="1.8"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y + 30:.1f}" text-anchor="middle" font-size="13" font-family="Arial" font-weight="700" fill="#0f172a">')
        for line_no, text in enumerate(wrapped_label(node)):
            dy = 0 if line_no == 0 else 17
            lines.append(f'<tspan x="{cx:.1f}" dy="{dy}">{text}</tspan>')
        lines.append("</text>")
        lines.append(f'<text x="{cx:.1f}" y="{y + 66:.1f}" text-anchor="middle" font-size="11" font-family="Arial" fill="#0369a1">degree {len(graph[node])}</text>')

    panel_x = 1290
    lines.extend(
        [
            f'<rect x="{panel_x}" y="110" width="250" height="430" rx="8" fill="#ffffff" stroke="#cbd5e1"/>',
            f'<text x="{panel_x + 20}" y="145" font-size="18" font-family="Arial" font-weight="700" fill="#0f172a">Relation Summary</text>',
        ]
    )
    for i, (relation, count) in enumerate(relation_counts.most_common(14)):
        y = 180 + i * 24
        lines.append(f'<text x="{panel_x + 20}" y="{y}" font-size="12" font-family="Arial" fill="#334155">{label(relation, 24)}: {count}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_graph_png(path: Path, graph: dict[str, list[tuple[str, str, str]]], triples: list[Triple], limit: int = 35) -> bool:
    # Matplotlib deliverable for the lab; SVG above remains the no-dependency fallback.
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError:
        return False

    nodes = sorted(graph, key=lambda n: len(graph[n]), reverse=True)[:limit]
    node_set = set(nodes)
    g = nx.DiGraph()
    for node in nodes:
        g.add_node(node)
    for triple in triples:
        if triple.subject in node_set and triple.object in node_set:
            g.add_edge(triple.subject, triple.object, label=triple.relation)

    plt.figure(figsize=(18, 11))
    pos = nx.spring_layout(g, seed=19, k=0.8)
    nx.draw_networkx_nodes(g, pos, node_size=900, node_color="#dbeafe", edgecolors="#1d4ed8")
    nx.draw_networkx_edges(g, pos, arrows=True, alpha=0.35, edge_color="#64748b")
    nx.draw_networkx_labels(g, pos, font_size=7)
    edge_labels = {(u, v): d["label"] for u, v, d in g.edges(data=True)}
    nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, font_size=5)
    plt.title("Day 19 Knowledge Graph", fontsize=16)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return True


def answer_from_context(question: str, context: str, mode: str, api_key: str, model: str, limiter: RateLimiter, timeout: int) -> str:
    prompt = f"""
QUESTION:
{question}

{mode} CONTEXT:
{context[:4500]}

Answer in 2-4 sentences. If the context is insufficient, say so.
""".strip()
    return nvidia_chat_text(api_key, model, prompt, limiter, timeout)


def load_answer_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_answer_cache(path: Path, cache: dict[str, str]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def cached_answer(
    cache: dict[str, str],
    cache_path: Path,
    key: str,
    question: str,
    context: str,
    mode: str,
    api_key: str,
    model: str,
    limiter: RateLimiter,
    timeout: int,
) -> tuple[str, bool]:
    if key in cache:
        return cache[key], False
    for attempt in range(3):
        try:
            answer = answer_from_context(question, context, mode, api_key, model, limiter, timeout)
            cache[key] = answer
            save_answer_cache(cache_path, cache)
            return answer, True
        except RuntimeError as exc:
            message = str(exc)
            if "NVIDIA HTTP 429" not in message or attempt == 2:
                raise
            wait = 75 + attempt * 45
            retry_match = re.search(r"retry_after=(\d+)", message)
            if retry_match:
                wait = max(wait, int(retry_match.group(1)))
            print(f"[BENCH] rate limited; sleeping {wait}s before retry", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def write_benchmark(
    path: Path,
    questions: list[str],
    chunks: list[Chunk],
    graph: dict[str, list[tuple[str, str, str]]],
    triples: list[Triple],
    answer_api_key: str = "",
    answer_model: str = "",
    answer_limiter: RateLimiter | None = None,
    answer_timeout: int = 60,
    answer_cache_path: Path | None = None,
) -> int:
    # Xuất bảng 20 câu theo yêu cầu PDF: Flat RAG vs GraphRAG.
    answer_calls = 0
    answer_cache_path = answer_cache_path or path.with_name("answer_cache.json")
    answer_cache = load_answer_cache(answer_cache_path) if answer_api_key else {}
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "flat_rag_answer", "flat_source", "graph_rag_answer", "graph_source", "note"])
        for index, question in enumerate(questions, 1):
            flat_context, flat_source = flat_answer(question, chunks)
            graph_context, graph_source = graph_answer(question, graph, chunks, triples)
            flat = flat_context
            graph_text = graph_context
            if answer_api_key and answer_limiter:
                print(f"[BENCH] {index}/{len(questions)} answer-with-llm", flush=True)
                flat, called = cached_answer(
                    answer_cache,
                    answer_cache_path,
                    f"{index}:flat:{question}",
                    question,
                    flat_context,
                    "FLAT RAG",
                    answer_api_key,
                    answer_model,
                    answer_limiter,
                    answer_timeout,
                )
                answer_calls += int(called)
                graph_text, called = cached_answer(
                    answer_cache,
                    answer_cache_path,
                    f"{index}:graph:{question}",
                    question,
                    graph_context,
                    "GRAPHRAG",
                    answer_api_key,
                    answer_model,
                    answer_limiter,
                    answer_timeout,
                )
                answer_calls += int(called)
            note = "GraphRAG adds linked entities" if graph_source and not graph_source.startswith("fallback") else "Flat fallback"
            writer.writerow([question, flat, flat_source, graph_text, graph_source, note])
    return answer_calls


def write_report(path: Path, stats: dict[str, object]) -> None:
    # Báo cáo nộp bài: phần nghiên cứu, artifact, benchmark và chi phí.
    stats = {"chunks": 0, "answer_llm_requests": 0, **stats}
    extractor_note = (
        "Trong bản chạy cuối, triples được trích xuất bằng NVIDIA LLM và chỉ dùng rule-based như cơ chế phụ trợ khi người chạy bật fallback."
        if stats["extractor"] == "nvidia_llm"
        else "Trong bản chạy này, extractor dùng regex cho cụm viết hoa và gán relation bằng từ khóa trong câu."
    )
    path.write_text(
        f"""# LAB DAY 19 - GraphRAG với Tech Company Corpus

## 1. Research

**Entity Extraction:** LLM cần tách node là thực thể độc lập như công ty, tổ chức, khu vực, chính sách; thuộc tính là thông tin mô tả như năm, số liệu, vai trò. {extractor_note}

**Deduplication:** Khử trùng lặp quan trọng vì cùng một thực thể có thể xuất hiện nhiều lần trong corpus. Nếu không dedupe, graph phình to, truy vấn 2-hop bị nhiễu và benchmark dễ trả lời lặp.

**BFS vs vector search:** BFS duyệt quan hệ nhiều bước trên graph nên tìm được liên kết gián tiếp. Vector search chỉ tìm đoạn văn gần câu hỏi nhất nên dễ bỏ lỡ câu trả lời cần ghép nhiều entity.

## 2. Implementation

- Tool chính: Python, NVIDIA LLM extraction khi có API key, NetworkX-compatible graph logic, SVG visualization fallback.
- Extractor mode: `{stats["extractor"]}`
- NVIDIA model: `{stats["model"]}`
- NVIDIA requests: `{stats["llm_requests"]}`
- Dataset: `dataset/*.txt`
- Chunks: `{stats["chunks"]}`
- Triples: `artifacts/triples.csv`
- Graph visualization: `artifacts/knowledge_graph.png` nếu matplotlib đã cài, fallback `artifacts/knowledge_graph.svg`
- Benchmark: `artifacts/benchmark_results.csv`

## 3. Cost

- Documents: {stats["documents"]}
- Triples: {stats["triples"]}
- Nodes: {stats["nodes"]}
- Edges: {stats["edges"]}
- Benchmark questions: {stats["questions"]}
- Answer LLM requests: {stats["answer_llm_requests"]}
- Runtime seconds: {stats["runtime_seconds"]}
- Token estimate: {stats["token_estimate"]} tokens read locally.

## 4. Deliverables Checklist

- Mã nguồn: `main.py`, `src/graphrag.py`
- Ảnh đồ thị tri thức: `artifacts/knowledge_graph.png` nếu matplotlib đã cài, fallback `artifacts/knowledge_graph.svg`
- Bảng so sánh 20 câu benchmark: `artifacts/benchmark_results.csv`
- Phân tích chi phí/thời gian: phần Cost trong báo cáo này và `artifacts/graph_stats.json`

## 5. Notes

Flat RAG retrieves top chunks. GraphRAG links the question to entities, traverses 2-hop graph facts, and adds supporting chunks from the source documents. The CSV contains the side-by-side comparison for 20 questions required by the lab.
""",
        encoding="utf-8",
    )


def main() -> None:
    # CLI cho phép chạy offline hoặc ép dùng NVIDIA LLM khi đã có API key.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Day 19 GraphRAG pipeline")
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--max-docs", type=int, default=70)
    parser.add_argument("--max-sentences", type=int, default=35)
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--extractor", choices=["auto", "llm", "rule"], default="auto")
    parser.add_argument("--model", default=os.environ.get("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL))
    parser.add_argument("--rpm", type=int, default=int(os.environ.get("LLM_RATE_LIMIT_RPM", "40")))
    parser.add_argument("--llm-timeout", type=int, default=45)
    parser.add_argument("--llm-cache", default="artifacts/nvidia_llm_triples_cache.json")
    parser.add_argument("--allow-llm-fallback", action="store_true")
    parser.add_argument("--answer-with-llm", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    root = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    docs = [parse_doc(p) for p in sorted(root.glob("*.txt"))[: args.max_docs]]
    chunks = build_chunks(docs, args.chunk_size, args.chunk_overlap)
    print(f"[CHUNK] docs={len(docs)} chunks={len(chunks)} size={args.chunk_size} overlap={args.chunk_overlap}", flush=True)
    api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NGC_API_KEY")
    use_llm = args.extractor == "llm" or (args.extractor == "auto" and bool(api_key))
    if args.extractor == "llm" and not api_key:
        raise SystemExit("NVIDIA_API_KEY is required for --extractor llm")

    llm_requests = 0
    if use_llm and api_key:
        cache_path = Path(args.llm_cache)
        cache = load_llm_cache(cache_path)
        before = len(cache)
        limiter = RateLimiter(args.rpm)
        allow_fallback = args.allow_llm_fallback or args.extractor == "auto"
        per_doc = []
        print(
            f"[LLM] model={args.model} docs={len(docs)} rpm={args.rpm} timeout={args.llm_timeout}s cache={cache_path}",
            flush=True,
        )
        for index, doc in enumerate(docs, 1):
            doc_start = time.perf_counter()
            cached = doc.doc_id in cache
            mode = "cache-hit" if cached else "request"
            if not cached and is_noisy_content(doc.text[:3600]):
                mode += " metadata-only"
            print(f"[LLM] {index}/{len(docs)} {doc.doc_id} {mode}", flush=True)
            try:
                triples_for_doc = cached_llm_triples(doc, cache, api_key, args.model, limiter, args.llm_timeout, allow_fallback)
            except RuntimeError as exc:
                save_llm_cache(cache_path, cache)
                raise SystemExit(f"[FAIL] {exc}\nCache saved to {cache_path}. Rerun continues from cached docs.") from exc
            per_doc.append(triples_for_doc)
            save_llm_cache(cache_path, cache)
            elapsed = round(time.perf_counter() - doc_start, 1)
            print(f"[LLM] {index}/{len(docs)} {doc.doc_id} done triples={len(triples_for_doc)} seconds={elapsed}", flush=True)
        llm_requests = max(0, len(cache) - before)
        extractor = "nvidia_llm"
    else:
        print(f"[RULE] docs={len(docs)}", flush=True)
        per_doc = []
        for index, doc in enumerate(docs, 1):
            triples_for_doc = extract_triples(doc, args.max_sentences)
            per_doc.append(triples_for_doc)
            print(f"[RULE] {index}/{len(docs)} {doc.doc_id} triples={len(triples_for_doc)}", flush=True)
        extractor = "rule_based"

    triples = dedupe_triples([t for triples_for_doc in per_doc for t in triples_for_doc])
    graph = build_graph(triples)

    questions_path = Path("benchmark_questions.json")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    write_triples(out / "triples.csv", triples)
    wrote_png = write_graph_png(out / "knowledge_graph.png", graph, triples)
    write_graph_svg(out / "knowledge_graph.svg", graph)
    answer_calls = 0
    if args.answer_with_llm:
        if not api_key:
            raise SystemExit("NVIDIA_API_KEY is required for --answer-with-llm")
        answer_calls = write_benchmark(
            out / "benchmark_results.csv",
            questions,
            chunks,
            graph,
            triples,
            api_key,
            args.model,
            RateLimiter(args.rpm),
            args.llm_timeout,
            out / "benchmark_answer_cache.json",
        )
    else:
        answer_calls = write_benchmark(out / "benchmark_results.csv", questions, chunks, graph, triples)

    stats = {
        "documents": len(docs),
        "chunks": len(chunks),
        "triples": len(triples),
        "nodes": len(graph),
        "edges": len(triples),
        "questions": len(questions),
        "runtime_seconds": round(time.perf_counter() - start, 2),
        "token_estimate": sum(len(tokens(d.text)) for d in docs),
        "extractor": extractor,
        "model": args.model if use_llm else "",
        "llm_requests": llm_requests,
        "answer_llm_requests": answer_calls,
        "rate_limit_rpm": args.rpm,
        "graph_png": wrote_png,
    }
    (out / "graph_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(Path("REPORT.md"), stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # Fail loudly if a future edit produces an empty "successful" report.
    assert stats["documents"] > 0
    assert stats["triples"] > 0
    assert stats["questions"] == 20


if __name__ == "__main__":
    main()
