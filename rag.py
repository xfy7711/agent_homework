import math
import re
from pathlib import Path


DATA_PATH = Path("data/learning_docs.md")


def load_documents(path: Path = DATA_PATH) -> str:
    if not path.exists():
        raise FileNotFoundError(f"找不到知识库文件：{path}")
    return path.read_text(encoding="utf-8")


def split_chunks(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if paragraph.startswith("#") and current:
            chunks.append(current)
            current = paragraph
            continue

        if len(current) + len(paragraph) <= chunk_size:
            current = f"{current}\n{paragraph}".strip()
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    expanded: list[str] = []
    for chunk in chunks:
        if len(chunk) <= chunk_size:
            expanded.append(chunk)
            continue

        start = 0
        while start < len(chunk):
            expanded.append(chunk[start : start + chunk_size])
            start += chunk_size - overlap

    return expanded


def tokenize(text: str) -> list[str]:
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    words = re.findall(r"[A-Za-z0-9_.+-]+", text.lower())
    bigrams = [text[i : i + 2] for i in range(max(0, len(text) - 1))]
    chinese_bigrams = [item for item in bigrams if re.fullmatch(r"[\u4e00-\u9fff]{2}", item)]
    return chinese_chars + chinese_bigrams + words


def vectorize(text: str, dim: int = 384) -> list[float]:
    vector = [0.0] * dim
    for token in tokenize(text):
        index = hash(token) % dim
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class SimpleRAG:
    def __init__(self, path: Path = DATA_PATH, chunk_size: int = 220, overlap: int = 40) -> None:
        self.path = path
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks = split_chunks(load_documents(path), chunk_size=chunk_size, overlap=overlap)
        self.embeddings = [vectorize(chunk) for chunk in self.chunks]

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[float, str]]:
        query_vector = vectorize(query)
        scored = [
            (cosine_similarity(query_vector, embedding), chunk)
            for chunk, embedding in zip(self.chunks, self.embeddings)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]

    def format_context(self, query: str, top_k: int = 3) -> str:
        results = self.retrieve(query, top_k=top_k)
        lines = []
        for index, (score, chunk) in enumerate(results, start=1):
            lines.append(f"[资料{index} | 相似度 {score:.3f}]\n{chunk}")
        return "\n\n".join(lines)


def main() -> None:
    rag = SimpleRAG()
    query = "我还有 7 天准备 Python 期末考试，每天 2 小时，基础一般"
    print(rag.format_context(query))


if __name__ == "__main__":
    main()
