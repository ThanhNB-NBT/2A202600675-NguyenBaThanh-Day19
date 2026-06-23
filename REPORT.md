# LAB DAY 19 - GraphRAG với Tech Company Corpus

## 1. Research

**Entity Extraction:** LLM cần tách node là thực thể độc lập như công ty, tổ chức, khu vực, chính sách; thuộc tính là thông tin mô tả như năm, số liệu, vai trò. Trong bản chạy cuối, triples được trích xuất bằng NVIDIA LLM và chỉ dùng rule-based như cơ chế phụ trợ khi người chạy bật fallback.

**Deduplication:** Khử trùng lặp quan trọng vì cùng một thực thể có thể xuất hiện nhiều lần trong corpus. Nếu không dedupe, graph phình to, truy vấn 2-hop bị nhiễu và benchmark dễ trả lời lặp.

**BFS vs vector search:** BFS duyệt quan hệ nhiều bước trên graph nên tìm được liên kết gián tiếp. Vector search chỉ tìm đoạn văn gần câu hỏi nhất nên dễ bỏ lỡ câu trả lời cần ghép nhiều entity.

## 2. Implementation

- Tool chính: Python, NVIDIA LLM extraction khi có API key, NetworkX-compatible graph logic, SVG visualization fallback.
- Extractor mode: `nvidia_llm`
- NVIDIA model: `meta/llama-3.1-8b-instruct`
- NVIDIA requests: `0`
- Dataset: `dataset/*.txt`
- Chunks: `269`
- Triples: `artifacts/triples.csv`
- Graph visualization: `artifacts/knowledge_graph.png` nếu matplotlib đã cài, fallback `artifacts/knowledge_graph.svg`
- Benchmark: `artifacts/benchmark_results.csv`

## 3. Cost

- Documents: 70
- Triples: 588
- Nodes: 692
- Edges: 588
- Benchmark questions: 20
- Answer LLM requests: 40
- Runtime seconds: 77.43
- Token estimate: 213678 tokens read locally.

## 4. Deliverables Checklist

- Mã nguồn: `main.py`, `src/graphrag.py`
- Ảnh đồ thị tri thức: `artifacts/knowledge_graph.png` nếu matplotlib đã cài, fallback `artifacts/knowledge_graph.svg`
- Bảng so sánh 20 câu benchmark: `artifacts/benchmark_results.csv`
- Phân tích chi phí/thời gian: phần Cost trong báo cáo này và `artifacts/graph_stats.json`

## 5. Notes

Flat RAG retrieves top chunks. GraphRAG links the question to entities, traverses 2-hop graph facts, and adds supporting chunks from the source documents. The CSV contains the side-by-side comparison for 20 questions required by the lab.
