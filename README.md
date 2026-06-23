# Day 19 GraphRAG

Chạy pipeline:

```powershell
python main.py
```

Chạy bằng NVIDIA LLM, giới hạn 40 request/phút:

```powershell
$env:NVIDIA_API_KEY="your_key_here"
$env:NVIDIA_MODEL="meta/llama-3.1-8b-instruct"
python main.py --extractor llm --model meta/llama-3.1-8b-instruct --rpm 40 --llm-timeout 120
```

`--extractor llm` chạy strict: NVIDIA lỗi thì dừng để tránh kết quả bị pha rule-based.
Nếu muốn benchmark có câu trả lời do NVIDIA viết từ Flat RAG context và GraphRAG facts:

```powershell
python main.py --extractor llm --model meta/llama-3.1-8b-instruct --rpm 40 --llm-timeout 120 --answer-with-llm
```

Nếu chấp nhận fallback cho vài document lỗi:

```powershell
python main.py --extractor llm --model meta/llama-3.1-8b-instruct --rpm 40 --llm-timeout 120 --allow-llm-fallback
```

Nếu máy chưa có thư viện theo đề:

```powershell
pip install -r requirements.txt
```

Kết quả nằm trong:

- `REPORT.md`
- `artifacts/triples.csv`
- `artifacts/benchmark_results.csv`
- `artifacts/knowledge_graph.svg`
- `artifacts/graph_stats.json`
