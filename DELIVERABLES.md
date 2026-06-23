# Day 19 Deliverables

## 1. Mã nguồn

- `main.py`
- `src/graphrag.py`
- `benchmark_questions.json`
- `requirements.txt`

Chạy lại pipeline:

```powershell
python main.py --extractor llm --model meta/llama-3.1-8b-instruct --rpm 39 --llm-timeout 120
```

Nếu muốn câu trả lời benchmark do NVIDIA viết lại từ context:

```powershell
python main.py --extractor llm --model meta/llama-3.1-8b-instruct --rpm 39 --llm-timeout 120 --answer-with-llm
```

## 2. Ảnh đồ thị tri thức

- `artifacts/knowledge_graph.svg`
- `artifacts/knowledge_graph.png` nếu máy đã cài `matplotlib`

Mở SVG trên PowerShell:

```powershell
Start-Process artifacts\knowledge_graph.svg
```

## 3. Bảng so sánh 20 câu benchmark

- `artifacts/benchmark_results.csv`

Mở bằng Excel:

```powershell
Start-Process artifacts\benchmark_results.csv
```

Xem nhanh bằng terminal:

```powershell
Get-Content artifacts\benchmark_results.csv -TotalCount 5
```

## 4. Phân tích chi phí

- `REPORT.md`
- `artifacts/graph_stats.json`

Xem thống kê:

```powershell
Get-Content artifacts\graph_stats.json
```
