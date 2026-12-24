# FinAgent

FinAgent là dự án hỏi đáp số liệu trên báo cáo tài chính năm của doanh nghiệp Việt Nam. Hệ thống nghiên cứu tách câu hỏi thành các nhu cầu dữ liệu theo mã chứng khoán, kỳ và phạm vi báo cáo, rồi tìm bảng, trích xuất số liệu có nguồn và kiểm tra phép tính trước khi trả lời.

- **Nhánh `main`** cung cấp tiền xử lý dữ liệu OCR, xây chỉ mục và truy xuất nhóm bằng chứng từ câu hỏi tiếng Việt. Truy xuất lai kết hợp BM25 với embedding BGE-M3 và hợp nhất kết quả bằng Reciprocal Rank Fusion (RRF). [Thiết kế lập kế hoạch truy vấn](docs/query-paraphrasing.md)
- **Nhánh phát triển `feat/dynamic-agentic-rag`** bổ sung Semantic Layer, trích xuất ô có nguồn, tính toán có kiểm tra và ba cấu hình hỏi đáp đầu cuối. Advanced RAG dùng luồng cơ sở. Fixed Adaptive RAG chọn bước tiếp theo theo luật. Dynamic Agentic RAG dùng mô hình để chọn trong số các hành động được phép.
- **Dữ liệu nguồn** là ViFinQA, gồm 1.012 câu hỏi tiếng Việt và 1.973 báo cáo OCR của 100 doanh nghiệp niêm yết trong giai đoạn 2015–2025. [Mô tả dữ liệu](data/README.md)

## Thử truy xuất trên `main`

Chạy từ thư mục gốc với các thư viện trong [requirements.txt](requirements.txt), snapshot SQLite và hai chỉ mục bảng đã chuẩn bị tương ứng. Ví dụ dùng đường dẫn SQLite mặc định và chỉ mục dense xây bằng FP16. Bỏ `--fp16` nếu chỉ mục đã được xây với FP32.

```powershell
python -m src.main.build_indexes search --chunk-types table --fp16 --query "doanh thu thuần" --ticker FPT --year 2023 --scope consolidated
```

Lệnh trả về các đoạn bằng chứng đã xếp hạng. Dùng `python -m src.main.build_indexes --help` để xem tùy chọn xây và đọc chỉ mục. [Mã CLI](src/main/build_indexes.py)

## Đánh giá trên Holdout100

Lượt đánh giá ngày 15/12/2026 chạy ba cấu hình trên cùng 100 câu. Accuracy trong bảng tính trên **98 câu có thể trả lời và chấm được (AE)**, bao gồm các lượt không trả lời. Hai câu thiếu dữ liệu được chấm riêng. Latency và chi phí ghi nhận trên toàn bộ 100 câu của mỗi cấu hình.

| Cấu hình | Đúng / AE | Accuracy | Sai / AE | Không trả lời / AE | Từ chối đúng khi thiếu dữ liệu | Latency P50 / P95 (giây) | Chi phí ghi nhận (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Advanced RAG | 11/98 | 11,22% | 1 | 86 | 2/2 | 6,38 / 16,83 | 0,0901786 |
| Fixed Adaptive RAG | 13/98 | 13,27% | 4 | 81 | 2/2 | 7,99 / 41,26 | 0,1426365 |
| Dynamic Agentic RAG | 13/98 | 13,27% | 2 | 83 | 2/2 | 14,01 / 42,48 | 0,1948820 |

Trong phép so sánh chính, Dynamic cao hơn Advanced **2,04 điểm phần trăm** (CI 95% bootstrap theo cặp từ −2,04 đến +6,12 điểm phần trăm, McNemar exact hai phía `p = 0,625`). Kết quả từ một lượt chạy chưa đủ để xác lập cải thiện về accuracy. Phân tích lỗi ghi nhận **235/250 lượt không trả lời trên AE** dừng trước khi gọi xếp hạng bảng, với các điểm nghẽn chính ở lập kế hoạch và ánh xạ chỉ tiêu.

**Định danh để đối chiếu.** Lượt chạy `exec-1-20261215T120445Z`, runtime `a18294b`, scorer `7d785da` với scoring semantics 2, model label `gpt-6-luna`. Các điểm số áp dụng cho snapshot đã đánh giá. Tập nhãn chuẩn Holdout100 và artifact chạy được lưu riêng.
