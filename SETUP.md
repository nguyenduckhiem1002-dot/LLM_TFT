# TFT Coach trên macOS

Mã nguồn dành cho Apple Silicon. Mã nguồn dùng adapter trong lora của kho. Ảnh, lịch sử đấu và bản huấn luyện cục bộ được giữ ngoài Git.

## Chuẩn bị

Cần Xcode Command Line Tools, Python 3.12 và uv. Cần tải các tệp Git LFS của kho. Bản chạy MLX dùng Qwen/Qwen3-0.6B gốc trong bộ nhớ đệm Hugging Face và adapter LoRA. Chạy tại thư mục gốc của dự án.

```bash
uv venv --python 3.12
uv pip install fastapi uvicorn requests pydantic pillow numpy mlx-lm rapidocr-onnxruntime
hf download Qwen/Qwen3-0.6B
mkdir -p bin model
if [ ! -e model/lora ] && [ -d lora ]
then
  ln -s ../lora model/lora
fi
for tool in vision input hud overlay
do
  swiftc -O "native/tft_${tool}.swift" -o "bin/tft-${tool}"
done
.venv/bin/python -m unittest discover -s tests
```

macOS cần cho phép ghi màn hình để đọc cửa sổ TFT và quyền Trợ năng để điều khiển. Cửa sổ thử nghiệm có kích thước 1280 × 752 kể cả thanh tiêu đề.

## Thử một trận

```bash
TFT_ADAPTER="$PWD/model/lora" TFT_SINGLE_GAME=1 TFT_SCAN_TIMING=1 TFT_REVIEW=0 ./scripts/start_all.sh --mlx --no-hud
```

Mở [bảng điều khiển](http://127.0.0.1:8765), bật tự chơi và tự nhận trận ở sảnh. Chế độ một trận tắt thao tác khi nhận diện được kết quả. Có thể tắt tự chơi trên bảng điều khiển bất kỳ lúc nào. Mỗi dòng trong .runtime/scan-timing.jsonl lần lượt ghi giây Unix, vòng, mili giây OCR, tổng mili giây quét và quyết định, cùng cờ có kết quả thao tác. Cờ này không xác nhận thao tác đã thành công.

### OCR dự phòng

Khi Apple Vision quá hạn, cài bộ nhận dạng riêng và đặt TFT_LOCAL_OCR=1 trước khi khởi động. Kiểm tra lại số máu, vàng và tên cửa hàng vì bộ nhận dạng này có thể bỏ sót dấu tiếng Việt và chữ nhỏ.

```bash
uv pip install --target .runtime/ocr-lib rapidocr-onnxruntime==1.4.4 'numpy<2.3'
```

### Giáo viên Claude-DS

TFT_REVIEW=1 bật đánh giá sau vòng và sau trận qua chương trình ~/.local/bin/claude-ds đã cấu hình. Giáo viên nhận dữ liệu trận đã lọc, gồm các số đo, mã sự kiện, đội hình mục tiêu, ô và trang bị nhận diện được. Không gửi ảnh hay văn bản OCR thô. Mỗi nhận xét được lưu trong .runtime/round_learning. Chỉ các mã có bằng chứng cục bộ và độ tin cậy cao tạo ví dụ học từ câu trả lời định sẵn. Nhận xét tự do chỉ phục vụ rà soát. Khi đã có .runtime/training/latest.json, bỏ TFT_ADAPTER để tự chọn bản mới nhất. Thêm --train để bật tiến trình theo dõi dữ liệu MLX. Cứ 25 ván đã phân tích, hệ thống train nếu có mẫu thay đổi. Xem mục 4 của README_MAC.md để biết cách chấm adapter. Quyết định thao tác trực tiếp phụ thuộc luật trong coach/autoplay.py.
