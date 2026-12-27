# TFT Coach (macOS) — Hướng dẫn sử dụng & Fine-tune

Bộ công cụ trợ lý TFT Set 19 chạy hoàn toàn local trên Apple Silicon, gồm:
- **`model/`**: `TFT-Qwen3-0.6B` (bản `gguf/tft-qwen3-0.6b-q8_0.gguf` + `lora/adapters.safetensors`).
- **`bin/tft-vision`**: Binary Swift chụp cửa sổ game TFT (không ảnh hưởng cửa sổ YouTube bên cạnh) và đọc chữ Tiếng Việt/Anh bằng **Apple Vision OCR**.
- **`bin/tft-hud`**: Cửa sổ nổi gọn nhẹ (~390px) đặt cạnh cửa sổ game TFT, có nút **Pin: ON/OFF** (luôn nổi trên cùng).
- **`coach/`**: Backend FastAPI + giao diện gợi ý real-time (Save/Level/Roll, mua tướng, xoay bài Top 3 Meta, chọn lõi, ghép đồ, hỏi đáp TFT).
- **`finetune/`**: Pipeline fine-tune LoRA bằng **MLX** (`mlx-lm`) trên GPU Apple Silicon.

---

## 1. Chạy hằng ngày

```bash
# Chạy từ thư mục gốc của kho
./scripts/start_all.sh
```

- Lần đầu chụp màn hình game, macOS sẽ hỏi quyền **Screen Recording (Ghi màn hình)**: bật cho Terminal (hoặc `tft-hud`) trong **System Settings → Privacy & Security → Screen Recording**, rồi khởi động lại app.
- Chọn cửa sổ **League of Legends / TFT** trong dropdown ở đầu panel.
- Bấm **Quét & Gợi ý (R)** (hoặc phím `R` / `Space`) mỗi khi roll hoặc sang vòng mới, hoặc bật **Auto: 4s** (tự bỏ qua gọi LLM nếu shop/vàng/vòng không đổi).
- Nếu muốn mở bằng trình duyệt thay vì cửa sổ nổi: `./scripts/start_all.sh --no-hud` rồi vào `http://127.0.0.1:8765`.
- Thêm `--no-overlay` nếu không muốn bật overlay trong suốt trên cửa sổ game.

---

## 1.4. Giảm tải khi tự chơi nhiều ván trên Mac

Khởi động Coach cho phiên tự chơi không có HUD bằng lệnh sau. Lệnh này không tự tìm trận.

```bash
TFT_SINGLE_GAME=1 TFT_LOCAL_OCR=1 ./scripts/start_all.sh --mlx --no-hud --no-overlay
```

- Coach chỉ nạp MLX khi cần suy luận. Sau 120 giây không có yêu cầu mới, Coach dừng tiến trình MLX do chính nó tạo. Lần hỏi đầu có thể chậm hơn. Dùng `TFT_KEEP_MLX=1` nếu cần giữ máy chủ MLX luôn sẵn sàng trên cổng 8080.
- Trước khi bấm Chơi lại hoặc Bắt đầu, `coach.timed_session` kiểm tra cột MEM của TFT trong `top` và mức áp lực bộ nhớ của macOS. Nếu TFT dùng từ 60% RAM vật lý (khoảng 9,6 GiB trên máy 16 GiB), hệ thống báo áp lực bộ nhớ hoặc không đọc được số đo, phiên chuyển sang `memory_pause` và kiểm tra lại sau 15 giây. Đây là ngưỡng phòng ngừa, không giới hạn lượng RAM game có thể cấp phát trong trận.
- Xem `.runtime/session-<mốc bắt đầu>/memory.json` để biết số đo gần nhất. Nếu TFT vẫn dùng nhiều bộ nhớ sau trận, hãy đóng và mở lại TFT ở sảnh. Coach sẽ tìm lại cửa sổ ở ván mới. Phiên vẫn giữ thời hạn và số trận đã lưu.
- Trình ghi cửa hàng chỉ lưu ảnh khi nhật ký hành động thay đổi. Các bản ghi roll vẫn tham chiếu đến ảnh tương ứng. Các ảnh đã có được giữ nguyên.

## 1.5. Overlay trên game & Theo dõi Pool tự động

- **`bin/tft-overlay`**: Cửa sổ trong suốt, xuyên chuột (`ignoresMouseEvents`) vẽ khung màu trực tiếp lên cửa sổ game TFT khi game đang ở phía trước (frontmost):
  - **Xanh lá**: Tướng thuộc đội hình #1 cần mua.
  - **Xanh dương**: Tướng hợp đội hình #2–3 (flex) hoặc gợi ý **LÊN CẤP** / chọn trang bị.
  - **Vàng**: Cặp tướng đang có trên sân/chờ để lên 2★.
  - **Cam**: Nhãn **ROLL** (kèm số vàng cần giữ & số lượt roll) và **CHỌN ★** khi chọn Lõi nâng cấp.
  - Có nút **Overlay: ON/OFF** trên giao diện để bật/tắt nhanh.
  - Biên dịch lại overlay khi sửa `native/tft_overlay.swift`:
    ```bash
    swiftc -O native/tft_overlay.swift -o bin/tft-overlay
    ```
- **Tự nhận mua tướng & Pool ván này**: Khi bạn mua tướng trong shop (vàng giảm đúng giá tướng và ô shop trống đi), hệ thống tự cộng vào danh sách **Đã có (tự nhận)** và tính tỉ lệ xuất hiện của tướng trong shop. Bấm `✕` trên chip tướng nếu cần sửa tay, hoặc bấm **Ván mới** khi bắt đầu trận mới.
- **Giải thích (AI)**: Quyết định mua/roll/lên cấp/lõi chạy tức thì bằng rule engine; bấm **Giải thích (AI)** khi muốn LLM Qwen3-0.6B giải thích lý do chi tiết.
- **Tùy chỉnh dữ liệu**: Cập nhật tier lõi trong `data/augment_tiers.json` (`S`/`A`/`B`/`C`) và giá tướng tự học trong `data/champion_costs.json`.
- *Giới hạn hiện tại*: OCR chưa đọc biểu tượng tướng trên sân/hàng chờ hoặc mảnh đồ ở hàng chờ đồ; các mảnh đồ vẫn nhập nhanh bằng các nút `+ Kiếm`, `+ Cung`...

---

## 2. Cân chỉnh vùng OCR (ROI) cho cửa sổ nhỏ

Vì bạn chơi dạng cửa sổ nhỏ, nếu khung cắt bị lệch:
1. Bấm **Quét & Gợi ý** 1 lần rồi bấm nút **ROI** trên giao diện để xem ảnh chụp kèm các khung màu.
2. Chỉnh toạ độ chuẩn hóa `[0.0 - 1.0]` trong `data/rois.json` (`x`, `y`, `w`, `h`).

---

## 3. Cập nhật Meta Comps & Từ điển Việt–Anh

- Thêm/sửa đội hình meta trong `data/meta_comps.json`.
- Thêm/sửa tên tộc/hệ, trang bị, lõi tiếng Việt sang tiếng Anh trong `data/vi_en_mapping.json`.

---

## 4. Fine-tune tiếp bằng MLX trên Mac

1. Chuẩn bị dữ liệu JSONL mẫu (hoặc truyền file JSONL của bạn qua `--input`):
   ```bash
   .venv/bin/python finetune/prepare_data.py
   ```
2. Chạy fine-tune LoRA (thêm `--resume` để train tiếp từ `model/lora/adapters.safetensors`, lưu ý sẽ tải base `Qwen/Qwen3-0.6B` từ Hugging Face ở lần chạy đầu):
   ```bash
   ./finetune/train.sh --resume
   ```
3. Gộp adapter thành model hoàn chỉnh và hướng dẫn xuất ra GGUF:
   ```bash
   ./finetune/fuse_and_export.sh
   ```
4. Đánh giá model trên tập `test.jsonl` qua `llama-server`:
   ```bash
   .venv/bin/python finetune/eval_model.py
   ```

## Fine-tune liên tục và kiểm tra kết quả

Khi đã đóng phiên Coach cũ, chạy trong thư mục dự án

```bash
./scripts/start_all.sh --train
```

- Coach chạy bộ luật mới và vẫn dùng GGUF cho phần giải thích. Cờ `--train` bật theo dõi cùng phiên Coach. Đóng Coach sẽ dừng trình theo dõi. Để chạy riêng ở Terminal khác, dùng `.venv/bin/python -u -m finetune.continuous --watch`.
- Khi phát hiện giao dịch qua thay đổi shop và vàng, Coach lưu tên tướng theo giai đoạn tại `.runtime/observed_units.json`. Mỗi cặp giai đoạn và tướng chỉ ghi một lần. Câu trả lời lấy từ `data/champion_bis.json` và `data/meta_comps.json`. Lượt mua chỉ giúp chọn tình huống, không chứng minh nước đi đó tốt. Xếp hạng cuối trận được xử lý riêng ở `coach/rl_store.py`.
- Có thể bổ sung câu trả lời đã kiểm tra vào `data/finetune/reviewed.jsonl`, mỗi dòng một mẫu như bên dưới. Câu hỏi trùng sẽ dùng câu trả lời cuối. Vòng lặp không dùng trực tiếp log OCR thô.
- Cứ 5 phút, `--train` kiểm tra mốc 25 ván đã được phân tích. Khi tới mốc và tập train có thay đổi, MLX chạy một lượt qua dữ liệu (`--epochs 1`, hoặc `--iters <n>`) từ adapter gần nhất. Nếu tập test có dưới 50 mẫu cho mỗi action save/level/roll thì bỏ qua lượt train và báo `insufficient_data`, vì chưa đủ dữ liệu để biết bản mới có tốt hơn không. Cần có Qwen/Qwen3-0.6B trong cache. Huấn luyện có thể làm giảm FPS khi dùng chung GPU.
- `prepare_data.py` giữ nguyên valid/test trong thư mục đầu ra, kể cả nhãn. Chỉ truyền `--log` với dữ liệu đã kiểm duyệt. Chế độ liên tục dùng bộ riêng ở `.runtime/training/holdout`, giữ phân vùng hỏi đáp cũ và chia riêng bốn dạng quyết định JSON. Cả hai lưu SHA-256 và dừng nếu dữ liệu đánh giá thay đổi. Nếu holdout cũ thiếu hẳn một action, chương trình lập bộ mới và chuyển bộ cũ vào `superseded-*`, điểm trên hai bộ không so sánh được. Sau đó nếu báo `Review changed`, chạy lại `.venv/bin/python -m finetune.legacy_review` (dùng lại các lô đã duyệt). Giữ cả thư mục khi chuyển máy. Muốn lập bộ mới, dùng thư mục mới và chấm lại mốc đối chứng.
- Chấm loss trên toàn bộ test và sinh câu trả lời cho từng mẫu quyết định. So theo cặp với bản cũ bằng bootstrap. Bản thử phải có JSON hợp lệ từ 99,5% và cận dưới 95% của chênh lệch không thấp hơn -1 điểm phần trăm, ở cả tỉ lệ quyết định đúng và độ chính xác cân bằng save/level/roll. Dưới 50 mẫu mỗi action thì kết luận là không đủ dữ liệu. Val loss cần có mốc đầu và checkpoint hợp lệ, dung sai 2%. Xem scores.json trong thư mục lượt train. Đây là phép thử hồi quy nhỏ. Việc dùng test nhiều lần để chọn model khiến nó không còn là đánh giá độc lập cuối cùng.
- Xem `/rounds` để đánh dấu ván có người can thiệp. Tắt tự chơi giữa ván, khởi động lại hoặc bắt đầu ghi sau stage 1 cũng được tính là can thiệp. Thao tác tay ngoài ứng dụng cần đánh dấu. Trong 100 lượt gần nhất, cần ít nhất 95 lượt tự kết thúc và 55 lượt tự vào top 4. Lượt dở dang vẫn nằm trong mẫu số. Vàng khi bị loại là số đọc mới gần nhất trước khi có hạng, ngưỡng theo dõi là 30. Đây chỉ là hai tiêu chí tỷ lệ, chưa chứng minh khả năng xử lý đồ, lõi, dự bị hoặc chuyển bài.
- Mỗi 10 ván đã phân tích, nếu ít nhất 3 ván có bằng chứng chậm tiêu hoặc roll, tăng ưu tiên roll khi nguy cấp. Sau mỗi 50 ván có hạng được ghi phiên bản, `/api/learning` so sánh tối đa 50 ván tự chơi mỗi adapter gần nhất nếu có hai bản. Bộ luật điều khiển trực tiếp vẫn có thể ảnh hưởng kết quả.
- Xem `tail -f .runtime/continuous.log` khi chạy qua `--train`. Thư mục mỗi lượt chứa ba tập dữ liệu và adapter. `.runtime/training/latest.json` trỏ đến adapter được giữ lại, chưa đảm bảo tốt hơn trong game. Muốn thử adapter đó ở lần mở kế tiếp, dùng `./scripts/start_all.sh --mlx --train`. Bỏ `--mlx` để quay lại GGUF. Không chạy đồng thời hai bản Coach trên cùng cổng.

```json
{"messages":[{"role":"system","content":"Bạn là chuyên gia TFT Set 19. Trả lời ngắn gọn, chính xác bằng tiếng Việt."},{"role":"user","content":"Ghép Giáo Shojin cho Ahri từ mảnh nào?"},{"role":"assistant","content":"Kiếm + Nước Mắt"}]}
```

Kiểm tra bằng `.venv/bin/python -m unittest discover -s tests`. Bộ nhận diện đã được đối chiếu trên ảnh client 1920×1112. Khi sân còn chỗ, bot ưu tiên vai trò đang thiếu và xác nhận ô đích bằng thanh máu. Bot chưa tự đổi toàn bộ đội hình khi sân đầy. Việc ghép hai mảnh cần OCR nhận ra tên và còn thấy người cầm đúng vị trí. Mất biểu tượng chỉ là dấu hiệu gián tiếp. Để đo hiệu quả thực chiến, so sánh máu ở 3-2, số báu vật sót và số đồ ghép đúng trên nhiều ván cùng bản cập nhật.

### Kiểm duyệt log cũ

Chỉ dùng quy trình này cho các kế hoạch cũ bị thiếu sân, dự bị và đồ. Đặt bản sao cố định của log tại `.runtime/legacy-review/source.jsonl`. Chạy `.venv/bin/python -m finetune.legacy_review`. Chương trình ghi lại kế hoạch đã chuẩn hóa trong `normalized.jsonl` để kiểm tra, không dùng trực tiếp làm nhãn. Các quyết định có cùng vòng, cấp, XP, vàng, máu, giới hạn sân và hành động được gom lại. Claude-DS chỉ nhận các trường đó kèm ID. Không gửi văn bản OCR, nội dung suy luận hay thông tin tài khoản. Chạy lại sẽ dùng lại các lô đã duyệt theo mã băm của yêu cầu.

- `verdicts.jsonl` ánh xạ số dòng nguồn sang kết quả xét duyệt kinh tế. Dòng trùng chỉ đóng góp một mẫu cho cả nhóm.
- `approved.jsonl` chỉ chứa bài tập kinh tế qua cả Claude-DS và bộ lọc cục bộ. Loại trạng thái trùng tập đánh giá, mâu thuẫn, XP bất hợp lý hoặc không đủ bằng chứng. Lời giải ngắn sinh từ mẫu cục bộ. Không dùng log để dạy mua bán, xếp tướng, ghép đồ hay chọn lõi.
- Sau khi đủ mọi lô, `complete.json` lưu số lượng và SHA-256. Chế độ `--train` kiểm tra lại tập duyệt, bổ sung luân phiên sau khi tách valid/test, đến khi tổng mẫu quyết định chạm 30% hoặc hết mẫu. Giữ nguyên bài tập chuẩn nếu tỷ lệ đã vượt 30%. Các lượt train thủ công với `train.sh` không tự nhập log cũ.
- Chạy `.venv/bin/python -m finetune.eval_model --test-file .runtime/training/holdout/test.jsonl` khi có máy chủ chat tương thích. Điểm F1 so danh sách tướng và cặp người cầm với từng món, bỏ qua ô trống ở cả hai phía. Điểm trùng từ cho kiến thức chỉ phục vụ chẩn đoán. Mẫu tham chiếu sai cấu trúc được báo riêng.

### Theo dõi trên máy

Mở [TFT Coach](http://127.0.0.1:8765/). Dòng trạng thái kiểm tra mỗi 5 giây. Khi chờ, giao diện hiển thị mốc đánh giá tiếp theo. Khi đang train, số bước hiển thị theo mốc MLX đã ghi vào log. API `/api/health` có trường `training`. So sánh `serving` với `latest` để biết phiên MLX đã nạp adapter mới nhất chưa. Việc chọn mua, đổi lõi và kéo tướng dùng bộ luật trực tiếp trong Coach.

### Đồ meta và tướng bị tranh

Chạy `.venv/bin/python -m finetune.meta_items` để cập nhật `data/meta_items.json` từ [MetaTFT](https://www.metatft.com/comps). Dữ liệu phải thuộc Set 19 và cùng cluster. Coach ghép đội hình cùng chủ lực với tỷ lệ giao trên hợp của hai danh sách tướng tối thiểu 50%. Mỗi bộ gồm ba món khác nhau có công thức thường. Chỉ xét bộ có ít nhất 200 mẫu và đạt tối thiểu 10% số mẫu của bộ hợp lệ phổ biến nhất trên tướng trong đội hình đó. Chọn hạng trung bình thấp nhất trong nhóm. Đây là thống kê quan sát. Các đội hình thiếu dữ liệu tiếp tục dùng cấu hình có sẵn.

Khi có thời gian, Coach soi tối đa một đối thủ mỗi vòng phù hợp và thử đọc hai vị trí. Trước khi chốt, bot chỉ tính chủ lực, tướng cần lên 3★ và hàng trước trong ba hướng bài dẫn đầu. Sau khi chốt, bot thu hẹp còn một hướng. Mục pool hiển thị số nhà và số bản tối thiểu đã thấy trong bảy vòng gần nhất. Mỗi tên tướng được tính một lần mỗi nhà, chưa quy đổi sao hoặc tính hàng chờ của họ. Không có số liệu đồng nghĩa chưa quan sát được. Từ vòng 3, bot có thể tự chốt khi đã thấy chủ lực trên sân cùng hai tướng khác thuộc bài và chưa thấy hai nhà khác tranh chủ lực.

### Kiểm tra đội hình theo vòng

Khi chạy Coach với `TFT_FIELD_ARCHIVE=1`, ảnh cửa sổ game và dữ liệu từng vòng được lưu cục bộ trong `.runtime/fields/<start>/`. Ảnh có thể chứa tên người chơi. Khi bật quy trình học qua Claude-DS, tiến trình duyệt vị trí dùng dữ liệu tướng, ô, đồ và bố cục tham khảo đã lọc. Đặt `TFT_FORMATION_WATCH=0` để tắt riêng tiến trình duyệt vị trí tự động.

Xem [lịch sử vòng](http://127.0.0.1:8765/rounds). Ô chưa nhận dạng có thể vẫn có tướng. Tên lặp lại qua nhiều ảnh có thể do bộ theo dõi giữ nhãn cũ. Số biểu tượng dưới thanh máu không xác định tên món. Đồ suy từ thay đổi trong kho là ước lượng. Không dùng tên tướng trùng ở nhiều ô để dạy vị trí.

Sau trận có thể chạy `.venv/bin/python -m coach.formation_teacher <start>` để duyệt nốt các vòng đã lưu. Bản thử `.venv/bin/python -m finetune.formation_trial <start>` cần có adapter đang dùng, bộ kiểm tra cố định và ít nhất một bài vị trí đã duyệt trong tập train. Nó chạy 40 bước trên 160 mẫu gồm 48 quyết định JSON, lưu riêng tại `.runtime/formation-trials/` và giữ nguyên adapter phục vụ. Bài tập xếp đội hình chỉ áp dụng nếu đi theo đội hình đã nêu.

Tùy chọn `--focused` của `finetune.formation_trial` lặp mỗi tình huống riêng biệt sáu lần trong 160 mẫu, chạy 120 bước. Tỷ lệ câu quyết định JSON vẫn là 30%. Kiểm tra khả năng nhớ bài trên chính câu đã học chỉ là chẩn đoán, không đo khả năng xử lý tình huống mới.

Thêm `--holder-replay` để thay 16 câu kiến thức bằng 16 câu chọn người cầm đồ từ tập train. Khi đó có 64/160 câu quyết định JSON. Hai tùy chọn này chỉ áp dụng cho bản thử riêng.

### Nâng cấp Master+ (Meta Pipeline, Pool, LinUCB, DPO/GRPO, Positioning)

- **Cập nhật Meta tự động & Hot Reload:** Chạy `.venv/bin/python -m finetune.meta_pipeline --publish` để kéo dữ liệu CommunityDragon (`data/game_data.json`), MetaTFT Master+ (`data/meta_comps_metatft.json`, `data/meta_stats.json`), tính `data/meta_derived.json` và phát hiện Patch/B-Patch (`data/meta_version.json`). Nếu phát hiện dịch chuyển meta (`meta_shift=True`), `coach/rl_store.py` tự động suy giảm mềm (`soft_decay(0.3)`). Cài lịch chạy định kỳ mỗi 6 giờ qua `launchd`: `./scripts/install_meta_schedule.sh` (xem trạng thái tại `GET /api/meta`).
- **Tín hiệu Pool trong Prompt (`TFT_PROMPT_POOL`):** Đặt `TFT_PROMPT_POOL=1` khi chạy Coach nếu muốn chèn dòng `Pool: ...` (tính từ `coach/pool_math.py`) vào prompt của `Qwen3-0.6B` (chỉ nên bật sau khi đã fine-tune adapter với dữ liệu `finetune/early_slam_data.py`).
- **Huấn luyện nâng cao (`TFT_WEIGHTED_LOSS`, DPO, GRPO):**
  - Sinh dữ liệu ghép đồ sớm & bộ kiểm tra khó: `.venv/bin/python -m finetune.early_slam_data`.
  - Bật token-weighted SFT loss (tăng trọng số cho `action`, `carry`, `items`, `pick`, `holder`): `TFT_WEIGHTED_LOSS=1 .venv/bin/python -m finetune.continuous`.
  - Sinh cặp DPO & huấn luyện DPO trên MLX: `.venv/bin/python -m finetune.dpo_pairs` (chỉ dùng cặp quyết định đã được duyệt; cần tối thiểu 64 cặp để train) rồi `.venv/bin/python -m finetune.continuous --mode dpo` (hoặc `--mode both`).
  - GRPO hiện chỉ thử nghiệm: simulator chưa được hiệu chuẩn bằng replay trận thật; lệnh train cần `--experimental-uncalibrated`, không phát hành adapter từ nhánh này.
  - Mọi adapter mới đều qua cổng kiểm duyệt `finetune/eval_gate.py` (tối thiểu 50 mẫu test mỗi action, `json_valid_rate >= 0.995`, khoảng tin cậy 95% của chênh lệch, hard cases không tụt, và `ms_per_decision <= 1.10x`). Để xuất GGUF mới cho `llama-server`, chạy `./finetune/fuse_and_export.sh` thủ công sau khi kiểm duyệt.
- **Positioning Solver (`solver_positioning`):** Đặt `"solver_positioning": true` trong `data/autoplay.json` để bật tối ưu vị trí Simulated Annealing (`coach/positioning.py`, `<30ms`) theo threat đối thủ **khi có dữ liệu gắn với đối thủ thực**; hiện chưa có ánh xạ đó, nên chỉ tối ưu vai trò tĩnh, không tự nhận là counter đội hình.
- **Benchmark độ trễ thời gian thực:** Chạy `.venv/bin/python scripts/bench_realtime.py`.

### Đo baseline trước khi train

Sau khi có các trận tự chơi đã kết thúc, chạy `.venv/bin/python -m finetune.baseline --rounds .runtime/rounds.json` để xem số trận, AVP, top-4 và số lần bị chặn theo patch. Bỏ trận có người hỗ trợ hoặc chưa kết thúc; `.runtime/rounds.json` chỉ giữ tối đa 20 trận gần đây, nên lưu/đối chiếu kết quả các đợt riêng nếu cần đánh giá dài hạn. Khi duyệt một quyết định DPO, thêm `reviewed_action` (`save`, `level` hoặc `roll`) và `review_reason` vào dòng round tương ứng; không tự suy ra hành động đúng chỉ từ một round thua.

### Dữ liệu và giới hạn của bản train

`train.sh` tạo bộ train/valid/test từ bài tập code sinh ra và `data/finetune/reviewed.jsonl` (55 mẫu kiến thức vị trí). Các JSONL sinh ra được giữ cục bộ, không có trong Git. Chỉ dùng nhãn chiến thuật đã được duyệt để tạo cặp DPO; điểm reward của một vòng thua không đủ quy lỗi cho nước đi cuối. Chia holdout theo `game_id`/`match_id` khi record có metadata; giữ patch mới làm bộ test ngoài train trước khi phát hành. `train.sh` mặc định chạy 3 lượt qua dữ liệu đã balance (`EPOCHS=<n>` để đổi), một iter của mlx-lm là một micro-batch; nên dùng `finetune.continuous` để có so sánh baseline/candidate trước khi phát hành.
