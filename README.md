# Treasure Gridworld — bản tinh giản, giao diện mới

**Đề tài 2.8: MDP & Q-Learning**. Một nhân vật khám phá bản đồ lưới có kho báu, bẫy, tường và chuyển động nhiễu. Hai thuật toán chính tự cài đặt bằng Python: Value Iteration (Model-Based) và Q-Learning (Model-Free).

## 1. Cài đặt và chạy

Giải nén ZIP, mở thư mục `Treasure_Gridworld_UI` trong VS Code. Dùng Python 3.10 trở lên (khuyến nghị 3.11 hoặc 3.12). Mở Terminal tại thư mục có `app.py`.

### macOS / Linux — lần đầu

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Những lần sau chỉ cần:

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

### Windows (PowerShell) — lần đầu

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Nếu máy chỉ có lệnh `py`, dùng `py -m venv .venv` ở bước đầu. Nếu PowerShell chặn Activate.ps1, không cần đổi chính sách máy; dùng trực tiếp Python trong môi trường ảo:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Những lần sau chỉ cần kích hoạt `.venv` và chạy Streamlit, hoặc dùng lệnh Python trực tiếp ở trên. Mở địa chỉ hiển thị trong Terminal (thường là http://localhost:8501). Dừng bằng `Ctrl + C`.

Nếu đã cài thư viện ở bản Clean, có thể chép các file giao diện liệt kê bên dưới vào dự án đang chạy thay vì tạo môi trường ảo mới. Nhớ giữ cả thư mục ẩn `.streamlit/` và khởi động lại ứng dụng để nạp theme. Không sao chép `.venv` giữa các máy/hệ điều hành.

## 2. Bản đồ các file cần đọc

| File | Nhiệm vụ | Mức cần hiểu |
| --- | --- | --- |
| `treasure_gridworld/world.py` | Môi trường MDP, S/A/P/R, tạo bản đồ, nhiễu, va tường, terminal | Rất cao |
| `treasure_gridworld/agents.py` | Value Iteration, Q-Learning, Random, Greedy, γ/α/ε | Rất cao |
| `treasure_gridworld/evaluate.py` | Chạy một policy, log từng bước, Return, Discounted Return, Success Rate | Cao |
| `run_experiments.py` | Chạy 3 gamma × 3 seed, xuất CSV, biểu đồ, manifest | Cao |
| `app.py` | Giao diện Streamlit, nút bấm, nhập tham số, kết nối các file | Trung bình |
| `treasure_gridworld/ui_style.py` | Header, nhãn trạng thái, chú giải, thẻ quyết định | Thấp: chỉ trang trí |
| `static/style.css` | Màu sắc, khoảng cách, card, tab, nút | Không chứa AI |
| `.streamlit/config.toml` | Theme mặc định của Streamlit | Không chứa AI |
| `treasure_gridworld/game_ui.py` | Vẽ bản đồ trò chơi, ảnh nhân vật/kho báu/bẫy, đường đi | Thấp: không chứa AI |
| `treasure_gridworld/visualization.py` | Heatmap V(s), mũi tên policy, biểu đồ residual | Trung bình: không chứa AI |
| `static/grid-assets/` | 3 ảnh PNG gốc của trò chơi | Không phải học thuật toán |
| `tests/` | Kiểm thử tự động phần MDP, AI và hình ảnh | Biết cách chạy |
| `results/` | Kết quả thật đã chạy, bảng CSV, ảnh minh chứng và manifest | Dùng để báo cáo |
| `GIAI_THICH_CODE.md` | Giải thích công thức, code, demo và câu hỏi bảo vệ | Đọc cùng mã nguồn |

`__init__.py` đánh dấu thư mục package. `requirements.txt` liệt kê thư viện. Hai file `.bat`/`.sh` chỉ hỗ trợ chạy ứng dụng.

## 3. Bốn màn hình chính

1. **Trò chơi**: xem bản đồ, chọn thuật toán, nhập simulation seed, tạo một lượt chơi, bấm Trước/Tiếp/Đến cuối, xem vị trí và reward theo bước.
2. **MDP & Value/Policy**: chọn ô và action để xem P/R, xem heatmap, Q của bốn hướng và action tốt nhất.
3. **Huấn luyện**: residual của Value Iteration, moving average return và success rate của Q-Learning, epsilon, độ ổn định policy, dữ liệu từng episode.
4. **Thực nghiệm**: so sánh 4 phương pháp trên bản đồ hiện tại và đọc bộ kết quả 3 gamma × 3 seed đã chạy sẵn.

Bốn phương pháp trong ứng dụng:

- **Value Iteration** — Thuật toán lặp giá trị.
- **Q-Learning** — Thuật toán học Q.
- **Greedy Baseline** — Phương pháp tham lam cơ sở.
- **Random Baseline** — Phương pháp ngẫu nhiên cơ sở.

Thanh bên chứa cấu hình. Nhóm Reward và tham số học tăng cường nằm trong hai mục có thể mở rộng. Hai nút áp dụng được đặt ở đầu form. Bấm **Tạo bản đồ** để xem môi trường mới (xóa kết quả cũ); bấm **Train AI** để tạo bản đồ và chạy cả hai thuật toán với cấu hình đó. Việc bấm nút xem bước không học lại Q-table.

## 4. Demo nhanh với cấu hình mặc định

Khi mở app, các giá trị mặc định đã được cài sẵn cho lượt demo này.

| Tham số                  | Giá trị                                |
| ------------------------ | -------------------------------------- |
| Grid size, map seed      | 6 × 6, 42                              |
| Mật độ tường, số bẫy     | 0.12, 3                                |
| Xác suất đúng hướng      | 0.8; hai hướng vuông góc 0.1 mỗi hướng |
| Kho báu / bẫy / ô thường | +10 / −50 / −1                         |
| Alpha / gamma / epsilon  | 0.2 / 0.9 / 0.25                       |
| Episodes / max steps     | 1500 / 120                             |
| Epsilon decay            | Bật                                    |
| Training seed            | 1042 = 42 + 1000                       |
| Simulation seed          | 2042 = 42 + 2000                       |

Bấm Train AI → tab MDP & Value/Policy → chọn s=(1,5), Left để thấy kho báu 80%, bẫy 10%, ô thường 10% → chọn heatmap VI và QL → tab Trò chơi, chọn Q-Learning, seed 2042, Tạo lượt mô phỏng → bấm Tiếp nhiều lần.

Kiểm thử đã xác nhận: VI hội tụ sau 176 vòng lặp; cả VI và QL đều đến kho báu sau 10 bước với seed này, return 1.0. Hai lần trượt ở bước 6 và 8 là nhiễu môi trường, không phải lỗi AI. Kết quả một lượt không bảo đảm mọi lượt sẽ thành công.

## 5. Thực nghiệm bắt buộc

```bash
python run_experiments.py
```

Mặc định 3 gamma (0.5, 0.8, 0.95) × 3 map seed (11, 22, 33), 500 episode Q-Learning/kịch bản, 60 lượt đánh giá mỗi policy. Mỗi map seed dùng cùng một môi trường và danh sách seed đánh giá cho bốn thuật toán. Cấu hình batch giữ nguyên từ kết quả cũ: 6 × 6, mật độ tường 0.10, 3 bẫy, p=0.8, reward +10/−10/−0.04, alpha=0.2, epsilon=0.25 có decay, max_steps=150. Không trộn kết quả batch với TEST_01 (trap reward −50).

Để khảo sát ngân sách học lớn hơn mà không ghi đè kết quả đi kèm:

```bash
python run_experiments.py --episodes 1500 --output results_1500
```

| File kết quả | Nội dung |
| --- | --- |
| `summary.csv` | Bảng tổng hợp 3 gamma và 4 phương pháp |
| `raw_results.csv` | 36 dòng kết quả từng gamma/map seed/phương pháp |
| `q_learning_curve.csv` | Return, success, steps, epsilon của 4500 episode |
| `vi_residuals.csv` | Residual và policy stability qua vòng lặp |
| `q_learning_stability.csv` | Policy stability qua checkpoint |
| `experiment_manifest.json` | Toàn bộ tham số, seed, phiên bản thư viện |
| `transition_examples.csv` | Ví dụ S/A/P/R lấy trực tiếp từ world.transitions |
| Các ảnh PNG | Bản đồ, heatmap, đường học, tỷ lệ thành công |

Độ ổn định VI đo giữa hai vòng lặp kế tiếp; QL đo giữa hai checkpoint (mỗi 50 episode và cuối). Hai khoảng thời gian đo khác nhau, không coi là bằng chứng hai thuật toán tốt như nhau. Random/Greedy không học nên ô stability để trống, không phải 0%. Return chưa chiết khấu khác Discounted Return. Tỷ lệ thành công trong thử nghiệm hữu hạn không chứng minh tối ưu.

## 6. Kiểm tra trước khi nộp

```bash
python -m pytest -q tests
python -m compileall -q app.py treasure_gridworld run_experiments.py tests
```

Kết quả kiểm thử khi đóng gói: 29/29 kiểm thử phần AI/MDP/hình ảnh đạt; 9/9 kịch bản VI đạt tolerance; 4.500 episode QL đã chạy lại. So sánh 36 dòng kết quả cũ và mới: mean_return, std_return, mean_discounted_return, success_rate, trap_rate, mean_steps, train_episodes, vi_iterations đều khớp (sai khác tối đa bằng 0 trong lần chạy này). Bổ sung timeout_rate và stability của VI.

**Giới hạn xác nhận:** môi trường kiểm thử Python 3.13.5 có NumPy, Pandas, Matplotlib và pytest nhưng không có Streamlit; cài đặt Streamlit tại đây không thành công. `app.py` đã kiểm tra cú pháp, hình vẽ đã chạy và phần gọi thuật toán đã kiểm thử riêng, nhưng chưa xác nhận nút bấm trên trình duyệt thực. Sau khi cài dependencies, cần chạy app và thử 4 tab, đổi gamma, Train AI, tiến/lùi bước, tạo mô phỏng mới và tải CSV. Không tuyên bố app đã được kiểm thử end-to-end.

## 7. Phạm vi đề tài

Giữ: lưới 6–12, Start/Goal/trap/wall, MDP nhiễu, VI, QL, α/γ/ε/episode, value/policy, path/reward, convergence, 3 gamma, baseline, seed/test/CSV và hình minh chứng. Bỏ: cơ sở dữ liệu, quản lý/import test nhiều định dạng, song ngữ, báo cáo audit dài, CSS trang trí dư thừa, cache và môi trường ảo. Không làm Policy Iteration vì đề bài chỉ yêu cầu VI **hoặc** PI. Không thêm bẫy di động/reward shaping vì không bắt buộc.

Tài liệu `PROJECT_SPEC.md` bản gốc còn ghi các yêu cầu chung như PEAS, phân loại môi trường, ví dụ transition, báo cáo DOCX và slide PPTX. Phần PEAS và lý thuyết được tóm tắt trong `GIAI_THICH_CODE.md`; ví dụ transition nằm trong CSV. ZIP này là **bản mã nguồn** và minh chứng, không thay thế báo cáo hoặc slide nộp riêng nếu giảng viên yêu cầu.

## 8. Thay đổi giao diện của bản UI

Chỉ sáu file giao diện thay đổi hoặc được thêm so với bản Clean:

- `app.py`: bố cục bốn tab, form, điều khiển, metrics.
- `treasure_gridworld/game_ui.py`: bản đồ bo góc, tường dạng gạch, sprite và đường đi xanh ngọc.
- `treasure_gridworld/visualization.py`: heatmap nền tối, viền ô đang chọn, biểu đồ residual.
- `treasure_gridworld/ui_style.py`: các thành phần trình bày nhỏ dùng HTML/CSS.
- `static/style.css`: định dạng trực quan cho Streamlit.
- `.streamlit/config.toml`: bảng màu mặc định.

Mã nguồn `world.py`, `agents.py`, `evaluate.py`, `run_experiments.py`, thư viện, ảnh sprite và toàn bộ dữ liệu trong `results/` giữ nguyên. 29/29 bài test đã chạy đạt lại trên bản UI, bao gồm TEST_01 và vẽ hình. Bản đồ 9 × 9 với seed 42, VI và simulation seed 2042 vẫn đến đích sau 16 bước, return 8.5. Các ảnh board và heatmap mới đã được render và kiểm tra trực quan. Chưa chạy được toàn bộ Streamlit trên trình duyệt trong môi trường kiểm thử do không cài được Streamlit; cần kiểm tra lại các nút, theme và bố cục trên máy thực tế. Nếu trình duyệt vẫn dùng theme cũ, vào Settings → Theme chọn mặc định tùy phiên bản Streamlit, hoặc khởi động lại server.
