# encour-lab — Thiết kế thí nghiệm khuyến khích dưới nhận dạng một phần

Phòng thí nghiệm chính xác cho *Designing Encouragement Experiments under
Partial Identification* (Carlos Chavez, arXiv:2612.27973, nộp 17/12/2026):
thí nghiệm ngẫu nhiên hoá một mức khuyến khích (ví dụ giá) và để người ta
tự quyết định tham gia điều trị hay không; khi chính sách quan tâm chạm tới
những người không mức khuyến khích nào lay chuyển được, hiệu ứng chỉ nhận
dạng một phần và thêm người tham gia không xoá được bất định đó. Bài báo
chọn đồng thời mức khuyến khích, cỡ từng nhánh và estimator để khoảng tin
cậy worst-case ngắn nhất trong ngân sách, và thấy thiết kế tối ưu thường
lạ: take-up cách đều chưa chắc tốt, so sánh trực tiếp hai chính sách có
thể thua chấp nhận một ít bias, nhánh take-up 100% đắt có thể nên bỏ;
hiệu chuẩn máy lọc nước Ghana cắt khoảng worst-case còn một nửa hoặc hơn.

**English summary.** Exact-rational laboratory for encouragement-experiment
design under partial identification (arXiv:2612.27973): finite threshold
segments with `Fraction` masses/effects, worst-case identification bias
`tau_max * sum_j w_j |1 - A_j|` for linear estimators
`sum_a alpha_a (mhat_a - mhat_0)`, closed-form optimal continuous
allocation, arm-subset oracle with convex alpha optimization (multi-start
coordinate ternary search), exact binomial-enumeration coverage including
the worst case over the unidentified shift, and naive-design benchmarks
(equally spaced take-up, direct policy comparison, LATE extrapolation).
Standard library only.

## Phạm vi & phương pháp

- **Chỉ đọc abstract** của bài báo (17/12/2026); mô hình dưới đây là
  analogue hữu hạn tự dựng theo abstract, không phải tái lập bài báo,
  và hiệu chuẩn Ghana ở đây là kịch bản cách điệu ghi rõ, không phải số
  liệu của bài báo.
- **Quần thể hữu hạn chính xác (Fraction)**: các đoạn ngưỡng (threshold
  segment) xếp theo mức khuyến khích cần để tham gia, khối lượng `w_j`,
  hiệu ứng `tau_j`, `|tau_j| <= tau_max`. Nhánh take-up `p` điều trị đúng
  các đoạn có khối lượng tích luỹ `<= p`; đoạn cuối có thể là
  never-taker. Estimand là hiệu ứng phổ cập `theta = sum_j w_j tau_j`;
  nhánh quan sát trung bình outcome nhị phân `m(p) = mu0 + G(p)`.
- **Estimator tuyến tính** `theta_hat = sum_a alpha_a (mhat_a - mhat_0)`:
  bias nhận dạng worst-case đúng bằng `tau_max * sum_j w_j |1 - A_j|`
  với `A_j = sum_{a phủ j} alpha_a` (Fraction tuyệt đối); nửa độ rộng
  khoảng đảm bảo = bias + `z * sqrt(Var)`, Var chính xác, chỉ căn bậc
  hai là float.
- **Thiết kế**: liệt kê tập con nhánh (tối đa 3), tối ưu alpha (hàm lồi,
  tìm kiếm ternary theo toạ độ nhiều điểm khởi đầu — cần thiết vì điểm
  gãy của bias từng đoạn tuyến tính làm coordinate descent một khởi đầu
  kẹt), phân bổ liên tục tối ưu dạng đóng
  `n_i ∝ |beta_i| sqrt(var_i/cost_i)`.
- **Độ phủ chính xác**: liệt kê mọi vector đếm nhị thức bằng xác suất
  Fraction, cả trường hợp xấu nhất trên độ dịch chưa nhận dạng `u`.

## Phát hiện chính

- **Đẳng thức tuyệt đối**: nhánh đơn alpha=1 bias đúng bằng khối lượng
  chưa phủ `1-p`; co rút alpha bias `1-alpha*p`; ngoại suy LATE
  `alpha=1/p` bias đúng `2(1-p)` — gấp đôi, nên ở B=1000 độ rộng
  alpha=1/p là 3,83/2,27/0,99 tại p=0,2/0,5/0,8 so 1,73/1,14/0,55 của
  alpha=1. Hạn chế dấu `tau_j in [0, tau_max]` giảm **một nửa** độ rộng
  đảm bảo (dịch tâm theo trung điểm khoảng bias), kiểm chứng tuyệt đối.
- **Nhánh đơn alpha=1 chi phối gần như khắp nơi** trong lớp estimator
  này: trên 24 menu ngẫu nhiên (chi phí/mu0/profile/ngân sách/control
  cost biến thiên), thiết kế nhiều nhánh chỉ thắng nhánh đơn tốt nhất
  >0,1% ở 1/24 menu, gain tối đa 3,5%, trung vị 0. Lý do: giảm alpha
  hay chia alpha sang nhánh rẻ đều tăng bias với tốc độ khối lượng đoạn
  bị hạ trọng số, thường đắt hơn phần phương sai tiết kiệm được. Cái
  "lạ" của thiết kế tối ưu nằm ở **chọn nhánh nào**, không phải trộn
  nhiều nhánh.
- **Take-up cách đều thua rõ, kể cả khi tối ưu lại alpha/phân bổ trên
  đúng các nhánh cách đều đó**: B=200 độ rộng oracle 0,548 so
  eqsp-opt 0,737 và eqsp-naive (chia đều ngân sách) 1,066; B=5000:
  0,141 so 0,467 và 0,693. Nhánh take-up thấp gần như không đóng góp gì
  ngoài việc đốt ngân sách.
- **Nhánh phổ cập đắt bị bỏ đúng như abstract nói**: B=1000, mandate
  thắng khi chi phí/người ≤20 (độ rộng 0,316) nhưng từ 30 trở lên
  oracle bỏ mandate, dùng p=0,9 chấp nhận bias 0,1 (độ rộng 0,356);
  với chi phí mandate 20, mandate chỉ vào thiết kế khi ngân sách đạt
  khoảng 800. So sánh trực tiếp hai chính sách (mandate + control)
  thua thiết kế chấp nhận bias ở ngân sách nhỏ: B=50 độ rộng 1,413 so
  0,896; B=200: 0,707 so 0,548.
- **Ngân sách lớn: độ rộng = phần chưa nhận dạng + sai số mẫu**: bỏ
  nhánh phổ cập khỏi menu, độ rộng tiến về sàn nhận dạng 0,2 với phần
  vượt đúng tỉ lệ `4,92/sqrt(B)` ở mọi B=200…100000 đã đo
  (excess·sqrt(B) hằng 4,92) — thêm người không xoá được 0,2.
- **Control đắt thì alpha âm thay thế control**: chi phí control ≥10
  (B=30), oracle dùng nhánh rẻ nhất alpha=-1 cộng mandate alpha=+1,
  phân bổ control đúng 0, bias chỉ bằng khối lượng đoạn đầu 0,1; độ
  rộng 1,262 không đổi khi chi phí control tăng 10→100.
- **Không làm thí nghiệm cũng có thể tối ưu**: B=5 alpha tối ưu 0 (độ
  rộng 2,0); `tau_max=0,2`, B=100 oracle chọn không nhánh nào, độ rộng
  0,4 bằng đúng khoảng tiên nghiệm, thắng mọi thiết kế có nhánh.
- **Độ phủ chính xác**: nhánh p=0,9, n=20/nhánh, độ phủ tại theta thật
  0,986 nhưng worst-case trên độ dịch chưa nhận dạng 0,951 (đúng danh
  nghĩa 95% tại biên u=+0,1); trong lòng khoảng độ phủ phình tới
  0,992. SE plug-in n=10 worst-case 0,953 so oracle-SE 0,976.
- **Độ rộng bền với profile tau, bias thật thì không**: 5 profile
  (hằng/giảm/tăng/chỉ-never-taker/0) độ rộng oracle B=200 chỉ dao
  0,527–0,563, trong khi bias thật theta-G(0,9) dao 0–0,05 và độ phủ
  n=20 dao 0,986–0,994 — thiết kế worst-case gần như không cần biết
  hiệu ứng nằm ở đoạn nào.
- **Analogue Ghana cách điệu** (nhánh phổ cập chi phí 40): B=1000
  oracle p=0,9 độ rộng 0,385, bằng 47% thiết kế take-up cách đều naive
  (0,817) và thắng so sánh trực tiếp (0,421); B=5000 nhánh phổ cập mới
  đáng tiền (0,188, 27% của naive). Cùng chiều với khẳng định "cắt còn
  một nửa hoặc hơn" của abstract, trên kịch bản tự dựng.
- **Phân bổ nguyên gần như miễn phí**: tỉ số phương sai nguyên/liên tục
  1,006/1,002/1,000 tại B=50/200/1000.

## Chạy

```bash
python3 -m unittest discover -s tests      # 29 test
python3 benchmarks/bench_encour.py         # 15 bảng, ~83 giây
```

Thư viện chuẩn thuần, Python ≥ 3.10. Cấu trúc: `encour_lab/core.py`
(quần thể/nhánh, bias, phân bổ, oracle thiết kế, độ phủ chính xác),
`tests/test_core.py`, `benchmarks/bench_encour.py`.

## Hướng mở (v0.2)

Đọc toàn văn đối chiếu lớp estimator/điều kiện của bài báo (hình dạng
hạn chế, take-up ngẫu nhiên phải ước lượng, chi phí theo người tham gia
thật), estimator phi tuyến (tỉ số Wald có chặn), take-up không chắc
chắn (p ước lượng từ dữ liệu, bias do sai số p), nhiều chính sách đích,
thiết kế tuần tự hai giai đoạn (pilot chọn nhánh), outcome liên tục
phương sai không đồng nhất theo đoạn, và hiệu chuẩn lại analogue Ghana
theo số liệu công bố nếu toàn văn có bảng.
