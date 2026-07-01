# Financial Distress Prediction

Project này xây dựng pipeline xử lý dữ liệu tài chính doanh nghiệp niêm yết trên HNX và HOSE, tạo bộ đặc trưng tài chính, huấn luyện mô hình dự báo `target`, và đánh giá kết quả bằng các metric phân loại. Ngoài các mô hình machine learning, bước đánh giá còn có baseline theo công thức Altman Z-score proxy để so sánh.

## Tổng Quan

Mục tiêu của bài toán là dự báo doanh nghiệp có rủi ro hiệu quả sinh lời thấp ở năm tiếp theo. Biến mục tiêu `target` được tạo từ `ROS_next`:

```text
target = 1 nếu ROS_next < 0.05
target = 0 nếu ROS_next >= 0.05
```

Các feature chính:

```text
CR, ROS, DS, TAT, SIZE, is_HNX
```

Trong đó:

- `CR`: current ratio.
- `ROS`: return on sales.
- `DS`: debt-to-sales.
- `TAT`: total asset turnover.
- `SIZE`: log tổng tài sản.
- `is_HNX`: biến sàn, HNX = 1 và HOSE = 0.

Các mô hình đang dùng:

- Logistic Regression.
- Random Forest.
- XGBoost.
- Altman Z-score Proxy baseline.

## Cài Đặt

Tạo môi trường ảo và cài thư viện:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu dùng file `.env`, có thể copy từ `.env.example`:

```powershell
Copy-Item .env.example .env
```

Các biến đường dẫn mặc định:

```text
RAW_HNX_FILE=Data/raw/HNX_V2.xlsx
RAW_HOSE_FILE=Data/raw/HOSE_V2.xlsx
FEATURED_DATA_FILE=Data/train/DATA_FEATURED.xlsx
SUPERVISED_DATA_FILE=Data/train/DATA_SUPERVISED.xlsx
PREPROCESSING_OUTPUT_DIR=src/output/preprocessing
MODELS_OUTPUT_DIR=src/output/models
```

## Cách Chạy Pipeline

### 1. Tổng quan dữ liệu raw

```powershell
python src/raw_data_overview.py
```

Output mặc định nằm ở:

```text
Data/raw/overview/
```

### 2. Tạo dữ liệu feature và supervised

```powershell
python src/process_financial_data.py
```

Output:

```text
Data/train/DATA_FEATURED.xlsx
Data/train/DATA_SUPERVISED.xlsx
```

Nếu muốn loại công ty tài chính khỏi `DATA_SUPERVISED`:

```powershell
python src/process_financial_data.py --exclude-finance
```

### 3. Chạy EDA và phân tích thống kê

Phân phối feature:

```powershell
python src/eda_feature_distribution.py
```

So sánh feature theo target:

```powershell
python src/analyze_features_by_target.py
```

Phân tích tương quan feature:

```powershell
python src/analyze_feature_correlations.py
```

So sánh HNX và HOSE:

```powershell
python src/analyze_exchange_difference.py
```

Các biểu đồ và file phân tích mặc định được lưu ở:

```text
src/output/
```

### 4. Preprocessing cho mô hình

```powershell
python src/preprocessing.py
```

Mặc định pipeline dùng time-based split:

```text
train: nam <= 2023
test : nam == 2024
```

Output:

```text
src/output/preprocessing/
  X_train.csv
  X_test.csv
  X_train_scaled.csv
  X_test_scaled.csv
  y_train.csv
  y_test.csv
  meta_train.csv
  meta_test.csv
  preprocessing_config.json
```

Có thể đổi năm split:

```powershell
python src/preprocessing.py --train-cutoff 2023 --test-year 2024
```

Giữ lại công ty tài chính:

```powershell
python src/preprocessing.py --keep-finance
```

### 5. Train models

Train tất cả mô hình:

```powershell
python src/train_models.py
```

Train một số mô hình cụ thể:

```powershell
python src/train_models.py --models lr rf xgb
```

Kiểm tra setup trước khi train:

```powershell
python src/train_models.py --check-only
```

Output:

```text
src/output/models/
  logistic_regression_model.pkl
  random_forest_model.pkl
  xgboost_model.pkl
  model_comparison.csv
  model_comparison.xlsx
  predictions_*.csv
```

### 6. Evaluate saved models

```powershell
python src/evaluate_models.py
```

Bước này đọc model đã train trong `src/output/models/`, đọc test set từ `src/output/preprocessing/`, sau đó tạo bảng đánh giá cuối cùng.

Output chính:

```text
src/output/models/model_evaluation.csv
src/output/models/model_evaluation.xlsx
src/output/models/evaluation_predictions_*.csv
src/output/models/evaluation_predictions_altman_z_score.csv
src/output/models/altman_z_score_components.csv
src/output/models/plots/
```

Bỏ qua audit train/test:

```powershell
python src/evaluate_models.py --skip-audit
```

Evaluate một số model cụ thể:

```powershell
python src/evaluate_models.py --models lr rf
```

Lưu ý: Altman Z-score Proxy vẫn được tính như baseline rule-based trong bước evaluate để so sánh với các model ML.

### 7. Hiệu chuẩn xác suất XGBoost (Probability Calibration)

XGBoost được tune theo F2 và dùng `scale_pos_weight` nên xác suất thô từ `predict_proba` bị lệch, không phản ánh đúng tỷ lệ rủi ro thực tế. Bước này bọc XGBoost bằng `CalibratedClassifierCV` để xác suất đáng tin trước khi phục vụ ứng dụng, đồng thời tìm lại threshold tối ưu (ưu tiên F2) trên mô hình đã hiệu chuẩn.

```powershell
python src/calibrate_xgboost.py
```

Mặc định chạy cả hai phương pháp và chọn theo Brier score thấp nhất. Có thể ép một phương pháp cụ thể:

```powershell
python src/calibrate_xgboost.py --method isotonic
python src/calibrate_xgboost.py --method sigmoid --save-method sigmoid
```

Yêu cầu trước đó: đã chạy `preprocessing.py` (có `X_*.csv`) và `train_models.py` (có `training_summary.json` chứa best_params).

Cách làm và nguyên tắc chống rò rỉ:

```text
- CalibratedClassifierCV fit trên train (cv=5 nội bộ).
- Threshold tune bằng OOF trên train (nested CV), không chạm test.
- Metric báo cáo trên test; Brier score dùng để đo độ lệch hiệu chuẩn.
```

Output (trong `src/output/models/`):

```text
xgboost_calibrated_model.pkl   # artifact đã hiệu chuẩn, kèm threshold mới — sẵn sàng cho API
calibration_summary.json       # Brier before/after + metric cả hai phương pháp
plots/calibration_xgboost.png  # calibration curve: uncalibrated vs isotonic vs sigmoid
```

Artifact có cùng format với các model khác (`{model, threshold, features, input_data, ...}`) nên load được bằng joblib và dùng trực tiếp threshold đã lưu.

## Altman Z-score Proxy

Do dữ liệu hiện tại không có đầy đủ các thành phần gốc của Altman Z-score như retained earnings và market value equity, project dùng proxy dựa trên các feature đã tạo:

```text
TL/TA ~= DS * TAT
WC/TA ~= (CR - 1) * TL/TA
EBIT/TA ~= ROS * TAT
Book Equity/TL ~= (1 - TL/TA) / TL/TA

Z ~= 1.2*WC/TA + 3.3*EBIT/TA + 0.6*BookEquity/TL + 1.0*TAT
```

Ngưỡng distress mặc định:

```text
Z <= 1.81
```

Altman baseline được lưu cùng bảng evaluation để dễ so sánh các metric như AUC, F1, F2, precision, recall, specificity và accuracy.

## API Dự Báo (Serving)

API phục vụ mô hình XGBoost đã hiệu chuẩn để dự báo rủi ro cho doanh nghiệp mới từ số liệu tài chính do người dùng nhập. Code nằm trong `src/api/`, dùng FastAPI.

Nguyên tắc: suy luận stateless, nạp artifact một lần lúc khởi động, áp dụng đúng chuỗi biến đổi đã đóng băng từ lúc train (train/serve nhất quán). Nhãn `Risk` nghĩa là rủi ro ROS năm sau dưới 5%, không phải dự báo phá sản.

Quan trọng về đơn vị: mọi số tiền nhập vào API phải cùng đơn vị VND (đồng), giống tập train. Các biến tỷ số không đổi theo đơn vị nhưng `SIZE = ln(tổng tài sản)` thì có — nhập sai đơn vị sẽ làm dự báo lệch.

### Cài đặt thêm dependency API

```powershell
pip install fastapi "uvicorn[standard]" shap httpx
```

### Sinh serving config (chạy lại khi train/calibrate thay đổi)

```powershell
python src/api/build_serving_config.py
```

Bước này đọc `preprocessing_config.json`, `X_train.csv`, `DATA_SUPERVISED.xlsx` và model đã hiệu chuẩn, rồi gom vào một file contract duy nhất:

```text
src/output/models/serving_config.json
  - đơn vị tiền tệ (VND) + tham số winsorize/log
  - envelope từng biến (để kiểm tra OOD)
  - ngưỡng phân loại + base-rate is_HNX
```

### Khởi động API

```powershell
python -m uvicorn api.main:app --app-dir src --reload
```

Sau khi chạy:

```text
http://127.0.0.1:8000/       # giao diện web nhập số liệu và xem kết quả
http://127.0.0.1:8000/docs   # Swagger UI (thử API trực tiếp)
```

Giao diện web (`src/api/static/index.html`) là một trang tĩnh gọi thẳng API cùng origin: nhập 6 số liệu tài chính (đơn vị VND) + sàn niêm yết, bấm Dự báo để xem kết quả. Kết quả gồm thước xác suất (gauge) với vạch ngưỡng, biểu đồ radar hồ sơ chỉ số so với trung vị ngành, biểu đồ SHAP đóng góp từng biến, phần nhận định theo văn phong phân tích, danh sách đề xuất, và bảng chỉ số kèm percentile. Các biểu đồ vẽ bằng SVG thuần, không phụ thuộc thư viện ngoài.

### Endpoints

```text
GET  /health         # liveness + trạng thái model
GET  /model/info     # feature, threshold, đơn vị, envelope tóm tắt
POST /predict        # dự báo 1 doanh nghiệp (query ?explain=none|shap)
POST /predict/batch  # dự báo nhiều doanh nghiệp
```

Input `/predict` (đơn vị VND): `revenue`, `pre_tax_profit`, `current_assets`, `short_term_debt`, `total_assets`, `total_liabilities`, `exchange` (HNX | HOSE | UNLISTED).

Output: `probability` (xác suất đã hiệu chuẩn), `label` (Risk | Non-risk), `threshold`, `confidence` (high | low theo kiểm tra OOD), `raw_ratios`, `features`, `explanation`, `warnings`, và `shap` nếu bật `?explain=shap`.

Ví dụ gọi thử:

```powershell
$body = @{ revenue=1e12; pre_tax_profit=8e10; current_assets=5e11;
           short_term_debt=3e11; total_assets=2e12; total_liabilities=9e11; exchange="HOSE" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

Ghi chú:

```text
- exchange=UNLISTED: is_HNX không xác định, kết quả lấy trung bình 2 kịch bản HNX/HOSE kèm cảnh báo.
- Nhập sai đơn vị hoặc số liệu ngoài vùng train: confidence=low kèm cảnh báo, không chặn.
- Số liệu phi lý (revenue <= 0, mẫu số = 0): trả HTTP 422.
- Diễn giải: rule-based mặc định; ?explain=shap dùng averaged TreeSHAP trên 5 base estimator.
```

### Triển khai bằng Docker

Image chỉ phục vụ serving, dùng `requirements-api.txt` (không gồm torch/matplotlib/statsmodels) nên gọn. Dockerfile chỉ copy `src/api/` cùng hai artifact `xgboost_calibrated_model.pkl` và `serving_config.json`.

Yêu cầu trước khi build: đã chạy `calibrate_xgboost.py` và `build_serving_config.py` để có hai artifact trên (hai file này được giữ trong git; phần còn lại của `src/output/` vẫn bị `.gitignore`).

```powershell
docker build -t financial-risk-api:latest .
docker run --rm -p 8000:8000 financial-risk-api:latest
```

Sau khi container chạy, mở `http://127.0.0.1:8000/` (giao diện web) hoặc `http://127.0.0.1:8000/docs`. Container có sẵn `HEALTHCHECK` gọi `/health`.

Các file `.dockerignore` và `.gitignore` đã được cấu hình để loại `venv/`, `Data/`, cache, và các output không cần cho serving, đồng thời vẫn giữ đúng hai artifact model cần thiết.

## Thứ Tự Chạy Nhanh

Nếu chạy lại toàn bộ từ đầu:

```powershell
python src/raw_data_overview.py
python src/process_financial_data.py
python src/preprocessing.py
python src/train_models.py
python src/evaluate_models.py
python src/calibrate_xgboost.py
python src/api/build_serving_config.py
```

Chạy thêm phân tích EDA:

```powershell
python src/eda_feature_distribution.py
python src/analyze_features_by_target.py
python src/analyze_feature_correlations.py
python src/analyze_exchange_difference.py
```
