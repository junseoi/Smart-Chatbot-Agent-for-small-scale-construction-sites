# model_utils.py
import config
from weather_utils_edit import get_weather_summary
from date_construction import get_today_construction


import pandas as pd

def get_model_input_features(user_id, file_path=None):
    file_path = file_path or config.SITE_INFO_XLSX
    df = pd.read_excel(file_path,header=0)
    df.columns = df.columns.str.strip()

    if "user_id" not in df.columns:
        raise ValueError("❌ 'user_id' 컬럼이 엑셀에 없습니다. 컬럼명을 확인해주세요.")
    
    user_row = df[df["user_id"] == user_id]

    if user_row.empty:
        return None

    row = user_row.iloc[0]
    return {
        "공공_민간": row["공공_민간"],
        "시설물 소분류": row["시설물 소분류"],
        "공사종류": row["공사종류"],
        "공사비": row["공사비"]  # ✅ 문자열 그대로 반환
    }

def get_combined_model_input(user_id):
    # 1. 공사 기본 정보
    base_info = get_model_input_features(user_id)  # dict

    # 2. 날씨 정보 (summary는 무시)
    _, category, temp, humidity = get_weather_summary()
    weather_info = {
        "날씨": category,
        "온도": temp,
        "습도": humidity
    }

    # 3. 오늘 공정 정보
    _, construction_inputs = get_today_construction()
    if not construction_inputs:
        raise ValueError("❌ 오늘 공정 정보가 없습니다.")
    construction_info = construction_inputs[0]  # 가장 첫 번째 공정만 사용

    # 4. 병합
    combined_dict = {
        **base_info,
        **weather_info,
        **construction_info
    }
    # 5. DataFrame 변환
    return pd.DataFrame([combined_dict])

# model_utils.py

def sanitize_feature_names(columns):
    return [col.replace("(", "_").replace(")", "_")
               .replace(" ", "_").replace("/", "_")
               .replace("-", "_").replace(":", "_") for col in columns]

def preprocess_input(input_df, ohe, scaler, categorical_cols, numeric_cols):
    input_cat = ohe.transform(input_df[categorical_cols])
    input_cat_df = pd.DataFrame(
        input_cat,
        columns=sanitize_feature_names(ohe.get_feature_names_out(categorical_cols))
    )

    input_num_df = input_df[numeric_cols].reset_index(drop=True)
    input_num_df[numeric_cols] = scaler.transform(input_num_df[numeric_cols])

    X_input = pd.concat([input_cat_df.reset_index(drop=True), input_num_df], axis=1)
    return X_input


def predict_accident_probs(user_id, xgb_model, ohe, scaler, le_target, feature_columns):
    input_df = get_combined_model_input(user_id)
    categorical_cols = input_df[feature_columns].select_dtypes(include='object').columns.tolist()
    numeric_cols = [col for col in feature_columns if col not in categorical_cols]

    X_input = preprocess_input(input_df, ohe, scaler, categorical_cols, numeric_cols)
    probs = xgb_model.predict_proba(X_input)
    result = pd.DataFrame(probs, columns=[f"{cls}_prob" for cls in le_target.classes_])
    return result
