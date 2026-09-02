#classifymodel.py

from model_utils import get_combined_model_input, preprocess_input
import config

model_input_df = get_combined_model_input(config.USER_ID)

import pandas as pd
import numpy as np

file_path = config.ACCIDENT_CSV

df = pd.read_csv(file_path,encoding='cp949')
target_columns = [
        '공공_민간', '날씨', '온도', '습도', '시설물 중분류','시설물 소분류','지상층수','지하층수',
        '공사종류', '공종(소분류)', '작업프로세스','사고객체(대분류)','사고위치 장소',
        '공사비', '해당공종 공사비', '공정율', '작업자수','낙찰율',
        '인적사고종류', '사고원인-중분류'
    ]

def clean_construction_data(df):
    df_clean = df.copy()

    # 1. '미입력' 제거
    for col in target_columns:
        df_clean = df_clean[~df_clean[col].astype(str).str.contains('미입력')]

    # 2. '분류불능' 제거 (공사비 관련)
    for col in ['공사비', '해당공종 공사비','인적사고종류']:
        df_clean = df_clean[~df_clean[col].astype(str).str.contains('분류불능')]

    return df_clean
    
def simplify_injury_type(df):
    df_simplified = df.copy()

    # 1. '떨어짐' 계열 통합
    drop_classes_fall = [
        '떨어짐(2미터 미만)',
        '떨어짐(2미터 이상 ~ 3미터 미만)',
        '떨어짐(3미터 이상 ~ 5미터 미만)',
        '떨어짐(5미터 이상 ~ 10미터 미만)',
        '떨어짐(10미터 이상)',
        '떨어짐(분류불능)'
    ]
    df_simplified['인적사고종류'] = df_simplified['인적사고종류'].replace(
        to_replace=drop_classes_fall, value='떨어짐'
    )

    # 2. '넘어짐' 계열 통합
    drop_classes_slip = [
        '넘어짐(기타)',
        '넘어짐(미끄러짐)',
        '넘어짐(물체에 걸림)'
    ]
    df_simplified['인적사고종류'] = df_simplified['인적사고종류'].replace(
        to_replace=drop_classes_slip, value='넘어짐'
    )

    return df_simplified
    
df_cleaned = clean_construction_data(df)
df_simplified = simplify_injury_type(df_cleaned)
# 온도 기준: -20도 ~ 40도, 습도는 이상치 없음


df_simplified = df_simplified.copy()
df_simplified['습도'] = pd.to_numeric(df_simplified['습도'], errors='coerce')
df_simplified['온도'] = pd.to_numeric(df_simplified['온도'], errors='coerce')
df_simplified['지상층수'] = pd.to_numeric(df_simplified['지상층수'], errors='coerce')
df_simplified['지하층수'] = pd.to_numeric(df_simplified['지하층수'], errors='coerce')
#df_simplified['연면적'] = pd.to_numeric(df_simplified['연면적'], errors='coerce')

df_filtered = df_simplified[(df_simplified['온도'].astype(float) >= -20) & (df_simplified['온도'].astype(float) <= 40)]
df_filtered = df_simplified[(df_simplified['지상층수'].astype(float) >= 0) & (df_simplified['지상층수'].astype(float) <= 100)]
df_filtered = df_simplified[(df_simplified['지하층수'].astype(float) >= 0) & (df_simplified['지하층수'].astype(float) <= 20)]
#df_filtered = df_simplified[(df_simplified['연면적'].astype(float) >= 0) & (df_simplified['지하층수'].astype(float) <= 20)]

# 1. '없음' 제거
df_filtered = df_filtered[df_filtered['인적사고종류'] != '없음']

# 2. 감전, 질식, 교통사고 → 기타로 통합
df_filtered['인적사고종류'] = df_filtered['인적사고종류'].replace(
    ['화상','감전', '질식', '교통사고','질병','찔림','깔림'], '기타'
)

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd

# 1. 컬럼 정의
feature_columns = [
    '공공_민간', '날씨', '온도', '습도', '시설물 소분류','지상층수','지하층수',
        '공사종류', '공종(소분류)', '작업프로세스','사고객체(대분류)','사고위치 장소',
        '공사비', '해당공종 공사비', '공정율', '작업자수','낙찰율',
]
target_column = '인적사고종류'

# 2. 범주형/수치형 구분
df_encoded = df_filtered.copy()
categorical_cols = df_encoded[feature_columns].select_dtypes(include='object').columns.tolist()
numeric_cols = [col for col in feature_columns if col not in categorical_cols]

# 3. OneHot 인코딩
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_cat = ohe.fit_transform(df_encoded[categorical_cols])
X_cat_df = pd.DataFrame(X_cat, columns=ohe.get_feature_names_out(categorical_cols), index=df_encoded.index)

# 4. 수치형 붙이기
X_num_df = df_encoded[numeric_cols].reset_index(drop=True)
X = pd.concat([X_cat_df.reset_index(drop=True), X_num_df], axis=1)

# 5. 타겟 인코딩
from sklearn.preprocessing import LabelEncoder
le_target = LabelEncoder()
y = le_target.fit_transform(df_encoded[target_column])

# 6. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 7. 스케일링 적용 (수치형에만)
scaler = StandardScaler()
X_train.loc[:, numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test.loc[:, numeric_cols] = scaler.transform(X_test[numeric_cols])

# ⚠ 먼저 설치 필요: 아래 명령어를 터미널에 입력하세요
# pip install imbalanced-learn xgboost lightgbm

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

# ✅ 전처리된 df_encoded, feature_columns, target_column을 기반으로 실행

# ▶ 1. 범주형/수치형 분리
categorical_cols = df_encoded[feature_columns].select_dtypes(include='object').columns.tolist()
numeric_cols = [col for col in feature_columns if col not in categorical_cols]

# ▶ 2. OneHot 인코딩 + 특수문자 제거
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_cat = ohe.fit_transform(df_encoded[categorical_cols])

def sanitize_feature_names(columns):
    return [col.replace("(", "_").replace(")", "_")
               .replace(" ", "_").replace("/", "_")
               .replace("-", "_").replace(":", "_") for col in columns]

X_cat_df = pd.DataFrame(X_cat, columns=sanitize_feature_names(ohe.get_feature_names_out(categorical_cols)), index=df_encoded.index)
X_num_df = df_encoded[numeric_cols].reset_index(drop=True)

# ▶ 3. 인코딩된 X 구성
X = pd.concat([X_cat_df.reset_index(drop=True), X_num_df], axis=1)

# ▶ 4. 타겟 인코딩
le_target = LabelEncoder()
y = le_target.fit_transform(df_encoded[target_column])

# ▶ 5. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ▶ 6. 스케일링 (수치형 피처만)
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# ▶ 7. SMOTE 적용
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

# ▶ 8. XGBoost 모델 훈련
xgb_model = XGBClassifier(
    objective='multi:softmax',
    num_class=len(le_target.classes_),
    learning_rate=0.1,
    n_estimators=500,
    max_depth=6,
    random_state=42,
    eval_metric='mlogloss'
)
xgb_model.fit(X_train_sm, y_train_sm)


# ▶ 10. 예측 및 평가
xgb_pred = xgb_model.predict(X_test)


from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import pandas as pd

import joblib

# 모델 학습 다 끝났으면 아래처럼 저장하세요
joblib.dump(xgb_model, "xgb_model.pkl")
joblib.dump(ohe, "ohe.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le_target, "le_target.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

"""
# ▶ 1. 예측 확률 구하기
probs = xgb_model.predict_proba(X_test)  # shape: (n_samples, n_classes)

# ▶ 2. 예측 클래스 구하기 (확률이 가장 높은 클래스 선택)
y_pred = np.argmax(probs, axis=1)

# ▶ 3. 정확도 및 분류 성능 출력
print("📊 XGBoost Accuracy:", accuracy_score(y_test, y_pred))
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# ▶ 4. 클래스별 확률 출력 (옵션)
probs_df = pd.DataFrame(probs, columns=[f"{cls}_prob" for cls in le_target.classes_])
print("\n🔍 Sample prediction probabilities (Top 5 rows):")
print(probs_df.head())


input_df = get_combined_model_input(config.USER_ID)

# ✅ 동일한 컬럼 기준 분리
categorical_cols = df_encoded[feature_columns].select_dtypes(include='object').columns.tolist()
numeric_cols = [col for col in feature_columns if col not in categorical_cols]

# ✅ 전처리
X_input = preprocess_input(input_df, ohe, scaler, categorical_cols, numeric_cols)

# ✅ 예측
probs = xgb_model.predict_proba(X_input)

# ✅ 결과 출력
result = pd.DataFrame(probs, columns=[f"{cls}_prob" for cls in le_target.classes_])
print("\n✅ 실시간 예측 결과:")
print(result.T.sort_values(by=0, ascending=False))


from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ▶ 정확도 출력
print("✅ Accuracy:", accuracy_score(y_test, xgb_pred))

# ▶ 분류 성능 리포트
print("\n📋 Classification Report:")
print(classification_report(y_test, xgb_pred, target_names=le_target.classes_))

# ▶ 혼동 행렬(Confusion Matrix) 시각화
cm = confusion_matrix(y_test, xgb_pred)
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le_target.classes_, yticklabels=le_target.classes_, cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

from sklearn.metrics import (
    classification_report, 
    accuracy_score, 
    confusion_matrix, 
    precision_score, 
    f1_score
)
import seaborn as sns
import matplotlib.pyplot as plt

# ▶ 정확도 출력
print("✅ Accuracy:", accuracy_score(y_test, xgb_pred))

# ▶ 개별 지표 계산
macro_precision = precision_score(y_test, xgb_pred, average='macro')
macro_f1 = f1_score(y_test, xgb_pred, average='macro')

print(f"📐 Macro Precision: {macro_precision:.4f}")
print(f"📐 Macro F1-score: {macro_f1:.4f}")

# ▶ 분류 성능 리포트
print("\n📋 Classification Report:")
print(classification_report(y_test, xgb_pred, target_names=le_target.classes_))

# ▶ 혼동 행렬 시각화
cm = confusion_matrix(y_test, xgb_pred)
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le_target.classes_, yticklabels=le_target.classes_, cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
"""