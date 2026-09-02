#classifymodel.py
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import make_scorer, f1_score
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from keras.utils import to_categorical
from imblearn.combine import SMOTETomek
from collections import Counter

from model_utils import get_combined_model_input, preprocess_input
import config

model_input_df = get_combined_model_input(config.USER_ID)

import numpy as np

file_path = config.ACCIDENT_CSV

df = pd.read_csv(file_path,encoding='cp949')
target_columns = [
        '공공_민간', '날씨', '온도', '습도', '시설물 중분류','시설물 소분류','지상층수','지하층수',
        '공사종류', '공종(소분류)', '작업프로세스','사고객체(대분류)','사고위치 장소',
        '공사비', '해당공종 공사비', '공정율', '작업자수','낙찰율',
        '인적사고종류', '사고원인-중분류'
    ]

# 1. 결측값 제거, 타겟 정리
def clean_construction_data(df):
    df_clean = df.copy()

    # 1. '미입력' 제거
    for col in target_columns:
        df_clean = df_clean[~df_clean[col].astype(str).str.contains('미입력')]

    # 2. '분류불능' 제거 (공사비, 인적사고종류 관련)
    for col in ['공사비', '해당공종 공사비', '인적사고종류']:
        df_clean = df_clean[~df_clean[col].astype(str).str.contains('분류불능')]

    # 3. '없음' 제거 (인적사고종류)
    df_clean = df_clean[df_clean['인적사고종류'] != '없음']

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

    # 3. 감전, 질식, 교통사고 등 기타로 통합
    to_other = ['화상', '감전', '질식', '교통사고', '질병', '찔림', '깔림']
    df_simplified['인적사고종류'] = df_simplified['인적사고종류'].replace(
        to_replace=to_other, value='기타'
    )

    return df_simplified

    
df_cleaned = clean_construction_data(df)
df_simplified = simplify_injury_type(df_cleaned)

# 온도 기준: -20도 ~ 40도, 습도는 이상치 없음

#2. 피처들의 데이터 타입 정리
# 수치형: 습도, 온도, 지하층수, 지상층수
# 범주형: 공사비 , 해당공종 공사비, 낙찰율, 공정율, 작업자수

#object -> 수치형으로
df_simplified = df_simplified.copy()
df_simplified['습도'] = pd.to_numeric(df_simplified['습도'], errors='coerce')
df_simplified['온도'] = pd.to_numeric(df_simplified['온도'], errors='coerce')
df_simplified['지상층수'] = pd.to_numeric(df_simplified['지상층수'], errors='coerce')
df_simplified['지하층수'] = pd.to_numeric(df_simplified['지하층수'], errors='coerce')

df_filtered = df_simplified.copy()
df_filtered = df_simplified.copy()
df_filtered = df_filtered[
    (df_filtered['온도'] >= -20) & (df_filtered['온도'] <= 40) &
    (df_filtered['지상층수'] >= 0) & (df_filtered['지상층수'] <= 100) &
    (df_filtered['지하층수'] >= 0) & (df_filtered['지하층수'] <= 20)
]


#범주형 -> 수치형으로 변환(Label Encoding)
def encode_ordered_features(df):
    df_encoded = df.copy()

    ### 1. '공사비' 순위 인코딩
    cost_order = [
        '1,000만원 미만', '1,000만 ~ 2,000만원 미만', '2,000만 ~ 4,000만원 미만', '4,000만 ~ 1억원 미만',
        '1억 ~ 2억원 미만', '2억 ~ 3억원 미만', '3억 ~ 5억원 미만', '5억 ~ 10억원 미만',
        '10억 ~ 20억원 미만', '20억 ~ 50억원 미만', '50억 ~ 100억원 미만',
        '100억 ~ 150억원 미만', '150억 ~ 200억원 미만', '200억 ~ 300억원 미만',
        '300억 ~ 500억원 미만', '500억 ~ 1,000억원 미만', '1,000억원 이상'
    ]
    cost_mapping = {label: i for i, label in enumerate(cost_order)}
    df_encoded = df_encoded[~df_encoded['공사비'].isin(['분류불능', '미입력'])]
    df_encoded['공사비_순위'] = df_encoded['공사비'].map(cost_mapping)

    ### 2. '해당공종 공사비' 순위 인코딩
    sub_cost_mapping = cost_mapping  # 동일한 구간 사용
    df_encoded = df_encoded[~df_encoded['해당공종 공사비'].isin(['분류불능', '미입력'])]
    df_encoded['해당공종공사비_순위'] = df_encoded['해당공종 공사비'].map(sub_cost_mapping)

    ### 3. '낙찰율' 순위 인코딩
    bid_rate_order = [
        '60% 미만', '60~64%', '65~69%', '70~74%', '75~79%',
        '80~84%', '85~89%', '90% 이상'
    ]
    bid_rate_mapping = {label: i for i, label in enumerate(bid_rate_order)}
    df_encoded = df_encoded[~df_encoded['낙찰율'].isin(['미입력'])]
    df_encoded['낙찰율_순위'] = df_encoded['낙찰율'].map(bid_rate_mapping)

    ### 4. '공정율' 순위 인코딩
    progress_rate_order = [
        '10% 미만', '10~19%', '20~29%', '30~39%', '40~49%',
        '50~59%', '60~69%', '70~79%', '80~89%', '90% 이상'
    ]
    progress_rate_mapping = {label: i for i, label in enumerate(progress_rate_order)}
    df_encoded = df_encoded[~df_encoded['공정율'].isin(['미입력'])]
    df_encoded['공정율_순위'] = df_encoded['공정율'].map(progress_rate_mapping)

    ### 5. '작업자 수' 순위 인코딩
    worker_count_order = [
        '19인 이하', '20~49인', '50~99인', '100~299인', '300~499인', '500인 이상'
    ]
    worker_count_mapping = {label: i for i, label in enumerate(worker_count_order)}
    df_encoded = df_encoded[~df_encoded['작업자수'].isin(['미입력', '(모두 선택)'])]
    df_encoded['작업자수_순위'] = df_encoded['작업자수'].map(worker_count_mapping)

    return df_encoded

df_encoded = encode_ordered_features(df_filtered)


# 1. 컬럼 정의
feature_columns = [
    '공공_민간', '날씨', '온도', '습도', '시설물 소분류','지상층수','지하층수',
    '공사종류', '공종(소분류)', '작업프로세스','사고객체(대분류)','사고위치 장소',
    '공사비_순위', '해당공종공사비_순위', '공정율_순위', '작업자수_순위','낙찰율_순위'
]
target_column = '인적사고종류'

df_encoded = df_encoded[feature_columns + [target_column]]

categorical_cols = df_encoded[feature_columns].select_dtypes(include='object').columns.tolist()

# 3. OneHot 인코딩
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_cat = ohe.fit_transform(df_encoded[categorical_cols])
X_cat_df = pd.DataFrame(X_cat, columns=ohe.get_feature_names_out(categorical_cols), index=df_encoded.index)

# 원래 object 컬럼 제거 후, One-Hot 인코딩된 결과 붙이기
df_encoded_ohe = pd.concat([df_encoded.drop(columns=categorical_cols), X_cat_df], axis=1)

# 5. 타겟 인코딩

le_target = LabelEncoder()
y = le_target.fit_transform(df_encoded[target_column])

# 6. 데이터 분할
X = df_encoded_ohe.drop(columns=[target_column])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ▶ 7. SMOTE 적용
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

print("Before resampling:", Counter(y_train))
# ▶ SMOTETomek 적용
smote_tomek = SMOTETomek(random_state=42)
X_train_st, y_train_st = smote_tomek.fit_resample(X_train, y_train)

print("After resampling:", Counter(y_train_st))



"""
# ▶ 8. XGBoost 학습
param_grid = {
    'learning_rate': [0.075, 0.1, 0.125],
    'n_estimators': [200,500],
    'max_depth': [6,8]
}

f1_macro_scorer = make_scorer(f1_score, average='macro')

xgb_clf = XGBClassifier(
    objective='multi:softmax',
    num_class=len(le_target.classes_),
    random_state=42,
    eval_metric='mlogloss',
    use_label_encoder=False  # 버전 경고 방지용
)
# Grid SearchCV 설정
grid_search = GridSearchCV(
    estimator=xgb_clf,
    param_grid=param_grid,
    scoring=f1_macro_scorer,  # 또는 'accuracy'
    cv=3,
    verbose=1,
    n_jobs=1  # 단일 코어만 사용
)

# 학습
grid_search.fit(X_train_sm, y_train_sm)
print("📌 Best Parameters:", grid_search.best_params_)
print("🏆 Best Macro F1 Score:", grid_search.best_score_)
"""
xgb_model = XGBClassifier(
    objective='multi:softmax',
    num_class=len(le_target.classes_),
    learning_rate=0.125,
    n_estimators=500,
    max_depth=8,
    random_state=42,
    eval_metric='mlogloss'
)
xgb_model.fit(X_train_st, y_train_st)
xgb_pred=  xgb_model.predict(X_test)
from sklearn.metrics import classification_report
print(classification_report(y_test, xgb_pred, target_names=le_target.classes_))

