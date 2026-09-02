# date_construction.py

import pandas as pd
from datetime import datetime

def get_today_construction():
    # 엑셀 파일 불러오기
    df = pd.read_excel(config.SCHEDULE_XLSX)
    df["구분"] = df["구분"].ffill()
    df = df.dropna(subset=["시작", "종료"])

    # 날짜 이동
    base_old = pd.to_datetime("2020-11-20")
    base_new = pd.to_datetime("2025-05-31")
    date_shift = base_new - base_old

    df["시작"] = df["시작"] + date_shift
    df["종료"] = df["종료"] + date_shift

    today = datetime.today()
    ongoing_tasks = df[(df["시작"] <= today) & (df["종료"] >= today)]

    if ongoing_tasks.empty:
        return "오늘은 예정된 작업이 없습니다."

    task_lines = []
    for _, row in ongoing_tasks.iterrows():
        task_lines.append(f"[{row['구분']}] {row['공종구분']}")
    

     #모델 입력용 데이터 추출 (딕셔너리 리스트)
    required_columns = {
        '지상층수': '지상층수',
        '지하층수': '지하층수',
        '공종(소분류)': '구분',
        '작업프로세스': '작업프로세스',
        '사고객체(대분류)': '작업 사용 객체',
        '사고위치 장소': '작업 장소',
        '해당공종 공사비': '해당공종 공사비',
        '공정율': '공정율',
        '작업자수': '작업자수',
        '낙찰율': '낙찰율'
    }

    model_inputs = []
    for _, row in ongoing_tasks.iterrows():
        row_data = {k: row[v] for k, v in required_columns.items()}
        model_inputs.append(row_data)

    
    return "오늘 예정된 작업은 다음과 같습니다:\n" + "\n".join(task_lines), model_inputs


"""
# 날짜 형식 변환
def parse_date(d):
    return datetime.strptime(f"2020-{d}", "%Y-%m/%d")

df["시작"] = df["시작"].apply(parse_date)
df["종료"] = df["종료"].apply(parse_date)

# 특정 날짜 설정 (예: 오늘)
target_date = datetime(2020, 11, 21)

# 해당 날짜에 진행 중인 공사 추출
filtered = df[(df["시작"] <= target_date) & (df["종료"] >= target_date)]

# 메시지 생성
for _, row in filtered.iterrows():
    print(f"✅ [{row['구분']}] {row['공종구분']}")

"""






"""
import pandas as pd
from datetime import datetime

# 엑셀 파일 경로 설정
file_path = "예정공정표양식.xlsx"  # 파일 경로에 맞게 수정하세요

# 엑셀 파일 로드 (시트 이름도 필요 시 지정)
df = pd.read_excel(file_path, sheet_name='예정공정표', header=None)

# 데이터 정리: 공종구분, 시작일, 종료일 정보만 추출
df_clean = df[[1, 2, 3]].dropna()
df_clean.columns = ['공종구분', '시작일', '종료일']

# 날짜 컬럼을 datetime 형식으로 변환
df_clean['시작일'] = pd.to_datetime(df_clean['시작일'], errors='coerce')
df_clean['종료일'] = pd.to_datetime(df_clean['종료일'], errors='coerce')

# 오늘 날짜 및 이번 달 범위 설정
today = datetime.today()
this_month_start = datetime(today.year, today.month, 1)
next_month_start = datetime(today.year, today.month + 1, 1) if today.month < 12 else datetime(today.year + 1, 1, 1)

# 오늘 기준 진행 중인 공정
ongoing_today = df_clean[(df_clean['시작일'] <= today) & (df_clean['종료일'] >= today)]

# 이번 달 시작/종료 공정
monthly_tasks = df_clean[
    ((df_clean['시작일'] >= this_month_start) & (df_clean['시작일'] < next_month_start)) |
    ((df_clean['종료일'] >= this_month_start) & (df_clean['종료일'] < next_month_start))
]

# 결과 출력
print("📅 오늘 진행 중인 공정:")
print(ongoing_today)

print("\n📆 이번 달에 시작하거나 종료되는 공정:")
print(monthly_tasks)
"""