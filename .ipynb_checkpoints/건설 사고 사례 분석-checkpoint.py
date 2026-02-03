import pandas as pd

file_path = r"C:\Users\준서\Desktop\준서\3-2\종설\챗봇 서비스\국토안전관리원_건설안전사고사례_20240630.csv"
df = pd.read_csv(file_path,encoding='cp949')

print(df.head())
print(df.columns.tolist())

"""
분석해야할 것: 

feature값: 
1.공종(소분류: 가설공사,전기설비공사 등등)
2.피해내용

입력값-> 공사 내용, 날씨(기온, 습도, 풍속 등),

출력값-> 어떤 사고가 일어날 수 있을지 : 사고 종류, 피해 정도, 

주의해야 할 사항을 출력 (재발방지 대책)

"""