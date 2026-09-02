from dotenv import load_dotenv
import requests
import json
import os


# .env 파일 로드
load_dotenv()

# 환경변수 가져오기
city = os.getenv("PROJECT_LOCATION")  # 기본값은 Seoul
apikey = os.getenv("WEATHER_API_KEY")
lang = "kr"

city = city or "Seoul,KR"
if not apikey:
    raise RuntimeError("WEATHER_API_KEY 환경변수가 필요합니다. .env.example 참고")

# API 호출 URL
api = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={apikey}&lang={lang}&units=metric"

# API 요청
result = requests.get(api)
data = json.loads(result.text)

# 결과 출력
# 지역 : name
print(data["name"],"의 날씨입니다.")
# 자세한 날씨 : weather - description
print("날씨는 ",data["weather"][0]["description"],"입니다.")
# 현재 온도 : main - temp
print("현재 온도는 ",data["main"]["temp"],"°C입니다.")
# 체감 온도 : main - feels_like
print("하지만 체감 온도는 ",data["main"]["feels_like"],"°C입니다.")
# 최저 기온 : main - temp_min
print("최저 기온은 ",data["main"]["temp_min"],"°C입니다.")
# 최고 기온 : main - temp_max
print("최고 기온은 ",data["main"]["temp_max"],"°C입니다.")
# 습도 : main - humidity
print("습도는 ",data["main"]["humidity"],"%입니다.")
# 기압 : main - pressure
print("기압은 ",data["main"]["pressure"],"hPa입니다.")
# 풍향 : wind - deg
print("풍향은 ",data["wind"]["deg"],"°입니다.")
# 풍속 : wind - speed
print("풍속은 ",data["wind"]["speed"],"m/s입니다.")