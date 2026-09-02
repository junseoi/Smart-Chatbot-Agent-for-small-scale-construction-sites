#weather_utils_edit.py

from dotenv import load_dotenv
import requests
import json
import os

def classify_weather(main, description):
    main = main.lower()
    description = description.lower()

    if "snow" in main or "snow" in description:
        return "강설"
    elif "rain" in main or "drizzle" in main or "shower" in description:
        return "강우"
    elif "thunderstorm" in main or "squall" in main or "tornado" in main or "wind" in description:
        return "강풍"
    elif "clear" in main:
        return "맑음"
    elif any(word in description for word in ["mist", "haze", "fog", "smoke", "dust", "ash", "sand"]):
        return "안개"
    elif "cloud" in main:
        return "흐림"
    else:
        return "기타"
    
def get_weather_summary():
    # .env 파일 로드
    load_dotenv()

    # 환경변수 불러오기
    city = os.getenv("PROJECT_LOCATION", "Seoul,KR")  # 기본값 서울
    apikey = os.getenv("WEATHER_API_KEY")
    lang = "kr"

    # API 요청 URL
    api = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={apikey}&lang={lang}&units=metric"

    # API 요청
    result = requests.get(api)
    data = json.loads(result.text)

    if "weather" not in data:
        return f"⚠️ 날씨 데이터를 불러오지 못했습니다. 이유: {data.get('message', '알 수 없음')}"

    # 정보 추출
    weather_main = data["weather"][0]["main"]
    desc        = data["weather"][0]["description"]
    temp        = float(data["main"]["temp"])
    feels_like  = data["main"]["feels_like"]
    temp_min    = data["main"]["temp_min"]
    temp_max    = data["main"]["temp_max"]
    humidity    = float(data["main"]["humidity"])
    pressure    = data["main"]["pressure"]
    wind_deg    = data["wind"]["deg"]
    wind_speed  = data["wind"]["speed"]

    category = classify_weather(weather_main, desc)

    # 메시지 구성
    summary = (
        f"🌤 오늘 날씨: '{desc}'\n"
        f"🌡 현재 기온: {temp}℃ (체감: {feels_like}℃)\n"
        f"📈 최고: {temp_max}℃ / 📉 최저: {temp_min}℃\n"
        f"💧 습도: {humidity}% | 🌀 기압: {pressure} hPa\n"
        f"🌬 풍향: {wind_deg}° | 풍속: {wind_speed} m/s"
    )

    return summary,category,temp, humidity






"""
# .env 파일 로드
load_dotenv()

# 환경변수 가져오기
city = os.getenv("PROJECT_LOCATION")  # 기본값은 Seoul
apikey = os.getenv("WEATHER_API_KEY")
lang = "kr"

city = "Seoul,KR"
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
"""