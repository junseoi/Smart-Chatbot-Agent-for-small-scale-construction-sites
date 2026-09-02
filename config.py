"""런타임 설정 — 값은 모두 환경변수(.env)에서 읽는다.

.env.example 을 .env 로 복사한 뒤 값을 채운다.
비밀값을 이 파일에 직접 적지 않는다.
"""
import os

from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
USER_ID = int(os.getenv("TELEGRAM_USER_ID", "0")) or None

# 데이터 파일 경로 — 절대경로 하드코딩 대신 환경변수로 주입
SITE_INFO_XLSX = os.getenv("SITE_INFO_XLSX", "data/공사현장기본정보.xlsx")
SCHEDULE_XLSX = os.getenv("SCHEDULE_XLSX", "data/예정공정표 간단 ver.xlsx")
ACCIDENT_CSV = os.getenv("ACCIDENT_CSV", "data/국토안전관리원_건설안전사고사례_20240630.csv")

if not TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN 환경변수가 필요합니다. .env.example 을 참고하세요.")
if not USER_ID:
    raise RuntimeError("TELEGRAM_USER_ID 환경변수가 필요합니다. .env.example 을 참고하세요.")
