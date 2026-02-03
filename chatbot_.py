import asyncio
import config
from telegram import Bot
from llmbotv2 import ensure_pdf_is_embedded
from weather_utils_edit import get_weather_summary
from date_construction import get_today_construction
from model_utils import get_combined_model_input, preprocess_input, predict_accident_probs
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
from telegram import Update
from llm_utils import get_llm_safety_tip
from llmbotv2 import collection, embedder


from llm_utils import get_llm_safety_tip
from llmbotv2 import embedder, collection  # 초기화된 객체 불러오기

import joblib
import pandas as pd

# ✅ 학습된 모델 및 인코더 불러오기
xgb_model = joblib.load("xgb_model.pkl")
ohe = joblib.load("ohe.pkl")
scaler = joblib.load("scaler.pkl")
le_target = joblib.load("le_target.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# 메시지 응답 핸들러
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_msg = update.message.text
    response = get_llm_safety_tip(user_msg, collection, embedder)
    await update.message.reply_text(f"⚠️ [스마트PM]\n{response}")


# ✅ 봇 토큰 설정 (바로 사용해보고 토큰은 재발급할 것!)
from telegram.request import HTTPXRequest

# 타임아웃 설정
request = HTTPXRequest(connect_timeout=10.0, read_timeout=10.0)
bot = Bot(token=config.TOKEN, request=request)

# ✅ 너의 텔레그램 사용자 ID 확인 필요 (@userinfobot 에게 가서 확인)

async def main():
    ensure_pdf_is_embedded()
    user_id = config.USER_ID

    weather_msg = get_weather_summary()
    task_msg, _ = get_today_construction()
    result = predict_accident_probs(user_id, xgb_model, ohe, scaler, le_target, feature_columns)

    probs_series = result.T[0]
    # ▶ 30% 이상 중 가장 높은 것 1개
    high_risk = probs_series[probs_series >= 0.3]
    top_risk = high_risk.sort_values(ascending=False).head(1)

    notable_risks = probs_series[probs_series >= 0.1].sort_values(ascending=False)
    
    if not top_risk.empty:
        main_risk = top_risk.index[0].replace("_prob", "")
        work_type = task_msg.split("]")[0].replace("[", "") if "[" in task_msg else "해당 작업"

        llm_query = f"{work_type} 작업 중 '{main_risk}' 사고를 방지하기 위한 방법은?"
        safety_tip = get_llm_safety_tip(llm_query, collection, embedder)

        risk_msg = f"⚠️ [스마트PM] 오늘 발생 위험이 높은 사고 유형: {main_risk}\n\n"
        risk_msg += f"\n💡 안전 대책 (Exaone 기반):\n{safety_tip.strip()}"
    else:
        risk_msg = "✅ [스마트PM] 현재 위험 수준이 높은 사고 유형은 없습니다.\n\n"

    # ▶ 10% 이상 사고 확률 리스트
    if not notable_risks.empty:
        risk_msg += "사고들의 발생 위험 확률:\n"
        for index, prob in notable_risks.items():
            label = index.replace("_prob", "")
            percent = round(prob * 100, 1)
            risk_msg += f"• {label} – {percent}%\n"



    message = f"""
📅 오늘의 스마트PM 안전 알림입니다.

{weather_msg}

🛠 {task_msg}

{risk_msg}
""".strip()



    await bot.send_message(chat_id=user_id, text=message)


if __name__ == "__main__":
    asyncio.run(main())
