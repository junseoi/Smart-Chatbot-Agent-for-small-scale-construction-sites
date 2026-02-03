import asyncio
import config
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
from telegram import Update

from llmbotv2 import ensure_pdf_is_embedded, retrieve_docs, generate_answer, embedder, collection
import nest_asyncio
nest_asyncio.apply()

# 🔧 초기 임베딩 보장 (처음 한 번만 실행됨)
ensure_pdf_is_embedded()

# 📩 사용자 메시지를 처리하는 함수
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_input = update.message.text.strip()

    if user_input == "끝":
        await update.message.reply_text("👋 챗봇을 종료합니다. 좋은 하루 보내세요!")
        await context.application.shutdown()  # 챗봇 종료
        return
    

    # RAG 기반 문서 검색 및 응답 생성
    retrieved_docs = retrieve_docs(user_input, collection, embedder)
    answer = generate_answer(user_input, retrieved_docs)

    # 사용자에게 응답 전송
    await update.message.reply_text(answer)

# 🧠 챗봇 실행 함수
async def main():
    application = ApplicationBuilder().token(config.TOKEN).build()
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("✅ 챗봇이 실행되었습니다. 텔레그램에서 메시지를 입력해보세요!")
    await application.run_polling()

if __name__ == "__main__":
    asyncio.get_event_loop().run_until_complete(main())
