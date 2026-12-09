"""Telegram bot for residents (Malay + English).

Setup:
  1. Talk to @BotFather on Telegram, create a bot, copy the token.
  2. export TELEGRAM_BOT_TOKEN=xxxxx
  3. python app/bot.py

Flow: user sends a flood photo (caption optional) -> bot asks for location -> AI verifies -> reply.
"""
import io
import sys
from pathlib import Path

from PIL import Image
from telegram import KeyboardButton, ReplyKeyboardMarkup, ReplyKeyboardRemove, Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import service  # noqa: E402
from banjirai import config  # noqa: E402

SEV_MS = {"no_flood": "tiada banjir", "ankle": "paras buku lali", "knee": "paras lutut",
          "waist": "paras pinggang", "above_waist": "melebihi pinggang"}
STATUS_MS = {"verified": "DISAHKAN", "needs_review": "SEDANG DISEMAK", "rejected": "TIDAK DITERIMA"}


async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Selamat datang ke BanjirAI.\nHantar GAMBAR banjir di tempat anda (boleh tulis keterangan), "
        "kemudian kongsi LOKASI.\n\nWelcome to BanjirAI. Send a PHOTO of the flood near you "
        "(add a caption if you like), then share your LOCATION.\n\n"
        "Kecemasan / Emergency: 999")


async def photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    f = await update.message.photo[-1].get_file()
    buf = io.BytesIO()
    await f.download_to_memory(buf)
    ctx.user_data["photo"] = buf.getvalue()
    ctx.user_data["text"] = update.message.caption or ""
    kb = ReplyKeyboardMarkup([[KeyboardButton("📍 Kongsi lokasi / Share location", request_location=True)]],
                             one_time_keyboard=True, resize_keyboard=True)
    await update.message.reply_text("Terima kasih. Sila kongsi lokasi anda. / Please share your location.",
                                    reply_markup=kb)


async def location(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if "photo" not in ctx.user_data:
        await update.message.reply_text("Sila hantar gambar dahulu. / Please send a photo first.")
        return
    loc = update.message.location
    img = Image.open(io.BytesIO(ctx.user_data.pop("photo")))
    res = service.submit_report(img, ctx.user_data.pop("text", ""), loc.latitude, loc.longitude, "telegram")
    msg = (f"Laporan #{res['report_id']}: {STATUS_MS[res['status']]}\n"
           f"Anggaran paras air: {SEV_MS[res['severity']]} (keyakinan {res['confidence']:.0%})\n"
           f"Report #{res['report_id']}: {res['status'].replace('_', ' ')}, "
           f"estimated level: {res['severity'].replace('_', ' ')} ({res['confidence']:.0%} confidence).")
    if res["status"] == "needs_review":
        msg += "\nPegawai akan menyemak laporan ini. / An officer will check this report."
    if res["urgency"] == "high":
        msg += "\n⚠️ Jika nyawa dalam bahaya, hubungi 999 sekarang. / If life is at risk, call 999 now."
    await update.message.reply_text(msg, reply_markup=ReplyKeyboardRemove())


def main():
    if not config.TELEGRAM_TOKEN:
        sys.exit("Set TELEGRAM_BOT_TOKEN first.")
    app = Application.builder().token(config.TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, photo))
    app.add_handler(MessageHandler(filters.LOCATION, location))
    print("BanjirAI bot running...")
    app.run_polling()


if __name__ == "__main__":
    main()
