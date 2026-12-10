# Telegram AI Bot

Telegram bot that sends text messages directly to the OpenAI API and returns the response. The channel owner can also generate a post draft and publish it only after approving it in Telegram.

## Requirements

- Python 3 (the current virtual environment uses Python 3.14)
- A Telegram bot token
- An OpenAI API key with API access and billing enabled
- FFmpeg for local video/audio-to-MP3 conversion (`brew install ffmpeg` on macOS)
- `whisper.cpp` and its multilingual `base` model (~142 MB) for local voice transcription
- Tesseract OCR and local language data for scanned PDFs and image files
- PyTorch and Transformers for local Uzbek text-to-speech; its model (~145 MB) downloads on first use
- eSpeak NG on Linux for local English/Korean text-to-speech; macOS uses built-in voices

## Setup on macOS

From this directory, create a virtual environment only if one does not already exist, then activate it and install the pinned direct dependencies:

```sh
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install local media/OCR tools, the Whisper model, and Tesseract language data:

```sh
brew install ffmpeg whisper.cpp tesseract
mkdir -p models models/tessdata
curl -fL --output models/ggml-base.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
for lang in eng uzb uzb_cyrl kor; do
  curl -fL --output "models/tessdata/${lang}.traineddata" \
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/${lang}.traineddata"
done
```

Create a `.env` file in the project directory if one does not already exist. Set `TELEGRAM_BOT_TOKEN`, `OPENAI_API_KEY`, and your numeric `TELEGRAM_OWNER_ID` as described below. If `.env` already exists, keep it and edit only the values you need. Keep `.env` private; it is ignored by Git.

Start the bot:

```sh
source .venv/bin/activate
python bot.py
```

Stop it with Control+C.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Telegram Bot API token | Required |
| `OPENAI_API_KEY` | API key for direct OpenAI API access | Required |
| `OPENAI_MODEL` | OpenAI model ID sent to Chat Completions | `gpt-6-luna` |
| `TELEGRAM_OWNER_ID` | Numeric Telegram user ID for owner-only actions | Required |
| `TELEGRAM_DISCUSSION_ID` | Numeric group ID allowed for group replies; blank disables group replies | Blank |
| `TELEGRAM_CHANNEL_ID` | Channel receiving approved posts | `@new_ai_agents` |
| `DAILY_LIMIT` | Daily AI request limit for non-owner users | `20` |

## OpenAI API spending guard

The bot reserves the maximum possible cost for each request before sending it and tracks the returned token usage in SQLite. Its local limit is **$2 per UTC calendar month** for requests made by this bot. This does not limit other apps or services using the same OpenAI account or API key; check OpenAI billing for account-wide spend. If a request ends without a trustworthy usage result, its reservation is retained until the next month to avoid accidentally exceeding the bot limit, so the bot may stop early.

## Bot commands and behavior

- `/start` shows a short greeting, the persistent keyboard, and a button for the capabilities popup; `/help` shows detailed usage guidance.
- `/new` clears the bot's in-memory conversation context for that chat and user; it does not delete Telegram messages.
- `/id` returns the caller's Telegram user ID in a private chat.
- `/usage` shows today's counted AI requests and remaining daily quota in a private chat.
- `/privacy` explains what account data the bot stores; `/delete_me` asks for confirmation, then removes the user's SQLite records, matching backup rows, and in-memory conversation/export cache. It cannot delete Telegram chat messages.
- `/language` selects Uzbek, English, or Korean; the choice is stored in SQLite and guides AI replies.
- The persistent keyboard offers question, file analysis, new chat, and language shortcuts.
- AI replies and document analyses include helpful/not-helpful, TXT/PDF, and voice-message buttons; `/stats` reports rating totals. The last 30 answers per user are cached in memory until restart.
- Tap the voice button to convert an answer of up to 1,400 characters into a Telegram voice message. Uzbek speech uses a local model; English and Korean use macOS voices on Mac or eSpeak NG on Linux. Synthesis does not use OpenAI or the daily AI request limit.
- Send supported documents, photos, or scanned PDFs in a private chat; add a caption to ask a specific question. OCR runs locally for images and scanned PDF pages.
- Send a video/audio file up to 15 MB in a private chat to receive an MP3. Conversion runs locally with FFmpeg and does not call OpenAI; temporary media files are deleted after processing.
- Send a Telegram voice message up to 10 minutes to receive a local Whisper transcription. It auto-detects the spoken language, uses no OpenAI API, and deletes temporary files after processing.
- Social-platform links are not downloaded by the bot. If the platform itself allows saving the media, save it there and upload the file to the bot for conversion.
- `/groupid` returns the current group ID to the configured owner.
- `/post <topic>` asks the owner-only bot to draft a channel post. Use the inline buttons to publish or cancel it.
- `/stats` shows usage statistics to the owner in a private chat.
- In a group, the bot responds only when mentioned or when someone replies to one of its messages. The group must match `TELEGRAM_DISCUSSION_ID`.

SQLite stores Telegram user IDs, activity and request counts, selected UI language, and feedback ratings in the local `bot.sqlite3` file; it does not store message text. It also stores unlinked monthly API totals for the bot spending guard. Daily SQLite snapshots are stored in `backups/` at startup and every 24 hours; seven UTC-dated snapshots are retained. `/delete_me` removes the user's rows from the active database and retained snapshots. `/privacy` explains this, and `/delete_me` removes one user's rows after confirmation. `/stats` (owner only, in a private chat) reports total users, users active today, users who requested AI today, AI request attempts, and helpful/not-helpful totals. Users are counted when they use `/start` or reach an AI request. Attempts are counted before the OpenAI call, so failed API calls count too. Daily quotas persist across restarts. Conversation history remains in memory and resets when the bot restarts. The database file is ignored by Git. Dates and daily limits use UTC. User messages are sent to OpenAI; avoid sending secrets or other sensitive information.

## Notes

A process lock helps prevent two copies from polling on the same host; run the bot on only one host to avoid Telegram polling conflicts. The bot does not include web search. In private chat it reads PDF, DOCX, XLSX, XLSM, PPTX, CSV, TXT, MD, PNG, JPG, WEBP, BMP, and TIFF files up to 15 MB. Scanned PDF pages and images use local Tesseract OCR; OCR is limited to 20 scanned PDF pages and images up to 40 megapixels. Media conversion requires FFmpeg on the host; videos and audio files up to 15 MB are converted to MP3 locally, without OpenAI. Voice-message transcription requires whisper.cpp plus the local multilingual base model; voice messages up to 10 minutes are transcribed locally with automatic language detection, without OpenAI. Text-to-speech is also local: the Uzbek MMS model downloads (~145 MB) on first use and is cached under `models/tts-cache`; English and Korean use macOS voices on Mac or eSpeak NG on Linux. The Uzbek model is licensed CC-BY-NC 4.0 and is for non-commercial use. Platform links are handled with guidance to use the platform's own download/save option where available; the bot does not scrape those platforms. OCR runs locally and does not send the image itself to OpenAI. Extracted text is sent to OpenAI for analysis; the original file is held in memory and is not saved to disk. Legacy DOC/XLS files are not supported. Publishing requires the bot to have permission to post in the configured channel. Keep API credentials in `.env` and never commit that file.


## Always-on Ubuntu VPS

For the bot to keep running while the Mac is off, use the systemd service in `deploy/mark2.service` and follow [`deploy/ubuntu-vps.md`](deploy/ubuntu-vps.md). The service restarts after VPS reboots and keeps the SQLite database on the VPS disk. Stop the Mac copy before starting the VPS copy to prevent Telegram polling conflicts.
