# MARK 2 on an Ubuntu VPS

This setup keeps the Telegram bot running as a system service after the Mac is off or the VPS reboots. The bot uses Telegram long polling, so it needs no public web port; keep SSH access available. Run exactly one copy with this bot token: stop the Mac copy before starting the VPS service, or Telegram will report `Conflict`.

## Server and prerequisites

Use Ubuntu 24.04 LTS. 4 GB RAM and 2 vCPUs are a practical starting point because the bot also runs local Whisper and PyTorch speech models. Whisper's upstream project lists about 388 MB memory for its base model; the TTS model and Python libraries need additional memory. This sizing recommendation is an estimate, not a benchmark of your exact VPS.

The VPS needs outbound HTTPS access to Telegram, OpenAI, and model/package sources. No inbound bot/webhook port is needed. Keep the firewall's SSH rule enabled.

## Copy the project from the Mac

First stop the Mac bot with Control+C. On the Mac, from the project directory, copy the source and SQLite user database to a staging folder on your VPS. Replace `SSH_USER` and `VPS_HOST` with the non-secret SSH username and server address:

```sh
rsync -av \
  --exclude='.env' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='models/' \
  --exclude='backups/' \
  ./ SSH_USER@VPS_HOST:~/mark2-upload/
```

This includes `bot.sqlite3` if it exists, so existing user counts/settings carry over. It deliberately leaves credentials, Mac virtualenvs, and Mac model caches behind. The VPS will create its own model files and backups.

On the VPS, create the service account and app folder, then move the staged files into place:

```sh
sudo useradd --system --home-dir /opt/mark2 --create-home --shell /usr/sbin/nologin mark2
sudo mkdir -p /opt/mark2
sudo rsync -a ~/mark2-upload/ /opt/mark2/
sudo chown -R mark2:mark2 /opt/mark2
```

If the `mark2` account already exists, skip `useradd`. Do not add `--delete` to the `rsync` command; it could remove the database or model files on a later update.

## Install Linux dependencies

```sh
sudo apt update
sudo apt install -y python3-venv python3-dev build-essential cmake git curl ffmpeg espeak-ng tesseract-ocr
sudo -u mark2 python3 -m venv /opt/mark2/.venv
sudo -u mark2 /opt/mark2/.venv/bin/python -m pip install --upgrade pip
sudo -u mark2 /opt/mark2/.venv/bin/python -m pip install -r /opt/mark2/requirements.txt
```

The English/Korean voice reply uses eSpeak NG on Linux; Uzbek voice synthesis remains local. The OpenAI API is not used for speech synthesis.

Build the local Whisper executable using the upstream Linux instructions:

```sh
git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git /tmp/whisper.cpp
cmake -B /tmp/whisper.cpp/build /tmp/whisper.cpp
cmake --build /tmp/whisper.cpp/build -j2 --config Release
sudo install -m 0755 /tmp/whisper.cpp/build/bin/whisper-cli /usr/local/bin/whisper-cli
```

Download the multilingual model and OCR language data as the `mark2` user:

```sh
sudo -u mark2 mkdir -p /opt/mark2/models/tessdata
sudo -u mark2 curl -fL --output /opt/mark2/models/ggml-base.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
for lang in eng uzb uzb_cyrl kor; do
  sudo -u mark2 curl -fL --output "/opt/mark2/models/tessdata/${lang}.traineddata" \
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/${lang}.traineddata"
done
```

The Uzbek speech model downloads into `models/tts-cache` on first use; the service account owns `/opt/mark2` so it can write the cache, SQLite file, and backups.

## Configure credentials and start

Create the protected environment file on the VPS. Enter the real values in the editor; do not paste tokens into chat or commit them:

```sh
sudo install -o root -g mark2 -m 0640 /dev/null /etc/mark2.env
sudoedit /etc/mark2.env
```

Set `TELEGRAM_BOT_TOKEN`, `OPENAI_API_KEY`, `TELEGRAM_OWNER_ID`, and `OPENAI_MODEL=gpt-6-luna`. Add `TELEGRAM_CHANNEL_ID`, `TELEGRAM_DISCUSSION_ID`, and `DAILY_LIMIT` only if needed. Do not place a `.env` file under `/opt/mark2`: the code loads that file with priority over systemd environment settings.

Install and enable the service:

```sh
sudo install -m 0644 /opt/mark2/deploy/mark2.service /etc/systemd/system/mark2.service
sudo systemctl daemon-reload
sudo systemctl enable --now mark2
sudo systemctl status mark2 --no-pager
sudo journalctl -u mark2 -f
```

Use `sudo systemctl restart mark2` after a code update and `sudo systemctl stop mark2` to stop it. The local database and seven daily backups stay under `/opt/mark2`; take separate VPS snapshots for disaster recovery.
