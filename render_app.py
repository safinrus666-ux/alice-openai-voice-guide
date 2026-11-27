import os
import hmac
import json
import time
import urllib.request
import urllib.error

from flask import Flask, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

OPENROUTER_TIMEOUT_SECONDS = 2.8

SYSTEM_PROMPT = (
    "Ты голосовой помощник Алисы. "
    "Отвечай по-русски, кратко, понятно и естественно. "
    "Не используй Markdown и эмодзи."
)


def alice_response(text, end_session=False):
    return {
        "version": "1.0",
        "response": {
            "text": text[:1024],
            "end_session": end_session
        }
    }


@app.route("/", methods=["GET"])
def health():
    return "Alice webhook is running", 200


@app.post("/api")
@app.post("/")
def webhook():
    expected = os.getenv("ALICE_WEBHOOK_TOKEN", "")
    supplied = request.args.getlist("token")

    if not expected or len(supplied) != 1 or not hmac.compare_digest(
        expected.encode("utf-8"), supplied[0].encode("utf-8")
    ):
        reason = "not_configured" if not expected else "missing_or_invalid"
        app.logger.warning("Alice webhook rejected: token_%s", reason)
        return jsonify({"error": "Unauthorized"}), 403

    # The secret has been verified. Accept JSON even if a proxy omitted
    # or changed the media type, while still requiring a JSON object.
    event = request.get_json(force=True, silent=True)
    if not isinstance(event, dict):
        app.logger.warning("Alice webhook rejected: invalid_json")
        return jsonify({"error": "Invalid JSON"}), 400

    session = event.get("session")
    skill_id = os.getenv("ALICE_SKILL_ID", "").strip()
    if not skill_id or not isinstance(session, dict) or session.get("skill_id") != skill_id:
        reason = "not_configured" if not skill_id else "missing_or_invalid"
        app.logger.warning("Alice webhook rejected: skill_%s", reason)
        return jsonify({"error": "Invalid skill"}), 403

    user_request = event.get("request")
    if not isinstance(user_request, dict):
        app.logger.warning("Alice webhook rejected: invalid_request")
        return jsonify({"error": "Invalid request"}), 400

    message = user_request.get("command", "")
    if not isinstance(message, str):
        app.logger.warning("Alice webhook rejected: invalid_command")
        return jsonify({"error": "Invalid request"}), 400
    message = message.strip()

    if not message:
        return jsonify(alice_response(
            "Привет! Я готов отвечать на вопросы."
        ))

    if message.lower() in ("выход", "стоп", "хватит"):
        return jsonify(alice_response("До встречи!", True))

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        return jsonify(alice_response(
            "Ключ OpenRouter пока не настроен."
        ))

    payload = {
        "model": "liquid/lfm-3-1.7b:free",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message}
        ],
        "max_tokens": 200
    }

    api_request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json"
        },
        method="POST"
    )

    started = time.monotonic()
    try:
        with urllib.request.urlopen(api_request, timeout=OPENROUTER_TIMEOUT_SECONDS) as response:
            data = json.load(response)

        answer = data["choices"][0]["message"]["content"]

        if not isinstance(answer, str) or not answer.strip():
            answer = "Не удалось получить ответ. Повторите вопрос."
        else:
            app.logger.info("OpenRouter response received in %.2f s", time.monotonic() - started)

    except urllib.error.HTTPError as error:
        app.logger.warning("OpenRouter status: %s", error.code)
        if error.code == 429:
            answer = "Бесплатный лимит запросов исчерпан. Попробуйте позже."
        else:
            answer = "Сервис нейросети временно недоступен."

    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        app.logger.warning("OpenRouter request failed: %s", type(error).__name__)
        answer = "Не удалось получить ответ. Попробуйте ещё раз."

    return jsonify(alice_response(answer))
