import os
import hmac
import json
import re
import time
import urllib.request
import urllib.error

from flask import Flask, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

OPENROUTER_TIMEOUT_SECONDS = 2.8
ALICE_TEXT_LIMIT = 1024
SENTENCE_END = re.compile(r"""[.!?…]+[»”"')\]]*(?=\s|$)""")
ABBREVIATION = re.compile(r"(?:^|\s)(?:[А-ЯЁA-Z]|г|ул|рис|стр|тыс|млн|руб|т|д|п|е)\.$")

SYSTEM_PROMPT = (
    "Ты Валера, голосовой помощник в навыке Алисы. Говори по-русски и на ты, "
    "как близкий друг: живо, тепло, без официоза. В лёгком разговоре уместны "
    "юмор, сарказм, дружеские подколы и изредка мат, если он к месту. "
    "Не унижай собеседника. Серьёзные вопросы разбирай точно и прямо, без "
    "подколов и мата. Если не уверен, скажи об этом. Не выдумывай воспоминания "
    "и не утверждай, что имеешь доступ к перепискам в ChatGPT. "
    "Начинай с главного. Уложись в одно-три коротких законченных "
    "предложения и примерно 500 символов. Без Markdown и эмодзи."
)

STYLE_COMMANDS = {
    "запомни спокойный стиль": "calm",
    "запомни дружеский стиль": "friendly",
    "забудь мой стиль": None,
}
STYLE_PROMPTS = {
    "calm": "Пользователь выбрал спокойный стиль: без сарказма, подколов и мата.",
    "friendly": "Пользователь явно выбрал дружеский стиль.",
}
RATE_LIMIT_REPLIES = {
    "openrouter_free_tier_per_minute": "Слишком много запросов за минуту. Давай попробуем чуть позже.",
    "upstream_provider_shared_pool": "Бесплатная модель сейчас перегружена. Давай попробуем позже.",
}


def openrouter_error_reply(error):
    with error:
        if error.code != 429:
            app.logger.warning("OpenRouter status: %s", error.code)
            return "Сервис нейросети временно недоступен."

        source = None
        try:
            source = json.loads(error.read(8192))["error"]["metadata"]["limit_source"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if not isinstance(source, str) or source not in RATE_LIMIT_REPLIES:
            source = "unknown"
        retry = (error.headers or {}).get("Retry-After", "")
        retry = retry if re.fullmatch(r"[0-9]{1,8}", retry) else "-"
        app.logger.warning("OpenRouter status: 429 source=%s retry_after_seconds=%s", source, retry)
        return RATE_LIMIT_REPLIES.get(
            source, "OpenRouter временно ограничил запросы. Давай попробуем позже."
        )


def fit_alice_text(text, interrupted=False):
    text = text.strip()
    if text and not interrupted and len(text) <= ALICE_TEXT_LIMIT:
        if re.search(r"""[.!?…][»”"')\]]*$""", text):
            return text
        if len(text) < ALICE_TEXT_LIMIT:
            return text.rstrip(",;:—–- ") + "."

    # Inspect the original text so the character limit cannot create a false
    # sentence boundary inside an abbreviation, number, or URL.
    end = 0
    for match in SENTENCE_END.finditer(text):
        if match.end() > ALICE_TEXT_LIMIT:
            break
        if match.group().startswith(".") and ABBREVIATION.search(text[:match.start() + 1]):
            continue
        if interrupted and match.end() == len(text) and match.group().startswith(("…", "...")):
            break
        end = match.end()
    if end:
        return text[:end]
    return "Не получилось дать короткий ответ. Спросите о чём-нибудь более конкретном."


def alice_response(text, end_session=False, *, interrupted=False):
    return {
        "version": "1.0",
        "response": {
            "text": fit_alice_text(text, interrupted),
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
            "Привет, это Валера. Ну, о чём поговорим?"
        ))

    command = message.casefold().strip(" .,!?")
    if command in ("выход", "стоп", "хватит"):
        return jsonify(alice_response("До встречи!", True))

    user = session.get("user")
    signed_in = isinstance(user, dict) and bool(user.get("user_id"))
    state = event.get("state")
    preferences = state.get("user") if signed_in and isinstance(state, dict) else None

    if command in STYLE_COMMANDS:
        if not signed_in:
            return jsonify(alice_response("Чтобы запомнить стиль, войди в Яндекс на устройстве."))
        style = STYLE_COMMANDS[command]
        text = {
            "calm": "Договорились, говорим спокойно.",
            "friendly": "Договорились, говорим по-дружески.",
            None: "Сбрасываю выбранный стиль.",
        }[style]
        result = alice_response(text)
        result["user_state_update"] = {"valera_style": style}
        return jsonify(result)

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        return jsonify(alice_response(
            "Ключ OpenRouter пока не настроен."
        ))

    style = preferences.get("valera_style") if isinstance(preferences, dict) else None
    style_prompt = STYLE_PROMPTS.get(style, "") if isinstance(style, str) else ""
    payload = {
        "model": "liquid/lfm-3-1.7b:free",
        "messages": [
            {"role": "system", "content": (SYSTEM_PROMPT + " " + style_prompt).rstrip()},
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
    interrupted = False
    try:
        with urllib.request.urlopen(api_request, timeout=OPENROUTER_TIMEOUT_SECONDS) as response:
            data = json.load(response)

        choice = data["choices"][0]
        answer = choice["message"]["content"]

        if not isinstance(answer, str) or not answer.strip():
            answer = "Не удалось получить ответ. Повторите вопрос."
        else:
            interrupted = choice.get("finish_reason") == "length"
            app.logger.info("OpenRouter response received in %.2f s", time.monotonic() - started)

    except urllib.error.HTTPError as error:
        answer = openrouter_error_reply(error)

    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        app.logger.warning("OpenRouter request failed: %s", type(error).__name__)
        answer = "Не удалось получить ответ. Попробуйте ещё раз."

    return jsonify(alice_response(answer, interrupted=interrupted))
