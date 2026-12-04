import os
import hmac
import json
import logging
import re
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
app.logger.setLevel(logging.INFO)

OPENROUTER_TIMEOUT_SECONDS = 2.8
OPENROUTER_WORKERS = 4
openrouter_slots = threading.BoundedSemaphore(OPENROUTER_WORKERS)
openrouter_pool = ThreadPoolExecutor(max_workers=OPENROUTER_WORKERS)
DEFAULT_OPENROUTER_MODEL = "liquid/lfm-3-1.7b:free"
OPENROUTER_MODEL_ID = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*:free")
SESSION_STATE_LIMIT = 900
SHORT_ANSWER_FALLBACK = "Не получилось дать короткий ответ. Спросите о чём-нибудь более конкретном."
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


def fetch_openrouter(api_request):
    try:
        with urllib.request.urlopen(api_request, timeout=OPENROUTER_TIMEOUT_SECONDS) as response:
            return json.load(response), None
    except urllib.error.HTTPError as error:
        return None, openrouter_error_reply(error)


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
    return SHORT_ANSWER_FALLBACK


def alice_response(text, end_session=False, *, interrupted=False):
    return {
        "version": "1.0",
        "response": {
            "text": fit_alice_text(text, interrupted),
            "end_session": end_session
        }
    }


def conversation_pair(question, answer):
    pair = {"question": question[:300], "answer": answer[:300]}
    if len(json.dumps(pair, ensure_ascii=True)) > SESSION_STATE_LIMIT:
        overhead = len(json.dumps({"question": "", "answer": ""}))
        field_budget = (SESSION_STATE_LIMIT - overhead) // 2
        for key, value in pair.items():
            end = 0
            length = 0
            for char in value:
                length += len(json.dumps(char, ensure_ascii=True)) - 2
                if length > field_budget:
                    break
                end += 1
            pair[key] = value[:end]
    return pair


@app.route("/", methods=["GET"])
def health():
    return "Alice webhook is running", 200


@app.post("/api")
@app.post("/")
def webhook():
    deadline = time.monotonic() + OPENROUTER_TIMEOUT_SECONDS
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

    command = message.casefold().strip(" .,!?")
    if command in ("выход", "стоп", "хватит"):
        return jsonify(alice_response("До встречи!", True))

    user = session.get("user")
    signed_in = isinstance(user, dict) and bool(user.get("user_id"))
    state = event.get("state")
    preferences = state.get("user") if signed_in and isinstance(state, dict) else None
    session_state = state.get("session") if isinstance(state, dict) and not session.get("new") else None
    history = None
    if isinstance(session_state, dict):
        question = session_state.get("question")
        previous_answer = session_state.get("answer")
        if isinstance(question, str) and question and isinstance(previous_answer, str) and previous_answer:
            history = conversation_pair(question, previous_answer)

    def reply(text, *, remember=False, interrupted=False, style_update=None):
        result = alice_response(text, interrupted=interrupted)
        spoken = result["response"]["text"]
        if remember and spoken != SHORT_ANSWER_FALLBACK:
            result["session_state"] = conversation_pair(message, spoken)
        elif history:
            result["session_state"] = history
        if style_update is not None:
            result["user_state_update"] = style_update
        return jsonify(result)

    if not message:
        return reply("Привет, это Валера. Ну, о чём поговорим?")
    if command == "забудь разговор":
        result = alice_response("Давай начнём заново.")
        result["session_state"] = {}
        return jsonify(result)

    if command in STYLE_COMMANDS:
        if not signed_in:
            return reply("Чтобы запомнить стиль, войди в Яндекс на устройстве.")
        style = STYLE_COMMANDS[command]
        text = {
            "calm": "Договорились, говорим спокойно.",
            "friendly": "Договорились, говорим по-дружески.",
            None: "Сбрасываю выбранный стиль.",
        }[style]
        return reply(text, style_update={"valera_style": style})

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        return reply("Ключ OpenRouter пока не настроен.")

    model = os.getenv("OPENROUTER_MODEL", "").strip() or DEFAULT_OPENROUTER_MODEL
    if not OPENROUTER_MODEL_ID.fullmatch(model) and model != "openrouter/free":
        app.logger.warning("OpenRouter configuration rejected: expected a free model")
        return reply("Бесплатная модель Валеры пока не настроена.")

    style = preferences.get("valera_style") if isinstance(preferences, dict) else None
    style_prompt = STYLE_PROMPTS.get(style, "") if isinstance(style, str) else ""
    messages = [{"role": "system", "content": (SYSTEM_PROMPT + " " + style_prompt).rstrip()}]
    if history:
        messages.extend([
            {"role": "user", "content": history["question"]},
            {"role": "assistant", "content": history["answer"]},
        ])
    messages.append({"role": "user", "content": message})
    payload = {
        "model": model,
        "messages": messages,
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
    if not openrouter_slots.acquire(blocking=False):
        app.logger.warning("OpenRouter busy: model=%s", model)
        return reply("Валера сейчас занят. Попробуй ещё раз.")
    try:
        try:
            future = openrouter_pool.submit(fetch_openrouter, api_request)
        except RuntimeError:
            openrouter_slots.release()
            app.logger.warning("OpenRouter worker unavailable: model=%s", model)
            return reply("Валера временно недоступен. Попробуй ещё раз.")
        # A timed-out request retains its slot until the network operation ends.
        future.add_done_callback(lambda _: openrouter_slots.release())
        data, failure = future.result(timeout=max(0, deadline - time.monotonic()))
        if failure is not None:
            return reply(failure)

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            app.logger.warning("OpenRouter response without choices: model=%s elapsed=%.2fs",
                               model, time.monotonic() - started)
            return reply("Валера не получил текст ответа. Попробуй спросить ещё раз.")
        choice = choices[0]
        model_message = choice.get("message")
        answer = model_message.get("content") if isinstance(model_message, dict) else None

        if not isinstance(answer, str) or not answer.strip():
            reason = choice.get("finish_reason")
            reason = reason if reason in ("length", "stop", "content_filter", "error", "tool_calls") else "unknown"
            app.logger.warning("OpenRouter empty response: model=%s reason=%s elapsed=%.2fs",
                               model, reason, time.monotonic() - started)
            return reply("Валера не получил текст ответа. Попробуй спросить ещё раз.")
        app.logger.info("OpenRouter success: model=%s elapsed_ms=%d",
                        model, round((time.monotonic() - started) * 1000))
        return reply(answer, remember=True, interrupted=choice.get("finish_reason") == "length")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        cause = error.reason if isinstance(error, urllib.error.URLError) else error
        if isinstance(cause, TimeoutError):
            app.logger.warning("OpenRouter timeout: model=%s elapsed=%.2fs timeout=%.1fs",
                               model, time.monotonic() - started, OPENROUTER_TIMEOUT_SECONDS)
            return reply("Валера не успел получить ответ. Попробуй ещё раз.")
        app.logger.warning("OpenRouter request failed: model=%s type=%s elapsed=%.2fs",
                           model, type(error).__name__, time.monotonic() - started)
        return reply("Не удалось получить ответ. Попробуй ещё раз.")
