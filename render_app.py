import os
import hashlib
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

RESPONSE_TIMEOUT_SECONDS = 2.8
GROQ_SOCKET_TIMEOUT_SECONDS = 1.6
MODEL_WORKERS = 4
model_slots = threading.BoundedSemaphore(MODEL_WORKERS)
model_pool = ThreadPoolExecutor(max_workers=MODEL_WORKERS)
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_MODEL_ID = re.compile(r"[a-z0-9][a-z0-9._/-]{0,127}")
OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"
MODEL_ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
FINISH_REASONS = ("stop", "length", "content_filter", "tool_calls", "error")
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


def openrouter_rate_limit(model, metadata, retry_after):
    source = metadata.get("limit_source") if isinstance(metadata, dict) else None
    if not isinstance(source, str) or source not in RATE_LIMIT_REPLIES:
        source = "unknown"
    retry = retry_after if re.fullmatch(r"[0-9]{1,8}", retry_after) else "-"
    app.logger.warning("OpenRouter status: 429 model=%s source=%s retry_after_seconds=%s",
                       model, source, retry)
    return RATE_LIMIT_REPLIES.get(
        source, "OpenRouter временно ограничил запросы. Давай попробуем позже."
    )


def fetch_completion(provider, api_key, model, messages, timeout):
    options = (
        {"max_completion_tokens": 200, "reasoning_effort": "none"} if provider == "groq"
        else {"max_tokens": 200, "reasoning": {"effort": "none"}}
    )
    api_request = urllib.request.Request(
        MODEL_ENDPOINTS[provider],
        data=json.dumps({"model": model, "messages": messages, **options}).encode("utf-8"),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(api_request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            metadata = None
            if provider == "openrouter" and error.code == 429:
                try:
                    metadata = json.loads(error.read(8192))["error"]["metadata"]
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            return None, error.code, metadata, (error.headers or {}).get("Retry-After", "")
    except (ValueError, UnicodeError):
        return None, None, None, ""

    embedded = data.get("error") if isinstance(data, dict) else None
    if isinstance(embedded, dict):
        code = embedded.get("code")
        if type(code) is int and 400 <= code <= 599:
            return None, code, embedded.get("metadata"), ""
    return data, None, None, ""


def log_completion(data, provider, model, started):
    choices = data.get("choices") if isinstance(data, dict) else None
    raw_choice = choices[0] if isinstance(choices, list) and choices else None
    choice = raw_choice if isinstance(raw_choice, dict) else {}
    message = choice.get("message")
    answer = message.get("content") if isinstance(message, dict) else None
    finish = choice.get("finish_reason")
    finish = finish if finish in FINISH_REASONS else "unknown"
    usage = data.get("usage") if isinstance(data, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    tokens = (usage.get("prompt_tokens"), usage.get("completion_tokens"), reasoning_tokens)
    prompt, completion, reasoning = (
        value if type(value) is int and 0 <= value <= 10_000_000 else "-" for value in tokens
    )
    usable = isinstance(answer, str) and bool(answer.strip()) and finish not in (
        "content_filter", "tool_calls", "error"
    )
    app.logger.log(
        logging.INFO if usable else logging.WARNING,
        "LLM %s: provider=%s model=%s elapsed_ms=%d finish_reason=%s "
        "prompt_tokens=%s completion_tokens=%s reasoning_tokens=%s",
        "success" if usable else "empty_or_unusable", provider, model,
        round((time.monotonic() - started) * 1000), finish, prompt, completion, reasoning,
    )
    return (answer, finish == "length") if usable else (None, False)


def complete_with_fallback(messages, providers, deadline):
    failure = "Сервис нейросети временно недоступен."
    for index, (provider, model, api_key) in enumerate(providers):
        started = time.monotonic()
        remaining = deadline - started
        if remaining <= 0:
            raise TimeoutError
        timeout = remaining
        if provider == "groq" and index + 1 < len(providers):
            timeout = min(remaining, GROQ_SOCKET_TIMEOUT_SECONDS)
        try:
            data, status, metadata, retry_after = fetch_completion(
                provider, api_key, model, messages, timeout
            )
        except OSError as error:
            cause = error.reason if isinstance(error, urllib.error.URLError) else error
            reason = "timeout" if isinstance(cause, TimeoutError) else "network_error"
            app.logger.warning("LLM %s: provider=%s model=%s elapsed_ms=%d",
                               reason, provider, model, round((time.monotonic() - started) * 1000))
            failure = ("Валера не успел получить ответ. Попробуй ещё раз." if reason == "timeout"
                       else "Сервис нейросети временно недоступен.")
        else:
            if time.monotonic() >= deadline:
                raise TimeoutError
            if status is not None:
                reason = f"http_{status}"
                app.logger.warning("LLM HTTP %d: provider=%s model=%s elapsed_ms=%d", status,
                                   provider, model, round((time.monotonic() - started) * 1000))
                failure = "Сервис нейросети временно недоступен."
                if status == 429:
                    failure = (openrouter_rate_limit(model, metadata, retry_after) if provider == "openrouter"
                               else "Сервис временно ограничил запросы. Попробуй позже.")
                elif status not in (401, 403) and not 500 <= status <= 599:
                    return failure, False, False
            else:
                answer, interrupted = log_completion(data, provider, model, started)
                if answer is not None:
                    return answer, interrupted, True
                reason = "empty_or_unusable"
                failure = "Валера не получил текст ответа. Попробуй спросить ещё раз."

        if index + 1 < len(providers) and time.monotonic() < deadline:
            app.logger.warning("LLM fallback: from=%s to=%s reason=%s",
                               provider, providers[index + 1][0], reason)

    return failure, False, False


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


def authorized_webhook_token(supplied):
    if len(supplied) != 1 or not supplied[0]:
        return False

    presented = hashlib.sha256(supplied[0].encode("utf-8")).digest()
    current = os.getenv("ALICE_WEBHOOK_TOKEN", "")
    next_token = os.getenv("ALICE_WEBHOOK_TOKEN_NEXT", "")
    # Compare both fixed-length digests before deciding which token matched.
    current_matches = hmac.compare_digest(presented, hashlib.sha256(current.encode("utf-8")).digest())
    next_matches = hmac.compare_digest(presented, hashlib.sha256(next_token.encode("utf-8")).digest())
    return (bool(current) and current_matches) or (bool(next_token) and next_matches)


@app.post("/api")
@app.post("/")
def webhook():
    deadline = time.monotonic() + RESPONSE_TIMEOUT_SECONDS
    supplied = request.args.getlist("token")
    if not authorized_webhook_token(supplied):
        app.logger.warning("Alice webhook rejected: unauthorized")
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

    providers = []
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        groq_model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
        if GROQ_MODEL_ID.fullmatch(groq_model):
            providers.append(("groq", groq_model, groq_key))
        else:
            app.logger.warning("Groq configuration rejected: invalid model identifier")
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        providers.append(("openrouter", OPENROUTER_MODEL, openrouter_key))
    if not providers:
        return reply("Модель Валеры пока не настроена.")

    style = preferences.get("valera_style") if isinstance(preferences, dict) else None
    style_prompt = STYLE_PROMPTS.get(style, "") if isinstance(style, str) else ""
    messages = [{"role": "system", "content": (SYSTEM_PROMPT + " " + style_prompt).rstrip()}]
    if history:
        messages.extend([
            {"role": "user", "content": history["question"]},
            {"role": "assistant", "content": history["answer"]},
        ])
    messages.append({"role": "user", "content": message})
    started = time.monotonic()
    if not model_slots.acquire(blocking=False):
        app.logger.warning("LLM workers busy")
        return reply("Валера сейчас занят. Попробуй ещё раз.")
    try:
        try:
            future = model_pool.submit(complete_with_fallback, messages, providers, deadline)
        except RuntimeError:
            model_slots.release()
            app.logger.warning("LLM worker unavailable")
            return reply("Валера временно недоступен. Попробуй ещё раз.")
        # A timed-out request retains its slot until the network operation ends.
        future.add_done_callback(lambda _: model_slots.release())
        answer, interrupted, remember = future.result(timeout=max(0, deadline - time.monotonic()))
        return reply(answer, remember=remember, interrupted=interrupted)
    except TimeoutError:
        app.logger.warning("LLM deadline exceeded: elapsed_ms=%d budget_ms=%d",
                           round((time.monotonic() - started) * 1000),
                           round(RESPONSE_TIMEOUT_SECONDS * 1000))
        return reply("Валера не успел получить ответ. Попробуй ещё раз.")
