import io
import json
import os
import runpy
import threading
import time
import unittest
from contextlib import contextmanager
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

import httpx

import render_app


@contextmanager
def mock_model_http(**kwargs):
    # Reuse the same fixtures for the OpenRouter transport and the official
    # Groq SDK. Intercept HTTPX only after the SDK builds its real request.
    with patch("render_app.urllib.request.urlopen", **kwargs) as upstream:
        def send(_client, request, **_kwargs):
            comparable = Request(str(request.url), data=request.content,
                                 headers=dict(request.headers), method=request.method)
            try:
                with upstream(comparable, timeout=request.extensions["timeout"]["read"]) as reply:
                    return httpx.Response(200, content=reply.read(),
                                          headers={"Content-Type": "application/json"}, request=request)
            except HTTPError as error:
                with error:
                    return httpx.Response(error.code, content=error.read(),
                                          headers=dict(error.headers or {}), request=request)
            except (TimeoutError, URLError) as error:
                cause = error.reason if isinstance(error, URLError) else error
                if isinstance(cause, TimeoutError):
                    raise httpx.ReadTimeout("mock timeout", request=request) from error
                raise httpx.ConnectError("mock connection error", request=request) from error

        with patch.object(httpx.Client, "send", send):
            yield upstream


class RenderWebhookTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "ALICE_SKILL_ID": "render-test",
            "ALICE_WEBHOOK_TOKEN": "private-test-value",
            "ALICE_WEBHOOK_TOKEN_NEXT": "",
            "GROQ_API_KEY": "groq-test-key",
            "GROQ_MODEL": "",
            "OPENROUTER_API_KEY": "router-test-key",
        })
        env.start()
        self.addCleanup(env.stop)
        self.client = render_app.app.test_client()

    def post(self, command, *, history=None, new=False, skill="render-test",
             token="private-test-value", profile=None, signed_in=True):
        return self.client.post("/api", query_string={"token": token}, json={
            "session": {"skill_id": skill, "new": new, "user": {"user_id": "test-user"} if signed_in else {}},
            "request": {"command": command},
            "state": {"session": history, "user": {"valera_style": "calm"} if profile is None else profile},
        })

    @staticmethod
    def completion(text, reason="stop"):
        body = {"choices": [{"message": {"content": text}, "finish_reason": reason}]}
        return io.BytesIO(json.dumps(body).encode())

    def test_authentication_and_logs(self):
        with self.assertLogs(render_app.app.logger, level="WARNING") as logs:
            self.assertEqual(self.post("Привет", token="other-secret").status_code, 403)
            self.assertEqual(self.post("Привет", skill="wrong").status_code, 403)
        self.assertNotIn("other-secret", str(logs.output))
        self.assertNotIn("private-test-value", str(logs.output))

    def test_token_rotation_and_retirement(self):
        current = "private-test-value"
        next_token = "новый+test/secret="
        with patch.dict(os.environ, ALICE_WEBHOOK_TOKEN_NEXT=next_token):
            for path in ("/", "/api"):
                for token in (current, next_token):
                    with self.subTest(path=path, token="current" if token == current else "next"):
                        response = self.client.post(path, query_string={"token": token}, json={
                            "session": {"skill_id": "render-test"}, "request": {"command": ""},
                        })
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.json["version"], "1.0")
            self.assertEqual(self.post("", token=next_token, skill="wrong").status_code, 403)

        with patch.dict(os.environ, ALICE_WEBHOOK_TOKEN=next_token, ALICE_WEBHOOK_TOKEN_NEXT=""):
            self.assertEqual(self.post("", token=next_token).status_code, 200)
            self.assertEqual(self.post("", token=current).status_code, 403)

    def test_next_token_alone_is_supported_and_unset_tokens_fail_closed(self):
        with patch.dict(os.environ, ALICE_WEBHOOK_TOKEN="", ALICE_WEBHOOK_TOKEN_NEXT="next-only"):
            self.assertEqual(self.post("", token="next-only").status_code, 200)
            self.assertEqual(self.post("", token="").status_code, 403)
        with patch.dict(os.environ, ALICE_WEBHOOK_TOKEN="", ALICE_WEBHOOK_TOKEN_NEXT=""):
            self.assertEqual(self.post("", token="next-only").status_code, 403)
            self.assertEqual(self.post("", token="").status_code, 403)

    def test_invalid_token_parameters_do_not_reach_json_or_expose_secrets(self):
        current = "private-test-value"
        next_token = "next-private-test-value"
        invalid = "invalid-private-test-value"
        with patch.dict(os.environ, ALICE_WEBHOOK_TOKEN_NEXT=next_token), \
                self.assertLogs(render_app.app.logger, level="WARNING") as logs:
            for query in ({}, {"token": ""}, {"token": invalid}, {"token": [current, next_token]},
                          {"token": [next_token, next_token]}):
                result = self.client.post("/api", query_string=query, data="{")
                self.assertEqual(result.status_code, 403)
                self.assertEqual(result.json, {"error": "Unauthorized"})
            self.assertEqual(self.client.post("/api", query_string={"token": next_token},
                                             data="{").status_code, 400)
        for token in (current, next_token, invalid):
            self.assertNotIn(token, "\n".join(logs.output))

    def test_groq_model_override_character_and_default(self):
        for configured in ("", "qwen/custom-model"):
            with self.subTest(model=configured), patch.dict(os.environ, GROQ_MODEL=configured):
                with mock_model_http(return_value=self.completion("Привет!")) as api:
                    self.assertEqual(self.post("Привет").json["response"]["text"], "Привет!")
                request = api.call_args.args[0]
                payload = json.loads(request.data)
                self.assertEqual(request.full_url, render_app.MODEL_ENDPOINTS["groq"])
                self.assertEqual(request.get_header("Authorization"), "Bearer groq-test-key")
                self.assertTrue(request.get_header("User-agent").startswith("Groq/Python "))
                self.assertEqual(payload["model"], configured or "qwen/qwen3.8-27b")
                self.assertEqual(payload["reasoning_effort"], "none")
                self.assertEqual(payload["max_completion_tokens"], 200)
                self.assertIn("Валера", payload["messages"][0]["content"])
                self.assertIn("спокойный стиль", payload["messages"][0]["content"])
                self.assertLessEqual(api.call_args.kwargs["timeout"], 1.6)

    def test_missing_groq_key_uses_only_fixed_free_backup(self):
        with patch.dict(os.environ, GROQ_API_KEY="", OPENROUTER_MODEL="openai/gpt-4o"), \
                mock_model_http(return_value=self.completion("Ответ.")) as api:
            self.assertEqual(self.post("Привет").json["response"]["text"], "Ответ.")
        api.assert_called_once()
        request = api.call_args.args[0]
        self.assertEqual(request.full_url, render_app.MODEL_ENDPOINTS["openrouter"])
        self.assertEqual(request.get_header("Authorization"), "Bearer router-test-key")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "nvidia/nemotron-3.5-lightning:free")
        self.assertEqual(payload["reasoning"], {"effort": "none"})

    def test_sdk_uses_official_endpoint_and_does_not_retry_groq_429(self):
        limited = HTTPError("https://example.test", 429, "", {"Retry-After": "30"}, io.BytesIO(b"{}"))
        with patch.dict(os.environ, GROQ_BASE_URL="https://example.invalid"), \
                mock_model_http(side_effect=[limited, self.completion("Резерв ответил.")]) as api:
            data = self.post("Привет").json
        self.assertEqual(data["response"]["text"], "Резерв ответил.")
        requests = [call.args[0] for call in api.call_args_list]
        self.assertEqual([request.full_url for request in requests], list(render_app.MODEL_ENDPOINTS.values()))
        self.assertTrue(requests[0].get_header("User-agent").startswith("Groq/Python "))

    def test_missing_keys_do_not_call_network(self):
        with patch.dict(os.environ, GROQ_API_KEY="", OPENROUTER_API_KEY=""), \
                mock_model_http() as api:
            self.assertIn("не настроена", self.post("Привет").json["response"]["text"])
        api.assert_not_called()

    def test_history_is_limited_to_current_session(self):
        with mock_model_http(side_effect=[
            self.completion("Марс — красная планета."), self.completion("У него два спутника."),
            self.completion("Расскажи подробнее."),
        ]) as api:
            first = self.post("Расскажи про Марс.", new=True).json["session_state"]
            answer = self.post("А спутники?", history=first).json
            self.assertEqual(answer["session_state"]["turns"][-1]["answer"], "У него два спутника.")
            messages = json.loads(api.call_args.args[0].data)["messages"]
            self.assertEqual(messages[1:3], [
                {"role": "user", "content": "Расскажи про Марс."},
                {"role": "assistant", "content": "Марс — красная планета."},
            ])
            self.post("Привет", history=first, new=True)
            self.assertEqual(len(json.loads(api.call_args.args[0].data)["messages"]), 2)

    def test_history_reset_exit_style_and_size(self):
        history = {"question": "вопрос", "answer": "ответ"}
        cleared = self.post("забудь разговор", history=history).json["session_state"]
        self.assertEqual(cleared, {})
        with mock_model_http(return_value=self.completion("Какой вопрос?")) as api:
            self.post("А дальше?", history=cleared)
        self.assertEqual(len(json.loads(api.call_args.args[0].data)["messages"]), 2)
        stopped = self.post("Стоп!", history=history).json
        self.assertTrue(stopped["response"]["end_session"])
        self.assertNotIn("session_state", stopped)
        style = self.post("запомни спокойный стиль", history=history).json
        self.assertEqual(style["session_state"], {"turns": [history]})
        self.assertEqual(style["user_state_update"], {"valera_style": "calm"})
        self.assertLessEqual(render_app.json_size(render_app.conversation_pair("🙂" * 300, "я" * 300)), 1024)

    def test_name_survives_topic_change_and_new_session(self):
        profile = {}
        with mock_model_http() as api:
            learned = self.post("Меня зовут руслан.", profile=profile, new=True).json
            api.assert_not_called()
        profile.update(learned["user_state_update"])
        self.assertEqual(profile, {"valera_name": "Руслан"})
        with mock_model_http(side_effect=[
            self.completion("Марс красный."), self.completion("Сварим борщ."),
        ]) as api:
            first = self.post("Расскажи про Марс.", profile=profile).json["session_state"]
            second = self.post("Как сварить борщ?", history=first, profile=profile).json
            prompt = json.loads(api.call_args.args[0].data)["messages"]
        self.assertIn("Твоё имя всегда Валера", prompt[0]["content"])
        self.assertNotIn("Руслан", prompt[0]["content"])
        self.assertIn('"имя пользователя": "Руслан"', prompt[-1]["content"])
        self.assertNotIn("user_state_update", second)
        self.assertEqual(self.post("Как меня зовут?", profile=profile, new=True).json["response"]["text"],
                         "Тебя зовут Руслан.")
        self.assertEqual(self.post("Как тебя зовут?", profile=profile).json["response"]["text"],
                         "Я Валера.")

    def test_profile_commands_and_clear(self):
        history = {"turns": [{"question": "вопрос", "answer": "ответ"}]}
        profile = {"valera_style": "calm", "valera_name": "Саша"}
        with mock_model_http() as api:
            stored = self.post("Запомни, что я люблю джаз.", profile=profile).json
            profile.update(stored["user_state_update"])
            shown = self.post("Покажи память", profile=profile).json["response"]["text"]
            self.assertIn("Саша", shown)
            self.assertIn("я люблю джаз", shown)
            self.assertNotIn("user_state_update", self.post("забудь разговор", profile=profile).json)
            cleared = self.post("очисти память", profile=profile, history=history).json
            self.assertEqual(cleared["session_state"], {})
            self.assertEqual(cleared["user_state_update"],
                             {"valera_name": None, "valera_facts": None, "valera_style": None})
            for key, value in cleared["user_state_update"].items():
                if value is None:
                    profile.pop(key, None)  # Dialogs deletes a key when the update contains null.
            self.assertIn("не знаю", self.post("Как меня зовут?", profile=profile, new=True).json["response"]["text"])
            api.assert_not_called()

    def test_no_inferred_facts_or_signed_out_profile(self):
        profile = {"valera_name": "Чужое имя"}
        signed_out = self.post("Как меня зовут?", profile=profile, signed_in=False).json
        self.assertIn("не знаю", signed_out["response"]["text"])
        self.assertNotIn("user_state_update", self.post("Меня зовут Маша", signed_in=False).json)
        with mock_model_http(return_value=self.completion("Наверное, ты Саша.")):
            reply = self.post("Угадай моё имя.", profile={}).json
        self.assertNotIn("user_state_update", reply)
        self.assertIn("не знаю", self.post("Как меня зовут?", profile={}).json["response"]["text"])

    def test_retains_three_recent_turns_within_utf8_budget(self):
        history = {}
        with mock_model_http(side_effect=[
            self.completion("Длинный ответ! " + "🙂" * 300) for _ in range(4)
        ]) as api:
            for index in range(4):
                result = self.post(f"Тема {index}. " + "я" * 300, history=history).json
                history = result["session_state"]
        self.assertEqual(len(history["turns"]), 3)
        self.assertTrue(history["turns"][0]["question"].startswith("Тема 1."))
        self.assertLessEqual(render_app.json_size(history), 900)
        self.assertEqual(len(json.loads(api.call_args.args[0].data)["messages"]), 8)

    def test_profile_size_with_multibyte_facts(self):
        profile = {"valera_name": "Саша", "valera_style": "calm"}
        for emoji in ("😀", "🙂", "😉"):
            result = self.post("запомни " + emoji * 100, profile=profile).json
            profile.update(result["user_state_update"])
        self.assertEqual(profile["valera_facts"][-1], "😉" * 100)
        self.assertLessEqual(render_app.json_size(profile), 900)

    def test_voice_address_and_memory_variants_never_call_model(self):
        profile = {"valera_name": "Руслан", "valera_facts": ["я люблю джаз", "я живу в Казани"]}
        with mock_model_http() as api:
            for command, expected in (
                ("Валера, ты помнишь, как меня зовут?", "Руслан"),
                ("Валер — какое у меня имя?", "Руслан"),
                ("Валера скажи, пожалуйста, моё имя", "Руслан"),
                ("Валер, как к тебе обращаться?", "Я Валера."),
                ("Валера, что ты сохранил обо мне?", "джаз"),
                ("Валер, какие сведения ты обо мне сохранил?", "Руслан"),
                ("Валера, помнишь, что я люблю?", "джаз"),
                ("Валер, в каком городе я живу?", "Казани"),
                ("Валера, где я работаю?", "пока о тебе не знаю"),
                ("Валер!", "Привет, это Валера"),
            ):
                with self.subTest(command=command):
                    reply = self.post(command, profile=profile).json
                    self.assertIn(expected, reply["response"]["text"])
                    self.assertNotIn("user_state_update", reply)
            self.assertTrue(self.post("Валера, стоп").json["response"]["end_session"])
            self.assertEqual(self.post("Валер, меня зовут Маша").json["user_state_update"],
                             {"valera_name": "Маша"})
        api.assert_not_called()

    def test_voice_address_is_removed_only_at_start_and_at_a_word_boundary(self):
        with mock_model_http(side_effect=[
            self.completion("Ответ.") for _ in range(3)
        ]) as api:
            for command in ("Валера, расскажи про Москву", "Валерий живёт в Москве", "Позови Валеру"):
                self.post(command)
        prompts = [json.loads(call.args[0].data)["messages"][-1]["content"] for call in api.call_args_list]
        self.assertEqual(prompts, ["расскажи про Москву", "Валерий живёт в Москве", "Позови Валеру"])

    def test_groq_403_logs_only_known_categories_and_keeps_nvidia_reserve(self):
        for error, expected in (
            ({"code": "model_permission_blocked_org"}, "model_permission_blocked_org"),
            ({"code": "model_permission_blocked_project"}, "model_permission_blocked_project"),
            ({"code": "private-code", "type": "permissions_error"}, "permissions_error"),
            ({"code": "private-code"}, "unknown"),
        ):
            error["message"] = "private-body"
            body = io.BytesIO(json.dumps({"error": error}).encode())
            failure = HTTPError("https://example.test/?token=private-url", 403, "", {}, body)
            with self.subTest(expected=expected), self.assertLogs(render_app.app.logger, level="WARNING") as logs, \
                    mock_model_http(side_effect=[failure, self.completion("Готово.")]) as api:
                self.assertEqual(self.post("Вопрос").json["response"]["text"], "Готово.")
            self.assertEqual(json.loads(api.call_args.args[0].data)["model"], render_app.OPENROUTER_MODEL)
            output = "\n".join(logs.output)
            self.assertIn(f"Groq access denied: reason={expected}", output)
            for secret in ("private-code", "private-body", "private-url", "groq-test-key", "router-test-key"):
                self.assertNotIn(secret, output)

    def test_groq_403_distinguishes_edge_and_json_without_logging_raw_values(self):
        cases = (
            ({"Content-Type": "text/html; charset=utf-8", "CF-Ray": "private-ray"},
             b"<p>Cloudflare</p><span>Error</span> <b>1010</b> private-body",
             "cloudflare_client_signature_block", "non_json", "text/html", True),
            ({"Content-Type": "text/html", "Server": "cloudflare"},
             b"<b>Error code: 1020</b> private-body",
             "cloudflare_access_rule", "non_json", "text/html", True),
            ({"CF-Mitigated": "challenge", "Server": "private-header"},
             b"", "cloudflare_challenge", "empty", "other", False),
            ({"Content-Type": "application/json"},
             b'{"error":{"code":"unsupported_country_region_territory","message":"private-body"}}',
             "unsupported_country_region_territory", "json", "application/json", False),
            ({"Content-Type": "private-header", "CF-Ray": "private-ray"},
             b"private-body", "unknown", "non_json", "other", True),
            ({"Content-Type": "text/plain"},
             b"Error 1020 private-body", "unknown", "non_json", "text/plain", False),
        )
        for headers, body, reason, kind, media, cloudflare in cases:
            failure = HTTPError("https://example.test/?token=private-url", 403, "", headers, io.BytesIO(body))
            with self.subTest(reason=reason, media=media), \
                    self.assertLogs(render_app.app.logger, level="WARNING") as logs, \
                    mock_model_http(side_effect=[failure, self.completion("Готово.")]):
                self.assertEqual(self.post("Вопрос").json["response"]["text"], "Готово.")
            output = "\n".join(logs.output)
            self.assertIn(f"reason={reason} body={kind} media_type={media} cloudflare_headers={cloudflare}", output)
            for value in ("private-ray", "private-header", "private-body", "private-url"):
                self.assertNotIn(value, output)

    def test_timeout_and_empty_answer_preserve_history(self):
        history = {"question": "вопрос", "answer": "ответ"}
        for error in (TimeoutError("secret-message"), URLError(TimeoutError("secret-message"))):
            with mock_model_http(side_effect=error), \
                    self.assertLogs(render_app.app.logger, level="WARNING") as logs:
                data = self.post("дальше", history=history).json
            self.assertIn("не успел", data["response"]["text"])
            self.assertEqual(data["session_state"], {"turns": [history]})
            self.assertIn("timeout", str(logs.output))
            self.assertNotIn("secret-message", str(logs.output))
        with mock_model_http(side_effect=[self.completion(" ", "length") for _ in range(2)]), \
                self.assertLogs(render_app.app.logger, level="WARNING") as logs:
            self.assertEqual(self.post("дальше", history=history).json["session_state"], {"turns": [history]})
        self.assertIn("empty_or_unusable", str(logs.output))

    def test_rate_limit_and_truncated_answer(self):
        with mock_model_http(side_effect=[
                HTTPError("https://example.test", 429, "", {}, io.BytesIO(b"{}")) for _ in range(2)]):
            self.assertIn("ограничил", self.post("вопрос").json["response"]["text"])
        with mock_model_http(return_value=self.completion("Готово. Незаверш", "length")):
            data = self.post("вопрос").json
        self.assertEqual(data["response"]["text"], "Готово.")
        self.assertEqual(data["session_state"]["turns"][-1]["answer"], "Готово.")

    def test_missing_choices_is_logged_without_response_body(self):
        body = io.BytesIO(b'{"choices":[],"extra":"private-body"}')
        with mock_model_http(side_effect=[io.BytesIO(body.getvalue()) for _ in range(2)]), \
                self.assertLogs(render_app.app.logger, level="WARNING") as logs:
            response = self.post("вопрос")
        self.assertIn("не получил текст", response.json["response"]["text"])
        self.assertIn("empty_or_unusable", str(logs.output))
        self.assertNotIn("private-body", str(logs.output))

    def test_timing_and_token_diagnostics_omit_secrets_and_dialogue(self):
        success = {"choices": [{"message": {"content": "private-answer"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 15, "completion_tokens": 12,
                             "completion_tokens_details": {"reasoning_tokens": 0}}}
        with mock_model_http(return_value=io.BytesIO(json.dumps(success).encode())), \
                self.assertLogs(render_app.app.logger, level="INFO") as logs:
            self.assertEqual(self.post("private-question").status_code, 200)
        output = " ".join(logs.output)
        self.assertRegex(output, r"provider=groq model=qwen/qwen3.8-27b elapsed_ms=\d+")
        self.assertIn("finish_reason=stop prompt_tokens=15 completion_tokens=12 reasoning_tokens=0", output)
        for secret in ("private-answer", "private-question", "private-test-value",
                       "groq-test-key", "router-test-key"):
            self.assertNotIn(secret, output)

    def test_groq_rate_limit_falls_back_with_same_history(self):
        overloaded = HTTPError("https://example.test/?token=private-url", 429, "", {},
                               io.BytesIO(b'{"error":{"private":"hidden-body"}}'))
        with mock_model_http(side_effect=[
            overloaded, self.completion("Вот ответ."),
        ]) as api, self.assertLogs(render_app.app.logger, level="INFO") as logs:
            response = self.post("private-question", history={"question": "Марс", "answer": "Красная планета."})
        self.assertEqual(response.json["session_state"]["turns"][-1]["answer"], "Вот ответ.")
        requests = [call.args[0] for call in api.call_args_list]
        self.assertEqual([request.full_url for request in requests], list(render_app.MODEL_ENDPOINTS.values()))
        self.assertEqual([request.get_header("Authorization") for request in requests],
                         ["Bearer groq-test-key", "Bearer router-test-key"])
        primary, backup = [json.loads(request.data) for request in requests]
        self.assertEqual(primary["messages"], backup["messages"])
        self.assertEqual(backup["messages"][1]["content"], "Марс")
        self.assertEqual(backup["model"], "nvidia/nemotron-3.5-lightning:free")
        self.assertEqual(backup["reasoning"], {"effort": "none"})
        output = " ".join(logs.output)
        self.assertIn("from=groq to=openrouter reason=http_429", output)
        for secret in ("private-question", "private-url", "hidden-body", "groq-test-key", "router-test-key"):
            self.assertNotIn(secret, output)

    def test_empty_reasoning_only_answer_is_logged_and_falls_back(self):
        empty = {"choices": [{"message": {"content": "", "reasoning": "secret-reasoning"},
                              "finish_reason": "length"}],
                 "usage": {"completion_tokens": 200,
                           "completion_tokens_details": {"reasoning_tokens": 200}}}
        with mock_model_http(side_effect=[
            io.BytesIO(json.dumps(empty).encode()), self.completion("Готово."),
        ]) as api, self.assertLogs(render_app.app.logger, level="INFO") as logs:
            self.assertEqual(self.post("вопрос").json["response"]["text"], "Готово.")
        self.assertEqual(api.call_count, 2)
        output = " ".join(logs.output)
        self.assertIn("finish_reason=length prompt_tokens=- completion_tokens=200 reasoning_tokens=200", output)
        self.assertNotIn("secret-reasoning", output)

    def test_groq_socket_timeout_preserves_budget_for_backup(self):
        with mock_model_http(side_effect=[
            URLError(TimeoutError("private-error")), self.completion("Резерв ответил."),
        ]) as api:
            self.assertEqual(self.post("вопрос").json["response"]["text"], "Резерв ответил.")
        self.assertEqual(api.call_count, 2)

    def test_authentication_error_from_openrouter_is_not_retried(self):
        error = HTTPError("https://example.test", 401, "", {}, io.BytesIO(b""))
        with patch.dict(os.environ, GROQ_API_KEY=""), \
                mock_model_http(side_effect=error) as api:
            self.assertEqual(self.post("вопрос").status_code, 200)
        api.assert_called_once()

    def test_deadline_covers_reading_the_response(self):
        release = threading.Event()
        reading = threading.Event()

        class SlowResponse(io.BytesIO):
            def read(self, *args):
                reading.set()
                release.wait(timeout=6)
                return super().read(*args)

        slow = SlowResponse(self.completion("Поздний ответ.").getvalue())
        try:
            def upstream(*args, **kwargs):
                if not reading.is_set() and json.loads(args[0].data)["model"] == render_app.DEFAULT_GROQ_MODEL:
                    time.sleep(0.2)
                    raise HTTPError("https://example.test", 503, "", {}, io.BytesIO(b""))
                return slow

            with mock_model_http(side_effect=upstream) as api:
                start = time.monotonic()
                response = self.post("вопрос")
                elapsed = time.monotonic() - start
            self.assertTrue(reading.is_set())
            self.assertEqual(api.call_count, 2)
            self.assertLess(api.call_args.kwargs["timeout"], 2.65)
            self.assertGreaterEqual(elapsed, 2.6)
            self.assertLess(elapsed, 3.5)
            self.assertIn("не успел", response.json["response"]["text"])
            self.assertNotIn("session_state", response.json)
        finally:
            release.set()

    def test_gunicorn_omits_request_target(self):
        config = runpy.run_path("gunicorn.conf.py")
        self.assertEqual(config["access_log_format"], "%(m)s %(s)s %(L)s")
        logger = config["logger_class"].__new__(config["logger_class"])
        with patch.object(logger, "error") as log:
            logger.exception("Error handling request %s %s", "POST", "/?token=do-not-log")
            log.assert_called_once_with("Error handling request", exc_info=False)
