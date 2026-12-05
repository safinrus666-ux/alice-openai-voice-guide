import io
import json
import os
import runpy
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import render_app


class RenderWebhookTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "ALICE_SKILL_ID": "render-test",
            "ALICE_WEBHOOK_TOKEN": "private-test-value",
            "OPENROUTER_API_KEY": "mock-key",
            "OPENROUTER_MODEL": "",
        })
        env.start()
        self.addCleanup(env.stop)
        self.client = render_app.app.test_client()

    def post(self, command, *, history=None, new=False, skill="render-test",
             token="private-test-value"):
        return self.client.post("/api", query_string={"token": token}, json={
            "session": {"skill_id": skill, "new": new, "user": {"user_id": "test-user"}},
            "request": {"command": command},
            "state": {"session": history, "user": {"valera_style": "calm"}},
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

    def test_model_override_character_and_default(self):
        for configured, expected in (
            ("", "google/gemma-4-26b-a4b-it:free"),
            ("liquid/lfm-3-1.7b:free", "liquid/lfm-3-1.7b:free"),
        ):
            with self.subTest(model=expected), patch.dict(os.environ, OPENROUTER_MODEL=configured):
                with patch("render_app.urllib.request.urlopen", return_value=self.completion("Привет!")) as api:
                    self.assertEqual(self.post("Привет").json["response"]["text"], "Привет!")
                payload = json.loads(api.call_args.args[0].data)
                self.assertEqual(payload["model"], expected)
                self.assertIn("Валера", payload["messages"][0]["content"])
                self.assertIn("спокойный стиль", payload["messages"][0]["content"])
                self.assertTrue(0 < api.call_args.kwargs["timeout"] <= 2.8)

    def test_paid_model_is_not_called(self):
        with patch.dict(os.environ, OPENROUTER_MODEL="openai/gpt-4o"), \
                patch("render_app.urllib.request.urlopen") as api:
            self.assertIn("не настроена", self.post("Привет").json["response"]["text"])
            api.assert_not_called()

    def test_history_is_limited_to_current_session(self):
        with patch("render_app.urllib.request.urlopen", side_effect=[
            self.completion("Марс — красная планета."), self.completion("У него два спутника."),
            self.completion("Расскажи подробнее."),
        ]) as api:
            first = self.post("Расскажи про Марс.", new=True).json["session_state"]
            answer = self.post("А спутники?", history=first).json
            self.assertEqual(answer["session_state"]["answer"], "У него два спутника.")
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
        with patch("render_app.urllib.request.urlopen", return_value=self.completion("Какой вопрос?")) as api:
            self.post("А дальше?", history=cleared)
        self.assertEqual(len(json.loads(api.call_args.args[0].data)["messages"]), 2)
        stopped = self.post("Стоп!", history=history).json
        self.assertTrue(stopped["response"]["end_session"])
        self.assertNotIn("session_state", stopped)
        style = self.post("запомни спокойный стиль", history=history).json
        self.assertEqual(style["session_state"], history)
        self.assertEqual(style["user_state_update"], {"valera_style": "calm"})
        self.assertLessEqual(len(json.dumps(render_app.conversation_pair("🙂" * 300, "я" * 300))), 1024)

    def test_timeout_and_empty_answer_preserve_history(self):
        history = {"question": "вопрос", "answer": "ответ"}
        for error in (TimeoutError("secret-message"), URLError(TimeoutError("secret-message"))):
            with patch("render_app.urllib.request.urlopen", side_effect=error), \
                    self.assertLogs(render_app.app.logger, level="WARNING") as logs:
                data = self.post("дальше", history=history).json
            self.assertIn("не успел", data["response"]["text"])
            self.assertEqual(data["session_state"], history)
            self.assertIn("timeout", str(logs.output))
            self.assertNotIn("secret-message", str(logs.output))
        with patch("render_app.urllib.request.urlopen", side_effect=[self.completion(" ", "length") for _ in range(3)]), \
                self.assertLogs(render_app.app.logger, level="WARNING") as logs:
            self.assertEqual(self.post("дальше", history=history).json["session_state"], history)
        self.assertIn("empty response", str(logs.output))

    def test_rate_limit_and_truncated_answer(self):
        with patch("render_app.urllib.request.urlopen", side_effect=[
                HTTPError("https://example.test", 429, "", {}, io.BytesIO(b"{}")) for _ in range(3)]):
            self.assertIn("ограничил", self.post("вопрос").json["response"]["text"])
        with patch("render_app.urllib.request.urlopen", return_value=self.completion("Готово. Незаверш", "length")):
            data = self.post("вопрос").json
        self.assertEqual(data["response"]["text"], "Готово.")
        self.assertEqual(data["session_state"]["answer"], "Готово.")

    def test_missing_choices_is_logged_without_response_body(self):
        body = io.BytesIO(b'{"choices":[],"extra":"private-body"}')
        with patch("render_app.urllib.request.urlopen", side_effect=[io.BytesIO(body.getvalue()) for _ in range(3)]), \
                self.assertLogs(render_app.app.logger, level="WARNING") as logs:
            response = self.post("вопрос")
        self.assertIn("не получил текст", response.json["response"]["text"])
        self.assertIn("missing choices", str(logs.output))
        self.assertNotIn("private-body", str(logs.output))

    def test_success_timing_omits_secrets_and_dialogue(self):
        with patch("render_app.urllib.request.urlopen", return_value=self.completion("private-answer")), \
                self.assertLogs(render_app.app.logger, level="INFO") as logs:
            self.assertEqual(self.post("private-question").status_code, 200)
        output = " ".join(logs.output)
        self.assertRegex(output, r"OpenRouter success: model=google/gemma-4-26b-a4b-it:free elapsed_ms=\d+")
        for secret in ("private-answer", "private-question", "private-test-value", "mock-key"):
            self.assertNotIn(secret, output)

    def test_fallback_keeps_history_and_only_uses_free_models(self):
        overloaded = HTTPError("https://example.test/?token=private-url", 429, "", {},
                               io.BytesIO(b'{"error":{"metadata":{"limit_source":"upstream_provider_shared_pool","private":"hidden-body"}}}'))
        unavailable = HTTPError("https://example.test", 503, "", {}, io.BytesIO(b""))
        with patch("render_app.urllib.request.urlopen", side_effect=[
            overloaded, unavailable, self.completion("Вот ответ."),
        ]) as api, self.assertLogs(render_app.app.logger, level="INFO") as logs:
            response = self.post("private-question", history={"question": "Марс", "answer": "Красная планета."})
        self.assertEqual(response.json["session_state"]["answer"], "Вот ответ.")
        payloads = [json.loads(call.args[0].data) for call in api.call_args_list]
        self.assertEqual([payload["model"] for payload in payloads], list(render_app.FREE_MODELS))
        self.assertTrue(all(payload["model"].endswith(":free") for payload in payloads))
        self.assertTrue(all(payload["messages"] == payloads[0]["messages"] for payload in payloads))
        self.assertEqual(payloads[0]["messages"][1]["content"], "Марс")
        timeouts = [call.kwargs["timeout"] for call in api.call_args_list]
        self.assertTrue(0 < timeouts[2] < timeouts[1] < timeouts[0] <= 2.8)
        output = " ".join(logs.output)
        for expected in ("upstream_provider_shared_pool", "reason=http_429", "reason=http_503"):
            self.assertIn(expected, output)
        for secret in ("private-question", "private-url", "hidden-body", "mock-key"):
            self.assertNotIn(secret, output)

    def test_empty_and_embedded_error_fall_back_without_repeating_primary(self):
        with patch.dict(os.environ, OPENROUTER_MODEL=render_app.FREE_MODELS[1]), \
                patch("render_app.urllib.request.urlopen", side_effect=[
                    io.BytesIO(b""),
                    io.BytesIO(b'{"error":{"code":429}}'),
                    self.completion("Готово."),
                ]) as api:
            self.assertEqual(self.post("вопрос").json["response"]["text"], "Готово.")
        self.assertEqual([json.loads(call.args[0].data)["model"] for call in api.call_args_list],
                         [render_app.FREE_MODELS[i] for i in (1, 0, 2)])

    def test_authentication_error_from_openrouter_is_not_retried(self):
        error = HTTPError("https://example.test", 401, "", {}, io.BytesIO(b""))
        with patch("render_app.urllib.request.urlopen", side_effect=error) as api:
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
                if not reading.is_set() and json.loads(args[0].data)["model"] == render_app.FREE_MODELS[0]:
                    time.sleep(0.2)
                    raise HTTPError("https://example.test", 503, "", {}, io.BytesIO(b""))
                return slow

            with patch("render_app.urllib.request.urlopen", side_effect=upstream) as api:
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
