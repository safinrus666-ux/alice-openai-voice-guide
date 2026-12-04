from gunicorn.glogging import Logger


class WebhookLogger(Logger):
    def exception(self, msg, *args, **kwargs):
        if msg.startswith("Error handling request"):
            return self.error("Error handling request", exc_info=False)
        return super().exception(msg, *args, **kwargs)


logger_class = WebhookLogger

# Gunicorn reads this from the repository root. Omit the URL, request line,
# query string and headers even when access logging is enabled.
access_log_format = "%(m)s %(s)s %(L)s"
