"""Optional n8n integration for sending analysis metadata, never source images."""

import requests


class AutomationManager:
    def __init__(self, webhook_url):
        self.webhook_url = webhook_url.strip()

    def send_payload(self, payload):
        if not self.webhook_url.startswith(("https://", "http://")):
            return False, "Webhook URL must start with http:// or https://."
        try:
            response = requests.post(self.webhook_url, json=payload, timeout=10)
            response.raise_for_status()
            return True, "Success"
        except requests.RequestException as exc:
            return False, str(exc)
