"""Recepteur du webhook GitHub (etape 4 du schema ngrok).

GitHub -> ngrok -> ce service (port 8000) -> API Prefect -> worker.

Lancement :
    export GITHUB_WEBHOOK_SECRET="le-meme-secret-que-dans-github"
    python webhook_receiver.py
"""

import hashlib
import hmac
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = 8000
SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
PREFECT_API_URL = os.environ.get("PREFECT_API_URL", "http://127.0.0.1:4200/api")
# deploiement lance a chaque push : "code" (verification) ou "all" (pipeline complet)
FLOW_NAME = os.environ.get("PREFECT_FLOW", "code")
DEPLOYMENT_NAME = os.environ.get("PREFECT_DEPLOYMENT", "ml-pipeline-code")
WATCHED_REF = "refs/heads/main"


def signature_is_valid(body, header):
    """Verifie que la requete vient bien de GitHub (HMAC SHA-256 avec le secret)."""
    if not SECRET or not header:
        return False
    expected = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)


def prefect_request(method, path, payload=None):
    """Appel simple a l'API REST de Prefect."""
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        PREFECT_API_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode())


def trigger_deployment():
    """Retrouve le deploiement par son nom puis cree une execution (flow run)."""
    deployment = prefect_request(
        "GET", "/deployments/name/{}/{}".format(FLOW_NAME, DEPLOYMENT_NAME)
    )
    run = prefect_request(
        "POST", "/deployments/{}/create_flow_run".format(deployment["id"]), {}
    )
    return run["id"]


class WebhookHandler(BaseHTTPRequestHandler):
    def _reply(self, status, message):
        body = message.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply(200, "webhook receiver OK")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)

        if not signature_is_valid(body, self.headers.get("X-Hub-Signature-256")):
            self._reply(401, "signature invalide")
            return

        event = self.headers.get("X-GitHub-Event", "")
        if event == "ping":
            self._reply(200, "pong")
            return
        if event != "push":
            self._reply(200, "evenement ignore : " + event)
            return

        try:
            payload = json.loads(body.decode())
        except ValueError:
            self._reply(400, "JSON invalide")
            return

        if payload.get("ref") != WATCHED_REF:
            self._reply(200, "branche ignoree : " + str(payload.get("ref")))
            return

        try:
            run_id = trigger_deployment()
        except Exception as error:
            self._reply(502, "echec Prefect : {}".format(error))
            return
        self._reply(200, "flow run cree : {}".format(run_id))


if __name__ == "__main__":
    if not SECRET:
        raise SystemExit("Definis GITHUB_WEBHOOK_SECRET avant de lancer le recepteur")
    print("Recepteur en ecoute sur le port {}".format(PORT))
    HTTPServer(("0.0.0.0", PORT), WebhookHandler).serve_forever()
