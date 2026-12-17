"""Editor local independente de câmera, pesos e servidor de inferência."""
from pathlib import Path

from flask import Flask, redirect

from training_admin import TrainingAdmin
from coleta import instalar_editor


def criar_editor(root=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024
    instalar_editor(app, TrainingAdmin(root or Path(__file__).resolve().parent, None))

    @app.get("/")
    def inicio():
        return redirect("/static/anotar.html")

    return app


if __name__ == "__main__":
    import webbrowser
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 5055, criar_editor(), threaded=True)
    url = "http://127.0.0.1:5055"
    print("Editor disponível em", url, flush=True)
    webbrowser.open(url)
    server.serve_forever()
