import os
from pathlib import Path

from flask import Flask, jsonify, send_from_directory
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from framecue.api import api
from framecue.errors import FrameCueError
from framecue.raster import MAX_BYTES
from framecue.service import Inspection
from framecue.storage import Workspace

ROOT = Path(__file__).resolve().parent


def create_app(data=None):
    app = Flask(__name__, static_folder=str(ROOT / "static"))
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 128 * 1024
    app.config["MAX_FORM_MEMORY_SIZE"] = 128 * 1024
    workspace = Workspace(data or os.environ.get("FRAMECUE_DATA", str(ROOT / "data")))
    workspace.seed_samples(ROOT / "samples")
    app.extensions["framecue"] = workspace, Inspection(workspace)
    app.register_blueprint(api)

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.errorhandler(FrameCueError)
    def app_error(error):
        return jsonify(error=str(error)), error.status

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(error):
        return jsonify(error="The original or request exceeds the workspace capacity."), 413

    @app.errorhandler(BadRequest)
    @app.errorhandler(UnsupportedMediaType)
    def bad_request(error):
        return jsonify(error="The request could not be read. Check the uploaded file or input values."), error.code

    return app


if __name__ == "__main__":
    host = os.environ.get("FRAMECUE_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    create_app().run(host=host, port=port, threaded=True)
