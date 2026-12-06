"""RentInspect AI - application factory and entry point."""
import os
import secrets

from flask import Flask, abort, g, redirect, request, session, url_for, flash

import db
from config import Config


def create_app(config_overrides=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if config_overrides:
        app.config.update(config_overrides)
    for folder in (app.config["UPLOAD_FOLDER"], app.config["REPORT_FOLDER"], os.path.dirname(app.config["DATABASE"])):
        os.makedirs(folder, exist_ok=True)
    db.init_app(app)

    from routes.auth import bp as auth_bp
    from routes.main import bp as main_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)

    @app.before_request
    def load_user_and_csrf():
        uid = session.get("user_id")
        g.user = db.query("SELECT * FROM users WHERE id=?", (uid,), one=True) if uid else None
        if request.method == "POST":
            token = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
            if not token or token != session.get("csrf_token"):
                abort(400, "Invalid or missing CSRF token. Reload the page and try again.")

    @app.context_processor
    def inject_globals():
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_hex(16)
        return {"csrf_token": session["csrf_token"], "current_user": g.get("user")}

    @app.errorhandler(413)
    def too_large(_e):
        flash("File too large (max 10 MB).", "danger")
        return redirect(request.referrer or url_for("main.dashboard"))

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    def http_error(e):
        from flask import render_template
        return render_template("error.html", error=e), e.code

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
