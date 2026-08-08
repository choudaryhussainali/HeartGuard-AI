"""
HeartGuard AI - Flask application factory
==========================================
Creates the app, wires up the four blueprints, and provides the shared
security helpers (login/role decorators and CSRF protection) that every
protected route uses.
"""

import os
import logging
import secrets
from functools import wraps

from flask import (Flask, session, redirect, url_for, flash,
                   render_template, request, abort, g)

from config import get_config

# ══════════════════════════════════════════════════════════════════
# ROLE MODEL
# ------------------------------------------------------------------
# The database stores the role as plain text. The original system used
# Doctor / Admin / SuperAdmin; a Patient role is added here for public
# self-registration. No schema change is required and every existing
# account keeps working exactly as before.
# ══════════════════════════════════════════════════════════════════
ROLE_PATIENT = "Patient"
ROLE_DOCTOR = "Doctor"
ROLE_ADMIN = "Admin"

# There is a SINGLE administrator tier. Admin holds every privilege in the
# system: user management, dataset, analytics, model training and the audit
# log. The old SuperAdmin role has been merged into Admin, and auth_db
# converts any leftover SuperAdmin account automatically on startup.
ADMIN_ROLES = (ROLE_ADMIN,)
CLINICAL_ROLES = (ROLE_DOCTOR, ROLE_ADMIN)

# Every role the system recognises, in order of increasing privilege
ALL_ROLES = [ROLE_PATIENT, ROLE_DOCTOR, ROLE_ADMIN]


def current_user():
    """Return the logged-in user dict from the session, or None."""
    return session.get("user")


def is_admin(user=None):
    user = user or current_user()
    return bool(user) and user.get("role") in ADMIN_ROLES


def is_doctor(user=None):
    user = user or current_user()
    return bool(user) and user.get("role") == ROLE_DOCTOR


# ══════════════════════════════════════════════════════════════════
# DECORATORS
# ══════════════════════════════════════════════════════════════════
def login_required(view):
    """Send anonymous visitors to the login page, remembering where they wanted to go."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user():
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def role_required(*allowed_roles):
    """
    Restrict a route to one or more roles.

    Used as @role_required("admin") or @role_required("doctor", "admin").
    A logged-in user with the wrong role gets a proper 403 page, never a crash.
    """
    # Translate the friendly names used at the call site into stored role values
    expanded = set()
    for name in allowed_roles:
        key = name.lower()
        if key == "admin":
            expanded.update(ADMIN_ROLES)
        elif key == "doctor":
            expanded.add(ROLE_DOCTOR)
        elif key == "patient":
            expanded.add(ROLE_PATIENT)
        else:
            expanded.add(name)

    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            user = current_user()
            if not user:
                flash("Please sign in to continue.", "warning")
                return redirect(url_for("auth.login", next=request.path))
            if user.get("role") not in expanded:
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return decorator


# ══════════════════════════════════════════════════════════════════
# CSRF PROTECTION
# ------------------------------------------------------------------
# A random token is stored in the session and echoed back in a hidden
# field on every form. A forged request from another site cannot read the
# session, so it cannot supply the right token. This is the same idea as
# Flask-WTF but needs no extra dependency.
# ══════════════════════════════════════════════════════════════════
def generate_csrf_token():
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)
    return session["_csrf_token"]


def _check_csrf():
    """Reject any POST that does not carry the session's CSRF token."""
    if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
        return
    expected = session.get("_csrf_token")
    supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
    if not expected or not supplied or not secrets.compare_digest(expected, supplied):
        abort(400, description="Security token missing or invalid. Please reload and try again.")


# ══════════════════════════════════════════════════════════════════
# APPLICATION FACTORY
# ══════════════════════════════════════════════════════════════════
def create_app(config_object=None):
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "templates"),
        static_folder=os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "static"),
    )
    app.config.from_object(config_object or get_config())

    # ── Logging: errors go to a file, never to the user ───────────
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    app.logger.setLevel(logging.INFO)

    # ── Database: create tables / seed accounts on first run ──────
    try:
        import auth_db
        auth_db.init_db()
    except Exception as e:
        app.logger.error(f"Database initialisation failed: {e}")

    # ── Warm the models once at startup, not per request ──────────
    try:
        import ml_engine
        ml_engine.init_engine(app.config["MODELS_DIR"])
        for warning in ml_engine.get_load_warnings():
            app.logger.warning(f"Model loading: {warning}")
    except Exception as e:
        app.logger.error(f"Model engine failed to start: {e}")

    # ── CSRF on every state-changing request ──────────────────────
    app.before_request(_check_csrf)

    # ── Make helpers available inside every template ──────────────
    @app.context_processor
    def inject_globals():
        return {
            "csrf_token": generate_csrf_token,
            "current_user": current_user(),
            "is_admin": is_admin(),
            "is_doctor": is_doctor(),
            "ROLE_PATIENT": ROLE_PATIENT,
            "ROLE_DOCTOR": ROLE_DOCTOR,
            "ADMIN_ROLES": ADMIN_ROLES,
        }

    # ── Blueprints ────────────────────────────────────────────────
    from routes.auth_routes import auth_bp
    from routes.patient_routes import patient_bp
    from routes.doctor_routes import doctor_bp
    from routes.admin_routes import admin_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(patient_bp)
    app.register_blueprint(doctor_bp)
    app.register_blueprint(admin_bp)

    # ── Root ──────────────────────────────────────────────────────
    @app.route("/")
    def index():
        if current_user():
            return redirect(url_for("patient.dashboard"))
        return redirect(url_for("auth.login"))

    # ── Error pages ───────────────────────────────────────────────
    @app.errorhandler(400)
    def bad_request(e):
        return render_template("errors/400.html",
                               message=getattr(e, "description", None)), 400

    @app.errorhandler(403)
    def forbidden(e):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        # Log the real problem, show the user something friendly
        app.logger.error(f"Internal error on {request.path}: {e}", exc_info=True)
        return render_template("errors/500.html"), 500

    return app
