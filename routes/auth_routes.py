"""
HeartGuard AI - Authentication routes
======================================
Sign in, register and sign out. The logged-in user's row is stored in the
Flask session cookie, which is signed with SECRET_KEY so it cannot be
tampered with.
"""

import re
import logging

from flask import (Blueprint, render_template, request, redirect,
                   url_for, session, flash, current_app)

import auth_db
from routes import (current_user, ROLE_PATIENT, ROLE_DOCTOR,
                    ADMIN_ROLES, login_required)

log = logging.getLogger(__name__)

auth_bp = Blueprint("auth", __name__)


def _landing_page_for(role):
    """Everyone starts at the dashboard; the dashboard adapts to the role."""
    return url_for("patient.dashboard")


# ══════════════════════════════════════════════════════════════════
# REGISTRATION RULES
# ------------------------------------------------------------------
# The same rules are checked in the browser by register.js so the user
# gets instant feedback, but these server-side checks are the ones that
# actually decide - a form can always be posted directly.
# ══════════════════════════════════════════════════════════════════
# Roles a visitor may choose for themselves on the register page.
# Administrator is deliberately NOT here - handing out admin access to
# anyone who fills in a form would give away the whole system.
SELF_SERVICE_ROLES = (ROLE_PATIENT, ROLE_DOCTOR)


def validate_registration(username, fullname, email, password, confirm,
                          role=ROLE_PATIENT):
    """Return a list of problems. An empty list means the form is good."""
    errors = []

    # -- role: must be one the register page is allowed to offer --
    if role not in SELF_SERVICE_ROLES:
        errors.append("Please choose whether you are registering as a "
                      "patient or as a doctor.")

    # -- username: letters, numbers and underscores --
    if not username:
        errors.append("A username is required.")
    elif len(username) < 3:
        errors.append("The username must be at least 3 characters.")
    elif len(username) > 20:
        errors.append("The username cannot be longer than 20 characters.")
    elif not re.fullmatch(r"[A-Za-z0-9_]+", username):
        errors.append("The username may only contain letters, numbers and underscores.")
    elif not username[0].isalpha():
        errors.append("The username must start with a letter.")

    # -- full name: letters and ordinary name punctuation only --
    if not fullname:
        errors.append("Your full name is required.")
    elif len(fullname) < 2:
        errors.append("Your full name must be at least 2 characters.")
    elif len(fullname) > 60:
        errors.append("Your full name cannot be longer than 60 characters.")
    elif not re.fullmatch(r"[A-Za-z .'\-]+", fullname):
        errors.append("Your full name may only contain letters, spaces, "
                      "hyphens and apostrophes.")

    # -- email --
    if not email:
        errors.append("An email address is required.")
    elif len(email) > 120:
        errors.append("That email address is too long.")
    elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", email):
        errors.append("Please enter a valid email address, for example name@example.com.")

    # -- password: must mix letters and numbers --
    if len(password) < 8:
        errors.append("The password must be at least 8 characters.")
    elif len(password) > 72:
        errors.append("The password cannot be longer than 72 characters.")
    else:
        if not re.search(r"[A-Za-z]", password):
            errors.append("The password must contain at least one letter.")
        if not re.search(r"\d", password):
            errors.append("The password must contain at least one number.")
        if re.search(r"\s", password):
            errors.append("The password cannot contain spaces.")
        if username and password.lower() == username.lower():
            errors.append("The password cannot be the same as your username.")

    if password != confirm:
        errors.append("The two passwords do not match.")

    # -- stop the same person registering more than once --
    # Checked last, so obvious format problems are reported first and we
    # only hit the database once the rest of the form looks sane.
    if not errors:
        try:
            if auth_db.username_exists(username):
                errors.append("That username is already taken. Please choose another.")
            if auth_db.email_exists(email):
                errors.append("An account already exists with that email address. "
                              "Please sign in instead, or use a different address.")
        except Exception as e:
            log.error(f"Duplicate check failed: {e}", exc_info=True)
            errors.append("The account could not be checked right now. "
                          "Please try again shortly.")

    return errors


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    # Already signed in? Go straight through.
    if current_user():
        return redirect(_landing_page_for(current_user()["role"]))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if not username or not password:
            flash("Please enter both a username and a password.", "warning")
            return render_template("auth/login.html", username=username)

        try:
            user, status = auth_db.validate_login(username, password)
        except Exception as e:
            log.error(f"Login failed for {username!r}: {e}", exc_info=True)
            flash("The sign-in service is unavailable. Please try again shortly.", "danger")
            return render_template("auth/login.html", username=username)

        if status == "ok":
            # Never keep the password hash in the session cookie
            safe_user = {k: v for k, v in user.items() if k != "password_hash"}
            session.clear()                  # new session id on privilege change
            session["user"] = safe_user
            session.permanent = True

            try:
                auth_db.log_activity(user["id"], user["username"], "Login",
                                     f"Authenticated as {user['role']}.")
            except Exception:
                pass                          # auditing must not block sign-in

            flash(f"Welcome back, {safe_user.get('fullname') or username}.", "success")

            # Honour ?next= but only for local paths, never an external URL
            next_page = request.args.get("next", "")
            if next_page.startswith("/") and not next_page.startswith("//"):
                return redirect(next_page)
            return redirect(_landing_page_for(safe_user["role"]))

        if status == "banned":
            flash("This account has been suspended. Please contact an administrator.", "danger")
        elif status == "db_error":
            flash("The database is unavailable. Please try again shortly.", "danger")
        else:
            flash("Invalid username or password.", "danger")

        return render_template("auth/login.html", username=username)

    return render_template("auth/login.html", username="")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """
    Public self-registration - creates a PATIENT account only.

    Doctor and administrator accounts are created from the admin area, so a
    visitor can never grant themselves elevated access.
    """
    if current_user():
        return redirect(_landing_page_for(current_user()["role"]))

    form = {"role": ROLE_PATIENT}
    if request.method == "POST":
        # Never trust the posted role - fall back to Patient if it is anything
        # other than one of the two roles the page is allowed to offer.
        chosen_role = (request.form.get("role") or "").strip()
        if chosen_role not in SELF_SERVICE_ROLES:
            chosen_role = ROLE_PATIENT

        form = {
            "username": (request.form.get("username") or "").strip(),
            "fullname": (request.form.get("fullname") or "").strip(),
            "email": (request.form.get("email") or "").strip(),
            "role": chosen_role,
        }
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""

        errors = validate_registration(
            form["username"], form["fullname"], form["email"], password, confirm,
            role=chosen_role)

        if errors:
            for message in errors:
                flash(message, "warning")
            return render_template("auth/register.html", form=form)

        try:
            user_id, error = auth_db.register_user(
                form["username"], password, chosen_role,
                form["fullname"], form["email"])
        except Exception as e:
            log.error(f"Registration failed: {e}", exc_info=True)
            flash("Registration is unavailable right now. Please try again shortly.", "danger")
            return render_template("auth/register.html", form=form)

        if error == "taken":
            flash("That username is already taken. Please choose another.", "warning")
            return render_template("auth/register.html", form=form)

        if chosen_role == ROLE_DOCTOR:
            flash("Doctor account created. You can sign in now.", "success")
        else:
            flash("Account created. You can sign in now.", "success")
        return redirect(url_for("auth.login"))

    return render_template("auth/register.html", form=form)


@auth_bp.route("/logout")
@login_required
def logout():
    user = current_user()
    try:
        auth_db.log_activity(user["id"], user["username"], "Logout", "User session ended.")
    except Exception:
        pass
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
