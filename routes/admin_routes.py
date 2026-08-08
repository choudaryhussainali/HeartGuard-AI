"""
HeartGuard AI - Administrator routes
=====================================
User and doctor management, prediction oversight, dataset inspection,
analytics, model performance, model training and the audit log.

Every route here is protected by @role_required("admin"). There is a single
administrator tier holding every privilege in the system. Every
state-changing action is written to the activity log through
auth_db.log_activity().
"""

import os
import json
import time
import logging
import threading
from collections import Counter, defaultdict

from flask import (Blueprint, render_template, request, redirect, url_for,
                   flash, current_app, abort)

import auth_db
import ml_engine
from routes import (role_required, current_user, ROLE_PATIENT, ROLE_DOCTOR,
                    ROLE_ADMIN, ADMIN_ROLES, ALL_ROLES)

log = logging.getLogger(__name__)

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")

# ── Background training state ─────────────────────────────────────
# A single dict guarded by a lock. The training thread writes to it and
# the page reads from it, so the browser can poll progress.
_training_state = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "status": "idle",          # idle | running | success | failed
    "message": "",
    "duration": None,
}
_training_lock = threading.Lock()


def _can_manage(target, action="modify"):
    """
    Decide whether the signed-in administrator may act on this account.

    There is a single Admin tier now, so an Admin may manage anyone -
    including other Admins. Two safety rules remain:

      1. Nobody may act on their own account, so an admin cannot
         accidentally ban or delete themselves.
      2. The LAST usable Admin is protected. Without this, deleting,
         banning or demoting the final administrator would leave the
         system with nobody able to manage it and no way back in.

    Returns: (allowed, reason)
    """
    actor = current_user()

    if target["id"] == actor["id"]:
        return False, "You cannot perform this action on your own account."

    # Guard the last administrator standing
    if target["role"] == ROLE_ADMIN and not target.get("is_banned"):
        try:
            remaining = auth_db.count_active_admins()
        except Exception as e:
            log.error(f"Could not count admins: {e}", exc_info=True)
            return False, "The account could not be checked. Please try again."

        if remaining <= 1:
            return False, (f"This is the only active administrator, so it cannot "
                           f"be {action}. Promote another user to Admin first.")

    return True, ""


# ══════════════════════════════════════════════════════════════════
# USERS
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/users")
@role_required("admin")
def users():
    try:
        rows = auth_db.get_all_users()
        counts = auth_db.count_predictions_by_user()
    except Exception as e:
        log.error(f"User list failed: {e}", exc_info=True)
        flash("The user list could not be loaded.", "danger")
        rows, counts = [], {}

    role_filter = request.args.get("role", "all")
    search = (request.args.get("q") or "").strip().lower()

    view = []
    for u in rows:
        if role_filter != "all" and u["role"] != role_filter:
            continue
        if search and search not in u["username"].lower() \
                and search not in (u["fullname"] or "").lower():
            continue
        view.append({**u, "count": counts.get(u["id"], 0)})

    by_role = Counter(u["role"] for u in rows)

    return render_template(
        "admin/users.html",
        rows=view, all_roles=ALL_ROLES,
        role_filter=role_filter, search=search,
        total=len(rows), by_role=by_role,
        banned=sum(1 for u in rows if u["is_banned"]),
    )


@admin_bp.route("/users/<int:user_id>/role", methods=["POST"])
@role_required("admin")
def change_role(user_id):
    actor = current_user()
    new_role = request.form.get("role", "")

    if new_role not in ALL_ROLES:
        flash("That is not a valid role.", "warning")
        return redirect(url_for("admin.users"))

    target = auth_db.get_user_by_id(user_id)
    if not target:
        flash("That user no longer exists.", "warning")
        return redirect(url_for("admin.users"))

    # Demoting the last administrator would lock everyone out, so that
    # specific change is blocked. Promoting anyone TO Admin is always fine.
    if new_role != ROLE_ADMIN:
        allowed, reason = _can_manage(target, action="demoted")
        if not allowed:
            flash(reason, "danger")
            return redirect(url_for("admin.users"))
    elif target["id"] == actor["id"]:
        flash("You cannot change your own role.", "danger")
        return redirect(url_for("admin.users"))

    if target["role"] == new_role:
        flash(f"{target['username']} already has the {new_role} role.", "info")
        return redirect(url_for("admin.users"))

    try:
        auth_db.update_user_role(user_id, new_role, actor["username"])
        flash(f"{target['username']} is now a {new_role}.", "success")
    except Exception as e:
        log.error(f"Role change failed: {e}", exc_info=True)
        flash("The role could not be changed.", "danger")

    return redirect(url_for("admin.users"))


@admin_bp.route("/users/<int:user_id>/ban", methods=["POST"])
@role_required("admin")
def ban(user_id):
    actor = current_user()
    target = auth_db.get_user_by_id(user_id)
    if not target:
        flash("That user no longer exists.", "warning")
        return redirect(url_for("admin.users"))

    # Reinstating is always safe; only suspending needs the last-admin check
    if not target["is_banned"]:
        allowed, reason = _can_manage(target, action="suspended")
        if not allowed:
            flash(reason, "danger")
            return redirect(url_for("admin.users"))

    try:
        if target["is_banned"]:
            auth_db.unban_user(user_id, actor["username"])
            flash(f"{target['username']} has been reinstated.", "success")
        else:
            auth_db.ban_user(user_id, actor["username"])
            flash(f"{target['username']} has been suspended.", "success")
    except Exception as e:
        log.error(f"Ban toggle failed: {e}", exc_info=True)
        flash("That account could not be updated.", "danger")

    return redirect(url_for("admin.users"))


@admin_bp.route("/users/<int:user_id>/delete", methods=["POST"])
@role_required("admin")
def delete_user(user_id):
    actor = current_user()
    target = auth_db.get_user_by_id(user_id)
    if not target:
        flash("That user no longer exists.", "warning")
        return redirect(url_for("admin.users"))

    allowed, reason = _can_manage(target, action="deleted")
    if not allowed:
        flash(reason, "danger")
        return redirect(url_for("admin.users"))

    try:
        auth_db.delete_user(user_id, actor["username"])
        flash(f"Account '{target['username']}' has been permanently deleted.", "success")
    except Exception as e:
        log.error(f"User delete failed: {e}", exc_info=True)
        flash("That account could not be deleted.", "danger")

    return redirect(url_for("admin.users"))


# ══════════════════════════════════════════════════════════════════
# DOCTORS
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/doctors", methods=["GET", "POST"])
@role_required("admin")
def doctors():
    actor = current_user()

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        fullname = (request.form.get("fullname") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""

        # Reuse the same rules the public register page applies, so a doctor
        # created here cannot be weaker or duplicated than one who signs up.
        from routes.auth_routes import validate_registration
        errors = validate_registration(username, fullname, email,
                                       password, password,
                                       role=ROLE_DOCTOR)

        if errors:
            for message in errors:
                flash(message, "warning")
        else:
            try:
                new_id, error = auth_db.register_user(
                    username, password, ROLE_DOCTOR, fullname, email)
                if error == "taken":
                    flash("That username is already taken.", "warning")
                else:
                    auth_db.log_activity(actor["id"], actor["username"],
                                         "Create Doctor",
                                         f"Doctor account '{username}' created.")
                    flash(f"Doctor account '{username}' created.", "success")
                    return redirect(url_for("admin.doctors"))
            except Exception as e:
                log.error(f"Doctor creation failed: {e}", exc_info=True)
                flash("The account could not be created.", "danger")

    try:
        everyone = auth_db.get_all_users()
        counts = auth_db.count_predictions_by_user()
    except Exception as e:
        log.error(f"Doctor list failed: {e}", exc_info=True)
        everyone, counts = [], {}

    rows = [{**u, "count": counts.get(u["id"], 0)}
            for u in everyone if u["role"] == ROLE_DOCTOR]

    return render_template("admin/doctors.html", rows=rows,
                           active=sum(1 for r in rows if not r["is_banned"]),
                           suspended=sum(1 for r in rows if r["is_banned"]))


# ══════════════════════════════════════════════════════════════════
# PREDICTIONS
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/predictions")
@role_required("admin")
def predictions():
    try:
        records = auth_db.get_predictions()
    except Exception as e:
        log.error(f"Prediction list failed: {e}", exc_info=True)
        flash("Prediction records could not be loaded.", "danger")
        records = []

    verdict = request.args.get("verdict", "all")
    model_filter = request.args.get("model", "all")
    search = (request.args.get("q") or "").strip().lower()

    models_seen = sorted({r["model_used"] for r in records if r["model_used"]})

    view = []
    for r in records:
        if verdict == "high" and r["predicted_class"] != 1:
            continue
        if verdict == "low" and r["predicted_class"] != 0:
            continue
        if model_filter != "all" and r["model_used"] != model_filter:
            continue
        if search and search not in str(r.get("patient_name", "")).lower() \
                and search not in str(r.get("doctor_name", "")).lower():
            continue
        view.append({**r, "risk": ml_engine.get_risk_level(r["probability"])})

    return render_template(
        "admin/predictions.html",
        rows=view, models_seen=models_seen,
        verdict=verdict, model_filter=model_filter, search=search,
        total=len(records),
        high=sum(1 for r in records if r["predicted_class"] == 1),
        low=sum(1 for r in records if r["predicted_class"] == 0),
    )


@admin_bp.route("/predictions/delete/<int:pred_id>", methods=["POST"])
@role_required("admin")
def delete_prediction(pred_id):
    actor = current_user()
    try:
        auth_db.delete_prediction(pred_id, actor["username"])
        flash(f"Prediction #{pred_id} deleted.", "success")
    except Exception as e:
        log.error(f"Prediction delete failed: {e}", exc_info=True)
        flash("That record could not be deleted.", "danger")
    return redirect(url_for("admin.predictions"))


@admin_bp.route("/predictions/clear", methods=["POST"])
@role_required("admin")
def clear_predictions():
    actor = current_user()
    # Typed confirmation guards an irreversible action
    if (request.form.get("confirm") or "").strip().upper() != "DELETE ALL":
        flash("Type DELETE ALL to confirm. Nothing was removed.", "warning")
        return redirect(url_for("admin.predictions"))
    try:
        auth_db.clear_all_predictions(actor["username"])
        flash("Every prediction record has been removed.", "success")
    except Exception as e:
        log.error(f"Clear predictions failed: {e}", exc_info=True)
        flash("The records could not be cleared.", "danger")
    return redirect(url_for("admin.predictions"))


# ══════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/dataset")
@role_required("admin")
def dataset():
    path = current_app.config["DATA_PATH"]
    info = {"exists": os.path.exists(path), "name": os.path.basename(path)}

    if not info["exists"]:
        return render_template("admin/dataset.html", info=info,
                               columns=[], preview=[], stats=None)

    info["size_mb"] = round(os.path.getsize(path) / (1024 * 1024), 2)

    try:
        import pandas as pd
        frame = pd.read_csv(path)
    except Exception as e:
        log.error(f"Dataset could not be read: {e}", exc_info=True)
        flash("The dataset file could not be read as a CSV.", "danger")
        return render_template("admin/dataset.html", info=info,
                               columns=[], preview=[], stats=None)

    target = "cardio" if "cardio" in frame.columns else (
        "target" if "target" in frame.columns else None)

    stats = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "target": target,
        "positive": int(frame[target].sum()) if target else 0,
        "negative": int((frame[target] == 0).sum()) if target else 0,
        "balance": round(float(frame[target].mean()) * 100, 1) if target else 0,
        "missing": int(frame.isnull().sum().sum()),
    }

    columns = [{"name": c,
                "dtype": str(frame[c].dtype),
                "nulls": int(frame[c].isnull().sum()),
                "unique": int(frame[c].nunique())}
               for c in frame.columns]

    preview = frame.head(10).to_dict(orient="records")

    balance_chart = [
        {"label": "No disease", "value": stats["negative"], "colour": "#10b981"},
        {"label": "Disease", "value": stats["positive"], "colour": "#ef4444"},
    ] if target else []

    return render_template("admin/dataset.html", info=info, stats=stats,
                           columns=columns, preview=preview,
                           preview_cols=list(frame.columns),
                           balance_chart=balance_chart)


# ══════════════════════════════════════════════════════════════════
# ANALYTICS
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/analytics")
@role_required("admin")
def analytics():
    try:
        records = auth_db.get_predictions()
        everyone = auth_db.get_all_users()
    except Exception as e:
        log.error(f"Analytics failed: {e}", exc_info=True)
        flash("Analytics data could not be loaded.", "danger")
        records, everyone = [], []

    high = sum(1 for r in records if r["predicted_class"] == 1)

    # Assessments per day, split by verdict
    by_day = defaultdict(lambda: {"high": 0, "low": 0})
    for r in records:
        day = (r["timestamp"] or "")[:10]
        if not day:
            continue
        by_day[day]["high" if r["predicted_class"] == 1 else "low"] += 1
    timeline = [{"label": d, "high": v["high"], "low": v["low"]}
                for d, v in sorted(by_day.items())][-30:]

    role_counts = Counter(u["role"] for u in everyone)
    role_chart = [{"label": role, "value": role_counts.get(role, 0)}
                  for role in ALL_ROLES if role_counts.get(role, 0)]

    model_counts = Counter(r["model_used"] for r in records)
    model_chart = [{"label": n, "value": c} for n, c in model_counts.most_common()]

    bands = Counter(ml_engine.get_risk_level(r["probability"])["label"] for r in records)
    band_chart = [
        {"label": "Low", "value": bands.get("LOW RISK", 0), "colour": "#10b981"},
        {"label": "Moderate", "value": bands.get("MODERATE RISK", 0), "colour": "#f59e0b"},
        {"label": "High", "value": bands.get("HIGH RISK", 0), "colour": "#ef4444"},
    ]

    return render_template(
        "admin/analytics.html",
        total=len(records), high=high, low=len(records) - high,
        users=len(everyone),
        doctors=role_counts.get(ROLE_DOCTOR, 0),
        patients=role_counts.get(ROLE_PATIENT, 0),
        timeline=timeline, role_chart=role_chart,
        model_chart=model_chart, band_chart=band_chart,
        split={"high": high, "low": len(records) - high},
        has_data=bool(records),
    )


# ══════════════════════════════════════════════════════════════════
# MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/model-performance")
@role_required("admin")
def model_performance():
    results = ml_engine.load_results()
    if not results:
        return render_template("admin/model_performance.html",
                               rows=[], best=None, chart=None,
                               importances=[], importance_model=None,
                               shap_image=None)

    best = ml_engine.best_model_name()

    rows = []
    for name, data in results.items():
        cv = data.get("kfold_cv") or {}
        matrix = data.get("conf_matrix", [[0, 0], [0, 0]])
        tn, fp = matrix[0][0], matrix[0][1]
        fn, tp = matrix[1][0], matrix[1][1]
        rows.append({
            "name": name,
            "short": ml_engine.MODEL_SHORT.get(name, name[:3]),
            "accuracy": data.get("accuracy", 0),
            "precision": data.get("precision", 0),
            "recall": data.get("recall", 0),
            "f1": data.get("f1", 0),
            "auc": data.get("auc", 0),
            "train_time": data.get("training_time_s", 0),
            "pred_time": data.get("pred_time_ms", 0),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity": tp / (tp + fn) if (tp + fn) else 0,
            "specificity": tn / (tn + fp) if (tn + fp) else 0,
            "cv_auc": (cv.get("mean") or {}).get("auc"),
            "cv_std": (cv.get("std") or {}).get("auc"),
            "cv_accuracy": (cv.get("mean") or {}).get("accuracy"),
            "is_best": name == best,
        })
    rows.sort(key=lambda r: r["auc"], reverse=True)

    # Feature importances are read from an already-trained model, which is
    # instant. SHAP is NOT computed per request - a summary image is written
    # once during training instead (see below).
    importances, importance_model = ml_engine.get_feature_importances("Random Forest")

    shap_name = "shap_summary.png"
    shap_path = os.path.join(current_app.config["STATIC_IMG_DIR"], shap_name)
    shap_image = shap_name if os.path.exists(shap_path) else None

    return render_template(
        "admin/model_performance.html",
        rows=rows, best=best,
        chart={"models": rows},
        importances=importances[:12],
        importance_model=importance_model,
        shap_image=shap_image,
        test_size=sum(sum(m) for m in
                      results[list(results)[0]].get("conf_matrix", [[0, 0], [0, 0]])),
    )


# ══════════════════════════════════════════════════════════════════
# AUDIT LOG
# ══════════════════════════════════════════════════════════════════
@admin_bp.route("/audits")
@role_required("admin")
def audits():
    try:
        entries = auth_db.get_system_logs(1000)
    except Exception as e:
        log.error(f"Audit log failed: {e}", exc_info=True)
        flash("The activity log could not be loaded.", "danger")
        entries = []

    action_filter = request.args.get("action", "all")
    search = (request.args.get("q") or "").strip().lower()

    actions = sorted({e["action"] for e in entries if e["action"]})

    filtered = []
    for e in entries:
        if action_filter != "all" and e["action"] != action_filter:
            continue
        if search and search not in str(e.get("username", "")).lower() \
                and search not in str(e.get("details", "")).lower():
            continue
        filtered.append(e)

    # -- pagination --
    per_page = current_app.config.get("AUDIT_PAGE_SIZE", 25)
    try:
        page = max(1, int(request.args.get("page", 1)))
    except (TypeError, ValueError):
        page = 1

    total_pages = max(1, (len(filtered) + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    rows = filtered[start:start + per_page]

    return render_template(
        "admin/audits.html",
        rows=rows, actions=actions,
        action_filter=action_filter, search=search,
        page=page, total_pages=total_pages, total=len(filtered),
        per_page=per_page,
    )


@admin_bp.route("/audits/clear", methods=["POST"])
@role_required("admin")
def clear_audits():
    # Every administrator can do this now that there is a single admin tier.
    actor = current_user()
    try:
        auth_db.clear_system_logs(actor["username"])
        flash("The activity log has been purged.", "success")
    except Exception as e:
        log.error(f"Audit purge failed: {e}", exc_info=True)
        flash("The log could not be cleared.", "danger")
    return redirect(url_for("admin.audits"))


# ══════════════════════════════════════════════════════════════════
# MODEL TRAINING  (background thread)
# ══════════════════════════════════════════════════════════════════
def _run_training(app, user_id, username):
    """
    Executed on a worker thread so the browser is never left hanging.
    Progress is published through _training_state, which the page polls.
    """
    started = time.time()
    try:
        import train_models
        results, duration = train_models.train_all()

        with _training_lock:
            _training_state.update({
                "running": False, "status": "success",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "duration": duration,
                "message": f"Training finished in {duration}s. "
                           f"{len(results)} models updated.",
            })

        # Reload the freshly written pickles so predictions use them at once
        with app.app_context():
            ml_engine.init_engine(app.config["MODELS_DIR"])

        auth_db.log_training_run(user_id, "success", duration, json.dumps(results))
        auth_db.log_activity(user_id, username, "Model Training",
                             f"Training completed in {duration}s.")

    except Exception as e:
        duration = round(time.time() - started, 1)
        log.error(f"Training failed: {e}", exc_info=True)

        # Turn the raw Python error into something a person can act on
        text = str(e)
        if "MemoryError" in text or isinstance(e, MemoryError):
            friendly = "The machine ran out of memory. Try a smaller dataset."
        elif isinstance(e, KeyError):
            friendly = ("The dataset is missing a column the pipeline needs. It must "
                        "contain the standard measurements plus 'cardio' or 'target'.")
        elif isinstance(e, FileNotFoundError):
            friendly = "The dataset file could not be found. Please check heart.csv exists."
        elif isinstance(e, ValueError):
            friendly = ("The dataset contains values the pipeline could not process - "
                        "check for text in numeric columns or an empty target column.")
        else:
            friendly = f"Training stopped unexpectedly ({type(e).__name__})."

        with _training_lock:
            _training_state.update({
                "running": False, "status": "failed",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "duration": duration, "message": friendly,
            })

        try:
            auth_db.log_training_run(user_id, "failed", duration, "{}")
            auth_db.log_activity(user_id, username, "Model Training",
                                 f"Training failed: {friendly}")
        except Exception:
            pass


@admin_bp.route("/training")
@role_required("admin")
def training():
    try:
        runs = auth_db.get_training_runs()
    except Exception as e:
        log.error(f"Training history failed: {e}", exc_info=True)
        runs = []

    with _training_lock:
        state = dict(_training_state)

    dataset_path = current_app.config["DATA_PATH"]
    dataset_ok = os.path.exists(dataset_path)

    return render_template(
        "admin/training.html",
        runs=runs, state=state,
        dataset_ok=dataset_ok,
        dataset_name=os.path.basename(dataset_path),
        models_loaded=len(ml_engine.available_models()),
        warnings=ml_engine.get_load_warnings(),
    )


@admin_bp.route("/training/run", methods=["POST"])
@role_required("admin")
def run_training():
    actor = current_user()

    with _training_lock:
        if _training_state["running"]:
            flash("Training is already running. Please wait for it to finish.", "warning")
            return redirect(url_for("admin.training"))

    # Check the dataset before starting, so an obvious problem is reported
    # immediately rather than several minutes later on a worker thread.
    dataset_path = current_app.config["DATA_PATH"]
    if not os.path.exists(dataset_path):
        flash(f"Training cannot start: {os.path.basename(dataset_path)} was not found.",
              "danger")
        return redirect(url_for("admin.training"))

    try:
        import pandas as pd
        head = pd.read_csv(dataset_path, nrows=5, sep=None, engine="python")
        if "cardio" not in head.columns and "target" not in head.columns:
            flash("Training cannot start: the dataset has no 'cardio' or 'target' column.",
                  "danger")
            return redirect(url_for("admin.training"))
    except Exception:
        flash("Training cannot start: the dataset could not be read as a CSV.", "danger")
        return redirect(url_for("admin.training"))

    with _training_lock:
        _training_state.update({
            "running": True, "status": "running",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None, "duration": None,
            "message": "Training is running in the background…",
        })

    worker = threading.Thread(
        target=_run_training,
        args=(current_app._get_current_object(), actor["id"], actor["username"]),
        daemon=True,
    )
    worker.start()

    flash("Training started. This page refreshes on its own until it finishes.", "info")
    return redirect(url_for("admin.training"))


@admin_bp.route("/training/status")
@role_required("admin")
def training_status():
    """Small JSON endpoint the training page polls."""
    with _training_lock:
        return dict(_training_state)
