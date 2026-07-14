from flask import Blueprint, render_template
from flask_login import login_required


rehabilitation_bp = Blueprint(
    "rehabilitation",
    __name__,
    url_prefix="/rehabilitation"
)


@rehabilitation_bp.route("/")
@login_required
def index():
    rehab_stats = {
        "active_plans": 0,
        "today_sessions": 0,
        "progress_logs": 0,
        "completed_plans": 0,
    }

    sample_plans = []

    return render_template(
        "rehabilitation.html",
        rehab_stats=rehab_stats,
        sample_plans=sample_plans,
    )