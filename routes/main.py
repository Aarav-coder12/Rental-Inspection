import os
import uuid

import cv2
from flask import (Blueprint, abort, current_app, flash, g, jsonify, redirect, render_template,
                   request, send_file, url_for)
from werkzeug.utils import secure_filename

import db
from cv.compare import compare_images
from cv.detector import analyze, draw_boxes
from nlp import chatbot, report as nlp_report, text_analysis
from reports.pdf import build_report
from routes.auth import login_required, role_required

bp = Blueprint("main", __name__)


# ---------- helpers ----------
def user_properties():
    col = "landlord_id" if g.user["role"] == "landlord" else "tenant_id"
    return db.query(
        f"SELECT p.*, t.name AS tenant_name, l.name AS landlord_name FROM properties p "
        f"LEFT JOIN users t ON t.id=p.tenant_id JOIN users l ON l.id=p.landlord_id "
        f"WHERE p.{col}=? ORDER BY p.created_at DESC", (g.user["id"],))


def get_property_or_403(pid):
    p = db.query("SELECT * FROM properties WHERE id=?", (pid,), one=True)
    if not p:
        abort(404)
    if g.user["id"] not in (p["landlord_id"], p["tenant_id"]):
        abort(403)
    return p


def get_inspection_or_403(iid):
    i = db.query("SELECT * FROM inspections WHERE id=?", (iid,), one=True)
    if not i:
        abort(404)
    get_property_or_403(i["property_id"])
    return i


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in current_app.config["ALLOWED_EXTENSIONS"]


def annotated_name(image_path):
    return "annotated_" + os.path.splitext(image_path)[0] + ".jpg"


# ---------- dashboard ----------
@bp.route("/dashboard")
@login_required
def dashboard():
    props = user_properties()
    ids = [p["id"] for p in props]
    ph = ",".join("?" * len(ids)) or "NULL"
    n_insp = db.query(f"SELECT COUNT(*) c FROM inspections WHERE property_id IN ({ph})", ids, one=True)["c"]
    n_issues = db.query(
        f"SELECT COUNT(*) c FROM observations o JOIN inspections i ON i.id=o.inspection_id "
        f"WHERE i.property_id IN ({ph}) AND o.status!='rejected'", ids, one=True)["c"]
    room_stats = db.query(
        f"SELECT i.room, COUNT(DISTINCT i.id) inspections, "
        f"SUM(CASE WHEN o.id IS NOT NULL AND o.status!='rejected' THEN 1 ELSE 0 END) issues "
        f"FROM inspections i LEFT JOIN observations o ON o.inspection_id=i.id "
        f"WHERE i.property_id IN ({ph}) GROUP BY i.room", ids)
    recent = db.query(
        f"SELECT i.*, p.name pname FROM inspections i JOIN properties p ON p.id=i.property_id "
        f"WHERE i.property_id IN ({ph}) ORDER BY i.created_at DESC, i.id DESC LIMIT 6", ids)
    comps = db.query(
        f"SELECT c.*, p.name pname, i.room FROM comparisons c JOIN properties p ON p.id=c.property_id "
        f"JOIN inspections i ON i.id=c.after_id WHERE c.property_id IN ({ph}) ORDER BY c.created_at DESC LIMIT 5", ids)
    reports = db.query(
        f"SELECT r.*, i.room FROM reports r JOIN inspections i ON i.id=r.inspection_id "
        f"WHERE i.property_id IN ({ph}) ORDER BY r.created_at DESC LIMIT 5", ids)
    return render_template("dashboard.html", props=props, n_insp=n_insp, n_issues=n_issues,
                           room_stats=[dict(r) for r in room_stats], recent=recent, comps=comps, reports=reports)


# ---------- properties ----------
@bp.route("/properties", methods=["GET", "POST"])
@login_required
def properties():
    if request.method == "POST":
        if g.user["role"] != "landlord":
            abort(403)
        name = request.form.get("name", "").strip()
        address = request.form.get("address", "").strip()
        tenant_email = request.form.get("tenant_email", "").strip().lower()
        errors = []
        if len(name) < 2:
            errors.append("Property name is required.")
        if len(address) < 5:
            errors.append("Enter a full address.")
        tenant_id = None
        if tenant_email:
            t = db.query("SELECT id FROM users WHERE email=? AND role='tenant'", (tenant_email,), one=True)
            if not t:
                errors.append("No registered tenant with that email.")
            else:
                tenant_id = t["id"]
        if errors:
            for e in errors:
                flash(e, "danger")
        else:
            db.execute("INSERT INTO properties(landlord_id,tenant_id,name,address) VALUES(?,?,?,?)",
                       (g.user["id"], tenant_id, name, address))
            flash("Property added.", "success")
        return redirect(url_for("main.properties"))
    return render_template("properties.html", props=user_properties())


@bp.route("/properties/<int:pid>/assign", methods=["POST"])
@role_required("landlord")
def assign_tenant(pid):
    p = get_property_or_403(pid)
    if p["landlord_id"] != g.user["id"]:
        abort(403)
    t = db.query("SELECT id FROM users WHERE email=? AND role='tenant'",
                 (request.form.get("tenant_email", "").strip().lower(),), one=True)
    if not t:
        flash("No registered tenant with that email.", "danger")
    else:
        db.execute("UPDATE properties SET tenant_id=? WHERE id=?", (t["id"], pid))
        flash("Tenant assigned.", "success")
    return redirect(url_for("main.properties"))


# ---------- upload & analysis ----------
@bp.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    props = user_properties()
    if request.method == "POST":
        pid = request.form.get("property_id", type=int)
        room = request.form.get("room", "")
        notes = request.form.get("notes", "").strip()[:1000]
        file = request.files.get("image")
        prop = get_property_or_403(pid) if pid else None
        if not prop or room not in current_app.config["ROOM_TYPES"] or not file or not file.filename:
            flash("Select a property, a room and an image.", "danger")
            return render_template("upload.html", props=props, rooms=current_app.config["ROOM_TYPES"]), 400
        if not allowed(file.filename):
            flash("Only JPG, JPEG and PNG images are allowed.", "danger")
            return render_template("upload.html", props=props, rooms=current_app.config["ROOM_TYPES"]), 400
        ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
        fname = f"{uuid.uuid4().hex}.{ext}"
        path = os.path.join(current_app.config["UPLOAD_FOLDER"], fname)
        file.save(path)
        try:
            img, detections, notes_cv = analyze(path, current_app.config)
        except ValueError as exc:
            os.remove(path)
            flash(str(exc), "danger")
            return render_template("upload.html", props=props, rooms=current_app.config["ROOM_TYPES"]), 400
        cv2.imwrite(os.path.join(current_app.config["UPLOAD_FOLDER"], annotated_name(fname)), draw_boxes(img, detections))
        ih, iw = img.shape[:2]
        iid = db.execute("INSERT INTO inspections(property_id,created_by,room,image_path,notes) VALUES(?,?,?,?,?)",
                         (pid, g.user["id"], room, fname, notes))
        texts = []
        for d in detections:
            loc = nlp_report.region_phrase(d.x, d.y, d.w, d.h, iw, ih)
            desc = nlp_report.describe_detection(d.category, d.confidence, d.source, room, loc)
            texts.append(desc)
            db.execute("INSERT INTO observations(inspection_id,category,confidence,x,y,w,h,source,description) "
                       "VALUES(?,?,?,?,?,?,?,?,?)", (iid, d.category, d.confidence, d.x, d.y, d.w, d.h, d.source, desc))
        _refresh_summary(iid)
        flash("Analysis complete. " + " ".join(notes_cv), "success")
        return redirect(url_for("main.inspection", iid=iid))
    return render_template("upload.html", props=props, rooms=current_app.config["ROOM_TYPES"])


def _refresh_summary(iid):
    insp = db.query("SELECT * FROM inspections WHERE id=?", (iid,), one=True)
    obs = db.query("SELECT * FROM observations WHERE inspection_id=?", (iid,))
    summary = nlp_report.inspection_summary(insp["room"], obs, insp["notes"])
    corpus = " ".join(o["description"] for o in obs if o["status"] != "rejected") + " " + (insp["notes"] or "")
    db.execute("UPDATE inspections SET summary=?, category_summary=?, keywords=? WHERE id=?",
               (summary, ", ".join(text_analysis.categorize_all(corpus)), ", ".join(text_analysis.keywords(corpus)), iid))


@bp.route("/inspections/<int:iid>")
@login_required
def inspection(iid):
    insp = get_inspection_or_403(iid)
    prop = db.query("SELECT * FROM properties WHERE id=?", (insp["property_id"],), one=True)
    obs = db.query("SELECT * FROM observations WHERE inspection_id=? ORDER BY id", (iid,))
    from cv.detector import build_detectors
    _d, cv_notes = build_detectors(current_app.config)
    short = text_analysis.summarize(insp["summary"], use_transformers=current_app.config["USE_TRANSFORMERS"])
    return render_template("inspection.html", insp=insp, prop=prop, obs=obs, cv_notes=cv_notes,
                           annotated=annotated_name(insp["image_path"]), short=short, label_of=nlp_report.label_of)


@bp.route("/observations/<int:oid>/review", methods=["POST"])
@login_required
def review(oid):
    o = db.query("SELECT * FROM observations WHERE id=?", (oid,), one=True)
    if not o:
        abort(404)
    get_inspection_or_403(o["inspection_id"])
    status = request.form.get("status")
    if status not in ("confirmed", "rejected", "pending"):
        abort(400)
    db.execute("UPDATE observations SET status=? WHERE id=?", (status, oid))
    _refresh_summary(o["inspection_id"])
    flash(f"Observation marked {status}.", "success")
    return redirect(url_for("main.inspection", iid=o["inspection_id"]))


@bp.route("/uploads/<path:filename>")
@login_required
def uploaded(filename):
    base = filename.replace("annotated_", "", 1).rsplit(".", 1)[0]
    row = db.query("SELECT property_id FROM inspections WHERE image_path LIKE ?", (base + ".%",), one=True)
    if row:
        get_property_or_403(row["property_id"])
    else:
        row = db.query("SELECT property_id FROM comparisons WHERE diff_image_path=?", (filename,), one=True)
        if not row:
            abort(404)
        get_property_or_403(row["property_id"])
    return send_file(os.path.join(current_app.config["UPLOAD_FOLDER"], os.path.basename(filename)))


# ---------- comparison ----------
@bp.route("/compare", methods=["GET", "POST"])
@login_required
def compare():
    props = user_properties()
    ids = [p["id"] for p in props]
    ph = ",".join("?" * len(ids)) or "NULL"
    insps = db.query(f"SELECT i.*, p.name pname FROM inspections i JOIN properties p ON p.id=i.property_id "
                     f"WHERE i.property_id IN ({ph}) ORDER BY i.room, i.created_at", ids)
    if request.method == "POST":
        b_id, a_id = request.form.get("before_id", type=int), request.form.get("after_id", type=int)
        if not b_id or not a_id or b_id == a_id:
            flash("Select two different inspections.", "danger")
            return redirect(url_for("main.compare"))
        b, a = get_inspection_or_403(b_id), get_inspection_or_403(a_id)
        if b["room"] != a["room"] or b["property_id"] != a["property_id"]:
            flash("Both inspections must be of the same room in the same property.", "danger")
            return redirect(url_for("main.compare"))
        if b["created_at"] > a["created_at"] or (b["created_at"] == a["created_at"] and b["id"] > a["id"]):
            b, a = a, b
        up = current_app.config["UPLOAD_FOLDER"]
        diff_name = f"diff_{uuid.uuid4().hex}.jpg"
        try:
            res = compare_images(os.path.join(up, b["image_path"]), os.path.join(up, a["image_path"]),
                                 os.path.join(up, diff_name))
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("main.compare"))
        bo = db.query("SELECT * FROM observations WHERE inspection_id=?", (b["id"],))
        ao = db.query("SELECT * FROM observations WHERE inspection_id=?", (a["id"],))
        summary = nlp_report.comparison_summary(a["room"], b["created_at"], a["created_at"], bo, ao,
                                                res["change_percent"], res["aligned"])
        cid = db.execute("INSERT INTO comparisons(property_id,before_id,after_id,diff_image_path,change_percent,summary) "
                         "VALUES(?,?,?,?,?,?)", (a["property_id"], b["id"], a["id"], diff_name, res["change_percent"], summary))
        return redirect(url_for("main.comparison", cid=cid))
    history = db.query(f"SELECT c.*, i.room, p.name pname FROM comparisons c JOIN inspections i ON i.id=c.after_id "
                       f"JOIN properties p ON p.id=c.property_id WHERE c.property_id IN ({ph}) ORDER BY c.created_at DESC", ids)
    return render_template("compare.html", insps=insps, history=history)


@bp.route("/comparisons/<int:cid>")
@login_required
def comparison(cid):
    c = db.query("SELECT * FROM comparisons WHERE id=?", (cid,), one=True)
    if not c:
        abort(404)
    get_property_or_403(c["property_id"])
    b = db.query("SELECT * FROM inspections WHERE id=?", (c["before_id"],), one=True)
    a = db.query("SELECT * FROM inspections WHERE id=?", (c["after_id"],), one=True)
    bo = db.query("SELECT * FROM observations WHERE inspection_id=? AND status!='rejected'", (b["id"],))
    ao = db.query("SELECT * FROM observations WHERE inspection_id=? AND status!='rejected'", (a["id"],))
    return render_template("comparison.html", c=c, b=b, a=a, bo=bo, ao=ao, label_of=nlp_report.label_of)


# ---------- reports ----------
@bp.route("/inspections/<int:iid>/report", methods=["POST"])
@login_required
def make_report(iid):
    insp = get_inspection_or_403(iid)
    prop = db.query("SELECT * FROM properties WHERE id=?", (insp["property_id"],), one=True)
    obs = db.query("SELECT * FROM observations WHERE inspection_id=? ORDER BY id", (iid,))
    up = current_app.config["UPLOAD_FOLDER"]
    comp = db.query("SELECT * FROM comparisons WHERE after_id=? ORDER BY id DESC LIMIT 1", (iid,), one=True)
    code = "RI-" + uuid.uuid4().hex[:8].upper()
    path = os.path.join(current_app.config["REPORT_FOLDER"], f"{code}.pdf")
    try:
        build_report(path, code, prop, insp, obs, os.path.join(up, annotated_name(insp["image_path"])),
                     comp, os.path.join(up, comp["diff_image_path"]) if comp else None)
    except Exception as exc:  # report errors must never crash the app
        current_app.logger.exception("PDF generation failed")
        flash(f"Could not generate the PDF: {exc}", "danger")
        return redirect(url_for("main.inspection", iid=iid))
    db.execute("INSERT INTO reports(report_code,inspection_id,file_path) VALUES(?,?,?)", (code, iid, path))
    return redirect(url_for("main.download_report", code=code))


@bp.route("/reports/<code>")
@login_required
def download_report(code):
    r = db.query("SELECT * FROM reports WHERE report_code=?", (code,), one=True)
    if not r:
        abort(404)
    get_inspection_or_403(r["inspection_id"])
    return send_file(r["file_path"], as_attachment=True, download_name=f"{code}.pdf")


@bp.route("/reports")
@login_required
def reports():
    ids = [p["id"] for p in user_properties()]
    ph = ",".join("?" * len(ids)) or "NULL"
    rows = db.query(f"SELECT r.*, i.room, p.name pname FROM reports r JOIN inspections i ON i.id=r.inspection_id "
                    f"JOIN properties p ON p.id=i.property_id WHERE i.property_id IN ({ph}) ORDER BY r.created_at DESC", ids)
    return render_template("reports.html", rows=rows)


# ---------- chatbot ----------
@bp.route("/chat")
@login_required
def chat():
    return render_template("chat.html")


@bp.route("/chat/ask", methods=["POST"])
@login_required
def chat_ask():
    q = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not q or len(q) > 500:
        return jsonify(error="Enter a question (max 500 characters)."), 400
    return jsonify(answer=chatbot.answer(q, g.user))
