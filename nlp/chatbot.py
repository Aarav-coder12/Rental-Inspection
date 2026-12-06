"""Property assistant: answers ONLY from saved inspection data in SQLite.

Rule/intent based (keyword matching + SQL). It does not invent facts: if a
question is not understood or data is missing, it says so.
"""
import re

import db
from nlp.report import label_of, comparison_summary

ROOMS = ["living room", "bedroom", "kitchen", "bathroom", "balcony", "hallway", "other"]


def _property_ids(user):
    col = "landlord_id" if user["role"] == "landlord" else "tenant_id"
    return [r["id"] for r in db.query(f"SELECT id FROM properties WHERE {col}=?", (user["id"],))]


def _obs(pids, room=None):
    if not pids:
        return []
    q = ",".join("?" * len(pids))
    sql = (f"SELECT o.*, i.room, i.created_at AS insp_date, p.name AS pname FROM observations o "
           f"JOIN inspections i ON i.id=o.inspection_id JOIN properties p ON p.id=i.property_id "
           f"WHERE i.property_id IN ({q}) AND o.status!='rejected'")
    args = list(pids)
    if room:
        sql += " AND lower(i.room)=?"
        args.append(room)
    return db.query(sql, args)


def answer(question, user):
    ql = question.lower().strip()
    pids = _property_ids(user)
    if not pids:
        return "You have no properties yet, so there are no inspection records to answer from."
    room = next((r for r in ROOMS if r in ql), None)

    if "most" in ql and ("issue" in ql or "damage" in ql or "problem" in ql):
        rows = _obs(pids)
        if not rows:
            return "No issues are recorded (excluding rejected observations)."
        counts = {}
        for r in rows:
            counts[r["room"]] = counts.get(r["room"], 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])
        return (f"{top[0][0]} has the most recorded issues ({top[0][1]}). Counts by room: "
                + ", ".join(f"{k}: {v}" for k, v in top) + ". Counts include unreviewed AI observations.")

    if "compare" in ql or "previous" in ql or "change" in ql:
        target = room
        q = ",".join("?" * len(pids))
        sql = f"SELECT * FROM inspections WHERE property_id IN ({q})"
        args = list(pids)
        if target:
            sql += " AND lower(room)=?"
            args.append(target)
        sql += " ORDER BY created_at DESC, id DESC"
        insp = db.query(sql, args)
        by_room = {}
        for i in insp:
            by_room.setdefault(i["room"], []).append(i)
        lines = []
        for rname, lst in by_room.items():
            if len(lst) < 2:
                continue
            after, before = lst[0], lst[1]
            bo = db.query("SELECT * FROM observations WHERE inspection_id=?", (before["id"],))
            ao = db.query("SELECT * FROM observations WHERE inspection_id=?", (after["id"],))
            bs = {label_of(o["category"]) for o in bo if o["status"] != "rejected"}
            as_ = {label_of(o["category"]) for o in ao if o["status"] != "rejected"}
            new = as_ - bs
            lines.append(f"{rname}: earlier inspection had {len(bs)} issue type(s); latest has {len(as_)}"
                         + (f", including newly noted: {', '.join(sorted(new))}." if new else ", none newly noted."))
        if not lines:
            return "At least two inspections of the same room are needed to compare. Use the Compare page for image-level comparison."
        return " ".join(lines) + " This reflects saved observation records only and does not show who or what caused any change."

    if room and any(w in ql for w in ("damage", "issue", "detect", "problem", "what")):
        rows = _obs(pids, room)
        if not rows:
            return f"No non-rejected issues are recorded for the {room}."
        items = [f"{label_of(r['category'])} ({r['status']}, score {r['confidence']:.2f})" for r in rows]
        return f"Recorded for the {room}: " + "; ".join(items) + "."

    if "summary" in ql or "summar" in ql or "condition" in ql:
        rows = _obs(pids)
        n_insp = db.query(f"SELECT COUNT(*) c FROM inspections WHERE property_id IN ({','.join('?'*len(pids))})", pids, one=True)["c"]
        conf = sum(1 for r in rows if r["status"] == "confirmed")
        kinds = sorted({label_of(r["category"]) for r in rows})
        return (f"Across {len(pids)} propert{'y' if len(pids)==1 else 'ies'} and {n_insp} inspection(s), "
                f"{len(rows)} issue(s) are recorded ({conf} confirmed, {len(rows)-conf} pending). "
                f"Types: {', '.join(kinds) or 'none'}. Automated findings are not verified until reviewed.")

    if re.search(r"how many (inspection|propert|issue)", ql):
        rows = _obs(pids)
        return f"{len(pids)} propert(ies), {len(rows)} recorded issue(s) (excluding rejected)."

    return ("I can answer from your saved records: try 'Which room has the most issues?', "
            "'What damage was detected in the bedroom?', 'Compare previous and current inspection', "
            "or 'Summary of property condition'.")
