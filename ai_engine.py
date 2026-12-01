import re
from collections import Counter
from datetime import date, datetime

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans


CATEGORY_KEYWORDS = {
    "IT and Network": ["wifi", "wi-fi", "internet", "network", "portal", "server", "online", "disconnect", "login", "password"],
    "Finance and Fee Payment": ["fee", "payment", "transaction", "bank", "refund", "deduct", "account", "scholarship"],
    "Hostel Maintenance": ["hostel", "room", "water", "electric", "fan", "light", "plumbing", "food", "mess"],
    "Scholarship": ["scholarship", "grant", "application", "beneficiary", "document"],
    "Library": ["library", "book", "catalogue", "issue", "return", "fine"],
    "Transportation": ["bus", "shuttle", "transport", "route", "driver", "arrival"],
    "Administration": ["certificate", "document", "office", "admission", "staff", "form"],
    "Infrastructure": ["building", "classroom", "lift", "ac", "road", "toilet", "repair"],
}

ROOT_CAUSE_MAP = {
    "IT and Network": ("Network infrastructure or connectivity failure", "Review network capacity, routers, access points, DNS, and affected locations."),
    "Finance and Fee Payment": ("Payment gateway or reconciliation failure", "Review gateway logs, transaction callbacks, and bank reconciliation."),
    "Hostel Maintenance": ("Recurring facilities maintenance breakdown", "Audit maintenance schedules, spare parts, and escalation response times."),
    "Scholarship": ("Scholarship workflow or document-processing delay", "Review application status tracking, document verification, and service-level targets."),
    "Library": ("Library catalogue or circulation process issue", "Check catalogue synchronization and issued-book handover records."),
    "Transportation": ("Transport scheduling or fleet-availability issue", "Review route schedules, vehicle capacity, dispatch, and attendance data."),
    "Administration": ("Administrative processing or document workflow issue", "Review ownership, queue duration, required documents, and office procedures."),
    "Infrastructure": ("Building infrastructure maintenance issue", "Inspect the reported facility and schedule preventive maintenance."),
}


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s\u0900-\u097f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def classify_complaint(title, description):
    text = normalize_text(f"{title} {description}")
    scores = {}
    for category, words in CATEGORY_KEYWORDS.items():
        scores[category] = sum(1 for word in words if re.search(rf"\b{re.escape(word)}\b", text))
    category = max(scores, key=scores.get) if max(scores.values()) > 0 else "Administration"
    all_words = re.findall(r"\b[a-z][a-z]{3,}\b", text)
    keywords = [word for word, _ in Counter(all_words).most_common(6)]
    critical_words = {"outage", "unsafe", "fire", "accident", "fraud", "critical"}
    high_words = {"deducted", "failed", "late", "missing", "disconnect", "water"}
    if any(word in text for word in critical_words):
        priority = "Critical"
        reason = "The description contains a critical-impact keyword."
    elif any(word in text for word in high_words):
        priority = "High"
        reason = "The description indicates a high-impact or repeated service failure."
    elif category in {"IT and Network", "Finance and Fee Payment", "Hostel Maintenance"}:
        priority = "Medium"
        reason = "The complaint belongs to a service category that may affect multiple users."
    else:
        priority = "Low"
        reason = "No critical or high-impact indicators were detected."
    return {
        "category": category,
        "keywords": ", ".join(keywords),
        "priority": priority,
        "main_issue": " ".join(text.split()[:10]),
        "reason": reason,
    }


def find_similar_complaints(text, records, threshold=0.18, limit=8, exclude_id=None):
    candidates = [row for row in records if row["id"] != exclude_id]
    if not candidates:
        return []
    corpus = [normalize_text(f"{row['title']} {row['description']}") for row in candidates]
    corpus.append(normalize_text(text))
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranking = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    matches = []
    for row, score in ranking[:limit]:
        if float(score) >= threshold:
            matches.append({
                "id": row["id"],
                "title": row["title"],
                "description": row["description"],
                "category": row.get("category") or row["department"],
                "location": row["location"],
                "status": row["status"],
                "similarity": round(float(score) * 100, 1),
            })
    return matches


def calculate_risk_score(row, recent_count=None, previous_action_verified=None):
    score = 0
    reasons = []
    count = recent_count or 1
    if count >= 8:
        score += 35
        reasons.append(f"{count} complaints indicate a repeated pattern")
    elif count >= 4:
        score += 25
        reasons.append(f"{count} complaints indicate recurrence")
    elif count >= 2:
        score += 15
        reasons.append(f"{count} complaints have been recorded")

    if row.get("status") not in {"Resolved", "Closed"}:
        score += 20
        reasons.append("The issue is currently unresolved")
    if row.get("priority") in {"High", "Critical"}:
        score += 20
        reasons.append("The complaint has high or critical priority")

    try:
        last_date = datetime.fromisoformat(str(row["complaint_date"])).date()
        days_since = (date.today() - last_date).days
        if days_since <= 14:
            score += 15
            reasons.append("A recent complaint was recorded")
    except (TypeError, ValueError):
        days_since = None

    if previous_action_verified is False:
        score += 10
        reasons.append("Earlier corrective action was not verified")

    score = min(score, 100)
    level = "Critical" if score >= 75 else "High" if score >= 50 else "Medium" if score >= 25 else "Low"
    return score, level, reasons


def cluster_complaints(records, k=None):
    if len(records) < 2:
        return records
    corpus = [normalize_text(f"{row['title']} {row['description']}") for row in records]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    cluster_count = k or min(6, max(2, len(records) // 20))
    cluster_count = min(cluster_count, len(records))
    model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = model.fit_predict(matrix)
    output = []
    for row, label in zip(records, labels):
        item = dict(row)
        item["cluster"] = int(label)
        output.append(item)
    return output


def build_root_cause_hypothesis(cluster_records):
    departments = Counter(row["department"] for row in cluster_records)
    department, department_count = departments.most_common(1)[0]
    locations = Counter(row["location"] for row in cluster_records)
    location, location_count = locations.most_common(1)[0]
    unresolved = sum(row["status"] not in {"Resolved", "Closed"} for row in cluster_records)
    title, investigation = ROOT_CAUSE_MAP.get(
        department,
        ("Recurring issue with a shared organizational process", "Review procedures, ownership, workload, and similar complaint patterns."),
    )
    confidence = min(90, 35 + department_count * 2 + unresolved * 2)
    evidence = [
        f"{len(cluster_records)} related complaints support this pattern.",
        f"{department_count} complaints point to {department}.",
        f"{location_count} complaints reference {location}.",
        f"{unresolved} of these complaints remain unresolved.",
    ]
    return {
        "title": title,
        "description": f"A potential shared cause affecting {department.lower()} in {location}.",
        "evidence": " ".join(evidence),
        "confidence": confidence,
        "alternatives": "Unrelated local incidents, incomplete records, or a different service failure.",
        "investigation": investigation,
        "department": department,
    }
