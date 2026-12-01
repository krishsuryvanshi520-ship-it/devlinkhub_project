from datetime import datetime, timedelta
import random
from database import initialize_database, insert_complaint


def build_synthetic_submission(
    complaint_id,
    title,
    description,
    department,
    location,
    complaint_date,
    analysis,
    confirmed_synthetic,
):
    if not confirmed_synthetic:
        raise ValueError("Confirm that the submission contains fictional demo data.")

    now = datetime.now().isoformat(timespec="seconds")
    return {
        "id": complaint_id,
        "title": title,
        "description": description,
        "department": department,
        "location": location,
        "complaint_date": complaint_date,
        "status": "Open",
        "priority": analysis["priority"],
        "category": analysis["category"],
        "contact": None,
        "attachment": None,
        "created_at": now,
        "updated_at": now,
        "is_synthetic": 1,
    }


SCENARIOS = [
    ("IT and Network", "Wi-Fi is unavailable in the main academic building", "Students cannot connect to Wi-Fi in Block A and lectures are repeatedly interrupted.", "Block A"),
    ("IT and Network", "Internet speed is extremely slow", "The internet connection is slow and online portal requests time out in Block B.", "Block B"),
    ("IT and Network", "Online portal cannot be accessed", "The student portal shows connection errors and classes keep disconnecting.", "Library"),
    ("Finance and Fee Payment", "Fee payment gateway fails", "The fee payment page does not complete transactions and charges appear pending.", "Administration Office"),
    ("Finance and Fee Payment", "Payment is deducted but not confirmed", "Money was deducted while the portal showed a payment failed message.", "Finance Office"),
    ("Hostel Maintenance", "Water shortage in hostel", "No running water is available in the hostel bathrooms since morning.", "Hostel C"),
    ("Hostel Maintenance", "Hostel fan and lights are not working", "The electrical fixtures in the hostel room stop working repeatedly.", "Hostel B"),
    ("Scholarship", "Scholarship application is not updated", "My scholarship status remains pending despite uploading all documents.", "Student Services"),
    ("Library", "Library books are missing from records", "Several issued books are not visible in the library catalogue.", "Central Library"),
    ("Transportation", "College bus arrives late", "The morning shuttle bus is consistently late and students miss classes.", "Bus Stop 1"),
]


def generate_demo_data(db_path=None, count=160, seed=42):
    random.seed(seed)
    start = datetime.now() - timedelta(days=95)
    statuses = ["Open", "In Progress", "Resolved", "Resolved", "Resolved"]
    for index in range(count):
        scenario = SCENARIOS[index % len(SCENARIOS)]
        department, title, description, location = scenario
        date = start + timedelta(days=random.randint(0, 95))
        status = random.choice(statuses)
        resolution = "Resolved after investigation and corrective action." if status == "Resolved" else None
        record = {
            "id": f"GQI-{index + 1:04d}",
            "title": title,
            "description": description,
            "department": department,
            "location": random.choice([location, "North Campus", "East Block"]) if index % 7 == 0 else location,
            "complaint_date": date.date().isoformat(),
            "status": status,
            "priority": random.choice(["Low", "Medium", "Medium", "High"]),
            "category": department,
            "resolution": resolution,
            "resolution_date": (date + timedelta(days=random.randint(1, 8))).date().isoformat() if status == "Resolved" else None,
            "created_at": date.isoformat(timespec="seconds"),
            "updated_at": date.isoformat(timespec="seconds"),
            "is_synthetic": 1,
        }
        if index % 19 == 0:
            record["priority"] = "Critical"
            record["status"] = "Open"
        insert_complaint(record, db_path)


def reset_demo(db_path=None):
    initialize_database(db_path, reset=True)
    generate_demo_data(db_path)
