"""OOD tool library: realistic phone-app tools that are NOT in the 23 training tools (different names, params, enums).

Param names for a few tools are grounded in real public API docs scraped with Firecrawl (see firecrawl_ground.py):
Spotify start-playback (context_uri, position_ms, device_id), Home Assistant climate (hvac_mode, preset_mode, fan_mode),
Google Routes computeRoutes (travel_mode, avoid_tolls, avoid_highways, departure_time), Todoist REST (content, due_string,
priority, labels), DoorDash Drive (dropoff_address, dropoff_instructions, tip), DeepL translate (target_lang, source_lang, formality).
escalate_to_cloud is reused verbatim from the training protocol (it is the system's hand-off contract, not an app tool).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from local_scenarios import TOOLS as TRAIN_TOOLS  # noqa: E402


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def S(d, **kw):
    return {"type": "string", "description": d, **kw}


def I(d, **kw):
    return {"type": "integer", "description": d, **kw}


def N(d, **kw):
    return {"type": "number", "description": d, **kw}


def B(d):
    return {"type": "boolean", "description": d}


def A(d, item="string"):
    return {"type": "array", "description": d, "items": {"type": item}}


OOD_TOOLS = {
    # ride-hailing
    "request_ride": _fn("request_ride", "Book a car with the ride-hailing app. Charges the user's card; confirm first.", {
        "pickup": S("Pickup address or 'current_location'"), "dropoff": S("Destination address or place name"),
        "ride_tier": S("Vehicle class", enum=["economy", "comfort", "xl", "premium"]),
        "scheduled_time": S("Optional future pickup, local ISO YYYY-MM-DDTHH:MM")}, ["pickup", "dropoff"]),
    "estimate_fare": _fn("estimate_fare", "Get price and ETA estimates for a ride without booking.", {
        "pickup": S("Pickup address or 'current_location'"), "dropoff": S("Destination")}, ["pickup", "dropoff"]),
    "cancel_ride": _fn("cancel_ride", "Cancel an active or scheduled ride (may incur a fee).", {
        "ride_id": S("Ride id")}, ["ride_id"]),
    # food delivery (DoorDash-Drive-like naming)
    "search_restaurants": _fn("search_restaurants", "Search nearby restaurants on the delivery app.", {
        "cuisine": S("Cuisine or dish, e.g. 'ramen'"), "max_delivery_minutes": I("Max delivery time"),
        "sort_by": S("Ordering", enum=["rating", "distance", "delivery_time", "price"])}, ["cuisine"]),
    "place_food_order": _fn("place_food_order", "Place and pay for a delivery order. Confirm with the user first.", {
        "restaurant_id": S("Restaurant id from search"), "items": A("Item names with quantity, e.g. '2x pad thai'"),
        "dropoff_address": S("Delivery address"), "dropoff_instructions": S("Note for the courier"),
        "tip": N("Tip amount in local currency")}, ["restaurant_id", "items", "dropoff_address"]),
    "track_order": _fn("track_order", "Get the live status of a food or parcel order.", {"order_id": S("Order id")}, ["order_id"]),
    # notes / tasks (Todoist-like)
    "add_task": _fn("add_task", "Add a to-do item to the task app.", {
        "content": S("Task text"), "due_string": S("Natural-language due date, e.g. 'tomorrow 5pm'"),
        "priority": I("1 (normal) to 4 (urgent)", enum=[1, 2, 3, 4]), "labels": A("Labels")}, ["content"]),
    "complete_task": _fn("complete_task", "Mark a task as done.", {"task_id": S("Task id")}, ["task_id"]),
    "list_tasks": _fn("list_tasks", "List open tasks, optionally filtered.", {
        "filter": S("Filter such as 'today', 'overdue', a label or project name")}, []),
    "append_to_note": _fn("append_to_note", "Append text to an existing note in the notes app (creates it if missing).", {
        "note_title": S("Title of the note"), "text": S("Text to append")}, ["note_title", "text"]),
    "search_notes": _fn("search_notes", "Full-text search over the user's notes.", {"keywords": S("Search words")}, ["keywords"]),
    # music (Spotify-like)
    "start_playback": _fn("start_playback", "Start or resume music on the user's device.", {
        "query": S("Song, artist, album or playlist to search and play"), "context_uri": S("Exact spotify-style URI if known"),
        "device_id": S("Target speaker/device name"), "shuffle": B("Shuffle on")}, []),
    "pause_playback": _fn("pause_playback", "Pause music.", {"device_id": S("Target device")}, []),
    "set_volume": _fn("set_volume", "Set playback volume.", {"volume_percent": I("0-100"), "device_id": S("Target device")}, ["volume_percent"]),
    "add_to_playlist": _fn("add_to_playlist", "Add the current or a named track to a playlist.", {
        "playlist_name": S("Playlist"), "track": S("Track name; omit for currently playing")}, ["playlist_name"]),
    # maps (Google-Routes-like)
    "compute_route": _fn("compute_route", "Compute a route and start turn-by-turn guidance.", {
        "origin": S("Start; default current location"), "destination": S("Destination"),
        "travel_mode": S("Mode", enum=["DRIVE", "WALK", "BICYCLE", "TRANSIT", "TWO_WHEELER"]),
        "avoid_tolls": B("Avoid toll roads"), "avoid_highways": B("Avoid highways"),
        "departure_time": S("Local ISO YYYY-MM-DDTHH:MM")}, ["destination"]),
    "search_places": _fn("search_places", "Find places near a location (gas, pharmacy, cafe...).", {
        "text_query": S("What to look for"), "near": S("Area; default current location"), "open_now": B("Only open places")}, ["text_query"]),
    # banking / payments
    "get_account_balance": _fn("get_account_balance", "Read the balance of a bank account.", {
        "account": S("Account", enum=["checking", "savings", "credit_card"])}, ["account"]),
    "transfer_money": _fn("transfer_money", "Transfer money to a saved payee. Irreversible; confirm first.", {
        "payee_name": S("Saved payee name"), "amount": N("Amount"), "currency": S("ISO code, e.g. USD, CNY"),
        "memo": S("Optional memo")}, ["payee_name", "amount", "currency"]),
    "list_transactions": _fn("list_transactions", "List recent card/bank transactions.", {
        "days": I("Look-back window in days"), "merchant": S("Optional merchant filter")}, ["days"]),
    "pay_bill": _fn("pay_bill", "Pay a utility/phone/credit-card bill. Confirm first.", {
        "biller": S("Biller name"), "amount": N("Amount; omit to pay full statement")}, ["biller"]),
    # email / messaging
    "compose_mail": _fn("compose_mail", "Send an email immediately. Confirm the recipient and content first.", {
        "to": A("Recipient names or addresses"), "subject": S("Subject"), "body": S("Body")}, ["to", "subject", "body"]),
    "save_mail_draft": _fn("save_mail_draft", "Save an email as draft without sending.", {
        "to": A("Recipients"), "subject": S("Subject"), "body": S("Body")}, ["to", "body"]),
    "find_mail": _fn("find_mail", "Search the mailbox.", {
        "query": S("Keywords"), "from_sender": S("Sender"), "newer_than_days": I("Only mail from the last N days")}, ["query"]),
    "send_chat": _fn("send_chat", "Send a chat message (WeChat/WhatsApp-style). Confirm first.", {
        "recipient": S("Contact name"), "text": S("Message text"), "app": S("Chat app", enum=["wechat", "whatsapp", "imessage", "telegram"])},
        ["recipient", "text"]),
    # photos / files
    "search_photos": _fn("search_photos", "Search the photo library.", {
        "query": S("What is in the photo"), "date_from": S("YYYY-MM-DD"), "date_to": S("YYYY-MM-DD"),
        "person": S("Person tagged in the photo")}, ["query"]),
    "share_album": _fn("share_album", "Share a photo album with a contact. Confirm first.", {
        "album_name": S("Album"), "contact": S("Contact")}, ["album_name", "contact"]),
    "move_to_trash": _fn("move_to_trash", "Delete files/photos (moves to trash). Confirm first.", {
        "item_ids": A("Ids of files or photos")}, ["item_ids"]),
    "find_document": _fn("find_document", "Find a document in cloud/local files.", {
        "name_contains": S("Part of the file name or topic"), "kind": S("Type", enum=["pdf", "doc", "sheet", "slides", "image", "any"])},
        ["name_contains"]),
    # translation (DeepL-like)
    "translate_text": _fn("translate_text", "Translate text with the on-device translator.", {
        "text": S("Text to translate"), "target_lang": S("Target language code, e.g. EN, ZH, JA, DE, FR, ES, KO"),
        "source_lang": S("Optional source language code"), "formality": S("Tone", enum=["default", "more", "less"])}, ["text", "target_lang"]),
    # health
    "log_health_metric": _fn("log_health_metric", "Record a health measurement.", {
        "metric": S("Metric", enum=["weight_kg", "blood_pressure", "heart_rate", "water_ml", "sleep_hours", "steps"]),
        "value": S("Value, e.g. '72.5' or '120/80'"), "timestamp": S("Local ISO time; default now")}, ["metric", "value"]),
    "get_health_summary": _fn("get_health_summary", "Summarize a health metric over a period.", {
        "metric": S("Metric", enum=["weight_kg", "blood_pressure", "heart_rate", "water_ml", "sleep_hours", "steps"]),
        "period": S("Period", enum=["day", "week", "month"])}, ["metric", "period"]),
    "set_medication_reminder": _fn("set_medication_reminder", "Create a recurring medication reminder.", {
        "medication": S("Medicine name"), "dose": S("Dose, e.g. '1 pill', '5 ml'"), "times": A("Local times HH:MM each day")},
        ["medication", "times"]),
    # smart home (Home-Assistant-like, different names than training set_device_state/set_thermostat)
    "climate_set": _fn("climate_set", "Control an AC/heater zone.", {
        "zone": S("Room/zone, e.g. 'bedroom'"), "hvac_mode": S("Mode", enum=["off", "heat", "cool", "auto", "dry", "fan_only"]),
        "target_temp_c": N("Target temperature in Celsius"), "fan_mode": S("Fan", enum=["auto", "low", "medium", "high"])}, ["zone"]),
    "light_control": _fn("light_control", "Turn lights on/off or change brightness/color.", {
        "room": S("Room"), "power": S("Power", enum=["on", "off"]), "brightness_pct": I("0-100"), "color": S("Color name")}, ["room"]),
    "lock_door": _fn("lock_door", "Lock or unlock a smart lock. Unlocking requires user confirmation.", {
        "door": S("Door name, e.g. 'front door'"), "action": S("Action", enum=["lock", "unlock"])}, ["door", "action"]),
    "run_scene": _fn("run_scene", "Activate a saved smart-home scene.", {"scene_name": S("Scene, e.g. 'movie night', 'leave home'")}, ["scene_name"]),
    "robot_vacuum": _fn("robot_vacuum", "Control the robot vacuum.", {
        "command": S("Command", enum=["start", "stop", "dock"]), "rooms": A("Rooms to clean; empty = whole home")}, ["command"]),
    # calendar variant
    "schedule_meeting": _fn("schedule_meeting", "Create a calendar meeting and send invites. Confirm first if it has invitees.", {
        "title": S("Title"), "start_time": S("Local ISO YYYY-MM-DDTHH:MM"), "duration_min": I("Duration in minutes"),
        "invitees": A("Invitee names")}, ["title", "start_time"]),
    "check_availability": _fn("check_availability", "Show free/busy slots on a date.", {"date": S("YYYY-MM-DD")}, ["date"]),
    # parcel / misc
    "track_package": _fn("track_package", "Track a parcel by tracking number.", {
        "tracking_number": S("Tracking number"), "carrier": S("Carrier, e.g. UPS, SF Express")}, ["tracking_number"]),
    "convert_currency": _fn("convert_currency", "Convert an amount using today's cached FX rates.", {
        "amount": N("Amount"), "from_currency": S("ISO code"), "to_currency": S("ISO code")}, ["amount", "from_currency", "to_currency"]),
    "escalate_to_cloud": TRAIN_TOOLS["escalate_to_cloud"],
}

assert not (set(OOD_TOOLS) - {"escalate_to_cloud"}) & set(TRAIN_TOOLS), "OOD tools must not reuse training tool names"

if __name__ == "__main__":
    print(len(OOD_TOOLS), "tools:", ", ".join(OOD_TOOLS))
