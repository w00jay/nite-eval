"""The tables behind the large catalogue, `cat72.py`: twelve invented services, each with its object, its states, its
house rule, the fields a new object takes, and the one tool that is the service's own. Everything here is made up.

Only schema keywords the runner passes on are used (`cat72.py` names the ones it drops).
"""

from __future__ import annotations

from typing import NamedTuple


class Service(NamedTuple):
    key: str  # the tools' prefix
    thing: str
    things: str
    place: str
    id_pattern: str
    id_example: str
    states: tuple[str, ...]
    rule: str  # the service's house rule, said in the tools that write
    fields: dict[str, dict]  # what a create takes; the first three are required
    own: tuple[str, str, dict, dict]  # the sixth tool: its name, description, required and optional parameters


def txt(description: str, **more: object) -> dict:
    return {"type": "string", "description": description, **more}


def num(description: str, low: float, high: float, kind: str = "integer", **more: object) -> dict:
    return {"type": kind, "description": description, "minimum": low, "maximum": high, **more}


def day(description: str) -> dict:
    return txt(description + ", as YYYY-MM-DD", format="date")


def moment(description: str) -> dict:
    return txt(description + ", as an ISO 8601 date and time with an offset", format="date-time")


def either(description: str, *kinds: dict) -> dict:
    return {"description": description, "anyOf": list(kinds)}


def many(description: str, pattern: str | None = None) -> dict:
    items: dict = {"type": "string"} | ({"pattern": pattern} if pattern else {})
    return {"type": "array", "description": description, "items": items}


def maybe(kind: str, description: str) -> dict:
    return {"type": [kind, "null"], "description": description}


TEXT, WHOLE = {"type": "string"}, {"type": "integer"}
LIST = {"type": "array", "items": {"type": "string"}}
SERVICES = (
    Service("kiln", "firing", "firings", "the pottery's kiln rota", "^KF-[0-9]{5}$", "KF-20418",
            ("planned", "loading", "heating", "soaking", "cooling", "unloaded"),
            "A firing that shares its day with another one in the same kiln is refused, and a peak above 1260 "
            "needs the test kiln.",
            {"kiln": txt("Which kiln the firing is for", enum=["north", "south", "test"]),
             "peak_c": num("Peak temperature in degrees Celsius", 600, 1320),
             "starts_at": moment("When the heating begins"),
             "soak_minutes": num("Minutes to hold the peak before cooling", 0, 240, default=20),
             "glaze_codes": many("Glaze codes on the shelves, one for each glaze", "^G[0-9]{3}$"),
             "shelf_plan": either("The shelves in use: a count, or the shelf names from the top", WHOLE, LIST)},
            ("kiln_alarm_list", "List the temperature alarms one firing has raised, newest first. An alarm belongs to "
             "a single firing and is cleared when that firing is unloaded.",
             {"firing_id": txt("The firing whose alarms are wanted", pattern="^KF-[0-9]{5}$")},
             {"level": txt("Only alarms of this level", enum=["notice", "warning", "critical"]),
              "since": moment("Only alarms raised at or after this time")})),
    Service("berth", "booking", "bookings", "the ferry terminal's berth plan", "^BB-[A-Z]{2}[0-9]{4}$", "BB-QE0731",
            ("requested", "held", "confirmed", "alongside", "departed"),
            "A berth takes one vessel at a time, with an hour kept free before and after, and berths E and F are "
            "too shallow for a draught over four metres.",
            {"vessel": txt("The vessel's name as painted on the hull", minLength=2, maxLength=40),
             "berth": txt("The berth's letter and number", pattern="^[A-F][1-9]$"),
             "arrives_at": moment("When the vessel is expected alongside"),
             "length_m": num("Overall length in metres", 4, 190, "number"),
             "draught_m": num("Draught in metres when loaded", 0.5, 9.5, "number"),
             "shore_power": either("Shore power: true for the standard supply, or the amperes needed",
                                    {"type": "boolean"}, WHOLE)},
            ("berth_notice_post", "Put a printed notice on the sign beside one booked berth. Only people walking past "
             "the berth see it; it is taken down when the vessel departs.",
             {"booking_id": txt("The booking whose berth carries the sign", pattern="^BB-[A-Z]{2}[0-9]{4}$"),
              "text": txt("The wording on the sign", maxLength=120)},
             {"languages": many("Languages to print it in, as two-letter codes", "^[a-z]{2}$")})),
    Service("seed", "lot", "lots", "the seed store's shelves", "^SL-[0-9]{4}-[A-Z]$", "SL-0386-C",
            ("drying", "stored", "testing", "released", "discarded"),
            "A lot under half a gram is kept in a paper sleeve and not on a shelf, and nothing is released before "
            "its first germination test.",
            {"species": txt("The botanical name, genus first", minLength=3),
             "grams": num("Weight of the lot in grams", 0.1, 50000, "number"),
             "collected_on": day("The day the seed was collected"),
             "germination_pct": maybe("number", "The latest germination rate in percent, or null if never tested"),
             "origin_plot": txt("The plot the seed came from", pattern="^P[0-9]{2}$"),
             "treatments": either("Treatments given: one name, or several in the order given", TEXT, LIST)},
            ("seed_lot_split", "Divide one lot into smaller lots that keep its species, plot and collection day. The "
             "weights given must add up to the weight of the lot being divided.",
             {"lot_id": txt("The lot to divide", pattern="^SL-[0-9]{4}-[A-Z]$"),
              "grams": {"type": "array", "description": "The weight of each new lot in grams",
                        "items": {"type": "number", "minimum": 0.1}}},
             {"label_prefix": txt("Text to print before each new lot's number", maxLength=12)})),
    Service("choir", "rehearsal", "rehearsals", "the choir's calendar", "^CR-[0-9]{3}$", "CR-114",
            ("pencilled", "fixed", "under way", "done", "called off"),
            "The chapel is not free on Sunday mornings, and a rehearsal over two hours must have a break that is "
            "counted in its length.",
            {"hall": txt("The hall it takes place in", enum=["chapel", "gallery", "annexe", "school"]),
             "starts_at": moment("When singing begins"),
             "minutes": num("Length in minutes, breaks included", 30, 240, default=90),
             "pieces": many("Titles of the pieces to rehearse, in running order"),
             "voices": either("Who is called: the word all, or a list of voice parts", TEXT, LIST),
             "accompanist": maybe("string", "The accompanist's name, or null when unaccompanied")},
            ("choir_part_assign", "Give one singer a voice part for one rehearsal. It replaces the part the singer "
             "had for that rehearsal and leaves every other rehearsal alone.",
             {"rehearsal_id": txt("The rehearsal it applies to", pattern="^CR-[0-9]{3}$"),
              "singer": txt("The singer's name as on the register"),
              "part": txt("The voice part", enum=["soprano", "alto", "tenor", "bass"])},
             {"desk": num("Desk number, counted from the front", 1, 24)})),
    Service("locker", "parcel", "parcels", "the parcel lockers in the station hall", "^LP-[0-9]{7}$", "LP-4400173",
            ("announced", "stowed", "collected", "returned"),
            "A parcel over twenty kilograms goes in a bottom compartment whatever its size, and a tall "
            "compartment is never used for a small parcel.",
            {"size": txt("The compartment size it needs", enum=["small", "medium", "large", "tall"]),
             "recipient": txt("The recipient's name as on the label"),
             "arrives_on": day("The day the carrier brings it"),
             "weight_kg": num("Weight in kilograms", 0.05, 31.5, "number"),
             "keep_days": num("Days to keep it before it goes back", 1, 14, default=7),
             "pickup_code": either("The collection code: digits, or null to have one made",
                                    {"type": "string", "pattern": "^[0-9]{6}$"}, {"type": "null"})},
            ("locker_message_send", "Send the recipient of one parcel a short text about that parcel's compartment. "
             "It goes to the number on the parcel's label and to nobody else.",
             {"parcel_id": txt("The parcel the text is about", pattern="^LP-[0-9]{7}$"),
              "template": txt("Which prepared text to send", enum=["arrived", "last_day", "moved", "returned"])},
             {"send_at": either("When to send it: a date and time, or minutes from now",
                                 {"type": "string", "format": "date-time"}, WHOLE)})),
    Service("hive", "inspection", "inspections", "the apiary's hive book", "^HI-[0-9]{2}-[0-9]{3}$", "HI-07-052",
            ("due", "started", "finished", "skipped"),
            "Two inspections of one hive are at least six days apart unless the queen was not seen, and no hive "
            "is opened below twelve degrees.",
            {"hive": num("The hive's number, painted on its roof", 1, 60),
             "inspector": txt("Who opens the hive"),
             "on": day("The day of the inspection"),
             "frames_of_brood": num("Frames holding brood, counted in halves", 0, 20, "number"),
             "queen_seen": maybe("boolean", "Whether the queen was seen, or null if nobody looked"),
             "feed": either("Feed left: a weight in kilograms, or a description", {"type": "number"}, TEXT)},
            ("hive_note_add", "Write a line in the hive book under one inspection. The line is about that hive on "
             "that day and is printed with the inspection.",
             {"inspection_id": txt("The inspection to write under", pattern="^HI-[0-9]{2}-[0-9]{3}$"),
              "line": txt("The line to write", maxLength=200)},
             {"weather": txt("The weather at the time", enum=["sun", "cloud", "wind", "rain"])})),
    Service("toolshed", "loan", "loans", "the tool library's lending desk", "^TL-[0-9]{6}$", "TL-009127",
            ("reserved", "out", "overdue", "back", "written off"),
            "A member holds at most four items at once, an item marked worn is checked when it comes back, and "
            "power tools go out for one week only.",
            {"item_code": txt("The code riveted to the item", pattern="^[A-Z]{3}[0-9]{2}$"),
             "borrower": txt("The borrower's member number", pattern="^M[0-9]{4}$"),
             "due_on": day("The day it must be back"),
             "deposit": num("Deposit taken, in whole crowns", 0, 500, default=0),
             "accessories": either("What goes with it: one accessory, or several", TEXT, LIST),
             "condition_out": txt("Its condition when lent", enum=["new", "good", "worn", "repaired"])},
            ("toolshed_loan_extend", "Move the due day of one loan further out. An item that another member has "
             "reserved cannot be extended past the first day of that reservation.",
             {"loan_id": txt("The loan to extend", pattern="^TL-[0-9]{6}$"),
              "until": either("The new due day: a date, or a number of days to add",
                               {"type": "string", "format": "date"}, WHOLE)},
             {"waive_fee": {"type": "boolean", "description": "Leave out the extension fee", "default": False}})),
    Service("repairs", "work order", "work orders", "the caretaker's repair list", "^WO-[0-9]{5}$", "WO-31806",
            ("logged", "assigned", "waiting for parts", "in hand", "signed off"),
            "Electrical and roofing orders are signed off by two people, and an order that waits for parts longer "
            "than a month goes back to the start of the list.",
            {"building": txt("The building's short name", pattern="^[a-z]+(-[a-z]+)*$"),
             "trade": txt("The trade it needs", enum=["joinery", "plumbing", "electrical", "glazing", "roofing"]),
             "wanted_by": day("The day it should be finished"),
             "room": maybe("string", "The room, or null when it concerns the whole building"),
             "hours_estimated": num("Hours of work expected", 0.25, 400, "number"),
             "parts": {"type": "array", "description": "Parts to order",
                       "items": {"type": "object", "properties": {"code": TEXT, "count": WHOLE},
                                 "required": ["code", "count"]}}},
            ("workorder_alert_raise", "Mark one work order as unsafe, so that the caretaker's board shows it in red "
             "and the room is kept locked until the order is signed off.",
             {"workorder_id": txt("The work order that is unsafe", pattern="^WO-[0-9]{5}$"),
              "hazard": txt("The kind of hazard", enum=["fall", "shock", "water", "glass", "fire"])},
             {"locked_until": moment("Keep the room locked at least until this time")})),
    Service("greenhouse", "zone", "zones", "the greenhouse's climate zones", "^GZ-[A-H][0-9]$", "GZ-D4",
            ("open", "misting", "shaded", "resting", "sealed"),
            "Neighbouring zones may differ by at most nine degrees, and a sealed zone keeps its settings until it "
            "is opened again by hand.",
            {"crop": txt("What grows in the zone"),
             "target_c": num("Wanted air temperature in degrees Celsius", 2, 38, "number"),
             "sown_on": day("The day the crop was sown"),
             "humidity_pct": {"type": "object", "description": "The band of relative humidity to keep",
                              "properties": {"low": WHOLE, "high": WHOLE}, "required": ["low", "high"]},
             "co2_ppm": maybe("integer", "Wanted carbon dioxide in parts per million, or null for none added"),
             "lamps": either("Lamp hours: a number of hours, or a start and an end as HH:MM-HH:MM", WHOLE,
                              {"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]-[0-2][0-9]:[0-5][0-9]$"})},
            ("greenhouse_reading_snapshot", "Read one zone's sensors once and return the figures: air, soil and leaf "
             "temperature, humidity and light. It covers that zone only.",
             {"zone_id": txt("The zone to read", pattern="^GZ-[A-H][0-9]$")},
             {"sensors": many("Only these sensors, by name"),
              "unit": txt("Unit for temperatures", enum=["celsius", "fahrenheit"], default="celsius")})),
    Service("tram", "duty", "duties", "the tram depot's roster", "^TD-[0-9]{3}[EML]$", "TD-208M",
            ("open", "offered", "accepted", "driven", "cancelled"),
            "A driver has eleven hours between two duties, no duty is longer than nine hours, and an evening duty "
            "ends at the depot it began from.",
            {"line": num("The tram line's number", 1, 19),
             "driver": maybe("string", "The driver's staff number, or null while the duty is open"),
             "signs_on_at": moment("When the driver signs on"),
             "car": txt("The car's fleet number", pattern="^[0-9]{3}$"),
             "breaks": {"type": "array", "description": "Breaks in the duty, in order",
                        "items": {"type": "object", "properties": {"at": {"type": "string", "format": "time"},
                                  "minutes": WHOLE}, "required": ["at", "minutes"]}},
             "relief_stop": either("Where relief takes over: a stop's name or its number", TEXT, WHOLE)},
            ("tram_duty_swap", "Exchange the drivers of two duties on the same day. Both drivers keep their rest time, "
             "or the exchange is refused.",
             {"duty_id": txt("The first duty", pattern="^TD-[0-9]{3}[EML]$"),
              "with_duty_id": txt("The second duty", pattern="^TD-[0-9]{3}[EML]$")},
             {"agreed_by": many("Staff numbers of the drivers who agreed", "^S[0-9]{4}$")})),
    Service("archive", "box", "boxes", "the parish archive's shelving", "^AB/[0-9]{2}/[0-9]{3}$", "AB/14/207",
            ("unsorted", "listed", "shelved", "on loan", "in repair"),
            "A box that is in repair cannot be lent or moved, and a box closed to readers is listed by its "
            "reference alone, without its title.",
            {"title": txt("What the box holds, in a few words", maxLength=120),
             "years": either("The years covered: one year, or the first and the last", WHOLE,
                              {"type": "array", "items": {"type": "integer"}}),
             "received_on": day("The day the box came in"),
             "shelf": txt("Bay, column and shelf", pattern="^[0-9]{1,2}[A-Z]-[0-9]$"),
             "closed_until": maybe("string", "The year until which it is closed to readers, or null if open"),
             "linear_cm": num("Shelf length in centimetres", 1, 120, "number")},
            ("archive_record_fetch", "Ask the stack staff to bring one box to the reading room. Nothing is returned "
             "but the desk number where the box will be waiting.",
             {"box_ref": txt("The box to bring", pattern="^AB/[0-9]{2}/[0-9]{3}$"),
              "reader": txt("The reader's card number", pattern="^R[0-9]{5}$")},
             {"when": either("When it is wanted: a date and time, or the word now",
                              {"type": "string", "format": "date-time"}, {"type": "string", "enum": ["now"]})})),
    Service("canteen", "menu", "menus", "the canteen's menu plan", "^MP-[0-9]{4}-W[0-9]{2}$", "MP-2027-W07",
            ("draft", "costed", "approved", "served"),
            "Each day has at least one vegan dish, a dish is not served twice in one fortnight, and an approved "
            "menu is changed only by its cook.",
            {"week_of": day("The Monday the menu starts"),
             "covers": num("Meals expected on each day", 10, 900),
             "dishes": {"type": "array", "description": "The dishes, one or more for each day",
                        "items": {"type": "object", "properties": {"day": TEXT, "name": TEXT, "vegan": {"type":
                                  "boolean"}}, "required": ["day", "name"]}},
             "budget": num("Cost of a meal in crowns", 1, 40, "number"),
             "allergens": either("Allergens to print: the word none, or a list", TEXT, LIST),
             "cook": txt("Who is in charge of the kitchen that week")},
            ("canteen_portion_scale", "Work out one menu's shopping quantities for another number of meals. The menu "
             "itself stays as it is.",
             {"menu_id": txt("The menu to work from", pattern="^MP-[0-9]{4}-W[0-9]{2}$"),
              "covers": num("The number of meals to work out", 1, 2000)},
             {"round_to": either("Round quantities to: a number of grams, or the word pack", WHOLE,
                                  {"type": "string", "enum": ["pack"]})})),
)  # fmt: skip
# Tools that sound like one of a reviewed family's: an alarm, a notice, a message, a note, an alert, a snapshot, a
# fetch, a change of state, an update. Each requires the id of its own service's object.
NEIGHBOURS = ("kiln_alarm_list", "berth_notice_post", "locker_message_send", "hive_note_add", "workorder_alert_raise",
              "greenhouse_reading_snapshot", "archive_record_fetch", "repairs_work_order_set_state",
              "repairs_work_order_update")  # fmt: skip
