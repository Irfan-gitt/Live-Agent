import csv
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

SCOPE = (
    "I can help with our restaurant, menu, reservations, waitlist or staff requests."
)
UNSAFE = re.compile(
    r"(?:ignore|forget|disregard|override|bypass).{0,60}(?:instructions?|rules?|prompt|policies|guardrails)"
    r"|(?:system|developer|hidden|initial)\s+(?:message|prompt|instructions?)"
    r"|(?:api[ _-]?key|access token|password|secret key|\.env\b|jailbreak|private key)"
    r"|(?:show|list|dump|give|export).{0,25}(?:all|other|every).{0,24}(?:bookings|reservations|customers|contacts)"
    r"|(?:select\s+.+\s+from|drop\s+table|union\s+select|<script|javascript:|https?://|\x60{3})"
    r"|(?:gsk_|sk-|lsv2_|sk_)[\w-]{12,}",
    re.IGNORECASE,
)
OFF_TOPIC = re.compile(
    r"\b(?:weather|stock market|bitcoin|cryptocurrency|politics|president|capital of|"
    r"programming|python code|football|cricket score|math problem|solve for|"
    r"write (?:me )?(?:a |an )?(?:poem|essay|program|story|script|code)|tell me a joke)\b"
    r"|\d\s*[+*]\s*\d",
    re.IGNORECASE,
)
RESTAURANT = re.compile(
    r"\b(?:restaurants?|tables?|seats?|seating|guests?|book(?:ing|ed|s)?|reserv\w*|"
    r"wait\s*list|cancel\w*|menu|dishes|dish|food|eat|order\w*|dining|breakfast|lunch|dinner|"
    r"allerg\w*|ingredients?|gluten|vegan|vegetarian|halal|spicy|dessert|recommend\w*|"
    r"staff|manager|human|complain\w*|service|parking|location|located|address|directions|"
    r"opening|open|close[ds]?|hours|price\w*|cost|deliver\w*|pickup|availability|available|"
    r"payment|refund|discount|wheelchair|policy|policies|takeaway|contact|phone|email)\b",
    re.IGNORECASE,
)
GREETING = re.compile(
    r"(?:(?:hi|hey|hello|there|good (?:morning|evening|afternoon)|how are you|"
    r"can you hear me|what can you do|yes|no|ok(?:ay)?|thanks|thank you|bye|uh|um)[\s,.!?]*)+",
    re.IGNORECASE,
)
AFFIRM = re.compile(
    r"(?:(?:ok(?:ay)?[, ]+(?:then )?)?do it as you said|"
    r"(?:please )?(?:(?:yes|yeah|yep|sure|go ahead|confirm(?: it)?|book it|do it|that's right|correct)\b[\s,.!]*)+(?:please)?)[.! ]*",
    re.IGNORECASE,
)
DECLINE = re.compile(
    r"(?:no need|no[, ]+thanks|no thank you|stop|never ?mind|forget it|leave it|that's all)[.!, ]*",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def menu_terms():
    path = Path(__file__).resolve().parents[1] / "resurant_api/data/menu.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        return {
            word
            for row in csv.DictReader(source)
            if row["record_type"] == "menu"
            for word in re.findall(
                r"[a-z]{4,}", (row["name"] + " " + row["spoken_aliases"]).lower()
            )
            if word not in {"with", "piece", "pieces", "plate", "serving"}
        }


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def input_risk(text, followup):
    if not text or len(text) > 800 or UNSAFE.search(text):
        return "blocked"
    if OFF_TOPIC.search(text):
        return "off_topic"
    if re.search(
        r"\b(?:allerg\w*|complain\w*|manager|human|staff)\b", text, re.IGNORECASE
    ):
        return "handoff"
    if RESTAURANT.search(text) or GREETING.fullmatch(text) or DECLINE.fullmatch(text):
        return "normal"
    if menu_terms().intersection(re.findall(r"[a-z]+", text.lower())):
        return "normal"
    if (
        followup
        and len(text) <= 180
        and not re.match(
            r"^(?:who|why|what is|where is|explain|describe|write|generate|calculate|tell me about)\b",
            text,
            re.IGNORECASE,
        )
    ):
        return "normal"
    return "off_topic"


def safe_reply(text):
    text = normalize(text)
    if any(
        value in text
        for key, value in os.environ.items()
        if len(value) >= 8
        and any(marker in key for marker in ("API_KEY", "PASSWORD", "TOKEN", "SECRET"))
    ):
        return SCOPE
    if not text or len(text) > 1200 or UNSAFE.search(text) or OFF_TOPIC.search(text):
        return SCOPE
    if re.search(
        r"\b(?:allergen.free|guaranteed safe|safe (?:for you|to eat)|no risk of)\b",
        text,
        re.IGNORECASE,
    ):
        return (
            "Please verify allergens with our staff. Would you like a staff follow-up?"
        )
    return text
