import os
import re
from typing import List, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

# ---- Setup ----
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

MODELS_TO_TRY = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"]


# ---- Request shape ----
class ExtractRequest(BaseModel):
    document_id: Optional[str] = None
    text: str
    schema: Optional[dict] = None  # we ignore the caller's raw JSON Schema and use our own strict one below


# ---- The exact output shape we enforce on the model ----
class LineItem(BaseModel):
    sku: str
    quantity: int
    unit_price: int


class InvoiceExtraction(BaseModel):
    vendor: str
    currency: str
    total_amount: int
    invoice_date: str
    due_in_days: int
    is_paid: bool
    priority: str
    contact_email: str
    line_items: List[LineItem]
    item_count: int


SYSTEM_INSTRUCTIONS = """You extract structured invoice data from messy free-text invoices for an ERP system.

Follow these rules exactly:

- vendor: the biller's proper name, exactly as written in the text.
- currency: the ISO 4217 code (USD, EUR, GBP, INR, JPY, etc). Infer from words or symbols:
  "euros"/"€" -> EUR, "pounds sterling"/"£" -> GBP, "₹"/"rupees" -> INR, "$"/"dollars" -> USD, "¥"/"yen" -> JPY.
- total_amount: a plain integer in the main currency unit, with NO separators, symbols, or decimals.
  The text might spell it out in words ("twelve thousand four hundred eighty" -> 12480),
  use standard grouping ("12,480" -> 12480), Indian-style grouping ("1,24,800" -> 124800),
  or a "12K" style suffix ("12K" -> 12000).
- invoice_date: normalize to ISO format YYYY-MM-DD regardless of how it's written in the text.
- due_in_days: an integer number of days derived from phrasing like "Net 30" -> 30,
  "payable within 45 days" -> 45, "due in two weeks" -> 14, "due in a month" -> 30.
- is_paid: boolean. Infer from wording: "paid in full", "payment received" -> true;
  "awaiting payment", "outstanding", "unpaid", no mention of payment -> false.
- priority: exactly one of "low", "normal", "high", "urgent", inferred from tone/wording/urgency cues.
  If nothing suggests urgency, use "normal".
- contact_email: the contact email address, always returned in lowercase.
- line_items: an array of objects, in the SAME ORDER they appear in the text, each with:
  - sku: the item code/SKU exactly as written.
  - quantity: integer quantity.
  - unit_price: integer price per unit in the main currency unit (no symbols/decimals/separators).
- item_count: the number of line items (must equal the length of the line_items array).

Be precise and consistent. Numbers must be plain integers with no formatting characters.
"""


def to_gemini_schema():
    """Structured output schema matching InvoiceExtraction exactly, so the model
    is constrained to always return valid types for every field."""
    return {
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "currency": {"type": "string"},
            "total_amount": {"type": "integer"},
            "invoice_date": {"type": "string"},
            "due_in_days": {"type": "integer"},
            "is_paid": {"type": "boolean"},
            "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
            "contact_email": {"type": "string"},
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "quantity": {"type": "integer"},
                        "unit_price": {"type": "integer"},
                    },
                    "required": ["sku", "quantity", "unit_price"],
                },
            },
            "item_count": {"type": "integer"},
        },
        "required": [
            "vendor", "currency", "total_amount", "invoice_date", "due_in_days",
            "is_paid", "priority", "contact_email", "line_items", "item_count",
        ],
    }


def normalize_date(value):
    if not value or not isinstance(value, str):
        return value
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return value
    try:
        from dateutil import parser as dateparser
        dt = dateparser.parse(value, fuzzy=True)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return value


@app.get("/")
def home():
    return {"status": "ok", "message": "Invoice Intelligence API is running"}


@app.post("/")
def extract_root(req: ExtractRequest):
    return extract(req)


@app.post("/extract")
def extract(req: ExtractRequest):
    last_error = None
    for model_name in MODELS_TO_TRY:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=req.text,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTIONS,
                    response_mime_type="application/json",
                    response_schema=to_gemini_schema(),
                ),
            )
            import json
            result = json.loads(response.text)

            # Light safety-net post-processing
            result["invoice_date"] = normalize_date(result.get("invoice_date"))
            if isinstance(result.get("contact_email"), str):
                result["contact_email"] = result["contact_email"].strip().lower()
            if isinstance(result.get("currency"), str):
                result["currency"] = result["currency"].strip().upper()
            if isinstance(result.get("priority"), str):
                result["priority"] = result["priority"].strip().lower()
            if "line_items" in result and isinstance(result["line_items"], list):
                result["item_count"] = len(result["line_items"])

            return result
        except Exception as e:
            last_error = e
            continue

    return {"error": f"extraction failed: {str(last_error)}"}
