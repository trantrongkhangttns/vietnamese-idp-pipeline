# app/policy.py
import json
from app.utils import parse_receipt_date
MAX_RECEIPT_AMOUNT = 500_000  # có thể đưa vào config/env sau

def check_policy(receipt, trip):
    flags = []
    if receipt.total_cost is None:
        flags.append("TOTAL_UNREADABLE")
    elif receipt.total_cost > MAX_RECEIPT_AMOUNT:
        flags.append("OVER_LIMIT")
    parsed = parse_receipt_date(receipt.timestamp_text)
    if parsed is None:
        flags.append("DATE_UNREADABLE")
    elif not (trip.start_date.date() <= parsed <= trip.end_date.date()):
        flags.append("DATE_OUT_OF_RANGE")
    if not receipt.seller:
        flags.append("MISSING_REQUIRED_FIELD")
    return flags