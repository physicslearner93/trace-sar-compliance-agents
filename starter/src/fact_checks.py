"""
Deterministic fact helpers shared by both agents.

Language models are unreliable at arithmetic and can echo misleading free-text descriptions, so every
total the agents may quote is computed here in Python, and every dollar amount they write is checked
against the case data before a SAR can be filed.

Data conventions (verified against data/transactions.csv): amounts are UNSIGNED. Direction comes from
``transaction_type``; ``Wire_Transfer`` and ``Online_Transfer`` carry no direction in this dataset.
"""
import re
from typing import Dict, List

DEBIT_TYPES = {"ACH_Debit", "ATM_Withdrawal", "Debit_Purchase", "Wire_Transfer_Debit", "Cash_Withdrawal"}
CREDIT_TYPES = {"ACH_Credit", "Direct_Deposit", "Check_Deposit", "Cash_Deposit", "Wire_Transfer_Credit"}

# Regulatory thresholds may be quoted without being transactions
THRESHOLD_AMOUNTS = {10000.00, 9000.00, 9999.99}


def direction(t) -> str:
    """'debit', 'credit' or 'unspecified', from transaction_type (amounts are unsigned)."""
    if t.transaction_type in DEBIT_TYPES:
        return "debit"
    if t.transaction_type in CREDIT_TYPES:
        return "credit"
    return "unspecified"


def is_wire(t) -> bool:
    return "wire" in t.transaction_type.lower() or (t.method or "").lower() == "wire"


def is_cash(t) -> bool:
    return "cash" in t.transaction_type.lower() or (t.method or "").lower() == "cash"


def money(x: float) -> str:
    return f"${abs(x):,.2f}"


def fact_groups(txns) -> Dict[str, list]:
    """Transaction groups whose totals are verified facts the agents may quote."""
    groups = {
        "near_ctr_cash": [t for t in txns if 9000 <= abs(t.amount) < 10000 and is_cash(t)],
        "all_wires": [t for t in txns if is_wire(t)],
        "incoming_wires": [t for t in txns if is_wire(t) and direction(t) == "credit"],
        "outgoing_wires": [t for t in txns if is_wire(t) and direction(t) == "debit"],
        "cash": [t for t in txns if "cash" in t.transaction_type.lower() or (t.method or "").lower() == "cash"],
        "credits": [t for t in txns if direction(t) == "credit"],
        "debits": [t for t in txns if direction(t) == "debit"],
        "all_activity": list(txns),
    }
    by_day: Dict[str, list] = {}
    for t in groups["outgoing_wires"]:
        by_day.setdefault(t.transaction_date, []).append(t)
    for day, g in by_day.items():
        if len(g) > 1:
            groups[f"outgoing_wires_on_{day}"] = g
    return groups


def computed_facts(txns) -> str:
    """One line per non-empty group: count, total, first and last date (the only totals agents may quote)."""
    lines = []
    for label, g in fact_groups(txns).items():
        if not g:
            continue
        dates = sorted(t.transaction_date for t in g)
        locs = sorted({t.location for t in g if t.location})
        loc = f"; locations: {', '.join(locs[:6])}" if label == "near_ctr_cash" and locs else ""
        scope = " (ENTIRE case period; if quoted, state these dates)" if label == "all_activity" else ""
        lines.append(f"- VERIFIED TOTAL ({label.replace('_', ' ')}{scope}): {len(g)} transactions, "
                     f"{money(sum(abs(t.amount) for t in g))}, {dates[0]} to {dates[-1]}{loc}")
    return "\n".join(lines) if lines else "- VERIFIED TOTALS: none"


def unsupported_amounts(text: str, case_data) -> List[str]:
    """Every dollar amount in ``text`` that matches no transaction, account balance or verified total.

    Only the regulatory threshold values ($9,000, $9,999.99, $10,000) are exempt.
    """
    if case_data is None or not text:
        return []
    txns = list(getattr(case_data, "transactions", []) or [])
    known = {round(abs(t.amount), 2) for t in txns}
    for a in getattr(case_data, "accounts", []) or []:
        known.add(round(abs(a.current_balance), 2))
        known.add(round(abs(a.average_monthly_balance), 2))
    for g in fact_groups(txns).values():
        if g:
            known.add(round(sum(abs(t.amount) for t in g), 2))
    by_acct: Dict[str, list] = {}
    for t in txns:
        by_acct.setdefault(t.account_id, []).append(t)
    for g in by_acct.values():
        known.add(round(sum(abs(t.amount) for t in g), 2))
    income = getattr(case_data.customer, "annual_income", None)
    if income:
        known.add(round(float(income), 2))
    bad = []
    for m in re.finditer(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)(\s?[kKmM]\b)?", text):
        try:
            val = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if m.group(2):
            val *= 1_000 if m.group(2).strip().lower() == "k" else 1_000_000
        val = round(val, 2)
        if val in THRESHOLD_AMOUNTS:
            continue
        if not any(abs(val - k) <= 0.01 for k in known):
            bad.append(m.group(0).strip())
    return bad


def keyword_hits(text: str, keywords) -> List[str]:
    """Whole-word keyword matches (so 'iran' does not match 'Orr-Miranda')."""
    low = (text or "").lower()
    return [k for k in keywords if re.search(r"(?<![a-z])" + re.escape(k.lower()) + r"(?![a-z])", low)]


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]


def date_mentioned(text: str, iso: str) -> bool:
    """True if an ISO date (YYYY-MM-DD) appears in text as ISO or as 'Month D'."""
    if not text or not iso:
        return False
    if iso in text:
        return True
    y, m, d = iso.split("-")
    return re.search(rf"{MONTHS[int(m) - 1]}\s+0?{int(d)}\b", text.lower()) is not None


def rapid_movement_evidence(txns, max_days: int = 3, min_amount: float = 5000.0) -> List[str]:
    """Inflows of at least min_amount followed by an outflow within max_days (the only basis for 'rapid')."""
    from datetime import date
    def d(t):
        return date.fromisoformat(t.transaction_date)
    ins = [t for t in txns if direction(t) == "credit" and abs(t.amount) >= min_amount]
    outs = [t for t in txns if direction(t) == "debit" and abs(t.amount) >= min_amount]
    ev = []
    for i in ins:
        for o in outs:
            if 0 <= (d(o) - d(i)).days <= max_days:
                ev.append(f"{money(i.amount)} in on {i.transaction_date}, {money(o.amount)} out on {o.transaction_date}")
    return ev


def unsupported_claims(text: str, case_data) -> List[str]:
    """Wording checks the amount matcher cannot do: period of the all-activity total, and 'rapid' claims."""
    if case_data is None or not text:
        return []
    txns = list(case_data.transactions)
    issues = []
    if txns:
        total = money(sum(abs(t.amount) for t in txns))
        dates = sorted(t.transaction_date for t in txns)
        if total in text and not (date_mentioned(text, dates[0]) and date_mentioned(text, dates[-1])):
            issues.append(f"all-activity total {total} quoted without its full period {dates[0]} to {dates[-1]}")
    if re.search(r"\brapid", text.lower()) and not rapid_movement_evidence(txns):
        issues.append("'rapid' movement claimed but no inflow followed by an outflow within 3 days exists")
    return issues


# ---------------------------------------------------------------------------------------------- #
# Pre-filing validation (resubmission): dates, counts, citations, history claims, flagged activity
# ---------------------------------------------------------------------------------------------- #
from datetime import date as _date

NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
                "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
                "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}

_MONTH_RE = "|".join(MONTHS)


def date_issues(text: str, case_data) -> List[str]:
    """Every date written in ``text`` must be a real calendar date that matches a transaction date.

    Recognised forms: 2024-03-05, March 5, March 5, 2024. 'January 99, 1900' fails (not a real date), and
    a real date with no transaction on it fails too, so the narrative cannot cite activity that never happened.
    """
    if case_data is None or not text:
        return []
    valid_days = {t.transaction_date for t in case_data.transactions}
    profile_days = {str(getattr(case_data.customer, "customer_since", "") or "")[:10]}
    profile_days |= {str(getattr(a, "opening_date", "") or "")[:10] for a in getattr(case_data, "accounts", []) or []}
    years = sorted({int(d[:4]) for d in valid_days})
    valid_days = valid_days | {d for d in profile_days if d}
    issues = []
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text):
        mo, d, y = (int(g) for g in m.groups())
        try:
            iso = _date(y, mo, d).isoformat()
        except ValueError:
            issues.append(f"invalid date '{m.group(0)}'")
            continue
        if iso not in valid_days:
            issues.append(f"date {m.group(0)} matches no transaction in the case")
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text):
        y, mo, d = (int(g) for g in m.groups())
        try:
            iso = _date(y, mo, d).isoformat()
        except ValueError:
            issues.append(f"invalid date '{m.group(0)}'")
            continue
        if iso not in valid_days:
            issues.append(f"date {iso} matches no transaction in the case")
    for m in re.finditer(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", text.lower()):
        mo = MONTHS.index(m.group(1)) + 1
        d = int(m.group(2))
        cand_years = [int(m.group(3))] if m.group(3) else (years or [2000])
        ok_real = ok_match = False
        for y in cand_years:
            try:
                iso = _date(y, mo, d).isoformat()
            except ValueError:
                continue
            ok_real = True
            ok_match = ok_match or iso in valid_days
        if not ok_real:
            issues.append(f"invalid date '{m.group(0)}'")
        elif not ok_match:
            issues.append(f"date '{m.group(0)}' matches no transaction in the case")
    return issues


# Words that name a kind of transaction, and how to count that kind in the case data
_COUNT_KINDS = {
    "deposit": lambda t: direction(t) == "credit" and "deposit" in t.transaction_type.lower(),
    "withdrawal": lambda t: "withdrawal" in t.transaction_type.lower(),
    "wire": lambda t: is_wire(t),
    "transfer": lambda t: "transfer" in t.transaction_type.lower(),
    "credit": lambda t: direction(t) == "credit",
    "debit": lambda t: direction(t) == "debit",
    "transaction": lambda t: True,
}


def amount_date_issues(text: str, case_data) -> List[str]:
    """'$9,100.00 on March 4' must describe a transaction of that amount on that date."""
    if case_data is None or not text:
        return []
    pairs = {(round(abs(t.amount), 2), t.transaction_date) for t in case_data.transactions}
    years = sorted({int(t.transaction_date[:4]) for t in case_data.transactions}) or [2000]
    issues = []
    pat = (r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)[^$.;]{0,25}?\bon\s+(?:(\d{4}-\d{2}-\d{2})|(" + _MONTH_RE
           + r")\s+(\d{1,2})(?:,?\s+(\d{4}))?)")
    for m in re.finditer(pat, text, re.IGNORECASE):
        try:
            val = round(float(m.group(1).replace(",", "")), 2)
        except ValueError:
            continue
        if val in THRESHOLD_AMOUNTS:
            continue
        if m.group(2):
            isos = [m.group(2)]
        else:
            mo, d = MONTHS.index(m.group(3).lower()) + 1, int(m.group(4))
            isos = []
            for y in ([int(m.group(5))] if m.group(5) else years):
                try:
                    isos.append(_date(y, mo, d).isoformat())
                except ValueError:
                    pass
        singles = {a for a, _ in pairs}
        if val in singles and not any((val, iso) in pairs for iso in isos):
            issues.append(f"amount ${val:,.2f} is not a transaction on {m.group(0).split(' on ')[-1]}")
    return issues


def _sentence_dates(sent: str, years) -> List[str]:
    out = []
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", sent):
        try:
            out.append(_date(*(int(g) for g in m.groups())).isoformat())
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", sent):
        mo, d, y = (int(g) for g in m.groups())
        try:
            out.append(_date(y, mo, d).isoformat())
        except ValueError:
            pass
    for m in re.finditer(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", sent.lower()):
        mo, d = MONTHS.index(m.group(1)) + 1, int(m.group(2))
        for y in ([int(m.group(3))] if m.group(3) else years):
            try:
                out.append(_date(y, mo, d).isoformat())
            except ValueError:
                pass
    return out


def sentence_date_issues(text: str, case_data) -> List[str]:
    """In each sentence that names both an individual transaction amount and dates, that transaction must fall
    on one of those dates or inside the range they span ("from July 22 to July 25"), whatever the word order."""
    if case_data is None or not text:
        return []
    txns = list(case_data.transactions)
    years = sorted({int(t.transaction_date[:4]) for t in txns}) or [2000]
    issues = []
    for sent in re.split(r"(?<!\d)[.;!?](?!\d)", text):
        dates = _sentence_dates(sent, years)
        if not dates:
            continue
        lo, hi = min(dates), max(dates)
        for m in re.finditer(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)", sent):
            try:
                val = round(float(m.group(1).replace(",", "")), 2)
            except ValueError:
                continue
            same = [t for t in txns if abs(round(abs(t.amount), 2) - val) <= 0.01]
            if val in THRESHOLD_AMOUNTS or not same:
                continue   # not an individual transaction amount (totals are checked elsewhere)
            if not any(t.transaction_date in dates or lo <= t.transaction_date <= hi for t in same):
                issues.append(f"${val:,.2f} is described with date(s) {', '.join(sorted(set(dates)))} "
                              f"but that transaction is dated {', '.join(sorted({t.transaction_date for t in same}))}")
    return issues


def count_issues(text: str, case_data) -> List[str]:
    """'four deposits', '90 transactions' and similar counts must match a count found in the case data.

    A count is accepted if it equals the number of transactions of that kind in the whole case, in one
    account, or inside one verified fact group (for example the near-threshold cash deposits).
    """
    if case_data is None or not text:
        return []
    txns = list(case_data.transactions)
    by_acct: Dict[str, list] = {}
    for t in txns:
        by_acct.setdefault(t.account_id, []).append(t)
    pools = [txns] + list(by_acct.values()) + [g for g in fact_groups(txns).values() if g]
    issues = []
    # a count is a bare number: not part of a dollar amount, decimal, date or ID (e.g. "$10,000" is not "000")
    pattern = (r"(?<![\d,.$/_-])\b(\d{1,3}(?:,\d{3})+|\d{1,6}|" + "|".join(NUMBER_WORDS) + r")(?![\d./]|,\d)\s+(?:[a-z\-]+\s+){0,3}?("
               + "|".join(_COUNT_KINDS) + r")s?\b")
    for m in re.finditer(pattern, text.lower()):
        raw, kind = m.group(1), m.group(2)
        n = NUMBER_WORDS[raw] if raw in NUMBER_WORDS else int(raw.replace(",", ""))
        pred = _COUNT_KINDS[kind]
        phrase = m.group(0)
        # a qualifier between the number and the noun ("four cash deposits") narrows the pool
        if "cash" in phrase:
            base = pred
            pred = lambda t, base=base: base(t) and is_cash(t)
        counts = {sum(1 for t in g if pred(t)) for g in pools} - {0}
        if n not in counts:
            issues.append(f"count '{m.group(0)}' does not match the case records")
    return issues


# Complete regulatory references the agents may cite, with the activity each one supports
CITATION_RULES = [
    (r"\b31\s*C\.?F\.?R\.?\s*(?:§\s*)?1020\.320\b", "31 CFR 1020.320", "sar_rule"),
    (r"\b12\s*C\.?F\.?R\.?\s*(?:§\s*)?21\.11\b", "12 CFR 21.11", "sar_rule"),
    (r"\b31\s*U\.?S\.?C\.?\s*(?:§\s*)?5318\s*\(g\)", "31 USC 5318(g)", "sar_rule"),
    (r"\b31\s*U\.?S\.?C\.?\s*(?:§\s*)?5324\b", "31 USC 5324", "Structuring"),
    (r"\b31\s*U\.?S\.?C\.?\s*(?:§\s*)?5313\b", "31 USC 5313", "Structuring"),
    (r"\b31\s*C\.?F\.?R\.?\s*(?:§\s*)?1010\.311\b", "31 CFR 1010.311", "Structuring"),
    (r"\b31\s*C\.?F\.?R\.?\s*(?:§\s*)?1010\.314\b", "31 CFR 1010.314", "Structuring"),
    (r"\b18\s*U\.?S\.?C\.?\s*(?:§\s*)?1956\b", "18 USC 1956", "Money_Laundering"),
    (r"\b18\s*U\.?S\.?C\.?\s*(?:§\s*)?1957\b", "18 USC 1957", "Money_Laundering"),
    (r"\b18\s*U\.?S\.?C\.?\s*(?:§\s*)?1344\b", "18 USC 1344", "Fraud"),
    (r"\b18\s*U\.?S\.?C\.?\s*(?:§\s*)?1343\b", "18 USC 1343", "Fraud"),
    (r"\b31\s*C\.?F\.?R\.?\s*(?:§\s*)?(?:Part\s*)?501\b", "31 CFR Part 501", "Sanctions"),
    (r"\b50\s*U\.?S\.?C\.?\s*(?:§\s*)?1705\b", "50 USC 1705", "Sanctions"),
]

CLASSIFICATION_CITATIONS = {
    "Structuring": "31 USC 5324 (structuring transactions to evade reporting)",
    "Money_Laundering": "18 USC 1956 (laundering of monetary instruments)",
    "Fraud": "18 USC 1344 (bank fraud)",
    "Sanctions": "50 USC 1705 (IEEPA penalties) and 31 CFR Part 501 (OFAC reporting)",
}


_SUBSECTION = r"(?:\s?\([a-z]\)(?:\([1-9]\))?(?:\([ivx]+\))?)?"
_ANY_REF = re.compile(r"\b\d+\s*(?:U\.?\s?S\.?\s?C\.?|C\.?\s?F\.?\s?R\.?)\s*(?:\u00a7+\s*)?(?:Part\s*)?\d+(?:\.\d+)*(?:\s?\([A-Za-z0-9]{1,5}\))*",
                     re.IGNORECASE)
_BARE_SECTION = re.compile(r"(?<![\d.,$])\b\d{3,4}\.\d{2,3}\b(?!\.\d)")
TOPIC_WORDS = {"Structuring": ("structur",), "Money_Laundering": ("launder",), "Fraud": ("fraud",),
               "Sanctions": ("sanction", "ofac", "ieepa")}


def citation_ids(text: str) -> List[tuple]:
    """(normalized id, topic) for every complete reference found in text."""
    return [(cid, topic) for pat, cid, topic in CITATION_RULES if re.search(pat, text or "", re.IGNORECASE)]


def _unknown_refs(text: str) -> List[str]:
    """References that look like a CFR/USC cite but are not exactly a recognised one (e.g. 1020.320.999)."""
    bad = []
    for m in _ANY_REF.finditer(text or ""):
        ref = m.group(0)
        if not any(re.fullmatch(pat.replace(r"\b", "") + _SUBSECTION, ref.strip(), re.IGNORECASE)
                   for pat, _, _ in CITATION_RULES):
            bad.append(ref)
    covered = [m.span() for m in _ANY_REF.finditer(text or "")]
    for m in _BARE_SECTION.finditer(text or ""):
        if not any(a <= m.start() < b for a, b in covered):
            bad.append(m.group(0) + " (section number without its title, e.g. 31 CFR)")
    return bad


def citation_issues(citations, classification: str, narrative: str = "") -> List[str]:
    """Each citation must be a complete, recognised reference and must support the classified activity.

    'fake 1020.320' fails (no title), a money-laundering statute on a structuring case fails, and the list
    must hold the SAR filing rule plus at least one reference for the classification. Statutes named in the
    narrative are held to the same rule, and only a Money_Laundering case may describe laundering.
    """
    issues, topics = [], set()
    if isinstance(citations, str):
        citations = [citations]
    if not isinstance(citations, (list, tuple)):
        return [f"citations must be a list, got {type(citations).__name__}"]
    for c in citations:
        c = str(c)
        ids = citation_ids(c)
        unknown = _unknown_refs(c)
        if not ids or unknown:
            issues.append(f"citation '{c}' is not a complete, recognised regulatory reference"
                          + (f" ({', '.join(unknown)})" if unknown else ""))
            continue
        for cid, topic in ids:
            topics.add(topic)
            if topic not in ("sar_rule", classification):
                issues.append(f"citation {cid} ({topic}) does not match the {classification} activity")
        low = c.lower()
        for other, words in TOPIC_WORDS.items():
            if other != classification and any(w in low for w in words):
                issues.append(f"citation '{c}' describes {other} but the case is {classification}")
    if "sar_rule" not in topics:
        issues.append("citations do not include the SAR filing rule 31 CFR 1020.320")
    if classification in CLASSIFICATION_CITATIONS and classification not in topics:
        issues.append(f"no citation supports the {classification} classification "
                      f"(expected {CLASSIFICATION_CITATIONS[classification]})")
    for cid, topic in citation_ids(narrative):
        if topic not in ("sar_rule", classification):
            issues.append(f"narrative names {cid} ({topic}) for {classification} activity")
    for ref in _unknown_refs(narrative):
        issues.append(f"narrative contains an incomplete or unrecognised reference: {ref}")
    low = (narrative or "").lower()
    if classification != "Money_Laundering" and re.search(r"(?<!no evidence of )(?<!not )\bmoney launder", low):
        issues.append(f"narrative describes money laundering but the case is classified {classification}")
    return issues


HISTORY_CLAIM_RE = re.compile(
    r"\b(prior(?! to)|previous(?:ly)?|historical(?:ly)?|history|minimal|no record of|never before|first[- ]time|"
    r"typical(?:ly)?|usual(?:ly)?|normally|ordinarily|out of character|baseline|deviat\w*|departure from|"
    r"(?:his|her|their|the customer's) (?:profile|pattern) (?:does|do|did) not)\b")


def history_claims(text: str) -> List[str]:
    """Claims about the customer's past behaviour. The case data holds no history baseline, so none is allowed."""
    return [f"unsupported claim about customer history: '{m.group(0)}'"
            for m in HISTORY_CLAIM_RE.finditer((text or "").lower())]


def account_scope_issues(text: str, case_data) -> List[str]:
    """A whole-case total quoted for a multi-account customer must say it covers all the accounts."""
    if case_data is None or not text:
        return []
    accts = {t.account_id for t in case_data.transactions}
    if len(accts) < 2:
        return []
    total = money(sum(abs(t.amount) for t in case_data.transactions))
    if total in text and not re.search(r"\b(across|all|combined)\b[^.]{0,60}\baccounts\b", text.lower()):
        return [f"all-activity total {total} covers {len(accts)} accounts but is not labelled as such"]
    return []


def account_facts(case_data) -> str:
    """Per-account totals, so a total quoted for one named account is that account's own figure."""
    by_acct: Dict[str, list] = {}
    for t in case_data.transactions:
        by_acct.setdefault(t.account_id, []).append(t)
    lines = []
    for acct, g in sorted(by_acct.items()):
        dates = sorted(t.transaction_date for t in g)
        lines.append(f"- VERIFIED TOTAL (account {acct} ONLY): {len(g)} transactions, "
                     f"{money(sum(abs(t.amount) for t in g))}, {dates[0]} to {dates[-1]}")
    if len(by_acct) > 1:
        lines.append(f"- The all-activity total covers ALL {len(by_acct)} accounts combined; if quoted, say "
                     f"'across all {len(by_acct)} accounts'.")
    return "\n".join(lines)


def narrative_transactions(text: str, case_data) -> list:
    """The transactions the narrative actually describes, found from its dollar amounts.

    A quoted verified-group total pulls in that group's transactions; an individual amount pulls in the
    transaction with that amount (preferring one whose date the narrative also names). The SAR's
    suspicious-activity block is computed from these transaction IDs, so it always agrees with the narrative.
    """
    if case_data is None or not text:
        return []
    txns = list(case_data.transactions)
    whole = round(sum(abs(t.amount) for t in txns), 2)
    by_acct: Dict[str, list] = {}
    for t in txns:
        by_acct.setdefault(t.account_id, []).append(t)
    acct_totals = {round(sum(abs(t.amount) for t in g), 2) for g in by_acct.values()}
    groups = [g for k, g in fact_groups(txns).items() if g and k != "all_activity" and len(g) > 1]
    chosen: Dict[str, object] = {}
    for m in re.finditer(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)", text):
        try:
            val = round(float(m.group(1).replace(",", "")), 2)
        except ValueError:
            continue
        if val in THRESHOLD_AMOUNTS or abs(val - whole) <= 0.01:
            continue   # thresholds and the whole-case total are reported in the case summary instead
        hit = [g for g in groups if abs(round(sum(abs(t.amount) for t in g), 2) - val) <= 0.01]
        if hit:
            for t in min(hit, key=len):
                chosen[t.transaction_id] = t
            continue
        if any(abs(val - a) <= 0.01 for a in acct_totals):
            continue   # an account-level total: shown in the case summary per account
        same = [t for t in txns if abs(round(abs(t.amount), 2) - val) <= 0.01]
        dated = [t for t in same if date_mentioned(text, t.transaction_date)]
        for t in (dated or same[:1]):
            chosen[t.transaction_id] = t
    return sorted(chosen.values(), key=lambda t: (t.transaction_date, t.transaction_id))


HIGH_RISK_TERMS = ["offshore", "cayman", "panama", "iran", "russia", "syria", "north korea", "cuba",
                   "venezuela", "shell", "crypto", "cyprus", "belize", "seychelles", "sanction"]


def pattern_transactions(classification: str, case_data, narrative: str = "") -> list:
    """Transactions behind the flagged pattern, chosen from the data by classification.

    Structuring: cash transactions of $9,000 to $9,999.99. Money_Laundering: inflows of at least $5,000
    followed by an outflow within 3 days, with those outflows. Sanctions: transactions naming a high-risk
    party or place. Otherwise (Fraud/Other, or no pattern found) the transactions the narrative cites.
    """
    txns = list(case_data.transactions)
    picked = []
    if classification == "Structuring":
        picked = fact_groups(txns)["near_ctr_cash"]
    elif classification == "Money_Laundering":
        from datetime import date
        ins = [t for t in txns if direction(t) == "credit" and abs(t.amount) >= 5000]
        outs = [t for t in txns if direction(t) == "debit" and abs(t.amount) >= 5000]
        keep = {}
        for i in ins:
            for o in outs:
                if 0 <= (date.fromisoformat(o.transaction_date) - date.fromisoformat(i.transaction_date)).days <= 3:
                    keep[i.transaction_id], keep[o.transaction_id] = i, o
        picked = list(keep.values())
    elif classification == "Sanctions":
        picked = [t for t in txns if keyword_hits(f"{t.counterparty or ''} {t.location or ''} {t.description or ''}",
                                                  HIGH_RISK_TERMS)]
    if not picked:
        picked = narrative_transactions(narrative, case_data)
    return sorted(picked, key=lambda t: (t.transaction_date, t.transaction_id))


def activity_block(txns) -> Dict[str, object]:
    """Count, total, period and IDs of a list of transactions."""
    if not txns:
        return {"transaction_ids": [], "transaction_count": 0, "total_amount": 0.0, "activity_period": None}
    dates = sorted(t.transaction_date for t in txns)
    return {"transaction_ids": [t.transaction_id for t in txns], "transaction_count": len(txns),
            "total_amount": round(sum(abs(t.amount) for t in txns), 2),
            "activity_period": {"start": dates[0], "end": dates[-1]}}


def prefiling_issues(narrative: str, citations, classification: str, case_data) -> Dict[str, List[str]]:
    """All deterministic pre-filing checks in one place; any non-empty list holds the draft."""
    return {
        "date_issues": (date_issues(narrative, case_data) + amount_date_issues(narrative, case_data)
                        + sentence_date_issues(narrative, case_data)),
        "count_issues": count_issues(narrative, case_data),
        "citation_issues": citation_issues(citations, classification, narrative),
        "history_claims": history_claims(narrative),
        "account_scope_issues": account_scope_issues(narrative, case_data),
    }
