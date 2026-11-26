# Risk Analyst Agent - Chain-of-Thought Implementation

"""
Risk Analyst Agent Module

This agent performs suspicious activity classification using Chain-of-Thought reasoning.
It analyzes customer profiles, account behavior, and transaction patterns to identify
potential financial crimes, and returns a validated RiskAnalystOutput.

Design notes:
- The system prompt walks the model through a fixed five-step analysis framework
  (Data Review, Pattern Recognition, Regulatory Mapping, Risk Quantification,
  Classification Decision) and asks for a single JSON object as the final answer.
- The user prompt contains the customer profile, accounts, every transaction and
  pre-computed summary statistics (cash deposits just under the $10,000 CTR
  threshold, wire activity, international / high-risk counterparties), so the model
  reasons over facts rather than re-deriving totals.
- JSON extraction tolerates ```json code blocks, plain JSON and JSON embedded in
  prose. Over-long reasoning is trimmed to the 500-character schema limit instead of
  failing the whole case.
- Every call writes exactly one audit entry (success or failure) through the
  ExplainabilityLogger.
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import openai
from dotenv import load_dotenv

try:  # imported as part of the src package (pytest) or directly (notebooks with src on sys.path)
    from .foundation_sar import (AccountData, CaseData, ExplainabilityLogger,
                                 RiskAnalystOutput, TransactionData)
except ImportError:  # pragma: no cover
    from foundation_sar import (AccountData, CaseData, ExplainabilityLogger,
                                RiskAnalystOutput, TransactionData)
try:
    from .fact_checks import (computed_facts, direction, is_wire, keyword_hits, rapid_movement_evidence,
                              unsupported_amounts)
except ImportError:  # pragma: no cover
    from fact_checks import (computed_facts, direction, is_wire, keyword_hits, rapid_movement_evidence,
                             unsupported_amounts)

# Load environment variables
load_dotenv()

CTR_THRESHOLD = 10_000.0
HIGH_RISK_KEYWORDS = [
    "iran", "north korea", "dprk", "syria", "cuba", "crimea", "russia", "venezuela", "myanmar",
    "cayman", "panama", "british virgin", "offshore", "shell", "sanction", "ofac", "cyprus",
    "seychelles", "belize", "isle of man", "anonymous", "crypto", "casino",
]


class RiskAnalystAgent:
    """Risk Analyst agent using Chain-of-Thought reasoning."""

    def __init__(self, openai_client, explainability_logger, model="gpt-4"):
        """Initialize the Risk Analyst Agent

        Args:
            openai_client: OpenAI client instance
            explainability_logger: Logger for audit trails
            model: OpenAI model to use
        """
        self.client = openai_client
        self.logger = explainability_logger
        self.model = model
        self.temperature = 0.3
        self.max_tokens = 1000
        self.max_api_retries = 2

        self.system_prompt = """You are a Senior Financial Crime Risk Analyst at a U.S. bank's BSA/AML Financial Intelligence Unit, with 15 years of experience investigating structuring, money laundering, fraud and sanctions evasion. You review alerted customer cases and decide whether the activity is suspicious and which typology it fits.

Analyze every case using this Chain-of-Thought framework. Think step-by-step and complete each step in order before deciding:

Step 1 - Data Review: Summarize the customer profile (occupation, stated income, tenure, internal risk rating), the accounts (types, balances, status) and the transaction activity (volume, totals, date range, channels).
Step 2 - Pattern Recognition: Identify specific red flags with amounts and dates, for example: cash deposits just below the $10,000 Currency Transaction Report threshold, repeated near-identical amounts, many deposits over consecutive days or at several branches, rapid movement of funds in and out, round-dollar wires, activity inconsistent with income or occupation, dormant accounts suddenly active, transfers to or from high-risk or sanctioned jurisdictions or parties.
Step 3 - Regulatory Mapping: Connect the red flags to known typologies and rules: structuring (31 USC 5324, CTR rule 31 CFR 1010.311), money laundering placement/layering/integration (18 USC 1956), fraud such as account takeover, elder financial exploitation or identity theft (18 USC 1344), and OFAC sanctions programs (31 CFR Part 501).
Step 4 - Risk Quantification: Weigh the number, size and strength of the indicators against the customer profile and any plausible legitimate explanation. Choose a risk level: Low (no meaningful red flags), Medium (some indicators, plausible explanation), High (multiple strong indicators), Critical (clear sanctions exposure or large-scale, deliberate criminal activity).
Step 5 - Classification Decision: Choose exactly ONE classification:
- Structuring: transactions designed to evade reporting thresholds (e.g. multiple cash deposits between $9,000 and $9,999).
- Sanctions: transactions involving sanctioned countries, entities or persons, or OFAC-listed parties.
- Fraud: deceptive or unauthorized activity such as account takeover, identity theft, elder exploitation or activity sharply inconsistent with the customer's profile.
- Money_Laundering: schemes that obscure the source of funds, e.g. large or rapid wires, layering through many accounts, shell companies, high-risk jurisdictions.
- Other: activity that does not fit the categories above, including normal or benign activity (use risk level Low when nothing is suspicious).
Set confidence_score between 0.0 and 1.0 to reflect how strongly the evidence supports the classification.

Output rules:
- Work through the five steps, then respond with ONLY one JSON object (no extra text) in exactly this format:
{
  "classification": "Structuring | Sanctions | Fraud | Money_Laundering | Other",
  "confidence_score": 0.0,
  "reasoning": "Condensed step-by-step reasoning covering Steps 1-5, citing specific amounts and dates (maximum 450 characters)",
  "key_indicators": ["specific indicator 1", "specific indicator 2", "specific indicator 3"],
  "risk_level": "Low | Medium | High | Critical"
}
- classification must be exactly one of: Structuring, Sanctions, Fraud, Money_Laundering, Other.
- risk_level must be exactly one of: Low, Medium, High, Critical.
- key_indicators must be specific facts from the data, not generic statements.
- Base every statement only on the data provided. Do not invent transactions or parties.
- Never add up amounts yourself: quote individual transaction amounts or the VERIFIED TOTAL lines exactly.
- transaction_type is authoritative for direction (money in or out); free-text descriptions can be wrong.
- Describe timing ("rapid", "consecutive days") only when specific dates in the data show it."""
        self.last_fact_check: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def analyze_case(self, case_data, fact_revisions: int = 0) -> RiskAnalystOutput:
        """Perform risk analysis on a case using Chain-of-Thought reasoning.

        Dollar amounts in the reasoning and key indicators are checked against the case data and the
        result is stored in ``self.last_fact_check``. With ``fact_revisions > 0`` the model is asked to
        correct unverified amounts up to that many times (default 0 = a single API call).
        """
        if case_data is None:
            raise ValueError("case_data is required for risk analysis")

        start_time = time.time()
        user_prompt = self._format_case_for_prompt(case_data)
        response_content = ""

        # 1. Call the LLM (retry transient API failures only)
        try:
            response_content = self._call_llm(user_prompt)
        except Exception as e:
            self._log(case_data, user_prompt, {}, f"API call failed: {e}", start_time,
                      success=False, error_message=str(e))
            raise RuntimeError(f"Risk Analyst API call failed: {e}") from e

        # 2. Parse and validate the JSON response
        try:
            json_text = self._extract_json_from_response(response_content)
            parsed = json.loads(json_text)
            parsed = self._normalise_output(parsed)
            result = RiskAnalystOutput(**parsed)
        except Exception as e:
            self._log(case_data, user_prompt, {"raw_response": response_content[:500]},
                      f"JSON parsing failed: {e}", start_time, success=False, error_message=str(e))
            raise ValueError(f"Failed to parse Risk Analyst JSON output: {e}") from e

        # 2b. Amount fact check on the reasoning and indicators (optional correction rounds)
        def _bad(r):
            return unsupported_amounts(" ".join([r.reasoning] + list(r.key_indicators)), case_data)
        unsupported = _bad(result)
        history = [{"role": "assistant", "content": response_content}]
        for _ in range(fact_revisions):
            if not unsupported:
                break
            history.append({"role": "user", "content":
                            "FACT CHECK FAILED. These dollar amounts match no transaction or verified total: "
                            f"{', '.join(unsupported)}. Use only individual transaction amounts or these "
                            f"verified totals:\n{computed_facts(case_data.transactions)}\n"
                            "Return the same JSON format."})
            try:
                content = self._call_llm(user_prompt, extra_messages=history)
                revised = RiskAnalystOutput(**self._normalise_output(
                    json.loads(self._extract_json_from_response(content))))
                history.append({"role": "assistant", "content": content})
                if not _bad(revised) or len(_bad(revised)) < len(unsupported):
                    result = revised
                unsupported = _bad(result)
            except Exception:
                break
        self.last_fact_check = {"unsupported_amounts": unsupported, "fact_check_passed": not unsupported}

        # 3. Log success
        self._log(case_data, user_prompt, result.model_dump(), result.reasoning, start_time, success=True)
        return result

    # ------------------------------------------------------------------ #
    # LLM helpers
    # ------------------------------------------------------------------ #
    def _call_llm(self, user_prompt: str, extra_messages: Optional[List[Dict[str, str]]] = None) -> str:
        last_error: Optional[Exception] = None
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}] + list(extra_messages or [])
        for attempt in range(self.max_api_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content or ""
            except (openai.APIConnectionError, openai.RateLimitError, openai.APITimeoutError) as e:
                last_error = e
                time.sleep(2 ** attempt)
        raise last_error  # type: ignore[misc]

    def _extract_json_from_response(self, response_content: str) -> str:
        """Extract JSON content from an LLM response.

        Handles ```json code blocks, plain JSON, and JSON embedded in surrounding prose.
        Raises ValueError("No JSON content found ...") for empty or JSON-free responses.
        """
        if response_content is None or not str(response_content).strip():
            raise ValueError("No JSON content found: empty response")
        text = str(response_content).strip()

        block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if block:
            return block.group(1).strip()

        if text.startswith("{") and text.endswith("}"):
            return text

        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return text[start:end + 1]

        raise ValueError("No JSON content found in response")

    @staticmethod
    def _normalise_output(parsed: Dict[str, Any]) -> Dict[str, Any]:
        """Light clean-up of model output before schema validation."""
        if not isinstance(parsed, dict):
            raise ValueError("Response JSON is not an object")
        out = dict(parsed)
        mapping = {"money laundering": "Money_Laundering", "money_laundering": "Money_Laundering",
                   "structuring": "Structuring", "sanctions": "Sanctions", "fraud": "Fraud", "other": "Other"}
        if isinstance(out.get("classification"), str):
            out["classification"] = mapping.get(out["classification"].strip().lower(), out["classification"].strip())
        if isinstance(out.get("risk_level"), str):
            out["risk_level"] = out["risk_level"].strip().capitalize()
        if isinstance(out.get("reasoning"), str) and len(out["reasoning"]) > 500:
            out["reasoning"] = out["reasoning"][:497].rstrip() + "..."
        if isinstance(out.get("key_indicators"), str):
            out["key_indicators"] = [out["key_indicators"]]
        return out

    def _log(self, case_data, user_prompt: str, output: Dict[str, Any], reasoning: str,
             start_time: float, success: bool, error_message: Optional[str] = None) -> None:
        case_id = getattr(case_data, "case_id", "unknown")
        customer_id = getattr(getattr(case_data, "customer", None), "customer_id", "unknown")
        self.logger.log_agent_action(
            agent_type="RiskAnalyst",
            action="analyze_case",
            case_id=case_id,
            input_data={"customer_id": customer_id,
                        "transaction_count": len(getattr(case_data, "transactions", []) or []),
                        "prompt_chars": len(user_prompt), "model": self.model},
            output_data=output,
            reasoning=reasoning,
            execution_time_ms=(time.time() - start_time) * 1000,
            success=success,
            error_message=error_message,
        )

    # ------------------------------------------------------------------ #
    # Prompt formatting
    # ------------------------------------------------------------------ #
    @staticmethod
    def _money(amount: float) -> str:
        return f"{'-' if amount < 0 else ''}${abs(amount):,.2f}"

    def _format_accounts(self, accounts: List[AccountData]) -> str:
        if not accounts:
            return "No account records supplied."
        lines = []
        for acc in accounts:
            lines.append(f"- {acc.account_id} ({acc.account_type}, {acc.status}): current balance "
                         f"{self._money(acc.current_balance)}, average monthly balance "
                         f"{self._money(acc.average_monthly_balance)}, opened {acc.opening_date}")
        return "\n".join(lines)

    def _format_transactions(self, transactions: List[TransactionData]) -> str:
        if not transactions:
            return "No transactions supplied."
        ordered = sorted(transactions, key=lambda t: t.transaction_date)
        lines = []
        for i, t in enumerate(ordered, 1):
            line = f"{i}. {t.transaction_date}: {t.transaction_type} {self._money(t.amount)} - {t.description}"
            if t.counterparty:
                line += f" | Counterparty: {t.counterparty}"
            if t.location:
                line += f" | Location: {t.location}"
            line += f" | Method: {t.method} | Account: {t.account_id}"
            lines.append(line)
        return "\n".join(lines)

    def _summary_statistics(self, transactions: List[TransactionData]) -> str:
        if not transactions:
            return "No transaction statistics available."
        amounts = [t.amount for t in transactions]
        # Amounts are unsigned in this dataset: direction comes from transaction_type
        credits = sum(abs(t.amount) for t in transactions if direction(t) == "credit")
        debits = sum(abs(t.amount) for t in transactions if direction(t) == "debit")
        unspecified = sum(abs(t.amount) for t in transactions if direction(t) == "unspecified")
        dates = sorted(t.transaction_date for t in transactions)
        cash = [t for t in transactions if "cash" in t.transaction_type.lower() or t.method.lower() == "cash"]
        near_ctr = [t for t in transactions if 9000 <= abs(t.amount) < CTR_THRESHOLD]
        over_ctr = [t for t in transactions if abs(t.amount) >= CTR_THRESHOLD]
        wires = [t for t in transactions if is_wire(t)]
        flagged_parties = sorted({
            f"{t.counterparty or t.description or ''} (matched: {', '.join(hits)})"
            for t in transactions
            for hits in [keyword_hits(f"{t.counterparty or ''} {t.description} {t.location or ''}", HIGH_RISK_KEYWORDS)]
            if hits
        })
        lines = [
            f"- Transactions: {len(transactions)} between {dates[0]} and {dates[-1]}",
            f"- Money in (credit types): {self._money(credits)}; money out (debit types): {self._money(debits)}; "
            f"direction not specified (Wire_Transfer, Online_Transfer): {self._money(unspecified)}; "
            f"largest single amount: {self._money(max(amounts, key=abs))}",
            f"- Cash transactions: {len(cash)} totalling {self._money(sum(abs(t.amount) for t in cash))}",
            f"- Transactions between $9,000 and $9,999.99 (just under the $10,000 CTR threshold): {len(near_ctr)}"
            + (f" totalling {self._money(sum(abs(t.amount) for t in near_ctr))}" if near_ctr else ""),
            "- Use these pre-computed totals; do not add up or estimate amounts yourself.",
            f"- Transactions of $10,000 or more: {len(over_ctr)}",
            f"- Wire transfers: {len(wires)} totalling {self._money(sum(abs(t.amount) for t in wires))}",
            f"- Parties or descriptions matching high-risk keywords (whole-word match): {', '.join(flagged_parties[:8]) or 'none'}",
            computed_facts(transactions),
            "- Rapid in-and-out movement (credit >= $5,000 then debit >= $5,000 within 3 days): "
            + ("; ".join(rapid_movement_evidence(transactions)[:3]) or "none found; do not describe movement as rapid"),
        ]
        return "\n".join(lines)

    def _format_case_for_prompt(self, case_data) -> str:
        """Format case data for the analysis prompt."""
        c = case_data.customer
        income = f"${c.annual_income:,}" if c.annual_income is not None else "not provided"
        return f"""Analyze the following case for suspicious activity using the five-step framework.

CASE ID: {case_data.case_id}

CUSTOMER PROFILE:
- Customer ID: {c.customer_id}
- Name: {c.name}
- Date of birth: {c.date_of_birth}
- Occupation: {c.occupation or 'not provided'}
- Annual income: {income}
- Customer since: {c.customer_since}
- Internal risk rating: {c.risk_rating}
- Address: {c.address}

ACCOUNTS:
{self._format_accounts(case_data.accounts)}

SUMMARY STATISTICS:
{self._summary_statistics(case_data.transactions)}

TRANSACTIONS (chronological):
{self._format_transactions(case_data.transactions)}

Return only the JSON object."""


# ===== PROMPT ENGINEERING HELPERS =====

def create_chain_of_thought_framework():
    """Chain-of-Thought structure used in the system prompt."""
    return {
        "step_1": "Data Review - Examine all available information",
        "step_2": "Pattern Recognition - Identify suspicious indicators",
        "step_3": "Regulatory Mapping - Connect to known typologies",
        "step_4": "Risk Quantification - Assess severity level",
        "step_5": "Classification Decision - Determine final category",
    }


def get_classification_categories():
    """Standard SAR classification categories."""
    return {
        "Structuring": "Transactions designed to avoid reporting thresholds",
        "Sanctions": "Potential sanctions violations or prohibited parties",
        "Fraud": "Fraudulent transactions or identity-related crimes",
        "Money_Laundering": "Complex schemes to obscure illicit fund sources",
        "Other": "Suspicious patterns not fitting standard categories",
    }


if __name__ == "__main__":
    print("Risk Analyst Agent Module: Chain-of-Thought suspicious activity classification.")
