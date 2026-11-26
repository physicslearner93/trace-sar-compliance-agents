# Compliance Officer Agent - ReACT Implementation

"""
Compliance Officer Agent Module

This agent generates regulatory-compliant SAR narratives using ReACT prompting.
It takes the Risk Analyst's findings and the case facts and produces a concise
narrative for FinCEN submission, with regulatory citations and a completeness check.

Design notes:
- The system prompt separates a REASONING phase (review findings, map requirements,
  identify who/what/when/where/why, plan structure) from an ACTION phase (draft the
  narrative of 120 words or fewer, cite regulations, self-check completeness).
- Hard limits are enforced in code, not only in the prompt: if the first draft is
  longer than 120 words the agent asks the model once to shorten it, and raises
  ValueError("... exceeds 120 word limit ...") if the limit is still exceeded.
- _validate_narrative_compliance() checks word count and required elements; the
  results are written to the audit log for examiners.
- Every successful call writes exactly one audit entry.
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import openai
from dotenv import load_dotenv

try:
    from .foundation_sar import (CaseData, ComplianceOfficerOutput, ExplainabilityLogger,
                                 RiskAnalystOutput, TransactionData)
except ImportError:  # pragma: no cover
    from foundation_sar import (CaseData, ComplianceOfficerOutput, ExplainabilityLogger,
                                RiskAnalystOutput, TransactionData)
try:
    from .fact_checks import (CLASSIFICATION_CITATIONS, account_facts, computed_facts, direction,
                              prefiling_issues, rapid_movement_evidence, unsupported_amounts, unsupported_claims)
except ImportError:  # pragma: no cover
    from fact_checks import (CLASSIFICATION_CITATIONS, account_facts, computed_facts, direction,
                             prefiling_issues, rapid_movement_evidence, unsupported_amounts, unsupported_claims)

# Load environment variables
load_dotenv()

WORD_LIMIT = 120
MAX_TXNS_IN_PROMPT = 25
MAX_FACT_REVISIONS = 2   # revision attempts when the narrative contains unverified dollar amounts


class ComplianceOfficerAgent:
    """Compliance Officer agent using the ReACT prompting framework."""

    def __init__(self, openai_client, explainability_logger, model="gpt-4"):
        """Initialize the Compliance Officer Agent

        Args:
            openai_client: OpenAI client instance
            explainability_logger: Logger for audit trails
            model: OpenAI model to use
        """
        self.client = openai_client
        self.logger = explainability_logger
        self.model = model
        self.temperature = 0.2
        self.max_tokens = 800
        self.max_api_retries = 2
        self.last_validation: Dict[str, Any] = {}

        self.system_prompt = """You are a Senior BSA/AML Compliance Officer at a U.S. financial institution. You write Suspicious Activity Report (SAR) narratives for filing with FinCEN, and your narratives are reviewed by bank examiners, so they must be factual, objective, concise and complete.

Use the ReACT framework: complete the REASONING phase, then the ACTION phase.

REASONING phase (think before writing):
1. Review the Risk Analyst's findings: classification, confidence, risk level, key indicators and reasoning.
2. Assess the regulatory requirements: the narrative must answer WHO (subject name and customer ID), WHAT (instruments, transaction types and dollar amounts), WHEN (dates or date range), WHERE (accounts, branches, channels or locations) and WHY (the specific red flags that make the activity suspicious).
3. Identify the compliance elements to include: total and individual amounts, the suspicious pattern, the SAR filing rule 31 CFR 1020.320 under the Bank Secrecy Act, and ONLY the law that matches the Risk Analyst's classification: 31 USC 5324 for Structuring, 18 USC 1956 for Money_Laundering, 18 USC 1344 for Fraud, 50 USC 1705 (IEEPA) and 31 CFR Part 501 (OFAC) for Sanctions. Never cite a statute for activity the facts do not support (for example, do not call structuring "money laundering" or cite 18 USC 1956 on a structuring case).
4. Plan the narrative structure: subject and accounts, then activity and amounts with dates, then why it is suspicious.

ACTION phase (write the output):
1. Draft the narrative in 120 words or fewer (strict word limit; aim for 80 to 110 words), in the third person, using regulatory terminology such as "suspicious activity", "Bank Secrecy Act", "currency transaction reporting threshold" or "money laundering" where relevant.
2. Include specific facts from the case (names, customer ID, dollar amounts, dates). Do not invent facts, parties, amounts, dates or counts, and do not speculate beyond the evidence. Every date must be a transaction date shown in the case, and every count (for example "four deposits") must match the transactions listed.
   Do not make claims about the customer's past behaviour ("prior", "previously", "minimal", "history of", "unusual for this customer"): the case data has no history baseline. Ground the suspicion only in the observed transactions.
   When you quote an account-level total, use that account's own VERIFIED TOTAL. Quote the all-activity total only as "across all N accounts".
3. Reference the suspicious activity pattern identified by the Risk Analyst.
4. List the regulatory citations that apply.
5. Self-check completeness: set completeness_check to true only if the narrative covers who, what, when, where and why and is within the word limit.

Respond with ONLY one JSON object (no extra text) in exactly this format:
{
  "narrative": "SAR narrative of 120 words or fewer",
  "narrative_reasoning": "Brief explanation of the REASONING phase and how the narrative was constructed (maximum 400 characters)",
  "regulatory_citations": ["31 CFR 1020.320 (BSA SAR filing)", "the statute matching the classification, written in full, e.g. 31 USC 5324"],
  "completeness_check": true
}"""

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def generate_compliance_narrative(self, case_data, risk_analysis,
                                      fact_revisions: int = 0) -> ComplianceOfficerOutput:
        """Generate a regulatory-compliant SAR narrative using the ReACT framework.

        Every dollar amount in the narrative is checked against the case data and the result is stored in
        ``self.last_validation``. With ``fact_revisions > 0`` (the production workflow uses
        MAX_FACT_REVISIONS) the model is asked to correct unverified amounts up to that many times;
        the default of 0 keeps a single API call.
        """
        if case_data is None or risk_analysis is None:
            raise ValueError("case_data and risk_analysis are required to generate a narrative")

        start_time = time.time()
        user_prompt = self._build_user_prompt(case_data, risk_analysis)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # 1. First draft
        try:
            response_content = self._call_llm(messages)
        except Exception as e:
            self._log(case_data, risk_analysis, {}, f"API call failed: {e}", start_time,
                      success=False, error_message=str(e))
            raise RuntimeError(f"Compliance Officer API call failed: {e}") from e

        try:
            parsed = self._parse(response_content)
        except Exception as e:
            self._log(case_data, risk_analysis, {"raw_response": response_content[:500]},
                      f"JSON parsing failed: {e}", start_time, success=False, error_message=str(e))
            raise ValueError(f"Failed to parse Compliance Officer JSON output: {e}") from e

        # 2. Enforce the word limit (one revision attempt)
        word_count = len(str(parsed.get("narrative", "")).split())
        if word_count > WORD_LIMIT:
            messages += [
                {"role": "assistant", "content": response_content},
                {"role": "user", "content": f"The narrative has {word_count} words, which exceeds the "
                                            f"{WORD_LIMIT}-word limit. Rewrite it in {WORD_LIMIT - 20} words or "
                                            f"fewer, keeping who/what/when/where/why. Return the same JSON format."},
            ]
            try:
                revised = self._parse(self._call_llm(messages))
                parsed = revised
                word_count = len(str(parsed.get("narrative", "")).split())
            except Exception:
                pass  # keep the first draft; the limit check below decides
        if word_count > WORD_LIMIT:
            msg = f"Narrative exceeds 120 word limit ({word_count} words)"
            self._log(case_data, risk_analysis, {"word_count": word_count}, msg, start_time,
                      success=False, error_message=msg)
            raise ValueError(msg)

        # 2b. Fact guardrail: every dollar amount, date, count and citation must be supported by the case data
        unsupported = self._unsupported_amounts(str(parsed.get("narrative", "")), case_data)
        problems = self._draft_problems(parsed, case_data, risk_analysis, unsupported)
        for _ in range(fact_revisions):
            if not problems:
                break
            messages += [
                {"role": "assistant", "content": json.dumps(parsed)},
                {"role": "user", "content": "PRE-FILING CHECK FAILED:\n- " + "\n- ".join(problems) + "\n"
                                            "Do not copy totals from the analyst reasoning. Verified totals you may use:\n"
                                            f"{self._computed_facts(case_data.transactions)}\n{account_facts(case_data)}\n"
                                            "Otherwise cite individual transaction amounts and dates only. Required "
                                            "citations: 31 CFR 1020.320 and "
                                            f"{CLASSIFICATION_CITATIONS.get(risk_analysis.classification, 'no statute')}. "
                                            f"Rewrite the narrative within {WORD_LIMIT} words. Return the same JSON format."},
            ]
            try:
                revised = self._parse(self._call_llm(messages))
                complete = all(k in revised for k in ("narrative", "narrative_reasoning", "regulatory_citations",
                                                       "completeness_check"))
                if complete and len(str(revised.get("narrative", "")).split()) <= WORD_LIMIT:
                    parsed = revised   # keep the earlier usable draft if the revision is incomplete
            except Exception:
                break
            unsupported = self._unsupported_amounts(str(parsed.get("narrative", "")), case_data)
            problems = self._draft_problems(parsed, case_data, risk_analysis, unsupported)

        # 3. Validate against the schema
        try:
            if isinstance(parsed.get("narrative_reasoning"), str) and len(parsed["narrative_reasoning"]) > 500:
                parsed["narrative_reasoning"] = parsed["narrative_reasoning"][:497].rstrip() + "..."
            if isinstance(parsed.get("regulatory_citations"), str):
                parsed["regulatory_citations"] = [parsed["regulatory_citations"]]
            result = ComplianceOfficerOutput(**parsed)
        except Exception as e:
            self._log(case_data, risk_analysis, {"parsed": str(parsed)[:500]},
                      f"JSON parsing failed: schema validation error {e}", start_time,
                      success=False, error_message=str(e))
            raise ValueError(f"Failed to parse Compliance Officer JSON output: {e}") from e

        validation = self._validate_narrative_compliance(result.narrative, case_data, risk_analysis)
        cites = [c for c in result.regulatory_citations if str(c).strip()]
        validation["has_citations"] = bool(cites)
        validation["cites_sar_rule"] = any("1020.320" in str(c) for c in cites)
        claims = unsupported_claims(result.narrative, case_data)
        validation["unsupported_claims"] = claims
        pre = prefiling_issues(result.narrative, cites, risk_analysis.classification, case_data)
        validation.update(pre)
        validation["prefiling_passed"] = not any(pre.values())
        validation["ready_to_file"] = (validation["all_elements_present"] and validation["has_citations"]
                                       and validation["cites_sar_rule"] and validation["word_count_ok"]
                                       and result.completeness_check and not unsupported and not claims
                                       and validation["prefiling_passed"])
        validation["unsupported_amounts"] = unsupported
        validation["fact_check_passed"] = not unsupported
        self.last_validation = validation      # read by the workflow; unverified amounts block auto-filing
        if not validation["word_count_ok"]:
            result.completeness_check = False

        output = result.model_dump()
        output["validation"] = validation
        self._log(case_data, risk_analysis, output, result.narrative_reasoning, start_time, success=True)
        return result

    # ------------------------------------------------------------------ #
    # LLM helpers
    # ------------------------------------------------------------------ #
    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        last_error: Optional[Exception] = None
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

    def _parse(self, response_content: str) -> Dict[str, Any]:
        parsed = json.loads(self._extract_json_from_response(response_content))
        if not isinstance(parsed, dict):
            raise ValueError("Response JSON is not an object")
        return parsed

    def _extract_json_from_response(self, response_content: str) -> str:
        """Extract JSON content from an LLM response (code blocks, plain JSON, or embedded JSON)."""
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

    def _log(self, case_data, risk_analysis, output: Dict[str, Any], reasoning: str,
             start_time: float, success: bool, error_message: Optional[str] = None) -> None:
        self.logger.log_agent_action(
            agent_type="ComplianceOfficer",
            action="generate_narrative",
            case_id=getattr(case_data, "case_id", "unknown"),
            input_data={"customer_id": getattr(getattr(case_data, "customer", None), "customer_id", "unknown"),
                        "classification": getattr(risk_analysis, "classification", None),
                        "risk_level": getattr(risk_analysis, "risk_level", None),
                        "model": self.model},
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

    def _format_transactions_for_compliance(self, transactions: List[TransactionData]) -> str:
        """One line per transaction: date, amount, type, location, channel, description, counterparty."""
        if not transactions:
            return "No transactions supplied."
        lines = []
        for i, t in enumerate(transactions, 1):
            flow = {"debit": "money out", "credit": "money in"}.get(direction(t), "direction not specified")
            line = f"{i}. {t.transaction_date}: {self._money(t.amount)} {t.transaction_type} [{flow}] account {t.account_id}"
            if t.location:
                line += f" at {t.location}"
            line += f" via {t.method}"
            if t.description:
                line += f" ({t.description})"
            if t.counterparty:
                line += f"; counterparty: {t.counterparty}"
            lines.append(line)
        return "\n".join(lines)

    def _select_relevant_transactions(self, transactions: List[TransactionData]) -> List[TransactionData]:
        """Keep the narrative prompt short: the most relevant transactions, in date order."""
        if len(transactions) <= MAX_TXNS_IN_PROMPT:
            return sorted(transactions, key=lambda t: t.transaction_date)

        def score(t: TransactionData) -> float:
            s = abs(t.amount)
            if 9000 <= abs(t.amount) < 10000:
                s += 1e6
            if "wire" in t.transaction_type.lower() or "cash" in t.transaction_type.lower():
                s += 5e5
            return s

        top = sorted(transactions, key=score, reverse=True)[:MAX_TXNS_IN_PROMPT]
        return sorted(top, key=lambda t: t.transaction_date)

    def _format_risk_analysis_for_prompt(self, risk_analysis) -> str:
        """Format the Risk Analyst's results for the compliance prompt."""
        indicators = "\n".join(f"  - {k}" for k in risk_analysis.key_indicators) or "  - none listed"
        return (f"- Classification: {risk_analysis.classification}\n"
                f"- Confidence: {risk_analysis.confidence_score:.2f}\n"
                f"- Risk level: {risk_analysis.risk_level}\n"
                f"- Key indicators:\n{indicators}\n"
                f"- Analyst reasoning: {risk_analysis.reasoning}")

    def _build_user_prompt(self, case_data, risk_analysis) -> str:
        c = case_data.customer
        txns = case_data.transactions
        selected = self._select_relevant_transactions(txns)
        dates = sorted(t.transaction_date for t in txns) if txns else []
        accounts = ", ".join(f"{a.account_id} ({a.account_type})" for a in case_data.accounts) or "not supplied"
        period = f"{dates[0]} to {dates[-1]}" if dates else "not available"
        return f"""Prepare the SAR narrative for this case using the ReACT framework.

SUBJECT:
- Name: {c.name}
- Customer ID: {c.customer_id}
- Occupation: {c.occupation or 'not provided'}; bank customer relationship opened {c.customer_since} (not an employment date); internal risk rating {c.risk_rating}
- Address: {c.address}
- Accounts: {accounts}

RISK ANALYST FINDINGS:
{self._format_risk_analysis_for_prompt(risk_analysis)}

ACTIVITY SUMMARY:
- {len(txns)} transactions from {period}; total value {self._money(sum(abs(t.amount) for t in txns))}
{computed_facts(txns)}
{account_facts(case_data)}
- Most relevant transactions ({len(selected)} shown):
{self._format_transactions_for_compliance(selected)}

FACT RULES:
- Quote individual transaction amounts or the VERIFIED TOTAL lines exactly; never add up, estimate or round.
- Do not copy totals from the analyst reasoning unless they appear in a VERIFIED TOTAL line.
- transaction_type and the [money in]/[money out] label decide direction; descriptions can be wrong.
- WHERE: name the account ID(s) and the branches, locations or channels (e.g. Wire, ATM) shown above.
- Describe timing (rapid, consecutive) only with specific dates; do not speculate beyond the data.
- The all-activity total covers the ENTIRE case period; if you quote it, state that full date range.
- Rapid in-and-out movement evidence (empty means do not use the word "rapid"): {'; '.join(rapid_movement_evidence(txns)[:3]) or 'none'}
- Dates and counts: use only dates and counts that appear in the transactions or VERIFIED TOTAL lines above.
- No statements about the customer's history or prior behaviour; the data has none.

REQUIRED CITATIONS (complete references, nothing else): 31 CFR 1020.320 (SAR filing rule) and {CLASSIFICATION_CITATIONS.get(risk_analysis.classification, 'no statute: describe the activity only')}.

Return only the JSON object. The narrative must be 120 words or fewer."""

    def _unsupported_amounts(self, narrative: str, case_data) -> List[str]:
        """Dollar amounts in the narrative not found in the case data (see fact_checks.unsupported_amounts)."""
        return unsupported_amounts(narrative, case_data)

    def _computed_facts(self, txns) -> str:
        return computed_facts(txns)

    def _draft_problems(self, parsed, case_data, risk_analysis, unsupported) -> List[str]:
        """Every reason a draft cannot be filed yet, written as instructions for the revision prompt."""
        narrative = str(parsed.get("narrative", ""))
        cites = parsed.get("regulatory_citations") or []
        if isinstance(cites, str):
            cites = [cites]
        problems = [f"dollar amount {a} matches no transaction or verified total" for a in unsupported]
        problems += unsupported_claims(narrative, case_data)
        for items in prefiling_issues(narrative, cites, risk_analysis.classification, case_data).values():
            problems += items
        return problems

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def _validate_narrative_compliance(self, narrative: str, case_data=None, risk_analysis=None) -> Dict[str, Any]:
        """Check word count and the presence of required SAR narrative elements."""
        text = narrative or ""
        lower = text.lower()
        word_count = len(text.split())
        checks = {
            "word_count": word_count,
            "word_count_ok": word_count <= WORD_LIMIT,
            "has_dollar_amount": "$" in text,
            "has_date": bool(re.search(r"\b(19|20)\d{2}-\d{2}-\d{2}\b", text)) or bool(re.search(
                r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b",
                lower)),
            "has_activity_reference": any(w in lower for w in ["transaction", "deposit", "transfer", "wire", "withdrawal", "activity"]),
            "has_suspicion_language": any(w in lower for w in ["suspicious", "structur", "launder", "fraud", "sanction", "threshold", "inconsistent"]),
        }
        if case_data is not None:
            checks["has_subject"] = (case_data.customer.name.lower() in lower) or (case_data.customer.customer_id.lower() in lower)
            places = {a.account_id.lower() for a in case_data.accounts}
            places |= {t.location.lower() for t in case_data.transactions if t.location}
            places |= {t.account_id.lower() for t in case_data.transactions}
            checks["has_location"] = any(p and p in lower for p in places)   # a specific account ID or location
        required = [k for k in checks if k.startswith("has_")]
        checks["elements_present"] = sum(1 for k in required if checks[k])
        checks["elements_required"] = len(required)
        checks["all_elements_present"] = checks["elements_present"] == len(required)
        return checks


# ===== REACT PROMPTING HELPERS =====

def create_react_framework():
    """ReACT structure used in the system prompt."""
    return {
        "reasoning_phase": [
            "Review risk analysis findings",
            "Assess regulatory requirements",
            "Identify compliance elements",
            "Plan narrative structure",
        ],
        "action_phase": [
            "Draft concise narrative",
            "Include specific details",
            "Reference activity patterns",
            "Use regulatory language",
        ],
    }


def get_regulatory_requirements():
    """Key regulatory requirements for SAR narratives."""
    return {
        "word_limit": 120,
        "required_elements": [
            "Customer identification",
            "Suspicious activity description",
            "Transaction amounts and dates",
            "Why activity is suspicious",
        ],
        "terminology": [
            "Suspicious activity",
            "Regulatory threshold",
            "Financial institution",
            "Money laundering",
            "Bank Secrecy Act",
        ],
        "citations": [
            "31 CFR 1020.320 (BSA)",
            "12 CFR 21.11 (SAR Filing)",
            "FinCEN SAR Instructions",
        ],
    }


def validate_word_count(text: str, max_words: int = 120) -> bool:
    """Helper to validate word count."""
    return len(text.split()) <= max_words


if __name__ == "__main__":
    print("Compliance Officer Agent Module: ReACT SAR narrative generation.")
