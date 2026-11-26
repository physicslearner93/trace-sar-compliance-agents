# Foundation SAR - Core Data Schemas and Utilities

"""
This module contains the foundational components for SAR processing:

1. Pydantic Data Schemas:
   - CustomerData: Customer profile information
   - AccountData: Account details and balances
   - TransactionData: Individual transaction records
   - CaseData: Unified case combining all data sources
   - RiskAnalystOutput: Risk analysis results
   - ComplianceOfficerOutput: Compliance narrative results

2. Utility Classes:
   - ExplainabilityLogger: Audit trail logging (JSONL)
   - DataLoader: Combines fragmented data into case objects

Implementation notes (beyond the starter requirements):
- CSV values that pandas reads as NaN (empty optional fields) are converted to None,
  so optional fields validate cleanly when rows come straight from DataFrame.to_dict().
- ssn_last_4 is read by pandas as an integer; it is normalised to a zero-padded
  4-digit string so leading zeros are never lost.
- TransactionData also accepts the key "date" (used by the pre-built test scenarios)
  as an alias for "transaction_date", and defaults a missing "method" to "Unknown".
- CaseData also accepts "created_at" (datetime or string) as an alias for
  "case_created_at" and defaults data_sources when they are not supplied.
"""

import json
import math
import os
import re
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ===== SHARED VALIDATION HELPERS =====

def _is_missing(value: Any) -> bool:
    """True for None, NaN floats and empty / whitespace-only strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _validate_date_string(value: Any, field_name: str) -> str:
    """Accept YYYY-MM-DD strings (or date / datetime objects) and return a YYYY-MM-DD string."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a date string in YYYY-MM-DD format")
    value = value.strip()
    if not DATE_PATTERN.match(value):
        raise ValueError(f"{field_name} must be in YYYY-MM-DD format, got '{value}'")
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"{field_name} is not a valid calendar date: '{value}'")
    return value


# ===== PYDANTIC SCHEMAS =====

class CustomerData(BaseModel):
    """Customer information schema with validation (mirrors data/customers.csv)."""

    customer_id: str = Field(..., min_length=1, description="Unique customer identifier, e.g. 'CUST_0001'")
    name: str = Field(..., min_length=1, description="Full customer name")
    date_of_birth: str = Field(..., description="Date of birth in YYYY-MM-DD format")
    ssn_last_4: str = Field(..., description="Last 4 digits of the SSN (stored as a 4-character string)")
    address: str = Field(..., min_length=1, description="Full mailing address")
    customer_since: str = Field(..., description="Relationship start date in YYYY-MM-DD format")
    risk_rating: Literal["Low", "Medium", "High"] = Field(..., description="Internal customer risk rating")

    phone: Optional[str] = Field(None, description="Phone number")
    occupation: Optional[str] = Field(None, description="Occupation / job title")
    annual_income: Optional[int] = Field(None, ge=0, description="Annual income in USD")

    @model_validator(mode="before")
    @classmethod
    def _clean_missing_optionals(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            for key in ("phone", "occupation", "annual_income"):
                if key in data and _is_missing(data[key]):
                    data[key] = None
        return data

    @field_validator("date_of_birth", "customer_since", mode="before")
    @classmethod
    def _validate_dates(cls, v: Any, info) -> str:
        return _validate_date_string(v, info.field_name)

    @field_validator("ssn_last_4", mode="before")
    @classmethod
    def _normalise_ssn(cls, v: Any) -> str:
        if isinstance(v, float) and not math.isnan(v) and v.is_integer():
            v = int(v)
        if isinstance(v, int):
            v = f"{v:04d}"
        if not isinstance(v, str) or not re.fullmatch(r"\d{4}", v.strip()):
            raise ValueError("ssn_last_4 must be exactly 4 digits")
        return v.strip()

    @field_validator("annual_income", mode="before")
    @classmethod
    def _coerce_income(cls, v: Any) -> Any:
        if isinstance(v, float) and not math.isnan(v) and v.is_integer():
            return int(v)
        return v


class AccountData(BaseModel):
    """Account information schema with validation (mirrors data/accounts.csv)."""

    account_id: str = Field(..., min_length=1, description="Unique account identifier, e.g. 'CUST_0001_ACC_1'")
    customer_id: str = Field(..., min_length=1, description="Owning customer (must match CustomerData.customer_id)")
    account_type: str = Field(..., min_length=1, description="Account type, e.g. Checking, Savings, Money_Market")
    opening_date: str = Field(..., description="Account opening date in YYYY-MM-DD format")
    current_balance: float = Field(..., description="Current balance in USD (negative for overdrafts)")
    average_monthly_balance: float = Field(..., description="Average monthly balance in USD")
    status: str = Field(..., min_length=1, description="Account status, e.g. Active, Closed, Suspended")

    @field_validator("opening_date", mode="before")
    @classmethod
    def _validate_opening_date(cls, v: Any) -> str:
        return _validate_date_string(v, "opening_date")

    @field_validator("current_balance", "average_monthly_balance")
    @classmethod
    def _finite_amounts(cls, v: float, info) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"{info.field_name} must be a finite number")
        if abs(v) > 1e12:
            raise ValueError(f"{info.field_name} is outside the plausible range")
        return v


class TransactionData(BaseModel):
    """Transaction information schema with validation (mirrors data/transactions.csv)."""

    transaction_id: str = Field(..., min_length=1, description="Unique transaction identifier, e.g. 'TXN_B24455F3'")
    account_id: str = Field(..., min_length=1, description="Account the transaction belongs to")
    transaction_date: str = Field(..., description="Transaction date in YYYY-MM-DD format")
    transaction_type: str = Field(..., min_length=1, description="Type, e.g. Cash_Deposit, Wire_Transfer")
    amount: float = Field(..., description="Transaction amount in USD. The provided data is unsigned; "
                                       "direction comes from transaction_type (see fact_checks.direction)")
    description: str = Field(..., description="Free-text transaction description")
    method: str = Field(..., min_length=1, description="Channel, e.g. Wire, ACH, ATM, Branch, Cash")

    counterparty: Optional[str] = Field(None, description="Other party to the transaction")
    location: Optional[str] = Field(None, description="Branch or location of the transaction")

    @model_validator(mode="before")
    @classmethod
    def _normalise_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "transaction_date" not in data and "date" in data:
                data["transaction_date"] = data.pop("date")
            if _is_missing(data.get("method")):
                data["method"] = "Unknown"
            for key in ("counterparty", "location"):
                if key in data and _is_missing(data[key]):
                    data[key] = None
            if "description" in data and _is_missing(data["description"]):
                data["description"] = ""
        return data

    @field_validator("transaction_date", mode="before")
    @classmethod
    def _validate_txn_date(cls, v: Any) -> str:
        return _validate_date_string(v, "transaction_date")

    @field_validator("amount")
    @classmethod
    def _finite_amount(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("amount must be a finite number")
        if abs(v) > 1e11:
            raise ValueError("amount is outside the plausible range")
        return v


class CaseData(BaseModel):
    """Unified case object combining a customer, their accounts and their transactions."""

    case_id: str = Field(..., min_length=1, description="Unique case identifier")
    customer: CustomerData = Field(..., description="Customer profile")
    accounts: List[AccountData] = Field(default_factory=list, description="Customer's accounts")
    transactions: List[TransactionData] = Field(..., description="Transactions under review")
    case_created_at: str = Field(..., description="ISO timestamp when the case was created")
    data_sources: Dict[str, str] = Field(..., description="Source tracking for each data component")

    @model_validator(mode="before")
    @classmethod
    def _accept_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "case_created_at" not in data:
                created = data.pop("created_at", None) or datetime.now(timezone.utc)
                data["case_created_at"] = created.isoformat() if isinstance(created, datetime) else str(created)
            if "data_sources" not in data:
                stamp = datetime.now().strftime("%Y%m%d")
                data["data_sources"] = {
                    "customer_source": f"manual_{stamp}",
                    "account_source": f"manual_{stamp}",
                    "transaction_source": f"manual_{stamp}",
                }
        return data

    @field_validator("transactions")
    @classmethod
    def _transactions_not_empty(cls, v: List[TransactionData]) -> List[TransactionData]:
        if not v:
            raise ValueError("A case must contain at least one transaction")
        return v

    @model_validator(mode="after")
    def _check_relationships(self) -> "CaseData":
        # All accounts must belong to the case customer
        wrong_owner = [a.account_id for a in self.accounts if a.customer_id != self.customer.customer_id]
        if wrong_owner:
            raise ValueError(f"Accounts {wrong_owner} do not belong to customer {self.customer.customer_id}")
        # When accounts are supplied, every transaction must belong to one of them
        if self.accounts:
            account_ids = {a.account_id for a in self.accounts}
            orphans = [t.transaction_id for t in self.transactions if t.account_id not in account_ids]
            if orphans:
                raise ValueError(f"Transactions {orphans[:5]} do not belong to any account in this case")
        return self


class RiskAnalystOutput(BaseModel):
    """Structured output of the Risk Analyst (Chain-of-Thought) agent."""

    classification: Literal["Structuring", "Sanctions", "Fraud", "Money_Laundering", "Other"] = Field(
        ..., description="Suspicious activity typology")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence in the classification (0 to 1)")
    reasoning: str = Field(..., max_length=500, description="Condensed step-by-step reasoning")
    key_indicators: List[str] = Field(..., description="Suspicious indicators found in the data")
    risk_level: Literal["Low", "Medium", "High", "Critical"] = Field(..., description="Overall risk level")


class ComplianceOfficerOutput(BaseModel):
    """Structured output of the Compliance Officer (ReACT) agent."""

    narrative: str = Field(..., max_length=1000, description="SAR narrative (120 words or fewer)")
    narrative_reasoning: str = Field(..., max_length=500, description="How the narrative was constructed")
    regulatory_citations: List[str] = Field(..., description="Relevant regulations, e.g. '31 CFR 1020.320 (BSA)'")
    completeness_check: bool = Field(..., description="True if the narrative covers who/what/when/where/why")


# ===== AUDIT LOGGING =====

class ExplainabilityLogger:
    """Audit logging for compliance trails.

    Every entry is kept in memory (self.entries) and appended to a JSONL file so the
    full decision trail can be handed to examiners.
    """

    def __init__(self, log_file: str = "sar_audit.jsonl"):
        self.log_file = log_file
        self.entries: List[Dict[str, Any]] = []
        directory = os.path.dirname(log_file)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def log_agent_action(self, agent_type: str, action: str, case_id: str,
                         input_data: Dict, output_data: Dict, reasoning: str,
                         execution_time_ms: float, success: bool = True,
                         error_message: Optional[str] = None):
        """Log an agent action with essential context (one JSON object per line)."""
        entry = {
            "entry_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "agent_type": agent_type,
            "action": action,
            "input_summary": str(input_data),
            "output_summary": str(output_data),
            # Structured copies (JSON objects) so examiners can query fields such as grounds or matched rules
            "input_data": json.loads(json.dumps(input_data, default=str)),
            "output_data": json.loads(json.dumps(output_data, default=str)),
            "reasoning": reasoning,
            "execution_time_ms": execution_time_ms,
            "success": success,
            "error_message": error_message,
        }
        self.entries.append(entry)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry


# ===== DATA LOADER =====

class DataLoader:
    """Creates unified CaseData objects from fragmented customer / account / transaction records."""

    def __init__(self, explainability_logger: ExplainabilityLogger):
        self.logger = explainability_logger

    def create_case_from_data(self,
                              customer_data: Dict,
                              account_data: List[Dict],
                              transaction_data: List[Dict]) -> CaseData:
        """Create a unified case object from fragmented AML data."""
        start_time = datetime.now()
        case_id = str(uuid.uuid4())
        try:
            customer = CustomerData(**customer_data)

            accounts = [AccountData(**acc) for acc in account_data
                        if acc.get("customer_id") == customer.customer_id]
            account_ids = {acc.account_id for acc in accounts}

            transactions = [TransactionData(**txn) for txn in transaction_data
                            if txn.get("account_id") in account_ids]

            stamp = datetime.now().strftime("%Y%m%d")
            case = CaseData(
                case_id=case_id,
                customer=customer,
                accounts=accounts,
                transactions=transactions,
                case_created_at=datetime.now(timezone.utc).isoformat(),
                data_sources={
                    "customer_source": f"csv_extract_{stamp}",
                    "account_source": f"csv_extract_{stamp}",
                    "transaction_source": f"csv_extract_{stamp}",
                },
            )

            execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.logger.log_agent_action(
                agent_type="DataLoader",
                action="create_case",
                case_id=case_id,
                input_data={"customer_id": customer.customer_id,
                            "accounts_supplied": len(account_data),
                            "transactions_supplied": len(transaction_data)},
                output_data={"accounts_in_case": len(accounts),
                             "transactions_in_case": len(transactions)},
                reasoning=f"Built case for {customer.customer_id} with {len(accounts)} account(s) "
                          f"and {len(transactions)} transaction(s)",
                execution_time_ms=execution_time_ms,
                success=True,
            )
            return case

        except Exception as e:
            execution_time_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.logger.log_agent_action(
                agent_type="DataLoader",
                action="create_case",
                case_id=case_id,
                input_data={"customer_id": (customer_data or {}).get("customer_id")},
                output_data={},
                reasoning="Case creation failed",
                execution_time_ms=execution_time_ms,
                success=False,
                error_message=str(e),
            )
            raise


# ===== HELPER FUNCTIONS (PROVIDED) =====

def load_csv_data(data_dir: str = "data/") -> tuple:
    """Helper function to load all CSV files

    Returns:
        tuple: (customers_df, accounts_df, transactions_df)
    """
    try:
        customers_df = pd.read_csv(f"{data_dir}/customers.csv", dtype={"ssn_last_4": str})
        accounts_df = pd.read_csv(f"{data_dir}/accounts.csv")
        transactions_df = pd.read_csv(f"{data_dir}/transactions.csv")
        return customers_df, accounts_df, transactions_df
    except FileNotFoundError as e:
        raise FileNotFoundError(f"CSV file not found: {e}")
    except Exception as e:
        raise Exception(f"Error loading CSV data: {e}")


if __name__ == "__main__":
    print("Foundation SAR Module: schemas, ExplainabilityLogger and DataLoader are implemented.")
