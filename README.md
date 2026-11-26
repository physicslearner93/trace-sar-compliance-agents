# Suspicious Activity Report (SAR) Processing with Two AI Agents and a Human Gate

Can two AI agents screen bank customers for financial crime and draft regulator-ready SAR narratives, while a human compliance officer stays in control and every step is auditable?

## Key findings

- On a simulated bank dataset (150 customers, 178 accounts, 4,268 transactions), rule-based screening covered 119 customers with activity and queued 8 alerts: the 5 strongest plus 3 low-signal ones.
- The Risk Analyst agent (Chain-of-Thought) classified 4 cases as structuring, 1 as money laundering and 3 as other. A human review gate approved 5 for filing and rejected 3. The reviewer had to state the grounds for each decision.
- Rejected cases skipped the Compliance Officer agent (ReACT), so 3 of 8 narrative calls were avoided. The run cost $0.00945 against $0.01115 if every case had a narrative, a 15% saving. This is a very small test run.
- Five SAR documents were filed to the output folder. Each is within 120 words, cites regulations and carries a SHA-256 checksum. A pre-filing check compares every amount, date and count in the narrative to the transaction records. Nothing was held in this run.
- The data is synthetic, the bank is simulated, and no real SARs were filed.

## What I did

- Built data loading and Pydantic validation, a rule-based screening score, and the two agents using `gpt-4o-mini`.
- Passed totals calculated in Python to the prompts, because early narratives contained totals that did not exist in the data.
- Added pre-filing validation for amounts, dates, counts and citations. A draft that still fails after two correction requests is held for a human analyst and not filed.
- Built the human gate so a typo is re-asked, and a case stays pending if no valid answer is given. Nothing is approved automatically.
- Kept a full audit trail (153 log entries in the final run). Only the last 4 SSN digits are stored, and they are not sent to the agents.
- Wrote offline tests for each component and an end-to-end test that passed.

## Tools

Python, OpenAI-compatible LLM API (`gpt-4o-mini`), Pydantic, pandas, pytest, Jupyter.

## Files

| File | What it is |
|---|---|
| `starter/notebooks/01_data_exploration.ipynb` | Data loading and exploration |
| `starter/notebooks/02_agent_development.ipynb` | Risk Analyst and Compliance Officer agents |
| `starter/notebooks/03_workflow_integration.ipynb` | End-to-end workflow, metrics and design notes |
| `starter/src/` | Foundation, both agents, fact checks and test scenarios |
| `starter/tests/` | Tests for each component |
| `starter/data/` | Synthetic customers, accounts and transactions (provided by Udacity) |
| `starter/outputs/filed_sars/` | The five generated SAR documents |
| `starter/outputs/audit_logs/` | Audit trails in JSONL |
| `starter/README.md` | Original project brief |
| `starter/requirements.txt` | Python dependencies |
| `NOTICE.md` | Terms of use |

## How to run

1. Install the packages in `starter/requirements.txt`.
2. Create a local `.env` file in `starter/` and add an OpenAI-compatible API key. The `.env` file is never committed.
3. Run the three notebooks in order, or run the tests with pytest. All outputs are already saved in the notebooks.

## About this project

Completed for the Udacity Agentic AI for Financial Services Nanodegree (passed project review, November 2026). Starter materials and project specifications belong to Udacity. The analysis and write-up are my own. See NOTICE.md. If you are a current Udacity student, do not copy this work; submitting it is a violation of the Udacity Honor Code.
