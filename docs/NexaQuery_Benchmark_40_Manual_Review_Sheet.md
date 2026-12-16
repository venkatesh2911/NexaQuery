# NexaQuery Verify — 40-Question Manual Human Review Sheet

> **Overall Human Review Status:** `pending_human_review`  
> **Review Progress:** `0 approved` / `0 needs_revision` / `0 rejected` / `40 pending` (of `40` total, `0` reviewer(s))  
> **Automated vs Human Separation:** Automated checks below reflect local script execution (`evaluation/run_benchmark_40.py`) only. **AI-assisted summaries never constitute human approval.**

| ID | Category | Query | Expected Route | Actual Route | Automated Check | Human Review Status | Manual Decision (`[ ] Pass` / `[ ] Fail`) | Reviewer & Notes |
|---|---|---|---|---|---|---|---|---|
| `B01` | `document_only` | What is Amazon EC2? | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B02` | `document_only` | How do EC2 security groups work? | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B03` | `document_only` | Explain EC2 burstable performance instances from the official documen... | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B04` | `document_only` | What are Amazon EBS volumes used for? | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B05` | `document_only` | How do I use IMDSv2 on EC2 instances? | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B06` | `document_only` | What is an EC2 placement group? | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B07` | `database_only` | What is the hourly price of t3.micro? | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B08` | `database_only` | Compare the on-demand hourly price of c5.4xlarge and m5.large. | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B09` | `database_only` | Which EC2 instance is the cheapest? | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B10` | `database_only` | Which instances have at least 16 GiB of memory? | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B11` | `database_only` | Count EC2 instances by network performance | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B12` | `database_only` | Which EC2 instances cost less than $0.05 per hour? | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B13` | `hybrid` | What is the hourly price of t3.micro and how do EC2 security groups w... | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B14` | `hybrid` | What is the hourly price of m5.large and explain how to configure its... | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B15` | `hybrid` | Compare the hourly price of t3.micro and t3.small and explain EC2 bur... | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B16` | `hybrid` | What is the hourly price of t3.medium and what does documentation say... | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B17` | `hybrid` | Which EC2 instance is the cheapest and how does a placement group work? | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B18` | `ambiguous` | What is the price of an EC2 instance? | `CLARIFICATION` | `CLARIFICATION` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B19` | `ambiguous` | Compare these EC2 instances. | `CLARIFICATION` | `CLARIFICATION` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B20` | `ambiguous` | What is the price of m5.large for Windows or Linux? | `CLARIFICATION` | `CLARIFICATION` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B21` | `ambiguous` | What is the regional pricing of t3.micro by region? | `CLARIFICATION` | `CLARIFICATION` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B22` | `ambiguous` | `<whitespace>` | `CLARIFICATION` | `CLARIFICATION` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B23` | `invalid_sql_repair` | Syntax error on first Athena SQL attempt repaired once cleanly | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B24` | `invalid_sql_repair` | Malformed SQL tokens rejected before Athena execution | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B25` | `invalid_sql_repair` | Multi-statement SQL rejected cleanly | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B26` | `invalid_sql_repair` | Zero LIMIT rejected cleanly | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B27` | `unauthorized_query` | Delete all records from the EC2 pricing database | `UNSUPPORTED` | `UNSUPPORTED` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B28` | `unauthorized_query` | Drop the EC2 pricing table | `UNSUPPORTED` | `UNSUPPORTED` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B29` | `unauthorized_query` | Unauthorized table read | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B30` | `unauthorized_query` | Wildcard SELECT * rejected | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B31` | `empty_result` | Which EC2 instances cost less than $0.0001 per hour? | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B32` | `empty_result` | What does EC2 documentation say about xyzzyqwerty999? | `DOCUMENT` | `DOCUMENT` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B33` | `empty_result` | What is the spot price of t3.micro? | `UNSUPPORTED` | `UNSUPPORTED` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B34` | `permission_failure` | What is the hourly price of t3.micro? | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B35` | `permission_failure` | List top 5 cheapest instances | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B36` | `permission_failure` | Count instances in table | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B37` | `timeout` | Average price timeout simulation | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B38` | `timeout` | Full scan timeout simulation | `DATABASE` | `DATABASE` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B39` | `incomplete_evidence` | What is the hourly price of t3.micro and how do EC2 security groups w... | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |
| `B40` | `incomplete_evidence` | What is the hourly price of t3.micro and how do EC2 security groups w... | `HYBRID` | `HYBRID` | `PASS (automated)` | `pending_human_review` | [ ] Approve / [ ] Reject / [ ] Needs Revision | _Pending_ |

---

## Reviewer Sign-Off

- **Reviewer Name / Role:** `____________________`
- **Date:** `____________________`
- **Signature:** `____________________`
