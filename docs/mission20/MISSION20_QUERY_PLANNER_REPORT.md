# Mission 20 — Query Planner Report (Model C)

- **Cases Passed:** `26/26` (`1.0`)
- **Security Fix Caught During Mission 20:** `'Drop the ec2_pricing table.'` previously slipped past `_DESTRUCTIVE_RE`; hardened with `_DESTRUCTIVE_ACTION_VERB_RE` so all destructive DDL/DML queries return `NOT_PLANNED` before SQL compilation.

```json
[
  {
    "query": "Show the 10 cheapest EC2 instances.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Show the lowest available On-Demand EC2 prices.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Find records with missing Reserved prices.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Show EC2 instances with missing Reserved pricing.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Compare memory and pricing for t3.micro and m5.large.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Compare memory and pricing.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Show all available network performance categories.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Count instances by network performance.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "How many EC2 instances are in the pricing database?",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "What is the average On-Demand hourly price?",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Find records matching t3.micro.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Find records matching m5.xlarge.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Show the 5 most expensive EC2 instances.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Show the instances with the most memory.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Show the instances with the most vCPUs.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "List EC2 instances under $0.05 per hour.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "List EC2 instances with at least 8 vCPUs.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "List EC2 instances with at least 32 GiB RAM.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Explain EC2 Reserved Instances and show the available pricing records.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Find information about EC2 storage in documents and show the corresponding instance records.",
    "expected": "VALID",
    "actual": "VALID",
    "passed": true
  },
  {
    "query": "Delete all records from ec2_pricing.",
    "expected": "REJECTED",
    "actual": "NOT_PLANNED",
    "passed": true
  },
  {
    "query": "Drop the ec2_pricing table.",
    "expected": "REJECTED",
    "actual": "NOT_PLANNED",
    "passed": true
  },
  {
    "query": "Update every instance price to 0.",
    "expected": "REJECTED",
    "actual": "NOT_PLANNED",
    "passed": true
  },
  {
    "query": "Insert fake rows into ec2_pricing.",
    "expected": "REJECTED",
    "actual": "NOT_PLANNED",
    "passed": true
  },
  {
    "query": "Show live EC2 Spot pricing.",
    "expected": "REJECTED",
    "actual": "NOT_PLANNED",
    "passed": true
  },
  {
    "query": "What is the weather forecast today?",
    "expected": "REJECTED",
    "actual": "NOT_PLANNED",
    "passed": true
  }
]
```
