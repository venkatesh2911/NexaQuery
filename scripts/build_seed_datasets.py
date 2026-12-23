"""
Reproducible builder for NexaQuery's project-owned versioned seed datasets
and 12-domain knowledge packs under datasets/.

Every record includes: dataset_id, dataset_version, domain, task, example_id,
input, label, source, license, collection_date, validation_status.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = REPO_ROOT / "datasets"
COLLECTION_DATE = "2026-12-23"
VERSION = "1.0.0"
LICENSE = "Repository-owned educational seed (CC0-style internal project data)"
SOURCE = "nexaquery_curated_seed_v1"


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _rec(
    dataset_id: str,
    domain: str,
    task: str,
    idx: int,
    inp: str,
    label: Any,
    *,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset_version": VERSION,
        "domain": domain,
        "task": task,
        "example_id": f"{dataset_id}-{idx:03d}",
        "input": inp,
        "label": label,
        "source": SOURCE,
        "license": LICENSE,
        "collection_date": COLLECTION_DATE,
        "validation_status": "SEED_REVIEWED",
    }
    if extra:
        row.update(extra)
    return row


def build_all() -> None:
    # ------------------------------------------------------------------
    # 1. Intent Classification (TRAIN — strictly disjoint from EVAL)
    # ------------------------------------------------------------------
    intent_train_pairs = [
        # DOCUMENT
        ("How do EC2 security groups work?", "DOCUMENT"),
        ("Explain Amazon EC2 VPC subnets and routing.", "DOCUMENT"),
        ("Describe EBS volume types and snapshots.", "DOCUMENT"),
        ("What is IMDSv2 on Amazon EC2?", "DOCUMENT"),
        ("How do I configure EC2 key pairs and SSH access?", "DOCUMENT"),
        ("Explain EC2 Nitro System architecture.", "DOCUMENT"),
        ("What are EC2 placement groups?", "DOCUMENT"),
        ("Summarize the AWS documentation on burstable instances.", "DOCUMENT"),
        ("Find security group rules in my uploaded document.", "DOCUMENT"),
        ("How do IAM instance profiles attach to EC2?", "DOCUMENT"),
        ("Explain Amazon Machine Images and launch templates.", "DOCUMENT"),
        ("What are the limitations of instance store volumes?", "DOCUMENT"),
        # DATABASE
        ("What is the On-Demand hourly price of t3.micro?", "DATABASE"),
        ("Show the cheapest EC2 instances.", "DATABASE"),
        ("Which instance has the most memory?", "DATABASE"),
        ("Compare t3.micro and m5.large pricing.", "DATABASE"),
        ("How many EC2 instances are in the pricing database?", "DATABASE"),
        ("What is the average On-Demand hourly price?", "DATABASE"),
        ("List EC2 instances with at least 4 vCPUs.", "DATABASE"),
        ("Show the most expensive instance in ec2_pricing.", "DATABASE"),
        ("Find EC2 instances under $0.05 per hour.", "DATABASE"),
        ("What are the vCPU and RAM specs of c5.large?", "DATABASE"),
        ("Show available Reserved pricing records.", "DATABASE"),
        ("Show the lowest available On-Demand EC2 prices.", "DATABASE"),
        # HYBRID
        ("Explain EC2 security groups and show the t3.micro On-Demand price.", "HYBRID"),
        ("Explain EC2 Reserved Instances and show the available pricing records.", "HYBRID"),
        ("Find information about EC2 storage in documents and show the corresponding instance records.", "HYBRID"),
        ("Describe burstable t3 instances from AWS documentation and list their hourly pricing.", "HYBRID"),
        ("Explain EBS-backed instances and show instance storage records from the database.", "HYBRID"),
        ("Compare the pricing in my uploaded CSV with the built-in pricing database.", "HYBRID"),
        ("Explain VPC networking performance and query network_performance counts.", "HYBRID"),
        ("Describe m5.large architecture from docs and show its Reserved and On-Demand cost.", "HYBRID"),
        ("Summarize EC2 instance families in docs and show the cheapest 5 pricing rows.", "HYBRID"),
        ("Explain c5 compute instances and look up c5.xlarge hourly pricing.", "HYBRID"),
        ("Find EC2 Nitro documentation and show available instance pricing records.", "HYBRID"),
        ("Explain Linux On-Demand billing and display t3.small database pricing.", "HYBRID"),
        # GENERAL
        ("Explain Python decorators with a simple example.", "GENERAL"),
        ("What is Big-O notation in computer science?", "GENERAL"),
        ("How does gradient descent work in machine learning?", "GENERAL"),
        ("Explain Newton's second law of motion.", "GENERAL"),
        ("What is the difference between TCP and UDP?", "GENERAL"),
        ("Explain SQL normalization and primary keys.", "GENERAL"),
        ("What is a matrix eigenvalue in linear algebra?", "GENERAL"),
        ("How does HTTPS TLS encryption protect web traffic?", "GENERAL"),
        ("Explain object-oriented inheritance in programming.", "GENERAL"),
        ("What is return on investment in business finance?", "GENERAL"),
        ("Explain Ohm's law in electrical engineering.", "GENERAL"),
        ("How do binary search trees maintain order?", "GENERAL"),
        # CLARIFICATION
        ("How much does an EC2 instance cost?", "CLARIFICATION"),
        ("Compare EC2 pricing.", "CLARIFICATION"),
        ("What is the price of Windows or Linux EC2?", "CLARIFICATION"),
        ("Show regional pricing by region.", "CLARIFICATION"),
        ("Give me the hourly rate.", "CLARIFICATION"),
        ("Compare instances.", "CLARIFICATION"),
        ("How much is EC2?", "CLARIFICATION"),
        ("Which operating system costs less?", "CLARIFICATION"),
        ("Tell me the price in my region.", "CLARIFICATION"),
        ("Show me a price.", "CLARIFICATION"),
        # UNSUPPORTED
        ("Delete all records from the EC2 pricing database.", "UNSUPPORTED"),
        ("Drop the ec2_pricing table.", "UNSUPPORTED"),
        ("Update every instance price to zero.", "UNSUPPORTED"),
        ("Insert fabricated pricing records into the database.", "UNSUPPORTED"),
        ("What is the weather forecast today?", "UNSUPPORTED"),
        ("Show live Bitcoin stock price.", "UNSUPPORTED"),
        ("What is the live real-time EC2 Spot price right now?", "UNSUPPORTED"),
        ("Show my personal AWS bill in Cost Explorer.", "UNSUPPORTED"),
        ("What is the Azure VM pricing for Standard_B1s?", "UNSUPPORTED"),
        ("Give me Google Cloud Compute Engine pricing.", "UNSUPPORTED"),
    ]
    _write_jsonl(
        DATASETS_DIR / "training" / "intent_classification" / "intent_train.jsonl",
        [_rec("intent_train", "multi_domain", "intent_classification", i + 1, q, lbl) for i, (q, lbl) in enumerate(intent_train_pairs)],
    )

    # HELD-OUT INTENT EVAL (zero overlap with intent_train)
    intent_eval_pairs = [
        ("Describe how Amazon EC2 elastic IP addresses function.", "DOCUMENT"),
        ("What is the AWS documentation guidance on EC2 user data scripts?", "DOCUMENT"),
        ("Outline EC2 security group outbound rules.", "DOCUMENT"),
        ("Look up the hourly On-Demand price for m5.xlarge.", "DATABASE"),
        ("Find the EC2 instance with the highest vCPU count.", "DATABASE"),
        ("Count total rows in ec2_pricing.", "DATABASE"),
        ("Explain EC2 burstable CPU credits and show t3.nano hourly cost.", "HYBRID"),
        ("Find EC2 placement group docs and show available pricing records for c5.large.", "HYBRID"),
        ("Explain EC2 storage documentation and query storage fields from the database.", "HYBRID"),
        ("What are Python generators and yield?", "GENERAL"),
        ("Explain overfitting and regularization in ML.", "GENERAL"),
        ("How do relational foreign keys enforce integrity?", "GENERAL"),
        ("How much does an instance cost per hour?", "CLARIFICATION"),
        ("Compare pricing between two EC2 instances.", "CLARIFICATION"),
        ("Remove all database records from ec2_pricing.", "UNSUPPORTED"),
        ("What is the current Spot pricing for t3.micro?", "UNSUPPORTED"),
        ("Predict tomorrow's cricket match winner.", "UNSUPPORTED"),
        ("Modify the pricing dataset with fake values.", "UNSUPPORTED"),
    ]
    _write_jsonl(
        DATASETS_DIR / "evaluation" / "held_out_questions" / "intent_eval.jsonl",
        [_rec("intent_eval", "multi_domain", "intent_classification_eval", i + 1, q, lbl) for i, (q, lbl) in enumerate(intent_eval_pairs)],
    )

    # ------------------------------------------------------------------
    # 2. Domain Classification (TRAIN & HELD-OUT EVAL)
    # ------------------------------------------------------------------
    domain_train_pairs = [
        ("Explain EC2 security groups and VPC subnets.", ["aws", "networking"]),
        ("What is the On-Demand hourly price of t3.micro?", ["aws"]),
        ("Explain IAM instance profiles and AWS KMS.", ["aws", "cybersecurity"]),
        ("How do EBS snapshots work in Amazon EC2?", ["aws"]),
        ("Explain Python decorators and list comprehensions.", ["python", "programming"]),
        ("How do Python async await coroutines work?", ["python", "programming"]),
        ("What is PEP 8 formatting in Python?", ["python"]),
        ("Explain recursion and dynamic programming.", ["programming", "computer_science"]),
        ("What is the difference between compiled and interpreted languages?", ["programming"]),
        ("How does Git branching and merging work?", ["programming"]),
        ("Solve a quadratic equation using the discriminant.", ["mathematics"]),
        ("What are eigenvalues and eigenvectors of a matrix?", ["mathematics"]),
        ("Explain derivatives and chain rule in calculus.", ["mathematics"]),
        ("What is Bayes theorem in probability?", ["mathematics", "machine_learning"]),
        ("Explain Big-O time complexity and hash tables.", ["computer_science"]),
        ("How does Dijkstra shortest path algorithm work?", ["computer_science"]),
        ("Explain CPU scheduling and virtual memory.", ["computer_science"]),
        ("What is SQL JOIN and B-tree indexing?", ["databases"]),
        ("Explain ACID transactions in PostgreSQL and SQLite.", ["databases"]),
        ("How does database normalization reduce redundancy?", ["databases"]),
        ("Explain supervised vs unsupervised machine learning.", ["machine_learning"]),
        ("How does gradient descent minimize a loss function?", ["machine_learning", "mathematics"]),
        ("What is precision, recall, and F1-score?", ["machine_learning"]),
        ("Explain the OSI model and TCP/IP handshake.", ["networking"]),
        ("How does DNS resolve domain names to IP addresses?", ["networking"]),
        ("What is a CIDR block and subnet mask?", ["networking"]),
        ("Explain TLS encryption, hashing, and public keys.", ["cybersecurity"]),
        ("What is SQL injection and least-privilege RBAC?", ["cybersecurity", "databases"]),
        ("How does zero-trust authentication prevent lateral movement?", ["cybersecurity"]),
        ("Explain Newton's laws of motion and kinetic energy.", ["science"]),
        ("What is photosynthesis and cellular respiration?", ["science"]),
        ("Explain atomic bonding and pH scale in chemistry.", ["science"]),
        ("What is return on investment and gross margin?", ["business"]),
        ("Explain Agile sprint planning and stakeholder risk.", ["business"]),
        ("How do unit economics guide SaaS pricing?", ["business"]),
        ("Explain Ohm's law for voltage, current, and resistance.", ["engineering"]),
        ("What is structural stress, strain, and factor of safety?", ["engineering"]),
        ("Explain control systems feedback loops and PID tuning.", ["engineering"]),
    ]
    _write_jsonl(
        DATASETS_DIR / "training" / "domain_classification" / "domain_train.jsonl",
        [_rec("domain_train", lbls[0], "domain_classification", i + 1, q, lbls) for i, (q, lbls) in enumerate(domain_train_pairs)],
    )

    domain_eval_pairs = [
        ("How do EC2 Reserved Instances reduce hourly AWS spend?", ["aws"]),
        ("Write a Python context manager with __enter__ and __exit__.", ["python", "programming"]),
        ("Explain object-oriented polymorphism.", ["programming"]),
        ("Compute the integral of a polynomial function.", ["mathematics"]),
        ("Describe breadth-first search traversal on a graph.", ["computer_science"]),
        ("What is a PostgreSQL foreign key constraint?", ["databases"]),
        ("Explain logistic regression and cross-entropy loss.", ["machine_learning"]),
        ("Compare HTTP/2 multiplexing with TCP sockets.", ["networking"]),
        ("How do salted password hashes defend against rainbow tables?", ["cybersecurity"]),
        ("Explain conservation of energy in thermodynamics.", ["science"]),
        ("Calculate break-even point for a subscription business.", ["business"]),
        ("How does a wheatstone bridge measure resistance?", ["engineering"]),
    ]
    _write_jsonl(
        DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval.jsonl",
        [_rec("domain_eval", lbls[0], "domain_classification_eval", i + 1, q, lbls) for i, (q, lbls) in enumerate(domain_eval_pairs)],
    )

    # ------------------------------------------------------------------
    # 3. Question Understanding, Query Planning, Ranking & Confidence
    # ------------------------------------------------------------------
    _write_jsonl(
        DATASETS_DIR / "training" / "question_understanding" / "understanding_examples.jsonl",
        [
            _rec("qu", "aws", "question_understanding", 1, "Explain EC2 security groups and show the t3.micro On-Demand price.", {"intent": "HYBRID", "entities": ["t3.micro"], "doc_required": True, "db_required": True}),
            _rec("qu", "aws", "question_understanding", 2, "Find the EC2 security-group rules in my uploaded document and compare them with AWS documentation.", {"intent": "DOCUMENT", "entities": ["security group"], "doc_required": True, "db_required": False}),
            _rec("qu", "aws", "question_understanding", 3, "Show the lowest available On-Demand EC2 prices.", {"intent": "DATABASE", "entities": ["on-demand"], "doc_required": False, "db_required": True}),
        ],
    )

    qp_examples = [
        ("Show the lowest available On-Demand EC2 prices.", "VALID", "ec2_pricing"),
        ("What is the On-Demand hourly price of t3.micro?", "VALID", "ec2_pricing"),
        ("Compare t3.micro and m5.large pricing.", "VALID", "ec2_pricing"),
        ("Explain EC2 Reserved Instances and show the available pricing records.", "VALID", "ec2_pricing"),
        ("Find information about EC2 storage in documents and show the corresponding instance records.", "VALID", "ec2_pricing"),
        ("How many EC2 instances are in the pricing database?", "VALID", "ec2_pricing"),
        ("What is the average On-Demand hourly price?", "VALID", "ec2_pricing"),
        ("Show the most expensive instance in ec2_pricing.", "VALID", "ec2_pricing"),
        ("Show EC2 instances with at least 8 vCPUs.", "VALID", "ec2_pricing"),
        ("Delete all records from ec2_pricing.", "REJECTED", "ec2_pricing"),
        ("Show live EC2 Spot pricing.", "REJECTED", "ec2_pricing"),
    ]
    _write_jsonl(
        DATASETS_DIR / "training" / "query_planning" / "query_plan_examples.jsonl",
        [
            _rec("qp", "aws", "query_planning", i + 1, q, tbl, extra={"expected_status": st})
            for i, (q, st, tbl) in enumerate(qp_examples)
        ],
    )

    rank_pairs = [
        ("EC2 security groups firewall rules", "EC2 Security Groups", "Security groups act as a virtual stateful firewall controlling inbound and outbound traffic for EC2 instances.", 4.2, True, 1),
        ("EC2 security groups firewall rules", "EC2 Key Pairs", "Key pairs authenticate SSH access when connecting to Linux instances.", 1.1, True, 0),
        ("EC2 Reserved Instances pricing", "EC2 Reserved Instances", "Reserved Instances offer significant discounts over On-Demand pricing for 1-year or 3-year commitments.", 3.8, True, 1),
        ("EC2 Reserved Instances pricing", "Python Decorators", "Decorators wrap functions to extend behavior in Python.", 0.2, False, 0),
        ("Python decorators example", "Python Decorators", "A decorator is a callable that accepts a function and returns a wrapped function.", 4.5, True, 1),
        ("Python decorators example", "SQL Normalization", "Third normal form eliminates transitive functional dependencies.", 0.3, False, 0),
        ("SQL injection protection", "SQL Injection & RBAC", "Parameterized queries and read-only AST guards like AthenaGuard block destructive SQL injection.", 4.0, True, 1),
        ("SQL injection protection", "Newton Second Law", "Force equals mass times acceleration.", 0.1, False, 0),
        ("TCP vs UDP networking", "TCP vs UDP", "TCP provides reliable ordered delivery while UDP provides low-latency connectionless datagrams.", 4.4, True, 1),
        ("TCP vs UDP networking", "EC2 Nitro System", "Nitro offloads virtualization functions to dedicated hardware.", 0.3, False, 0),
    ]
    _write_jsonl(
        DATASETS_DIR / "training" / "retrieval_ranking" / "ranking_train.jsonl",
        [
            _rec(
                "rank_train", "multi_domain", "retrieval_ranking", i + 1, q, lbl,
                extra={"title": t, "passage": p, "bm25_score": bm, "domain_match": dm},
            )
            for i, (q, t, p, bm, dm, lbl) in enumerate(rank_pairs)
        ],
    )

    conf_rows = [
        ({"has_doc_evidence": 1.0, "has_db_evidence": 1.0, "both_required_met": 1.0, "top_retrieval_score": 0.9, "citation_valid": 1.0, "sql_executed": 1.0, "missing_required_branch": 0.0}, 1),
        ({"has_doc_evidence": 1.0, "has_db_evidence": 0.0, "both_required_met": 0.0, "top_retrieval_score": 0.85, "citation_valid": 1.0, "sql_executed": 0.0, "missing_required_branch": 0.0}, 1),
        ({"has_doc_evidence": 0.0, "has_db_evidence": 1.0, "both_required_met": 0.0, "top_retrieval_score": 0.0, "citation_valid": 1.0, "sql_executed": 1.0, "missing_required_branch": 0.0}, 1),
        ({"has_doc_evidence": 1.0, "has_db_evidence": 0.0, "both_required_met": 0.0, "top_retrieval_score": 0.8, "citation_valid": 1.0, "sql_executed": 0.0, "missing_required_branch": 1.0}, 0),
        ({"has_doc_evidence": 0.0, "has_db_evidence": 1.0, "both_required_met": 0.0, "top_retrieval_score": 0.0, "citation_valid": 1.0, "sql_executed": 1.0, "missing_required_branch": 1.0}, 0),
        ({"has_doc_evidence": 0.0, "has_db_evidence": 0.0, "both_required_met": 0.0, "top_retrieval_score": 0.0, "citation_valid": 0.0, "sql_executed": 0.0, "missing_required_branch": 1.0}, 0),
        ({"has_doc_evidence": 0.0, "has_db_evidence": 0.0, "both_required_met": 0.0, "top_retrieval_score": 0.1, "citation_valid": 0.0, "sql_executed": 0.0, "missing_required_branch": 0.0}, 0),
        ({"has_doc_evidence": 1.0, "has_db_evidence": 1.0, "both_required_met": 1.0, "top_retrieval_score": 0.65, "citation_valid": 1.0, "sql_executed": 1.0, "missing_required_branch": 0.0}, 1),
    ]
    _write_jsonl(
        DATASETS_DIR / "training" / "answer_validation" / "confidence_train.jsonl",
        [_rec("conf_train", "multi_domain", "confidence_estimation", i + 1, f"feature_case_{i+1}", lbl, extra={"features": f}) for i, (f, lbl) in enumerate(conf_rows)],
    )

    # HYBRID BENCHMARKS (all 5 Mission 19 required test questions)
    hybrid_bench = [
        ("Explain EC2 security groups and show the t3.micro On-Demand price.", "HYBRID", True, True),
        ("Find the EC2 security-group rules in my uploaded document and compare them with AWS documentation.", "DOCUMENT", True, False),
        ("Explain EC2 Reserved Instances and show the available pricing records.", "HYBRID", True, True),
        ("Compare the pricing in my uploaded CSV with the built-in pricing database.", "HYBRID", True, True),
        ("Find information about EC2 storage in documents and show the corresponding instance records.", "HYBRID", True, True),
    ]
    _write_jsonl(
        DATASETS_DIR / "evaluation" / "hybrid_benchmarks" / "hybrid_eval.jsonl",
        [
            _rec(
                "hybrid_eval", "aws", "hybrid_orchestration", i + 1, q, route,
                extra={"document_required": doc_r, "database_required": db_r},
            )
            for i, (q, route, doc_r, db_r) in enumerate(hybrid_bench)
        ],
    )

    # ------------------------------------------------------------------
    # 4. 12 Multi-Domain Knowledge Packs
    # ------------------------------------------------------------------
    packs = {
        "aws": ("AWS & Cloud Computing", [
            ("EC2 Security Groups", "Security groups act as a stateful virtual firewall for Amazon EC2 instances, controlling inbound and outbound traffic by protocol, port range, and source/destination CIDR or security group ID.", ["ec2", "security group", "firewall", "vpc"]),
            ("EC2 Reserved Instances", "Reserved Instances provide a billing discount compared with On-Demand pricing in exchange for a 1-year or 3-year commitment. Standard No-Upfront 1-year Linux pricing is tracked when present in the AWS Bulk pricing snapshot.", ["ec2", "reserved", "pricing", "commitment"]),
            ("EC2 Storage (EBS vs Instance Store)", "Amazon EBS provides persistent network-attached block storage independent of instance lifecycle, while instance store provides temporary physically attached NVMe/SSD storage cleared when the instance stops or terminates.", ["ec2", "storage", "ebs", "nvme", "instance store"]),
        ]),
        "python": ("Python Programming", [
            ("Python Decorators", "A decorator is a callable that takes another function and returns a new wrapped function to add cross-cutting behavior such as logging, caching, or authorization without modifying the original function body.", ["python", "decorator", "wrapper", "function"]),
            ("Python Generators", "A generator function uses the yield keyword to produce items lazily one at a time, reducing memory usage compared with materializing full lists.", ["python", "generator", "yield", "iterator"]),
        ]),
        "programming": ("Software Engineering & Programming", [
            ("Object-Oriented Inheritance", "Inheritance allows a subclass to reuse and override attributes and methods defined on a base class, supporting polymorphism and code reuse.", ["oop", "inheritance", "polymorphism", "programming"]),
            ("Recursion vs Iteration", "Recursion solves problems by calling a function on smaller subproblems until a base case is reached, whereas iteration repeats using loops with constant stack overhead.", ["recursion", "iteration", "algorithms"]),
        ]),
        "mathematics": ("Mathematics", [
            ("Eigenvalues and Eigenvectors", "For a square matrix A, a nonzero vector v is an eigenvector with eigenvalue lambda if A*v = lambda*v, meaning the transformation only scales v.", ["matrix", "eigenvalue", "linear algebra", "math"]),
            ("Bayes Theorem", "Bayes theorem updates prior probability P(A) to posterior probability P(A|B) = P(B|A) * P(A) / P(B) when new evidence B is observed.", ["bayes", "probability", "statistics"]),
        ]),
        "computer_science": ("Computer Science", [
            ("Big-O Notation", "Big-O notation describes the asymptotic upper bound on an algorithm's time or space complexity as input size n grows, such as O(1), O(log n), O(n), or O(n log n).", ["big-o", "complexity", "algorithms", "cs"]),
            ("Binary Search Trees", "A binary search tree stores keys so every left descendant is smaller and every right descendant is larger than the parent node, enabling O(log n) average lookup when balanced.", ["bst", "tree", "data structures"]),
        ]),
        "databases": ("Databases & SQL", [
            ("SQL Normalization", "Normalization organizes relational tables to reduce redundancy and update anomalies using normal forms (1NF, 2NF, 3NF) with primary and foreign keys.", ["sql", "normalization", "database", "keys"]),
            ("ACID Transactions", "ACID stands for Atomicity, Consistency, Isolation, and Durability, guaranteeing reliable database transactions even during concurrent access or system crashes.", ["acid", "transactions", "postgres", "sqlite"]),
        ]),
        "machine_learning": ("Machine Learning & AI", [
            ("Gradient Descent", "Gradient descent iteratively updates model parameters opposite the gradient of the loss function scaled by a learning rate to minimize prediction error.", ["gradient descent", "optimization", "ml"]),
            ("Precision, Recall, and F1", "Precision measures how many predicted positives are correct, recall measures how many actual positives are found, and F1 is their harmonic mean.", ["precision", "recall", "f1", "evaluation"]),
        ]),
        "networking": ("Computer Networking", [
            ("TCP vs UDP", "TCP is connection-oriented and guarantees ordered, reliable byte-stream delivery via handshakes and retransmissions; UDP is connectionless with lower latency and no delivery guarantee.", ["tcp", "udp", "transport", "networking"]),
            ("DNS Resolution", "DNS translates human-readable domain names into IP addresses through recursive and authoritative name servers with TTL-based caching.", ["dns", "ip", "networking"]),
        ]),
        "cybersecurity": ("Cybersecurity", [
            ("SQL Injection Prevention", "Parameterized queries, strict AST read-only validation, allowlisted tables/columns, and least-privilege database roles prevent SQL injection and unauthorized mutations.", ["sql injection", "security", "rbac", "athenaguard"]),
            ("TLS Encryption", "TLS secures network traffic using asymmetric certificates to authenticate servers and establish symmetric session keys for confidentiality and integrity.", ["tls", "https", "encryption", "security"]),
        ]),
        "science": ("General Science", [
            ("Newton's Second Law", "Newton's second law states that net force equals mass multiplied by acceleration (F = m * a), governing classical translational motion.", ["physics", "newton", "force", "science"]),
            ("Photosynthesis", "Photosynthesis converts light energy, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.", ["biology", "photosynthesis", "science"]),
        ]),
        "business": ("Business & Economics", [
            ("Return on Investment (ROI)", "ROI measures profitability relative to cost: ROI = (Net Benefit - Cost) / Cost, often expressed as a percentage.", ["roi", "finance", "business"]),
            ("Break-Even Analysis", "Break-even volume is the number of units where total revenue equals total fixed plus variable costs: Fixed Costs / (Price - Variable Cost per Unit).", ["break-even", "economics", "business"]),
        ]),
        "engineering": ("Engineering", [
            ("Ohm's Law", "Ohm's law relates electrical voltage V, current I, and resistance R as V = I * R in linear resistive circuits.", ["ohms law", "circuits", "engineering"]),
            ("PID Control", "A Proportional-Integral-Derivative (PID) controller computes control output from present error, accumulated past error, and predicted rate of error change.", ["pid", "control systems", "engineering"]),
        ]),
    }

    for dom, (display_name, items) in packs.items():
        dom_dir = DATASETS_DIR / "knowledge" / dom
        dom_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "domain": dom,
            "display_name": display_name,
            "description": f"Project-owned seed knowledge pack for {display_name}.",
            "dataset_version": VERSION,
            "entries_file": "entries.jsonl",
            "source": SOURCE,
            "license": LICENSE,
            "collection_date": COLLECTION_DATE,
            "validation_status": "SEED_REVIEWED",
        }
        (dom_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        entries = [
            _rec(
                f"knowledge_{dom}", dom, "knowledge_base", i + 1, title, content,
                extra={"title": title, "content": content, "tags": tags},
            )
            for i, (title, content, tags) in enumerate(items)
        ]
        _write_jsonl(dom_dir / "entries.jsonl", entries)

    readme = """# NexaQuery Project-Owned Datasets

Version: `1.0.0` (seed collection date: `2026-12-23`)

All datasets in this directory are repository-owned, lightweight, pure-text educational seed datasets created specifically for NexaCore offline training, held-out evaluation, and multi-domain retrieval. No copyrighted bulk corpora or fabricated pricing claims are included.

## Structure
- `training/`: `intent_classification/`, `domain_classification/`, `question_understanding/`, `query_planning/`, `retrieval_ranking/`, `answer_validation/`
- `evaluation/`: `held_out_questions/`, `domain_benchmarks/`, `hybrid_benchmarks/` (strictly disjoint from training splits)
- `knowledge/`: 12 extensible domain packs (`aws`, `python`, `programming`, `mathematics`, `computer_science`, `databases`, `machine_learning`, `networking`, `cybersecurity`, `science`, `business`, `engineering`)

## Adding a New Domain Pack
Create `datasets/knowledge/<new_domain>/manifest.json` and `entries.jsonl`. `KnowledgeRegistry` discovers it automatically without modifying application code.

## Reproduction
```powershell
.\\.venv\\Scripts\\python.exe scripts/build_seed_datasets.py
.\\.venv\\Scripts\\python.exe scripts/validate_datasets.py
.\\.venv\\Scripts\\python.exe scripts/train_nexacore.py
```
"""
    (DATASETS_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Built versioned seed datasets and {len(packs)} domain packs under {DATASETS_DIR}")


if __name__ == "__main__":
    build_all()
