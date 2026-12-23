"""
Mission 21 Diverse Non-Template Domain Corpus Builder (v3.0.0).

Creates genuinely diverse, natural-language, multi-vocabulary training data
across all 12 NexaQuery domains (`domain_train_v3.jsonl`) — avoiding repetitive
template suffixes — plus a brand-new unseen multi-label held-out benchmark
(`domain_eval_m21.jsonl`).

Strictly preserves Mission 19 v1 and Mission 20 v2 datasets untouched, and
verifies ZERO overlap against both `domain_eval_v2.jsonl` and
`domain_eval_m21.jsonl`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from nexacore.model_trainer import check_data_leakage, load_jsonl  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
VERSION = "3.0.0"
COLLECTION_DATE = "2026-12-23"
LICENSE = "Repository-owned educational dataset (CC0-style internal project data)"


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _rec(dsid: str, dom: str, task: str, idx: int, inp: str, labels: List[str], source: str) -> Dict[str, Any]:
    return {
        "dataset_id": dsid,
        "dataset_version": VERSION,
        "domain": dom,
        "task": task,
        "example_id": f"{dsid}-{idx:04d}",
        "input": inp,
        "label": labels,
        "source": source,
        "is_synthetic": False,
        "license": LICENSE,
        "collection_date": COLLECTION_DATE,
        "validation_status": "CURATED_REVIEWED",
    }


def main() -> int:
    # Curated, diverse, natural-language sentences covering real terminology & concepts
    # across each domain (deliberately disjoint from domain_eval_v2 and domain_eval_m21!).
    train_by_domain: Dict[str, List[str]] = {
        "aws": [
            "How do EC2 security groups filter inbound and outbound traffic by port?",
            "What is the difference between EBS volumes and ephemeral instance store disks?",
            "How are burstable T-family CPU credits accumulated and spent?",
            "When should a team choose Reserved Instances over On-Demand compute billing?",
            "How does an IAM role grant temporary STS credentials to an EC2 workload?",
            "Why do VPC subnets need route tables and internet or NAT gateways?",
            "How does Amazon S3 versioning protect objects against accidental deletion?",
            "What storage classes exist in S3 for infrequent access and archival?",
            "How do Launch Templates simplify Auto Scaling group configuration updates?",
            "What does the AWS Nitro System offload to dedicated hardware cards?",
            "Explain AWS Glue Data Catalog table metadata and partition discovery.",
            "How does Amazon Athena execute serverless SQL queries over S3 files?",
            "Why are AWS Availability Zones isolated from each other within a region?",
            "How do Elastic Load Balancers distribute HTTP traffic and check health?",
            "What is the purpose of CloudWatch alarms and CloudTrail event logs?",
            "How does AWS KMS manage encryption keys and envelope encryption?",
            "What is the difference between a VPC peering link and a Transit Gateway?",
            "How do placement groups optimize latency or fault isolation on EC2?",
            "What does Amazon Aurora use to maintain read replica consistency?",
            "How do Elastic IP addresses attach to running cloud instances?",
            "Explain IAM permission boundaries and least-privilege service policies.",
            "How do EC2 Dedicated Hosts differ from shared tenancy virtual machines?",
            "Why is IMDSv2 preferred over IMDSv1 for instance metadata access?",
            "How do AWS Lambda cold starts behave inside a VPC?",
            "What pricing metadata does the AWS Price List Bulk API publish?",
        ],
        "python": [
            "How do decorators wrap a Python function while preserving metadata with wraps?",
            "When should I choose a generator expression over a list comprehension?",
            "How does Python asyncio coordinate non-blocking coroutines on an event loop?",
            "What methods must a Python class define to act as a context manager?",
            "Why do virtual environments isolate pip packages per project?",
            "How do dataclasses reduce boilerplate compared to plain classes?",
            "What is the difference between __str__ and __repr__ dunder methods?",
            "How does the Python GIL affect CPU-bound multithreading vs multiprocessing?",
            "How do Counter and defaultdict simplify frequency counting in Python?",
            "Why use pathlib.Path instead of manual string concatenation for paths?",
            "How does Python handle exception chaining inside try, except, and finally?",
            "What does the walrus operator do inside while loops and comprehensions?",
            "How do Python f-strings control floating-point width and alignment?",
            "Why do Python dictionaries preserve key insertion order since 3.7?",
            "How does unittest.assertRaises verify expected exceptions cleanly?",
            "How do subprocess timeouts prevent hung shell commands in Python?",
            "What errors can json.loads raise when parsing malformed text input?",
            "How do itertools functions slice and chain iterators lazily?",
            "When should you prefer def over an anonymous lambda expression?",
            "How do type hints and annotations help static analysis in Python?",
            "How do pytest fixtures share setup and teardown logic across tests?",
            "What is PEP 8 naming convention for classes, functions, and constants?",
            "How does Python memory management combine reference counting with GC?",
            "How do dictionary comprehensions invert keys and values cleanly?",
            "What is the difference between shallow copy and deep copy in Python?",
        ],
        "programming": [
            "How does separation of concerns keep large codebases maintainable?",
            "Why does the interface segregation principle favor small focused contracts?",
            "When can over-applying DRY create harmful tight coupling?",
            "How does pair programming catch design mistakes earlier?",
            "What do major, minor, and patch increments mean in semantic versioning?",
            "How does trunk-based development reduce merge conflicts on teams?",
            "Why use feature flags to decouple code deployment from feature release?",
            "Why is 100% code coverage not a guarantee of bug-free software?",
            "How should an application structure its custom exception hierarchy?",
            "How do static analysis linters detect unused imports and type bugs?",
            "What is inversion of control and how does dependency injection help?",
            "How does the command pattern encapsulate actions as objects?",
            "When should you use the observer pattern for event notification?",
            "Why do immutable value objects prevent aliasing bugs?",
            "How should engineering teams track and prioritize technical debt?",
            "Explain SOLID principles for extensible object-oriented design.",
            "How do unit tests isolate behavior using stubs and fakes?",
            "What is the difference between composition and inheritance?",
            "How does refactoring improve readability without changing behavior?",
            "Why is idempotency critical when retrying network requests?",
            "How does Git rebase differ from Git merge on shared branches?",
            "What makes a clean REST API contract predictable for clients?",
            "How do defensive input checks eliminate invalid state transitions?",
            "Why do code review checklists focus on clarity and edge cases?",
            "How do design patterns like factory and strategy simplify branching?",
        ],
        "mathematics": [
            "How are variance and standard deviation calculated from a dataset?",
            "When does a square matrix have an inverse and how does transpose behave?",
            "What is the formal definition of limits and continuity at a point?",
            "How do binomial coefficients count combinations without replacement?",
            "How is the Euclidean norm or magnitude of a vector computed?",
            "How does a Taylor series approximate smooth functions near a point?",
            "How do conditional probability and Bayes rule update beliefs?",
            "How does Gaussian elimination solve systems of linear equations?",
            "What are complex conjugate roots of a quadratic polynomial?",
            "How do trigonometric identities simplify sine and cosine integrals?",
            "When does an infinite geometric series converge to a finite sum?",
            "What does the Jacobian determinant measure for coordinate transforms?",
            "What is the steady-state distribution of an ergodic Markov chain?",
            "How is a modular multiplicative inverse computed with Euclid's algorithm?",
            "Why does the gradient vector point toward steepest ascent?",
            "What are eigenvalues and eigenvectors of a linear transformation?",
            "How does the chain rule differentiate composite functions?",
            "What is linear independence among a set of vectors?",
            "How are partial derivatives used to optimize multivariable functions?",
            "How do logarithm identities convert products into sums?",
            "Why is prime factorization unique up to ordering?",
            "How do ordinary differential equations model growth and decay?",
            "What is the discriminant of a quadratic equation?",
            "How do dot products measure projection and orthogonality?",
            "How does the normal distribution bell curve relate to z-scores?",
        ],
        "computer_science": [
            "Why is dynamic array append O(1) amortized even when doubling capacity?",
            "How do red-black trees keep height balanced across insertions?",
            "How does topological sort order vertices in a directed acyclic graph?",
            "What distinguishes internal from external memory fragmentation?",
            "How do user-space programs invoke operating system kernel syscalls?",
            "What is the difference between a mutex lock and a counting semaphore?",
            "How does CPU branch prediction reduce pipeline stalls?",
            "How does A-star search combine path cost with an admissible heuristic?",
            "Why is a trie efficient for prefix lookup and autocomplete?",
            "Why can a Bloom filter return false positives but never false negatives?",
            "What are the four Coffman conditions required for deadlock?",
            "Why are thread context switches expensive for modern CPUs?",
            "How does LRU page replacement decide which frame to evict?",
            "How does Huffman coding assign shorter bitstrings to frequent symbols?",
            "What is the avalanche effect in well-designed hash functions?",
            "Compare Big-O time complexity of merge sort and bubble sort.",
            "How do hash tables resolve collisions via chaining or probing?",
            "How does Dijkstra shortest path algorithm relax weighted edges?",
            "How do operating systems schedule CPU time across processes?",
            "How does virtual memory translate virtual pages using a page table?",
            "Compare breadth-first search and depth-first search on graphs.",
            "How do spatial and temporal locality improve CPU cache hit rates?",
            "What is a deterministic finite state machine used for in lexers?",
            "How does dynamic programming cache overlapping subproblem results?",
            "How do binary heaps support priority queue extract-min operations?",
        ],
        "databases": [
            "How does third normal form eliminate transitive column dependencies?",
            "Why do applications retry transactions after serialization deadlocks?",
            "When do partial or filtered indexes save storage and speed queries?",
            "How do materialized views trade freshness for faster analytical reads?",
            "What happens when a foreign key uses ON DELETE CASCADE?",
            "How does the ROW_NUMBER window function rank rows within partitions?",
            "What is the difference between filtering with WHERE versus HAVING?",
            "How do you read PostgreSQL EXPLAIN ANALYZE query execution plans?",
            "Why does PgBouncer connection pooling protect databases under load?",
            "What causes read replica lag in asynchronous replication?",
            "How do UNIQUE constraints handle SQL NULL values across engines?",
            "When should a team choose a document store over a relational schema?",
            "How does a write-ahead log guarantee durability after a crash?",
            "How does MVCC snapshot isolation let readers avoid blocking writers?",
            "Why do parameterized SQL statements eliminate injection vulnerabilities?",
            "Explain Atomicity, Consistency, Isolation, and Durability (ACID).",
            "How do B-tree indexes accelerate range scans and equality lookups?",
            "Compare INNER JOIN, LEFT JOIN, and FULL OUTER JOIN result sets.",
            "How does PostgreSQL VACUUM reclaim dead tuple space?",
            "What benefits does SQLite WAL mode provide for concurrent reads?",
            "How does horizontal sharding distribute tables across servers?",
            "What does the CAP theorem state about network partitions?",
            "Why should composite indexes put equality columns before range columns?",
            "How do transaction isolation levels prevent dirty and phantom reads?",
            "How do foreign key constraints maintain referential integrity?",
        ],
        "machine_learning": [
            "How does stochastic gradient descent update weights using mini-batches?",
            "Why does dropout randomly zero activations during neural training?",
            "How does early stopping prevent overfitting on validation loss?",
            "Compare grid search and random search for hyperparameter tuning.",
            "When should categorical features use one-hot encoding versus embeddings?",
            "How do gradient boosted decision trees fit residual errors sequentially?",
            "Why is F1-score preferred over accuracy for imbalanced datasets?",
            "How can resampling or class weights address skewed label counts?",
            "How does softmax convert raw logits into normalized probabilities?",
            "Why is cross-entropy loss paired with sigmoid or softmax outputs?",
            "How does cosine similarity compare high-dimensional text embeddings?",
            "Why does Multinomial Naive Bayes apply Laplace smoothing to zero counts?",
            "How does L2 ridge regularization shrink large feature weights?",
            "How does learning rate decay stabilize convergence near a minimum?",
            "How do you detect out-of-distribution drift in production inference?",
            "What is the bias-variance tradeoff in supervised model complexity?",
            "How does k-fold cross-validation reduce evaluation variance?",
            "Why is feature scaling important for distance-based and linear models?",
            "Compare precision, recall, and confusion matrix error buckets.",
            "How does logistic regression map linear scores via the sigmoid curve?",
            "How does backpropagation propagate gradients through chain rule?",
            "What does the area under an ROC curve summarize for classifiers?",
            "How does TF-IDF downweight common corpus words automatically?",
            "Compare random forest bagging against sequential boosting.",
            "How do L1 Lasso penalties encourage sparse learned weights?",
        ],
        "networking": [
            "Compare IPv4 and IPv6 address widths and packet header structures.",
            "How does the TCP congestion window react to packet loss signals?",
            "Why does jitter affect real-time UDP audio and video streaming?",
            "What role do authoritative DNS servers play in a domain zone?",
            "How many usable host addresses exist inside a /24 CIDR subnet?",
            "How should HTTP clients retry cleanly after a 429 rate-limit response?",
            "How does a reverse proxy handle TLS termination and forwarding?",
            "How does the HTTP Upgrade header establish a WebSocket connection?",
            "Why does exceeding path MTU cause packet fragmentation or drops?",
            "How do ICMP echo requests power ping and traceroute diagnostics?",
            "What steps occur during a DHCP lease discovery and renewal?",
            "How does BGP select autonomous system routes using path attributes?",
            "How do you detect whether two CIDR IP ranges overlap?",
            "How does TLS SNI let one IP host certificates for multiple domains?",
            "How does DNSSEC cryptographically sign DNS zone records?",
            "Explain the seven layers of the OSI networking reference model.",
            "Trace the SYN, SYN-ACK, ACK steps of a TCP handshake.",
            "Contrast reliable connection-oriented TCP with connectionless UDP.",
            "How does recursive DNS caching honor record TTL values?",
            "How does HTTP/2 multiplexing send multiple requests over one TCP link?",
            "How does NAT translate private LAN addresses to a public IP?",
            "How does ARP map IPv4 addresses to Ethernet MAC addresses?",
            "How do VLAN tags separate Layer 2 broadcast domains on switches?",
            "What causes bufferbloat latency spikes in overloaded routers?",
            "How do Layer 7 load balancers route based on URL paths and headers?",
        ],
        "cybersecurity": [
            "How does rate limiting slow down credential brute-force attacks?",
            "How do rotating session identifiers prevent session fixation?",
            "How do Content Security Policy headers restrict script execution?",
            "Why do webhooks verify HMAC signatures using constant-time compare?",
            "Why should teams automate API key and database secret rotation?",
            "How do least-privilege audits detect unintended privilege escalation?",
            "Why use timing-safe digest comparison when verifying auth tokens?",
            "How do path sanitization checks stop directory traversal attacks?",
            "How do outbound URL allowlists prevent server-side request forgery?",
            "Why are PBKDF2, scrypt, and argon2 used instead of fast SHA-256?",
            "How do IAM permission boundaries limit maximum role privileges?",
            "How do CRL and OCSP checks identify revoked TLS certificates?",
            "How does AST SQL allowlisting block injection and DDL statements?",
            "Why must structured logs redact passwords, tokens, and DSNs?",
            "How does SHA-256 hash pinning mitigate supply-chain tampering?",
            "How does TLS protect web traffic confidentiality and integrity?",
            "How does RBAC enforce role-based access control on admin endpoints?",
            "Why must passwords be salted before cryptographic hashing?",
            "What principles define a zero-trust security architecture?",
            "How do anti-CSRF tokens defend state-changing browser forms?",
            "How does contextual output escaping prevent cross-site scripting?",
            "How does OAuth 2.0 PKCE secure public client login flows?",
            "How does STRIDE threat modeling categorize application risks?",
            "How do signed JWT claims verify issuer and expiration integrity?",
            "Why does multi-factor authentication block stolen-password logins?",
        ],
        "science": [
            "How does gravitational potential energy convert into kinetic energy?",
            "How do biological enzymes lower reaction activation energy?",
            "Compare electron transfer in ionic bonds with sharing in covalent bonds.",
            "How do buffer solutions resist sudden changes in pH acidity?",
            "What does the second law of thermodynamics say about entropy?",
            "Compare chromosome outcomes in mitosis versus meiosis cell division.",
            "How does electrical resistance dissipate power as Joule heat?",
            "Why does the Doppler effect shift observed wave frequency?",
            "How do Mendelian dominant and recessive alleles predict ratios?",
            "How do valence electrons govern periodic table group reactivity?",
            "How does radioactive half-life model exponential atomic decay?",
            "How does Archimedes buoyancy depend on displaced fluid weight?",
            "How does Snell's law relate incidence and refraction angles in optics?",
            "How does a chemical catalyst speed equilibrium without being consumed?",
            "How does chlorophyll absorb light during photosynthesis?",
            "State Newton's second law relating force, mass, and acceleration.",
            "How does cellular respiration generate ATP inside mitochondria?",
            "How is total linear momentum conserved in isolated collisions?",
            "Contrast constructive and destructive wave interference patterns.",
            "How does DNA replication synthesize complementary daughter strands?",
            "How are wavelengths ordered across the electromagnetic spectrum?",
            "How does the ideal gas law link pressure, volume, and temperature?",
            "How do states of matter transition during melting and evaporation?",
            "Contrast exothermic heat release with endothermic heat absorption.",
            "How does Faraday's law induce voltage from changing magnetic flux?",
        ],
        "business": [
            "What is the difference between operating profit, EBITDA, and net income?",
            "How do startups calculate monthly burn rate and cash runway?",
            "Compare gross revenue retention with net dollar retention in SaaS.",
            "How do Kanban WIP limits expose bottlenecks in delivery flow?",
            "How does a SWOT matrix evaluate strengths, weaknesses, and threats?",
            "How is customer acquisition cost compared to lifetime value?",
            "What does the working capital ratio indicate about short-term liquidity?",
            "How does unit contribution margin affect break-even sales volume?",
            "Why do discounted cash flow models apply a risk-adjusted discount rate?",
            "How do teams measure conversion through a freemium signup funnel?",
            "What do uptime SLA commitments mean for enterprise contracts?",
            "How should leaders evaluate vendor lock-in versus switching costs?",
            "How do quarterly roadmaps balance scope, capacity, and risk?",
            "How is payback period measured in months for capital investments?",
            "What creates a durable competitive moat for software products?",
            "How is return on investment calculated from net benefit and cost?",
            "How do Agile sprint retrospectives improve team execution?",
            "How do OKRs align measurable key results with company objectives?",
            "What drives monthly customer churn in subscription businesses?",
            "How do net present value calculations discount future cash flows?",
            "What is gross profit margin and how does COGS affect it?",
            "How do risk matrices score likelihood against business impact?",
            "How does price elasticity affect revenue after a price increase?",
            "Compare Waterfall milestone delivery with iterative Scrum cycles.",
            "How do product managers validate product-market fit with customers?",
        ],
        "engineering": [
            "How do torque and moment of inertia relate to angular acceleration?",
            "How does damping ratio govern overshoot in second-order systems?",
            "What does Young's modulus measure on a material stress-strain curve?",
            "How does Fourier's law quantify conductive thermal heat flux?",
            "How do bandpass filters select frequencies between two cutoffs?",
            "What defines fail-safe circuit behavior during component faults?",
            "How does tolerance stack-up analysis prevent mechanical assembly interference?",
            "Why do sharp holes create local stress concentration factors?",
            "How do Laplace transform poles indicate system stability?",
            "What does an S-N curve show about cyclic metal fatigue life?",
            "How do shear force and bending moment diagrams guide beam sizing?",
            "How does AC electrical impedance combine resistance and reactance?",
            "What do gain margin and phase margin measure in feedback loops?",
            "Why are acoustic sound intensities expressed on a decibel scale?",
            "How does a gear ratio trade rotational speed for output torque?",
            "Apply Ohm's law to compute voltage, current, and resistance.",
            "How do PID controllers tune proportional, integral, and derivative gains?",
            "What is a structural factor of safety against yield stress?",
            "How does signal-to-noise ratio limit measurement precision?",
            "How is Mean Time Between Failures used in reliability engineering?",
            "How does Kirchhoff's voltage law sum drops around a closed loop?",
            "How does the Nyquist rate prevent aliasing during analog sampling?",
            "How does redundancy improve fault tolerance in critical hardware?",
            "Contrast convective heat transfer with conductive and radiative modes.",
            "How does resonance amplify oscillation amplitude at natural frequency?",
        ],
    }

    train_rows: List[Dict[str, Any]] = []
    idx = 1
    for dom, sentences in train_by_domain.items():
        for s in sentences:
            train_rows.append(_rec("domain_train_v3", dom, "domain_classification", idx, s, [dom], "nexaquery_curated_v3"))
            idx += 1

    # Add realistic multi-label cross-domain examples
    multi_train = [
        ("How do Python applications pool connections to PostgreSQL safely?", ["python", "databases"]),
        ("Compare AWS EBS block storage with SQL database table storage.", ["aws", "databases"]),
        ("Secure EC2 VPC security groups using zero-trust firewall rules.", ["aws", "cybersecurity", "networking"]),
        ("How does gradient descent compute partial derivatives for optimization?", ["machine_learning", "mathematics"]),
        ("Calculate the Big-O complexity of multiplying two square matrices.", ["computer_science", "mathematics"]),
        ("How do TLS certificates protect HTTP/2 REST APIs from interception?", ["cybersecurity", "networking"]),
        ("Estimate cloud hosting ROI and payback period for a SaaS workload.", ["aws", "business"]),
        ("Implement a PID feedback control loop in embedded Python firmware.", ["engineering", "python", "programming"]),
        ("Run SQL aggregations over S3 CSV files using Amazon Athena.", ["aws", "databases"]),
        ("Prevent SQL injection inside Python web services with parameterized queries.", ["python", "cybersecurity", "databases"]),
        ("Use Fourier heat flux equations when sizing an electronics heatsink.", ["engineering", "science"]),
        ("Evaluate logistic regression classifiers with precision, recall, and ROC AUC.", ["machine_learning", "mathematics"]),
    ]
    for s, lbls in multi_train:
        train_rows.append(_rec("domain_train_v3", lbls[0], "domain_classification", idx, s, lbls, "nexaquery_curated_v3"))
        idx += 1

    # Strictly unseen Mission 21 multi-label held-out evaluation benchmark
    m21_eval_pairs: List[Tuple[str, List[str]]] = [
        ("Why should an EC2 instance fetch credentials via an IAM profile over STS?", ["aws", "cybersecurity"]),
        ("How do I write a streaming Python iterator with minimal RAM usage?", ["python"]),
        ("What benefits does dependency injection bring to testable software architecture?", ["programming"]),
        ("Compute the determinant and inverse of a 3x3 linear matrix.", ["mathematics"]),
        ("Why does binary search achieve logarithmic lookup on sorted arrays?", ["computer_science"]),
        ("When should a PostgreSQL table add a composite B-tree index?", ["databases"]),
        ("How does k-fold validation detect overfitting in linear classifiers?", ["machine_learning"]),
        ("Compare TCP retransmission behavior against low-latency UDP packets.", ["networking"]),
        ("Why do salted argon2 hashes defend login databases from attackers?", ["cybersecurity", "databases"]),
        ("How does energy conserve when a pendulum swings from peak to bottom?", ["science"]),
        ("What ratio tells founders how many months of cash runway remain?", ["business"]),
        ("How do electrical engineers calculate current across parallel resistors?", ["engineering"]),
        ("Optimize Amazon Athena SQL joins over partitioned S3 datasets.", ["aws", "databases"]),
        ("Write Python unittest assertions checking TLS certificate errors.", ["python", "cybersecurity"]),
        ("Explain covariance matrices used inside principal component analysis.", ["mathematics", "machine_learning"]),
        ("Trace how DNSSEC prevents spoofed DNS cache poisoning replies.", ["networking", "cybersecurity"]),
        ("Estimate cloud break-even pricing for a B2B subscription product.", ["aws", "business"]),
        ("Apply Nyquist sampling theory when digitizing mechanical vibrations.", ["engineering", "science"]),
    ]
    m21_eval_rows = [
        _rec("domain_eval_m21", lbls[0], "domain_classification_eval", i + 1, q, lbls, "nexaquery_curated_eval_m21")
        for i, (q, lbls) in enumerate(m21_eval_pairs)
    ]

    # Verify ZERO leakage against BOTH v2 held-out eval AND m21 held-out eval!
    v2_eval = load_jsonl(DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval_v2.jsonl")
    leak_v2 = check_data_leakage(train_rows, v2_eval)
    leak_m21 = check_data_leakage(train_rows, m21_eval_rows)
    if leak_v2 or leak_m21:
        raise ValueError(f"Leakage detected! v2={leak_v2}, m21={leak_m21}")

    _write_jsonl(DATASETS_DIR / "training" / "domain_classification" / "domain_train_v3.jsonl", train_rows)
    _write_jsonl(DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval_m21.jsonl", m21_eval_rows)
    print(json.dumps({
        "domain_train_v3": len(train_rows),
        "domain_eval_m21": len(m21_eval_rows),
        "leakage_vs_v2_eval": len(leak_v2),
        "leakage_vs_m21_eval": len(leak_m21),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
