# Multi-Agent LLM for Fraud Detection

## Overview

This project presents a SIEM-inspired fraud detection platform that combines Retrieval-Augmented Generation (RAG) with a Multi-Agent Large Language Model (LLM) architecture to analyze financial transactions in real time.

The system continuously monitors transaction records stored in a structured database, retrieves relevant historical context using semantic search, and employs multiple specialized AI agents to determine whether a transaction should be **ALLOWED** or **BLOCKED**. All decisions are logged to provide traceability and support security auditing.

---

## Features

- Real-time financial transaction monitoring
- Binary fraud classification (Fraudulent / Legitimate)
- Retrieval-Augmented Generation (RAG) for contextual transaction analysis
- Multi-Agent LLM architecture
- SIEM-inspired monitoring workflow
- Decision logging and audit trail
- RESTful API built with FastAPI
- Interactive monitoring dashboard

---

## System Architecture

The platform consists of the following components:

- **Transaction Database**
  - Stores structured financial transaction records.

- **RAG Engine**
  - Retrieves semantically similar historical transactions using FAISS vector search.

- **Multi-Agent LLM Framework**
  - **Threat Analysis Agent**
    - Evaluates security threats and fraud indicators.
  - **Behavioral Analysis Agent**
    - Detects anomalous transaction behavior.
  - **Governance Analysis Agent**
    - Verifies compliance and policy rules.

- **Fusion Layer**
  - Combines the outputs from all agents to produce a final fraud decision.

- **SIEM Logging Module**
  - Records every transaction analysis and decision for monitoring and auditing.

---

## Technologies

- Python
- FastAPI
- FAISS
- Sentence Transformers
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- HTML / JavaScript Dashboard
- REST API

---

## Project Structure

```text
backend/
│
├── main.py                 # FastAPI application
├── agents.py               # Multi-agent reasoning
├── fusion_layer.py         # Decision fusion logic
├── rag_utils.py            # RAG retrieval utilities
├── rag_data/
│   ├── credit_card_fraud_10k.csv
│   ├── fraud_index.faiss
│   └── fraud_docs.txt
│
├── soc_frontend.html       # Monitoring dashboard
├── requirements.txt
└── .env
```

---

## Workflow

1. A financial transaction is received.
2. The transaction is compared with historical records using the RAG engine.
3. Relevant contextual information is retrieved through FAISS semantic search.
4. Three specialized LLM agents independently evaluate the transaction:
   - Threat Analysis
   - Behavioral Analysis
   - Governance Analysis
5. The Fusion Layer aggregates all agent outputs.
6. The system produces one of two decisions:
   - **ALLOW**
   - **BLOCK**
7. Every decision is logged for auditability and SIEM monitoring.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/cyberookie-cookie/Multi-Agent-LLM-for-Fraud-detection.git
cd Multi-Agent-LLM-for-Fraud-detection/backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file containing your API credentials.

Run the application:

```bash
python -m uvicorn main:app --reload
```

The API will be available at:

```
http://127.0.0.1:8000
```

Swagger Documentation:

```
http://127.0.0.1:8000/docs
```

---

## API Endpoints

### GET `/next-transaction`

Streams the next transaction from the dataset.

### POST `/analyze`

Analyzes a transaction using the RAG-enhanced Multi-Agent framework.

Returns:

- Fusion Score
- Threat Score
- Behavioral Score
- Governance Score
- Final Verdict (ALLOW / BLOCK)
- Natural-language explanation

---

## SIEM Capabilities

- Financial transaction monitoring
- Fraud detection
- Context-aware threat analysis
- Decision traceability
- Audit logging
- Historical transaction retrieval
- Multi-agent AI reasoning

---

## Future Improvements

- Live database integration
- Real-time event streaming with Kafka
- Interactive SIEM dashboard
- Explainable AI (XAI)
- Risk scoring visualization
- User authentication and RBAC
- Cloud deployment on Microsoft Azure
- Containerization with Docker
- Automated alerting and notifications

---

## Author

**cyberookie-cookie**
