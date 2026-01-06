# Intelligent Tutoring App - High-Level Design (HLD)

**Author:** Senior AI Architect  
**Date:** January 2026  
**Version:** 1.0  
**Status:** Design Phase

---

## 1. Executive Summary

This document outlines the architecture for a **multi-agentic intelligent tutoring system** using LangGraph, Neo4j, Qdrant, and Streamlit. The system intelligently generates, validates, and adapts questions based on user performance, maintaining a comprehensive knowledge graph of student learning patterns.

**Key Design Principles:**
- **Token Efficiency at Scale:** Heavy reasoning during pilot phase; knowledge graph-driven decisions in production
- **Multi-Agent Orchestration:** Supervisor pattern with specialized agents for each responsibility
- **Dual Memory Systems:** Vector DB for semantic search (Qdrant), Graph DB for structured knowledge (Neo4j)
- **Progressive Learning:** Adaptive question difficulty and personalized review cycles

---

## 2. System Context & Scope

### 2.1 Functional Requirements

#### Core Features
1. **Question Management**
   - Generate 20 daily questions per domain
   - Mix of MCQ and open-ended questions
   - Smart rephrasing for repeat appearances
   - Difficulty adaptation based on performance

2. **Answer Processing**
   - Real-time evaluation (MCQ/text-based)
   - Explanation generation
   - Guidance on incorrect answers
   - Progress tracking and metrics

3. **Learning Optimization**
   - Track question difficulty trajectories
   - Identify weak knowledge areas
   - Schedule spaced repetition
   - Personalized retry scheduling

4. **Analytics & Monitoring**
   - Dashboard metrics (accuracy, time, progress)
   - Learning curve visualization
   - Knowledge gap identification
   - Performance trending

### 2.2 Non-Functional Requirements

| Requirement | Target | Notes |
|------------|--------|-------|
| **Response Latency** | < 2 seconds (next question) | Sub-second agent decisions via graph queries |
| **Token Efficiency** | 80% reduction post-pilot | Knowledge graph-driven decisions |
| **Scalability** | 1000 concurrent users | Async processing, stateless agents |
| **Availability** | 99.5% uptime | Redis caching, graceful degradation |
| **Data Retention** | Indefinite | Student learning history, knowledge graph |

---

## 3. System Architecture Overview

### 3.1 High-Level Architecture Diagram

```mermaid
graph TB
    subgraph "User Interface Layer"
        UI["🎯 Streamlit Web App"]
    end
    
    subgraph "API & Session Layer"
        API["FastAPI / AsyncIO Handler"]
        SESSION["Session Manager<br/>Thread-based State"]
    end
    
    subgraph "Multi-Agent Orchestration Layer"
        LG["LangGraph<br/>State Machine"]
        
        subgraph "Agent Nodes"
            SUPER["🎓 Supervisor Agent<br/>(Router/Decision Engine)"]
            QG["📝 Question Generation Agent"]
            EV["✓ Evaluator Agent<br/>(Answer Validation)"]
            EXP["💡 Explanation Agent<br/>(Reasoning Guide)"]
            REC["🎯 Recommender Agent<br/>(Review Scheduling)"]
        end
    end
    
    subgraph "Memory & Knowledge Layer"
        NEO4J["🔗 Neo4j Graph DB<br/>Knowledge Graph"]
        QDRANT["🔍 Qdrant Vector Store<br/>Semantic Memory"]
        REDIS["⚡ Redis Cache<br/>Session State"]
    end
    
    subgraph "Observability & Metrics"
        MLFLOW["📊 MLflow<br/>Experiment Tracking"]
        LOGGER["📋 Logger<br/>Metrics Collection"]
    end
    
    subgraph "External Systems"
        LLM["🧠 LLM API<br/>(GPT/Claude)"]
        VECTOR_MODEL["🔤 Embedding Model"]
    end
    
    UI -->|User Input| API
    API -->|State| SESSION
    SESSION -->|Workflow| LG
    
    LG -->|Route| SUPER
    SUPER -->|Generate| QG
    SUPER -->|Evaluate| EV
    SUPER -->|Explain| EXP
    SUPER -->|Schedule| REC
    
    QG -->|Query| NEO4J
    QG -->|Semantic Search| QDRANT
    
    EV -->|Store Result| NEO4J
    EV -->|Check Graph| NEO4J
    
    EXP -->|Retrieve Context| QDRANT
    EXP -->|Query Graph| NEO4J
    
    REC -->|Analyze Graph| NEO4J
    REC -->|Retrieve Similar| QDRANT
    
    QDRANT -->|Embedding| VECTOR_MODEL
    NEO4J -->|Learning Graph| REDIS
    
    QG -->|LLM Call| LLM
    EXP -->|LLM Call| LLM
    EV -->|LLM Call (Pilot)| LLM
    
    SUPER -->|Metrics| MLFLOW
    SUPER -->|Logs| LOGGER
    LG -->|State Events| MLFLOW

    style UI fill:#e1f5ff
    style SUPER fill:#fff3e0
    style NEO4J fill:#f3e5f5
    style QDRANT fill:#e8f5e9
    style LLM fill:#fce4ec
```

### 3.2 Data Flow Architecture

```mermaid
sequenceDiagram
    participant User as User
    participant UI as Streamlit UI
    participant API as Session API
    participant LG as LangGraph
    participant NEO4J as Neo4j KG
    participant QDRANT as Qdrant VectorDB
    participant LLM as LLM API
    
    User->>UI: Open App / Select Domain
    UI->>API: Initialize Session (user_id, domain)
    API->>NEO4J: Create/Fetch Student Node
    NEO4J-->>API: Student Context
    
    API->>LG: Start Question Workflow
    LG->>NEO4J: Query Performance History
    NEO4J-->>LG: [Performance Data, Review Queue]
    
    LG->>LLM: Generate Question (Pilot: LLM-driven)
    LLM-->>LG: Question + Options/Prompt
    LG->>UI: Display Question + Timer
    
    User->>UI: Submit Answer
    UI->>API: POST Answer + Metadata
    API->>LG: Trigger Evaluation
    
    LG->>NEO4J: Fetch Answer Key / Expected Response
    NEO4J-->>LG: Reference Answer
    
    alt MCQ Answer
        LG->>NEO4J: Record as Correct/Incorrect
    else Text Answer
        LG->>LLM: Validate Answer (Pilot phase)
        LLM-->>LG: Evaluation Score + Feedback
    end
    
    NEO4J-->>LG: Validation Result
    LG->>QDRANT: Store Answer + Embedding
    LG->>LG: Generate Explanation
    LG->>UI: Display Feedback + Explanation
    
    UI->>User: Show Results + Next Button
    User->>UI: Click Next
    
    API->>LG: Request Next Question
    LG->>NEO4J: Update Performance Node
    LG->>NEO4J: Calculate Review Schedule
    NEO4J-->>LG: Next Question Selection
    
    loop Repeat for Next Question
        Note over LG: Question 2-20 follow same flow
    end
    
    User->>UI: End Session
    API->>MLFLOW: Log Session Metrics
    API->>NEO4J: Finalize Session Node
```

---

## 4. Component-Level Architecture

### 4.1 Agent Specification

| Agent | Purpose | LLM Calls | Graph Queries | Decisions |
|-------|---------|-----------|---------------|-----------|
| **Supervisor** | Route requests, orchestrate workflow | 0 | Per step | Deterministic routing |
| **Question Generator** | Create/rephrase questions | Heavy (Pilot) | Performance history | Content selection |
| **Evaluator** | Validate answers | Heavy (Pilot) | Answer keys | Correctness scoring |
| **Explanation** | Guide learning | Medium | Context retrieval | Clarity level |
| **Recommender** | Schedule reviews | Minimal | Spaced repetition | Question sequencing |

### 4.2 Neo4j Knowledge Graph Schema

```
Nodes:
├── Student
│   ├── user_id (PK)
│   ├── email
│   ├── domain (domain_id)
│   ├── created_at
│   └── last_active
│
├── Domain
│   ├── domain_id (PK)
│   ├── name
│   ├── description
│   └── topic_count
│
├── Topic
│   ├── topic_id (PK)
│   ├── domain_id (FK)
│   ├── name
│   ├── difficulty_level
│   └── subtopic_count
│
├── Question
│   ├── question_id (PK)
│   ├── topic_id (FK)
│   ├── question_text
│   ├── question_type (MCQ | TEXT)
│   ├── options (if MCQ)
│   ├── correct_answer
│   ├── difficulty_score (1-10)
│   ├── created_at
│   └── is_active
│
├── QuestionSession
│   ├── session_id (PK)
│   ├── student_id (FK)
│   ├── session_date
│   ├── domain_id (FK)
│   ├── status (in_progress | completed)
│   ├── total_questions (20)
│   ├── correct_count
│   └── total_time
│
├── QuestionAttempt
│   ├── attempt_id (PK)
│   ├── session_id (FK)
│   ├── question_id (FK)
│   ├── student_answer
│   ├── is_correct
│   ├── time_taken
│   ├── difficulty_perceived
│   ├── attempt_number
│   └── timestamp
│
├── PerformanceMetric
│   ├── metric_id (PK)
│   ├── student_id (FK)
│   ├── topic_id (FK)
│   ├── accuracy
│   ├── avg_time
│   ├── attempt_count
│   ├── last_attempt_date
│   └── mastery_level
│
└── ReviewSchedule
    ├── schedule_id (PK)
    ├── student_id (FK)
    ├── question_id (FK)
    ├── next_review_date
    ├── review_interval
    ├── easiness_factor
    └── repetition_count

Relationships:
├── Student --[LEARNING]--> Domain
├── Student --[ENROLLED]--> Topic
├── Student --[TOOK]--> QuestionSession
├── Student --[PERFORMED]--> PerformanceMetric
├── Student --[SCHEDULED]--> ReviewSchedule
├── QuestionSession --[CONTAINS]--> QuestionAttempt
├── QuestionAttempt --[ON]--> Question
├── Question --[TESTS]--> Topic
├── Topic --[BELONGS_TO]--> Domain
├── Question --[MARKED_FOR]--> ReviewSchedule
└── PerformanceMetric --[TRACKS]--> Topic
```

### 4.3 Qdrant Vector Store Schema

```
Qdrant Collections:

1. **question_embeddings**
   - Point ID: question_id
   - Vector: 1536-dim (OpenAI) / 384-dim (sentence-transformers)
   - Payload:
     {
       "question_id": "q_001",
       "question_text": "...",
       "topic_id": "t_001",
       "difficulty": 5,
       "question_type": "MCQ",
       "created_at": "2026-01-01"
     }

2. **answer_explanations**
   - Point ID: explanation_id
   - Vector: 1536-dim
   - Payload:
     {
       "explanation_id": "exp_001",
       "question_id": "q_001",
       "explanation_text": "...",
       "clarity_level": "intermediate",
       "concept_references": ["concept_1", "concept_2"]
     }

3. **student_responses**
   - Point ID: attempt_id
   - Vector: 1536-dim (student response embedding)
   - Payload:
     {
       "attempt_id": "att_001",
       "student_id": "s_001",
       "question_id": "q_001",
       "response_text": "...",
       "is_correct": true,
       "timestamp": "2026-01-01T10:00:00Z"
     }

4. **learning_concepts**
   - Point ID: concept_id
   - Vector: 1536-dim
   - Payload:
     {
       "concept_id": "c_001",
       "concept_name": "...",
       "definition": "...",
       "related_topics": ["t_001", "t_002"]
     }
```

---

## 5. Multi-Agent Workflow Orchestration

### 5.1 LangGraph State Definition

```
@dataclass
class AgentState:
    # Session Context
    session_id: str
    student_id: str
    domain_id: str
    current_question_number: int  # 1-20
    
    # Question Context
    current_question_id: str | None
    current_question_text: str | None
    current_options: list[str] | None
    question_type: str  # MCQ | TEXT
    
    # Student Response
    student_answer: str | None
    answer_timestamp: datetime
    time_taken_seconds: float
    
    # Evaluation Results
    is_correct: bool | None
    confidence_score: float  # 0-1
    evaluation_reasoning: str | None
    
    # Explanation & Guidance
    explanation_text: str | None
    guidance_text: str | None
    concept_references: list[str]
    
    # Session Metrics
    correct_count: int  # Cumulative
    session_start_time: datetime
    questions_answered: int
    
    # Review Scheduling
    next_question_id: str | None
    review_priority: float  # 0-1
    
    # Metadata
    graph_context: dict  # Neo4j query results
    vector_context: dict  # Qdrant similarity search results
    messages: list[dict]  # Conversation history
    
    # Routing
    next_action: str  # GENERATE_Q | EVALUATE | EXPLAIN | SCHEDULE | END_SESSION
```

### 5.2 Agent Orchestration Flow

```mermaid
graph TD
    START["🟢 START: Session Initialize"] -->|Create State| SUPER["🎓 SUPERVISOR"]
    
    SUPER -->|Route| DECIDE{"Question<br/>Status?"}
    
    DECIDE -->|New Question Needed| QG["📝 QUESTION GENERATOR"]
    DECIDE -->|Answer Submitted| EV["✓ EVALUATOR"]
    DECIDE -->|20 Questions Done| END["🔴 END SESSION"]
    
    QG -->|Graph Query| NEO4J1["Neo4j: Fetch<br/>Performance<br/>& History"]
    NEO4J1 -->|Data| QG
    QG -->|Vector Search| QDRANT1["Qdrant: Similar<br/>Questions<br/>& Concepts"]
    QDRANT1 -->|Results| QG
    QG -->|Generate| GQ["Generate Question<br/>(LLM in Pilot)"]
    GQ -->|Question| UI["📤 Display to UI"]
    UI -->|Next State| SUPER
    
    EV -->|Neo4j Check| NEO4J2["Neo4j: Fetch<br/>Answer Key"]
    NEO4J2 -->|Key| EV
    EV -->|Evaluate| EV_PROCESS["Validate Answer<br/>(LLM in Pilot)"]
    EV_PROCESS -->|Result| STORE["📥 Store in<br/>Qdrant"]
    STORE -->|Next| EXP["💡 EXPLANATION"]
    
    EXP -->|Retrieve| QDRANT2["Qdrant: Similar<br/>Explanations"]
    QDRANT2 -->|Results| EXP
    EXP -->|Context| NEO4J3["Neo4j: Get<br/>Concept Links"]
    NEO4J3 -->|Graph| EXP
    EXP -->|Generate| EXP_GEN["Generate Guidance<br/>(LLM)"]
    EXP_GEN -->|Explanation| UI2["📤 Display<br/>Feedback"]
    UI2 -->|Next| REC["🎯 RECOMMENDER"]
    
    REC -->|Analyze| NEO4J4["Neo4j: Calculate<br/>Review Schedule<br/>SM2 Algorithm"]
    NEO4J4 -->|Schedule| REC
    REC -->|Update| NEO4J5["Neo4j: Update<br/>Performance<br/>Metrics"]
    NEO4J5 -->|Done| DECIDE
    
    END -->|Finalize| FINAL["Log Metrics<br/>to MLflow"]
    FINAL -->|Complete| STOP["✅ STOP"]
    
    SUPER -.->|Metrics| MLFLOW["📊 MLflow<br/>Tracking"]
    
    style START fill:#c8e6c9
    style STOP fill:#ffcdd2
    style SUPER fill:#fff9c4
    style QG fill:#b3e5fc
    style EV fill:#c5cae9
    style EXP fill:#f8bbd0
    style REC fill:#d1c4e9
    style NEO4J1 fill:#f3e5f5
    style QDRANT1 fill:#e8f5e9
```

---

## 6. Token Efficiency Strategy

### 6.1 Pilot Phase (Heavy LLM Usage)

**Duration:** Months 1-2  
**Purpose:** Build training data for knowledge graph and establish baseline

| Agent | Reasoning Required | LLM Calls | Token Budget |
|-------|------------------|-----------|--------------|
| Question Generator | Full content generation | 20 per session | 50K tokens/session |
| Evaluator | Answer validation & reasoning | 20 per session | 40K tokens/session |
| Explanation Generator | Multi-step reasoning | 20 per session | 30K tokens/session |
| **Total per Session** | — | 60 | **120K tokens** |

**Activities:**
- Collect diverse Q&A pairs
- Generate detailed explanations
- Record evaluation rationales
- Build concept graph relationships

### 6.2 Production Phase (Graph-Driven)

**Duration:** Month 3+  
**Purpose:** 80% reduction in token usage via knowledge graph

| Agent | Decision Method | LLM Calls | Token Usage |
|-------|-----------------|-----------|------------|
| Question Generator | Graph query + similarity search | 2 (only rephrasing) | 5K tokens |
| Evaluator | Exact/similarity match (no LLM) | 0 | 0 tokens |
| Explanation Generator | Retrieval + minimal generation | 1 (context filling) | 3K tokens |
| **Total per Session** | — | 3 | **~8K tokens** |

**Token Reduction Mechanism:**
```
Pilot Tokens/Session: 120K
Production Tokens/Session: 8K
Reduction: (120K - 8K) / 120K = 93.3% ✓
```

**Graph-Based Decision Making:**
1. Question selection from graph similarity
2. Answer validation via graph templates
3. Explanation retrieval from vector DB
4. Review scheduling via SM-2 algorithm (deterministic)

---

## 7. Technology Stack Rationale

### 7.1 Chosen Components

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **Orchestration** | LangGraph | Stateful graph-based orchestration; deterministic control flow |
| **Agent Framework** | LangChain | Extensive agent tools; native Neo4j + Qdrant integration |
| **Vector DB** | Qdrant | In-memory support; efficient similarity search; semantic storage |
| **Graph DB** | Neo4j | Knowledge graph standard; native Python driver; relationship queries |
| **LLM API** | Claude/GPT-4 | Long context; strong reasoning for pilot phase |
| **Cache** | Redis | Session state; fast metric lookups |
| **Tracking** | MLflow | Metrics logging; experiment tracking; LLM observability |
| **Frontend** | Streamlit | Rapid UI prototyping; session-based; Python-native |

### 7.2 Integration Points

```
LangChain Ecosystem:
├── langchain_core.agents (tool calling)
├── langchain_community.graphs.neo4j (Neo4j integration)
├── langchain_community.vectorstores.qdrant (Qdrant integration)
├── langchain_text_splitters (document chunking)
├── langchain.memory (conversation history)
└── langchain.tools (custom tools)

LangGraph:
├── StateGraph (workflow definition)
├── Command (agent routing)
├── Checkpointer (state persistence)
└── ThreadedEventLoop (async execution)

Observability:
├── MLflow (experiment tracking, metrics)
├── LangSmith (optional, LLM tracing)
└── Custom Logger (domain-specific metrics)
```

---

## 8. Data Flow & Persistence Strategy

### 8.1 Session State Flow

```
User Input (Streamlit)
    ↓
Session API (AsyncIO)
    ↓
LangGraph State Object
    ↓
Agent Processing (with memory lookups)
    ↓
Neo4j Updates (persistent)
    ↓
Qdrant Storage (for later retrieval)
    ↓
Redis Cache (for next request)
    ↓
MLflow Logging (analytics)
    ↓
UI Response (Streamlit)
```

### 8.2 Memory Management

| Memory Type | Storage | Scope | Retrieval |
|------------|---------|-------|-----------|
| **Session State** | LangGraph Checkpointer | Thread-scoped | Current request |
| **Short-term** | Redis (TTL: 1 hour) | User session | Fast lookup |
| **Long-term Performance** | Neo4j | Indefinite | Graph queries |
| **Semantic Context** | Qdrant | Indefinite | Vector similarity |
| **Conversation** | Neo4j + Streamlit State | Session | Graph traversal |

---

## 9. Production Readiness Checklist

### Phase 1: Pilot & Validation (Months 1-2)
- [ ] LangGraph multi-agent orchestration stable
- [ ] Neo4j knowledge graph populated (100+ questions/domain)
- [ ] Qdrant vector store operational
- [ ] LLM-based evaluation baseline established
- [ ] MLflow experiment tracking functional
- [ ] Streamlit UI responsive
- [ ] 10+ students testing end-to-end

### Phase 2: Transition to Graph-Driven (Month 3)
- [ ] Knowledge graph rules engine implemented
- [ ] Evaluator switched to graph-based matching
- [ ] Question generator using similarity-based selection
- [ ] Token usage reduced 80%+
- [ ] Explanation retrieval from vector DB (no LLM)
- [ ] SM-2 spaced repetition algorithm live

### Phase 3: Scale & Optimize (Month 4+)
- [ ] 1000+ concurrent users supported
- [ ] Latency < 2 seconds for question generation
- [ ] Agent decision-making entirely from graphs
- [ ] Zero LLM calls in production paths
- [ ] Dashboard metrics live
- [ ] Auto-scaling infrastructure ready

---

## 10. Assumptions & Constraints

### Assumptions
1. **Neo4j graph:** Can be queried in < 100ms for typical student data
2. **Qdrant latency:** Sub-100ms for vector similarity at 1000 concurrent requests
3. **LLM API:** Available with reasonable rate limits (100+ concurrent requests)
4. **Student data:** 20 questions per session; 1 session per day per user
5. **Domain complexity:** 50-200 questions per domain initially

### Constraints
1. **Token budget:** Limited to $500/month during pilot (drives aggressive graph transition)
2. **Infrastructure:** Must fit in standard cloud tier (4GB RAM minimum)
3. **Database size:** Neo4j and Qdrant limited to 10GB (scalable as needed)
4. **Concurrent users:** Target 100-1000 depending on infrastructure allocation
5. **Model availability:** Assumes Claude/GPT-4 API stability

---

## 11. Risk Mitigation

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|-----------|
| LLM token overrun | Medium | High | Aggressive graph transition schedule |
| Neo4j query bottleneck | Low | High | Caching layer + query optimization |
| Qdrant similarity irrelevance | Medium | Medium | Hybrid retrieval (BM25 + semantic) |
| Student data privacy | Low | Critical | Encryption at rest; access controls |
| Knowledge graph incompleteness | High | Medium | Continuous data enrichment; fallback to LLM |

---

## 12. Monitoring & Success Metrics

### System Metrics
- **Agent latency:** < 500ms per decision
- **Graph query time:** < 100ms average
- **Vector search time:** < 50ms average
- **Overall question display time:** < 2 seconds
- **System uptime:** 99.5%

### Learning Metrics
- **Session completion rate:** > 95%
- **Student engagement:** > 80% return rate
- **Knowledge retention:** Measured via repeat performance
- **Mastery progression:** Topics completed at 80%+ accuracy
- **Time efficiency:** Average time per question trending down

### Token Efficiency Metrics
- **Tokens per session (Pilot):** 120K baseline
- **Tokens per session (Month 3):** < 25K target
- **Cost per session:** < $0.10 by Month 3
- **LLM call reduction:** 80%+ by Month 3

---

## 13. Future Enhancements

1. **Multimodal Support:** Image/video questions via Claude Vision
2. **Collaborative Learning:** Peer comparison, group challenges
3. **Personalized Learning Paths:** Dynamic curriculum based on mastery
4. **Mobile App:** React Native with same backend
5. **API Marketplace:** Open API for 3rd-party question providers
6. **Advanced Analytics:** Predictive performance modeling
7. **Certification:** Automated assessment & credentialing
8. **Offline Mode:** Cached questions available offline

---

## Appendix A: Glossary

- **Supervisor Agent:** Router that decides which agent to invoke
- **Knowledge Graph:** Neo4j graph encoding student performance and content relationships
- **Vector Embeddings:** Numerical representations of questions/answers (Qdrant)
- **SM-2 Algorithm:** Spaced repetition algorithm for optimal review scheduling
- **GraphRAG:** Combining graph queries with vector similarity for retrieval
- **Checkpointing:** Persistence mechanism for agent state (LangGraph)
- **Thread:** Unique conversation session in LangGraph
- **StateGraph:** LangGraph structure defining agent workflow

---

**End of HLD Document**
