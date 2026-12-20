# 📝 BlogForge

**BlogForge** is an AI-powered blog writing assistant built using **LangGraph**, **LangChain**, **Groq (gpt-oss-120b / gpt-oss-20b)**, **Tavily Search**, and **Streamlit**. It automatically researches a topic, plans the content structure, generates section-wise blogs, and assembles them into a complete article through a multi-agent workflow.

---

## 🚀 Features

- 🔍 Automated web research with Tavily Search
- 🧠 Multi-agent workflow powered by LangGraph
- 📋 Intelligent blog planning
- ✍️ Two-tier models: a fast model for routing and filtering, a stronger one for planning and writing
- ⚡ Real-time generation pipeline tracking
- 🔄 Section-wise rewrite support
- 📚 Evidence collection with numbered citations and an auto-built References section
- 🛡️ Citation validation: links to anything that is not a gathered source are removed
- 🔢 Fact check: numbers that appear in no source are flagged and corrected or removed
- ✏️ Editor pass that removes repetition and filler across sections
- 🧭 Accurate diagrams: the LLM writes Mermaid code, syntax errors are fed back for a fix, and it is rendered to PNG (Kroki / mermaid.ink)
- 📊 Charts drawn with Matplotlib, only from numbers found in the sources
- ✋ Outline review: the run pauses after planning (LangGraph interrupt + SQLite checkpointer) so you can edit, add or remove sections, then resumes
- 🧑‍⚖️ Critic loop: an LLM judge scores every section 1–10 and weak sections are rewritten with its notes
- 🎛️ Tone, audience and length presets, plus "match my writing style" from a pasted sample
- 📤 Export to Markdown, standalone HTML (images embedded), Word (.docx), PDF, and Hugo/Jekyll posts with YAML front matter
- 🚀 Publish to Dev.to or Hashnode as a draft (or live), with diagrams re-linked to public image URLs
- 🕘 Saved history in SQLite: every blog with its plan and sources, every rewrite and restore as a version, with diffs and one-click restore
- 🎨 Interactive Streamlit interface
- 📝 Complete blog generation from a single topic

---

## 🛠️ Tech Stack

### Backend
- Python
- LangGraph
- LangChain
- Groq API
- Tavily Search API

### Visuals
- Mermaid (rendered via Kroki / mermaid.ink)
- Matplotlib

### Frontend
- Streamlit

### LLM
- `openai/gpt-oss-120b` (planner and writers) and `openai/gpt-oss-20b` (router, research filter, image planning) on Groq
- Swappable: any LangChain provider can be set in `.env` (see `.env.example`)

---

## 📂 Project Structure

```text
BLOG-WRITTING_ASSISTANT/
│
├── frontend.py              # Streamlit UI (streamlit run frontend.py)
├── ui/styles.css            # UI theme
├── blogforge/               # the pipeline package
│   ├── __main__.py          # CLI: python -m blogforge "topic"
│   ├── graph.py             # LangGraph wiring (main graph + reducer subgraph)
│   ├── config.py            # models, concurrency, cache, visuals, output settings
│   ├── llm.py               # two model tiers, dev cache, structured-output retries
│   ├── schemas.py           # Pydantic models + graph State
│   ├── citations.py         # citation validation + References
│   ├── grounding.py         # finds numbers no source supports
│   ├── render.py            # Mermaid / chart / cover rendering
│   ├── export.py            # HTML / DOCX / PDF / front matter
│   ├── publish.py           # Dev.to and Hashnode drafts
│   ├── history.py           # SQLite history of blogs and versions
│   ├── storage.py, textutil.py, logging_setup.py
│   └── agents/              # one module per step
│       ├── router.py  research.py  planner.py  writer.py
│       ├── editor.py  checks.py    visuals.py
├── tests/                   # unit tests (no API keys needed)
├── outputs/                 # generated blogs, one folder each (git-ignored)
│   ├── history.sqlite       # blog index + version history
│   └── <slug>-<timestamp>/blog.md + images/
└── screenshots/
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/18-aman/BLOG_WRITTING_ASSISTANT.git
cd BLOG_WRITTING_ASSISTANT
```

### Create Virtual Environment

```bash
python -m venv neww_env
```

### Activate Environment

#### Windows

```bash
neww_env\Scripts\activate
```

#### Linux / macOS

```bash
source neww_env/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Copy `.env.example` to `.env` and add your API keys:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Optional settings in `.env`:

| Variable | Default | What it does |
|---|---|---|
| `FAST_MODEL` | `openai/gpt-oss-20b` | Router, research filter, image planning |
| `SMART_MODEL` | `openai/gpt-oss-120b` | Planner, section writers, rewrites |
| `MAX_CONCURRENCY` | `1` | Section writers running at once (raise on a paid plan) |
| `MAX_VISUALS` | `3` | Most diagrams/charts per post |
| `COVER_IMAGE` | `none` | `pollinations` adds a decorative cover image |
| `CRITIC_MAX_ROUNDS` | `1` | Critic rewrite rounds (`0` turns the critic off) |
| `CRITIC_THRESHOLD` | `7` | Sections scoring below this are rewritten |
| `DEV_CACHE` | `0` | `1` caches LLM and search responses locally to save quota while developing |
| `DEVTO_API_KEY` | – | Lets the Export tab create Dev.to drafts (or paste a key in the UI) |
| `HASHNODE_TOKEN`, `HASHNODE_PUBLICATION_ID` | – | Same for Hashnode |
| `PUBLIC_IMAGE_BASE_URL` | – | Where the output folder's `images/` are hosted, so charts survive publishing |

---

## ▶️ Run the Application

```bash
streamlit run frontend.py
```

The application will start at:

```text
http://localhost:8501
```

---

## 💻 Command line

```bash
python -m blogforge "How B-tree indexes work"
python -m blogforge "Latest open-weight LLM releases" --json
python -m blogforge "Rust ownership" --tone Conversational --length short --style-file my_post.txt
python -m blogforge "Rust ownership" --export html,docx,pdf,hugo   # extra files next to blog.md
```

---

## 🔭 Logging and tracing

- Logs go to the console and `logs/blogforge.log` (`LOG_LEVEL` in `.env`).
- Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to trace every LLM call in LangSmith. Runs are tagged `ui` or `cli` with the topic as metadata.

---

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest
pyflakes blogforge frontend.py
```

The tests need no API keys. Unit tests cover citation validation, fact checking, the editor's safety rules, rendering and exports; publishing is tested against a local stub server. `tests/test_graph.py` runs the whole LangGraph pipeline with a fake LLM (critic loop, outline review pause and resume), and `tests/test_ui.py` drives the real Streamlit page headlessly.

---

## 🔄 Workflow

1. User enters a blog topic.
2. Router agent determines the execution strategy.
3. Research agent gathers relevant information.
4. Planner creates the blog outline.
5. Writer agents generate section-wise content, citing sources by number.
6. The editor removes repetition; the fact checker fixes numbers no source supports.
7. Citations are validated and turned into links; a References section is added.
8. Visuals are planned; diagrams are rendered from Mermaid code and charts from source numbers.
9. The assembler places visuals, adds References and saves the final blog.
10. Users can rewrite individual sections if required.

---

## 📸 Screenshots

### 🏠 Home Page

Enter a topic and generate a complete blog.

![Home Page](screenshots/home_page.png)

---

### ⚡ Blog Generation Pipeline

Track every stage of the workflow in real time.

![Generation Pipeline](screenshots/generation_pipeline.png)

---

### 📝 Generated Blog Content

View section-wise generated content with rewrite support.

![Generated Blog](screenshots/generated_blog_1.png)

---

### 📚 Complete Blog Output

Read the final assembled article.

![Complete Blog](screenshots/generated_blog_2.png)

---

## 📦 Major Dependencies

- streamlit
- langgraph
- langchain
- langchain-groq
- langchain-community
- tavily-python
- python-dotenv
- pydantic
- markdown-it-py, python-docx, fpdf2 (exports)

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🔮 Future Improvements

- 🌐 Deployment on Streamlit Cloud
- 📚 Blog templates and customization

---