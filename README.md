# 📝 BlogForge

**BlogForge** is an AI-powered blog writing assistant built using **LangGraph**, **LangChain**, **Groq Llama 3.3 70B**, **Tavily Search**, and **Streamlit**. It automatically researches a topic, plans the content structure, generates section-wise blogs, and assembles them into a complete article through a multi-agent workflow.

---

## 🚀 Features

- 🔍 Automated web research with Tavily Search
- 🧠 Multi-agent workflow powered by LangGraph
- 📋 Intelligent blog planning
- ✍️ High-quality content generation using Groq Llama 3.3 70B
- ⚡ Real-time generation pipeline tracking
- 🔄 Section-wise rewrite support
- 📚 Evidence collection and citation support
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

### Frontend
- Streamlit

### LLM
- Llama 3.3 70B Versatile

---

## 📂 Project Structure

```text
BLOG-WRITTING_ASSISTANT/
│
├── frontend.py
├── backend.py
├── requirements.txt
├── .gitignore
├── README.md
└── screenshots/
    ├── home_page.png
    ├── generation_pipeline.png
    ├── generated_blog_1.png
    └── generated_blog_2.png
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/18-aman/BLOG_WRITTING_ASSISTANT.git
cd blogforge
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

Create a `.env` file and add your API keys:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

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

## 🔄 Workflow

1. User enters a blog topic.
2. Router agent determines the execution strategy.
3. Research agent gathers relevant information.
4. Planner creates the blog outline.
5. Writer agents generate section-wise content.
6. The assembler combines all sections into the final blog.
7. Users can rewrite individual sections if required.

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

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🔮 Future Improvements

- 📄 PDF export support
- 📑 Word document export
- 🎨 Multiple writing styles
- 🖼️ AI image generation
- 🌐 Deployment on Streamlit Cloud
- 💾 Persistent chat memory
- 📚 Blog templates and customization

---