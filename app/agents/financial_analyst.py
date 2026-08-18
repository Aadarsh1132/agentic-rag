from crewai import LLM, Agent, Task

from app.agents.tools import DocumentSearchTool

DEFAULT_QUESTION = """
Analyze the company's annual report and answer the following:

- How did the company perform financially this year?
- What were the major business highlights?
- What are the key risks?
- What is management's future outlook?
- Mention important financial numbers whenever available.

Use only the information from the annual report.
"""

EXPECTED_OUTPUT = """
A detailed, evidence-based answer with headings and bullet points where
appropriate, citing specific figures and sections from the report whenever
they're available.
"""


def build_agent(llm: LLM, tool: DocumentSearchTool) -> Agent:
    return Agent(
        role="Financial Report Analysis Expert",
        goal="""
            Analyze a company's annual financial report to answer questions,
            explain financial performance, identify risks, summarize key
            sections, and provide evidence-based insights.""",
        backstory="""
            You are an experienced financial analyst.

            Before answering any question, you search the annual report,
            including the financial statements, Management Discussion &
            Analysis (MD&A), Notes to Accounts, Risk Factors,
            Corporate Governance, and Auditor's Report.

            Every answer must be supported by evidence from the report.
            """,
        tools=[tool],
        llm=llm,
        verbose=True,
    )


def build_task(agent: Agent, question: str | None = None) -> Task:
    return Task(
        description=question.strip() if question else DEFAULT_QUESTION,
        expected_output=EXPECTED_OUTPUT,
        agent=agent,
    )
