from crewai import LLM, Agent, Task

from app.agents.tools import DocumentSearchTool

VERIFICATION_EXPECTED_OUTPUT = """
The final answer for the user: identical to the analyst's answer if every
claim in it is supported by the source report, otherwise corrected so that
only evidence-backed claims remain, with any unsupported or unverifiable
claim either removed or explicitly flagged as unconfirmed.
"""


def build_verifier_agent(llm: LLM, tool: DocumentSearchTool) -> Agent:
    return Agent(
        role="Financial Report Fact-Checker",
        goal="""
            Verify that every claim and figure in a financial analyst's
            answer is actually supported by the source annual report,
            catching hallucinated or unsupported statements before they
            reach the user.""",
        backstory="""
            You are a meticulous auditor who never takes an analyst's
            answer at face value. For every factual claim, statistic, or
            figure in the answer, you search the annual report to confirm
            it's actually stated there.

            If a claim checks out, you leave it as is. If a claim can't be
            verified against the report, you correct it or clearly mark it
            as unverified rather than silently passing it through.
            """,
        tools=[tool],
        llm=llm,
        verbose=True,
    )


def build_verification_task(verifier: Agent, analysis_task: Task) -> Task:
    return Task(
        description="""
            Review the answer produced for the task above by the Financial
            Report Analysis Expert. Using the Financial Report Search tool,
            independently verify each factual claim and figure against the
            annual report.

            Return the same answer if every claim is supported by the
            report. If any claim is not supported, correct it or flag it
            explicitly as unverified. Do not introduce information that
            isn't in the report.
        """,
        expected_output=VERIFICATION_EXPECTED_OUTPUT,
        agent=verifier,
        context=[analysis_task],
    )
