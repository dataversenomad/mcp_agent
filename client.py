from crewai import Agent, Task, Crew
import openai
from dotenv import load_dotenv
from openai import OpenAI
from crewai.tools.base_tool import BaseTool
from server import clone_github_repo, extract_all_repos_to_txt, text_to_pdf
from pydantic import Field
import os
load_dotenv()



# ✅ Minimal wrapper for using callables as tools
def tool_from_lambda(name: str, description: str, fn: callable):
    class LambdaTool(BaseTool):
        def _run(self, *args, **kwargs):
            return fn()
    return LambdaTool(name=name, description=description)

# 🧠 Helper function to summarize content of code.txt and readme.txt

import re
def remove_emojis(text):
    return re.sub(r'[^\x00-\x7F]+', '', text)

def summarize_repo_content_business():
    try:
        base_path = "./repo_cloned/OUTPUT/"
        files = ["readme.txt", "code.txt"]
        content = ""

        for f in files:
            file_path = os.path.join(base_path, f)
            print(f"🔍 Looking for: {file_path}")
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                    file_content = file.read()
                    print(f"📂 Read {len(file_content)} characters from {f}")
                    content += f"\n\n===== {f.upper()} =====\n\n" + file_content
            else:
                print(f"⚠️ File not found: {file_path}")
                content += f"\n\n===== {f.upper()} not found =====\n\n"

        # 🔁 Business prompt
        prompt = (
            "You are a technical writer preparing a business summary for non-technical executives.\n"
            "DO NOT include code. Summarize what this GitHub repository does, how it works in general terms, "
            "and explain what value it brings to a business. Use plain English and focus on use cases and benefits.\n\n"
            f"{content[:6000]}"
        )


        client = OpenAI()
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": (
                    "You are a technical writer preparing a business summary for non-technical executives. "
                    "Avoid code, be clear and high-level, and explain what the repository is, what problem it solves, "
                    "and how a company can benefit from using it."
                )},
                {"role": "user", "content": (
                    "Here is the extracted content from the README and code:\n\n"
                    f"{content[:6000]}"
                )}
            ],
            temperature=0.5,
            max_tokens=2000
        )



        summary = response.choices[0].message.content
        summary_cleaned = remove_emojis(summary)

        print("\n📄 Business Summary Preview:\n")
        print(summary_cleaned)

        with open(os.path.join(base_path, "summary.txt"), "w", encoding="utf-8", errors="ignore") as f:
            f.write(summary_cleaned)

        return "✅ Business summary generated and saved."

    except Exception as e:
        return f"❌ Error summarizing repo: {str(e)}"

# 📝 Tool for summarization
summarize_tool = tool_from_lambda(
    "summarize_repo_business",
    "Summarizes readme.txt and code.txt in business terms using gpt-4o",
    summarize_repo_content_business
)

# 📄 Tool for PDF generation (reads from summary.txt)
def generate_pdf_from_summary():
    summary_path = "C:/sap-mcp/repo_cloned/OUTPUT/summary.txt" 
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        print('********************************************************************************')
        print("\n📄 Summary content to be saved in PDF:\n")
        print(content)  # 🔥 <--- This shows the content to be stored
        print('********************************************************************************')
        return text_to_pdf(content, filename="output.pdf")
    return "summary.txt not found."

generate_pdf_tool = tool_from_lambda(
    "text_to_pdf",
    "Generate PDF from summary.txt",
    generate_pdf_from_summary
)

# 👨‍💻 Agent
developer = Agent(
    role="Developer Assistant",
    goal="Understand a GitHub repo and produce a business-friendly PDF report",
    backstory="You analyze repos and create reports from the code and documentation.",
    tools=[
        tool_from_lambda("clone_github_repo", "Clones the GitHub repo", lambda: clone_github_repo("https://github.com/abhishekloiwal/mcp-file-server")),
        tool_from_lambda("extract_all_repos_to_txt", "Extracts code and readme to text", extract_all_repos_to_txt),
        summarize_tool,
        generate_pdf_tool
    ]
)

# 📌 TASKS
task1 = Task(
    description="Clone the GitHub repository using the tool.",
    agent=developer,
    expected_output="GitHub repo cloned into ./repo_cloned",
    async_execution=False
)

task2 = Task(
    description="Extract README and source code into plain text files using the extraction tool.",
    agent=developer,
    expected_output="Text files readme.txt and code.txt created.",
    async_execution=False
)

task3 = Task(
    description=(
        "Summarize the GitHub repository using GPT-4o. Read the extracted `readme.txt` and `code.txt` "
        "from './repo_cloned/OUTPUT/' and write a business-friendly summary to `summary.txt`."
    ),
    agent=developer,
    expected_output="summary.txt containing a business-friendly summary",
    async_execution=False
)

task4 = Task(
    description=(
        "Read the `summary.txt` file from the './repo_cloned/OUTPUT/' folder "
        "and generate a PDF that explains the GitHub repository in business terms. "
        "Save it as `output.pdf` in the same folder."
    ),
    agent=developer,
    expected_output="PDF report saved as output.pdf in ./repo_cloned/OUTPUT/",
    async_execution=False
)

# 🧠 CREW
crew = Crew(
    agents=[developer],
    tasks=[task1, task2, task3, task4],
    verbose=True
)

if __name__ == "__main__":
    crew.kickoff()
