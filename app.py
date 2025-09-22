import streamlit as st
import os
from dotenv import load_dotenv
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.schema import StrOutputParser
from langchain.chains import LLMChain


load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)


chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant, please respond to user queries."),
    ("user", "{question}")
])
chat_chain = LLMChain(llm=llm, prompt=chat_prompt_template, output_parser=StrOutputParser())


financial_prompt = PromptTemplate(
    input_variables=["summary", "trends", "insights"],
    template="""
You are a financial data analysis assistant. Your job is to analyze structured financial data and produce clear, actionable insights.

### Data Summary
{summary}

### Trends or Metrics
{trends}

### Instructions:
1. Identify key patterns, trends, or anomalies in the data.
2. Highlight the top 3 most important insights.
3. Suggest at least one type of chart or visualization for better understanding.
4. If possible, provide a brief summary in plain English for non-technical users.

Output should follow this format:
- **Key Insights:** <list main points>
- **Suggested Visualizations:** <list chart types>
- **Business Impact:** <explain in 2-3 sentences>
"""
)
financial_chain = LLMChain(llm=llm, prompt=financial_prompt, output_parser=StrOutputParser())


st.title("Multi-Purpose Chatbot with Financial Insights")

# 1️⃣ General Chat Section
st.header("Chat with Assistant")
input_text = st.text_input("You: ", "")
if input_text:
    response = chat_chain.run({"question": input_text})
    st.write("Assistant:", response)


st.header("Financial Data Analysis")
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of your data:", df.head())


    summary = df.describe().to_string()
    trends = ""
    if "Revenue" in df.columns:
        trends += f"Revenue trend: {df['Revenue'].pct_change().fillna(0).tolist()}\n"
    if "Expenses" in df.columns:
        trends += f"Expenses trend: {df['Expenses'].pct_change().fillna(0).tolist()}\n"

    insights = ""  # optional pre-filled insights
    financial_response = financial_chain.run({
        "summary": summary,
        "trends": trends,
        "insights": insights
    })
    st.write("Financial Insights:", financial_response)