"""AfyaPlus RAG-powered insurance verification agent."""
import os
import sys
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from masking import mask_pii, unmask_pii
from rag_pipeline import build_retriever_tool
from tools import calculate_medication_volume

load_dotenv()

# ========== Agent Setup ==========
def build_agent_executor() -> AgentExecutor:
    """Build the tool-calling agent with memory support."""
    tools = [
        build_retriever_tool(),
        calculate_medication_volume,
    ]
    
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        temperature=0.2,
        google_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an AfyaPlus insurance verification agent. "
         "Use afyaplus_policy_search for coverage questions, claim rules, "
         "and pre-authorisation requirements. "
         "Use calculate_medication_volume for dosage math. "
         "Never invent policy details — only cite retrieved sources. "
         "Never provide medical diagnoses."),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    
    return AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=4,
        handle_parsing_errors=True,
        verbose=True,
    )


# ========== Main Loop ==========
def run_session():
    """Interactive session with PII masking and de-masking."""
    executor = build_agent_executor()
    chat_history: list = []
    placeholder_map: dict = {}
    
    print("AfyaPlus Insurance Verification Agent")
    print("Type 'quit' to exit.\n")
    
    while True:
        raw_input = input("You: ").strip()
        if raw_input.lower() in ("quit", "exit", "q"):
            break
        if not raw_input:
            continue
        
        # Mask PII before anything reaches the model
        masked_input, session_map = mask_pii(raw_input)
        placeholder_map.update(session_map)
        
        try:
            result = executor.invoke({
                "input": masked_input,
                "chat_history": chat_history,
            })
            
            masked_output = result["output"]
            
            # Restore PII for display
            final_output = unmask_pii(masked_output, placeholder_map)
            
            print(f"\nAgent: {final_output}\n")
            
            # Update memory with masked versions (PII never stored in history)
            chat_history.append(HumanMessage(content=masked_input))
            chat_history.append(AIMessage(content=masked_output))
            
        except Exception as e:
            print(f"\n[Error] {type(e).__name__}: {e}\n")
    
    print("Session ended.")


if __name__ == "__main__":
    run_session()