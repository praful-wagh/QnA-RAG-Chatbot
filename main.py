import os
import glob
from termcolor import colored
from src.vector_store import RAGEngine
from src.processor import DocumentProcessor

# Setup Sample Data 
def create_sample_data():
    if not os.path.exists("sample_docs"):
        os.makedirs("sample_docs")
        
    docs = {
        "doc1.txt": "We need SSO login for enterprise users. Currently authentication is manual and this blocks rollout. Also the dashboard loads very slowly when more than 500 records are displayed. Priority is high.",
        "doc2.txt": "The billing page sometimes crashes when exporting invoices. Additionally, customers are requesting PDF summaries of usage. This affects finance teams directly.",
        "doc3.txt": "Our security team noticed API keys are visible in browser logs. This could expose sensitive customer data. We also want audit logs for admin actions."
    }
    
    for filename, content in docs.items():
        with open(f"sample_docs/{filename}", "w") as f:
            f.write(content)

def main():
    print(colored("QnA RAG Chatbot Initializing...", "green", attrs=["bold"]))
    
    # 1. Setup Data
    create_sample_data()
    
    # 2. Ingest Documents (RAG)
    rag = RAGEngine("sample_docs")
    rag.ingest()
    
    processor = DocumentProcessor()
    
    # 3. Process each document for Structured Extraction & Routing
    print(colored("\n--- Processing Documents (Extraction & Routing) ---", "cyan"))
    doc_files = glob.glob("sample_docs/*.txt")
    
    for doc_path in doc_files:
        with open(doc_path, "r") as f:
            content = f.read()
            
        print(f"\nAnalyzing {doc_path}...")
        result = processor.extract_and_route(content)
        
        if result:
            for ticket in result.tickets:
                print(colored(f"Title: {ticket.title}", "yellow"))
                print(f"Summary: {ticket.summary}")
                print(f"Type: {ticket.type} | Priority: {ticket.priority}")
                print(f"Team: {ticket.assigned_team}")
                print(f"Reason: {ticket.routing_reasoning}")
                print(f"Affected: {ticket.affected_area}")
                print("-" * 40)

    # 4. Interactive Q&A Mode
    print(colored("\n--- Interactive Q&A Mode (Type 'exit' to quit) ---", "cyan"))
    while True:
        query = input("\nAsk a question about the docs: ")
        if query.lower() in ["exit", "quit"]:
            break
            
        answer = processor.answer_question(query, rag)
        print(colored(f"Answer: {answer}", "green"))

if __name__ == "__main__":
    main()