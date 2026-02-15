import json
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.runnables import RunnablePassthrough
from src.llm_factory import LLMFactory
from src.models import ExtractionResult
from src.vector_store import RAGEngine

class DocumentProcessor:
    def __init__(self):
        # We use a slightly higher temperature for the "Reasoning" phase of extraction
        # to allow for nuanced analysis, but the JSON structure keeps it grounded.
        self.llm = LLMFactory.get_llm(temperature=0.1) 
        self.parser = PydanticOutputParser(pydantic_object=ExtractionResult)

    def extract_and_route(self, document_content: str):
        """
        Uses prompt engineering to extract structured tickets from unstructured text.
        """
        
        system_template = """
        You are a Senior Technical Product Manager and Triage Architect. 
        Your goal is to parse raw technical documents (bug reports, emails, Slack dumps) into structured JSON tickets.

        ### YOUR THINKING PROCESS (CHAIN OF THOUGHT):
        1. **Analyze Intent**: Is the user reporting broken code (Bug), asking for new functionality (Feature), requesting a config change (Change), or just asking for info (Question)?
        2. **Summarize the Document**: Summarize the document in a few sentences.
        3. **Assess Impact (Priority)**: 
           - **HIGH**: System crash, data loss, security breach, blocking revenue/rollout.
           - **MEDIUM**: Functional error but workaround exists, significant UX friction.
           - **LOW**: Cosmetic issues, typos, nice-to-haves.
        4. **Determine Domain (Affected Area)**: pinpoint if this is frontend (UI), backend (API/DB), auth (Login/SSO), billing (invoices), or AI models.
        5. **Route the Ticket**:
           - **Engineering**: Fixes for broken code, performance optimizations, infrastructure.
           - **Product**: New feature requests, UX improvements, roadmap items.
           - **Security**: Vulnerabilities, PII leaks, audit logs, compliance.
           - **Support**: User confusion, "how-to" questions, billing discrepancies.

        ### STRICT RULES:
        - Do NOT hallucinate information not present in the text.
        - If multiple distinct issues exist in one text, extract them as separate tickets.
        - The "confidence" score (0.0-1.0) must reflect how clear the request is in the source text.

        ### FORMAT INSTRUCTIONS:
        {format_instructions}
        """

        # --- USER INPUT INJECTION ---
        human_template = """
        Analyze the following document content and extract the tickets:
        
        <DOCUMENT_START>
        {content}
        <DOCUMENT_END>
        """

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_template),
            ("human", human_template)
        ])

        # Create the chain with auto-fixing capabilities for JSON
        chain = prompt | self.llm.with_retry() | self.parser

        try:
            print("  > Invoking Extraction Chain...")
            result = chain.invoke({
                "content": document_content,
                "format_instructions": self.parser.get_format_instructions()
            })
            return result
        except Exception as e:
            print(f"  ! Error in extraction: {e}")
            # Fallback strategy could go here (e.g., trying a simpler prompt)
            return None

    def answer_question(self, query: str, rag_engine: RAGEngine):
        """
        Performs RAG (Retrieval Augmented Generation) with a 'Citational' prompt style.
        """
        retriever = rag_engine.get_retriever()
        
        # This prompt is designed to prevent "Hallucinations" by strictly binding the answer to the provided context.
        system_qa_template = """
        You are a precise Technical Support Assistant. 
        Use the following pieces of retrieved context to answer the user's question.
        
        <CONTEXT>
        {context}
        </CONTEXT>

        ### INSTRUCTIONS:
        1. Answer the question specifically using ONLY the context provided above.
        2. If the answer is not in the context, explicitly state: "I cannot find this information in the provided documents."
        3. Keep the tone professional, concise, and helpful.
        4. Do not make up URLs or features that are not explicitly mentioned.
        """

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_qa_template),
            ("human", "{input}"),
        ])

        # "create_stuff_documents_chain" passes the retrieved docs into the {context} variable
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        # "create_retrieval_chain" handles the retrieval step automatically
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

        print(f"  > RAG Query: {query}")
        try:
            response = rag_chain.invoke({"input": query})
            return response["answer"]
        except Exception as e:
            return f"Error retrieving answer: {str(e)}"