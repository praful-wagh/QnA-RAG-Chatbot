from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from config import Config

class LLMFactory:
    @staticmethod
    def get_llm(temperature=0):
        provider = Config.LLM_PROVIDER.lower()
        
        if provider == "openai":
            return ChatOpenAI(
                model=Config.OPENAI_MODEL, 
                temperature=temperature,
                api_key=Config.OPENAI_API_KEY
            )
        elif provider == "gemini":
            return ChatGoogleGenerativeAI(
                model=Config.GEMINI_MODEL,
                temperature=temperature,
                google_api_key=Config.GOOGLE_API_KEY,
                convert_system_message_to_human=True
            )
        elif provider == "groq":
            return ChatGroq(
                model_name=Config.GROQ_MODEL,
                temperature=temperature,
                groq_api_key=Config.GROQ_API_KEY
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")