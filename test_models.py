import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

models_to_test = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b"
]

class TestSchema(BaseModel):
    status: str = Field(description="Mettre 'OK'")
    message: str = Field(description="Un message de confirmation")

print("🔍 TEST DES MODÈLES EN DIRECT...\n")

for model in models_to_test:
    try:
        llm = ChatGroq(model=model, api_key=os.getenv("GROQ_API_KEY"), temperature=0.0)
        structured = llm.with_structured_output(TestSchema)
        res = structured.invoke("Réponds 'OK' et confirme que tu fonctionnes.")
        print(f"✅ Modèle VALIDÉ : {model} -> {res.status}: {res.message}")
    except Exception as e:
        print(f"❌ Modèle ÉCHOUÉ : {model} -> {str(e)[:80]}...")

print("\n Test terminé !")