from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# 1) Carregar um modelo leve só para testar o pipeline
model_name = "distilbert-base-uncased"

# Observação: No projeto real você substituirá pelo modelo fine-tunado
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=100
)

llm = HuggingFacePipeline(pipeline=pipe)

# 2) "Assistente médico" — versão Hello World
def medical_assistant(question: str):
    prompt = f"""
    Você é um assistente médico fictício.
    NÃO prescreva nada.
    Apenas responda de forma educada e generalista.

    Pergunta: {question}
    Resposta:
    """
    return llm(prompt)

# 3) Teste
if __name__ == "__main__":
    resposta = medical_assistant("Quais exames devo pedir para dor abdominal?")
    print("\n=== HELLO WORLD DO TECH CHALLENGE ===\n")
    print(resposta)

