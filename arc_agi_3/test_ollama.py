import requests
import json

OLLAMA_URL = "http://localhost:11434"

print("--- Testando conexão com o Ollama local ---")
try:
    models_resp = requests.get(f"{OLLAMA_URL}/api/tags")
    print(f"Status da resposta do Ollama: {models_resp.status_code}")
    models_data = models_resp.json()
    print("Modelos carregados no Ollama:")
    for model in models_data.get("models", []):
        print(f"- Nome: {model['name']}, Tamanho: {model['size'] // (1024*1024)}MB")
    
    print("\nTestando geração simples com o modelo Phi-4...")
    payload = {
      "model": "phi4-mini",
      "prompt": "Explique de forma resumida o que é o puzzle ARC-AGI.",
      "stream": False
    }
    
    gen_resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload)
    if gen_resp.status_code == 200:
        print("Resposta do Phi-4:")
        print(gen_resp.json().get("response"))
    else:
        print(f"Erro na inferência: {gen_resp.status_code} - {gen_resp.text}")
        
except Exception as e:
    print(f"Erro na conexão com o Ollama: {e}")
