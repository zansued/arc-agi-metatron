import requests
import json

MEM0_URL = "https://mem0.techstorebrasil.com"

print("--- Testando conexão com Mem0 API Server ---")
try:
    response = requests.get(f"{MEM0_URL}/memories", params={"limit": 5})
    print(f"Status da resposta de memórias: {response.status_code}")
    print("Corpo da resposta:", response.text)
    
    print("\nAdicionando memória contextual de teste do ARC...")
    payload = {
        "messages": [
            {"role": "user", "content": "Para a tarefa ARC-AGI com grids azuis e pretos, a regra de transformação de SMT z3 válida é a translação horizontal de 2 blocos para a direita."}
        ],
        "user_id": "arc_bot_01",
        "agent_id": "hermes_arc",
        "run_id": "test_run_999"
    }
    
    add_resp = requests.post(f"{MEM0_URL}/memories", json=payload)
    print(f"Status ao adicionar: {add_resp.status_code}")
    print("Memória adicionada:", add_resp.json())
    
except Exception as e:
    print(f"Erro na conexão com Mem0: {e}")
