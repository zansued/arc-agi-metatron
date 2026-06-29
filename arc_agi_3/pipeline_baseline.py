import os
import json
import requests

MEM0_URL = "https://mem0.techstorebrasil.com"
OLLAMA_URL = "http://localhost:11434"

SAMPLE_TASK = {
    "train": [
        {
            "input": [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 0]
            ],
            "output": [
                [1, 1, 1],
                [1, 0, 1],
                [1, 1, 1]
            ]
        }
    ],
    "test": [
        {
            "input": [
                [0, 0, 0],
                [0, 2, 0],
                [0, 0, 0]
            ]
        }
    ]
}

def analyze_grid_task(task_data):
    print("=== PIPELINE ARC-AGI-3 COGNITIVE SOLVER ===")
    print(f"Analisando tarefa de exemplo de treino: {len(task_data['train'])} pares de exemplos.")
    
    print("\n[Etapa 1/4] Buscando regras ou analogias de transformações passadas no Mem0...")
    past_memories = []
    try:
        mem_resp = requests.get(f"{MEM0_URL}/memories", params={"limit": 3})
        if mem_resp.status_code == 200:
            past_memories = mem_resp.json()
            print(f"-> Encontradas {len(past_memories)} memórias contextuais.")
    except Exception as e:
        print(f"-> Falha ao ler memórias (utilizando fallback vazio): {e}")

    print("\n[Etapa 2/4] Preparando e enviando prompt estruturado para o Phi-4 (Ollama)...")
    prompt = f"""Você é o resolvedor inteligente de tarefas do ARC-AGI-3 do ecossistema BLACKGOV.
Analise a matriz de treino abaixo e descubra a regra lógica de transformação do grid de entrada (input) para o grid de saída (output).

TASK TRAIN EXAMPLES:
Input Matrix:
{json.dumps(task_data['train'][0]['input'])}
Output Matrix:
{json.dumps(task_data['train'][0]['output'])}

Memórias contextuais relevantes sobre transformações passadas:
{json.dumps(past_memories, indent=2) if past_memories else "Nenhuma memória associada."}

Responda em formato estrito descrevendo:
1. Regra Lógica Identificada: (Descreva a transformação geométrica ou lógica)
2. Abstração Objectual: (Quais foram os objetos ou cores identificados e como mudaram)
3. Regra de Transformação em Pseudocódigo DSL: (Exemplo: se o pixel for cor X, inverta a cor ao redor)
"""

    logic_hypothesis = "Falha na inferência"
    try:
        payload = {
            "model": "phi4-mini",
            "prompt": prompt,
            "stream": False
        }
        gen_resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload)
        if gen_resp.status_code == 200:
            logic_hypothesis = gen_resp.json().get("response")
            print("-> Hipótese lógica gerada com sucesso pelo Phi-4:")
            print("-" * 60)
            print(logic_hypothesis)
            print("-" * 60)
        else:
            print(f"-> Erro na inferência do Ollama: {gen_resp.status_code}")
    except Exception as e:
        print(f"-> Erro na conexão com o Ollama: {e}")

    print("\n[Etapa 3/4] Persistindo o aprendizado obtido e a hipótese lógica no Mem0...")
    try:
        mem_payload = {
            "messages": [
                {"role": "user", "content": f"A hipótese de transformação gerada para o grid de treino foi: {logic_hypothesis}"}
            ],
            "user_id": "arc_bot_01",
            "agent_id": "hermes_arc",
            "run_id": "run_arc_baseline_01"
        }
        add_resp = requests.post(f"{MEM0_URL}/memories", json=mem_payload)
        if add_resp.status_code in [200, 201]:
            print("-> Aprendizado gravado e persistido no Mem0 + Qdrant com sucesso!")
        else:
            print(f"-> Falha ao adicionar no Mem0: {add_resp.status_code} - {add_resp.text}")
    except Exception as e:
        print(f"-> Erro ao conectar com o Mem0: {e}")

    print("\n[Etapa 4/4] Pipeline executado com sucesso! Pronto para integração com o Solver SMT (z3) e DSL.")

if __name__ == "__main__":
    analyze_grid_task(SAMPLE_TASK)
