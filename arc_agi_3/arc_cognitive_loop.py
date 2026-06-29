import base64
import copy
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone


COMMUNICATION_DIR = "/root/arc_agi_3/communication"
CONFIG_FILE = os.path.join(COMMUNICATION_DIR, "config.json")
RULES_FILE = os.path.join(COMMUNICATION_DIR, "user_rules.json")
REPORT_FILE = os.path.join(COMMUNICATION_DIR, "last_report.json")
INSTRUCTION_FILE = os.path.join(COMMUNICATION_DIR, "next_instruction.json")

DEFAULT_SUPABASE_URL = "http://127.0.0.1:8000"
DEFAULT_NEO4J_URL = "http://127.0.0.1:7474"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_DATABASE = "neo4j"
DEFAULT_AGENT_ZERO_CONTAINER = "agent-zero"
DEFAULT_PROMPT_HOST_PATH = "/var/lib/docker/volumes/agent-zero_agentzero_usr/_data/workdir/next_prompt.txt"
DEFAULT_PROMPT_CONTAINER_PATH = "/a0/usr/workdir/next_prompt.txt"
DEFAULT_AUTO_PROMPT_CONTAINER_PATH = "/a0/usr/workdir/auto_prompt.py"
DEFAULT_HACKATHON_TRACK = "ARC-AGI-3 autonomous solver loop for Rapid Agent"
DEFAULT_PROMOTION_CRITERIA = [
    "Rodar o harness oficial sem crash.",
    "Publicar last_report.json com status WAITING_FOR_SUPERVISOR.",
    "Superar o baseline anterior em score, niveis concluidos ou evidencia objetiva de reducao de entropia.",
    "Se ainda ficar em zero-progress, registrar hipotese testada, patch aplicado e proximo experimento minimo.",
]

IDLE_SLEEP_SECONDS = 10
ERROR_SLEEP_SECONDS = 15
SIMILAR_CASE_LIMIT = 3


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def read_json_file(path, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def write_json_file(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def http_request(method, url, headers=None, payload=None, timeout=30):
    request_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")

    request = urllib.request.Request(url, data=data, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")
    except Exception as error:
        return 500, str(error)


def send_whatsapp_notification(config, message):
    print("-> WhatsApp/Evolution desabilitado para este projeto; usando apenas arquivo, Supabase, Neo4j e Agent Zero.")
    return

    instance = config.get("whatsapp_instance")
    api_key = config.get("evolution_api_key")
    server_url = config.get("evolution_server_url")
    target_number = config.get("whatsapp_target_number")

    if not instance or not api_key or not server_url or not target_number:
        print("-> WhatsApp desabilitado por falta de configuracao.")
        return

    state_url = f"{server_url}/instance/connectionState/{instance}"
    headers = {"apikey": api_key}
    code, resp_text = http_request("GET", state_url, headers=headers)
    if code == 200:
        try:
            state_data = json.loads(resp_text)
            state = state_data.get("instance", {}).get("state", "")
            if state != "open":
                print(f"-> WhatsApp nao esta conectado (estado: {state}). Pulando notificacao.")
                return
        except Exception as error:
            print(f"-> Falha ao processar estado do WhatsApp: {error}")

    url = f"{server_url}/message/sendText/{instance}"
    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "number": target_number,
        "text": message,
    }
    code, resp = http_request("POST", url, headers=headers, payload=payload)
    if code in (200, 201):
        print("-> Notificacao de WhatsApp enviada com sucesso!")
    else:
        print(f"-> Falha ao enviar notificacao de WhatsApp: {code} - {resp}")


def merge_runtime_config(config):
    runtime = {
        "supabase_url": (
            config.get("supabase_url")
            or config.get("SUPABASE_URL")
            or os.getenv("ARC_SUPABASE_URL")
            or os.getenv("SUPABASE_URL")
            or DEFAULT_SUPABASE_URL
        ),
        "supabase_service_role_key": (
            config.get("supabase_service_role_key")
            or config.get("service_role_key")
            or config.get("SUPABASE_SERVICE_ROLE_KEY")
            or config.get("SERVICE_ROLE_KEY")
            or os.getenv("ARC_SUPABASE_SERVICE_ROLE_KEY")
            or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
            or ""
        ),
        "neo4j_url": (
            config.get("neo4j_url")
            or config.get("NEO4J_URL")
            or os.getenv("ARC_NEO4J_URL")
            or os.getenv("NEO4J_URL")
            or DEFAULT_NEO4J_URL
        ),
        "neo4j_user": (
            config.get("neo4j_user")
            or config.get("NEO4J_USER")
            or os.getenv("ARC_NEO4J_USER")
            or os.getenv("NEO4J_USER")
            or DEFAULT_NEO4J_USER
        ),
        "neo4j_password": (
            config.get("neo4j_password")
            or config.get("NEO4J_PASSWORD")
            or os.getenv("ARC_NEO4J_PASSWORD")
            or os.getenv("NEO4J_PASSWORD")
            or ""
        ),
        "neo4j_database": (
            config.get("neo4j_database")
            or config.get("NEO4J_DATABASE")
            or os.getenv("ARC_NEO4J_DATABASE")
            or os.getenv("NEO4J_DATABASE")
            or DEFAULT_NEO4J_DATABASE
        ),
        "supabase_transport": (
            config.get("supabase_transport")
            or config.get("SUPABASE_TRANSPORT")
            or os.getenv("ARC_SUPABASE_TRANSPORT")
            or os.getenv("SUPABASE_TRANSPORT")
            or "psql"
        ),
        "agent_zero_trigger_enabled": (
            str(
                config.get("agent_zero_trigger_enabled")
                or os.getenv("ARC_AGENT_ZERO_TRIGGER_ENABLED")
                or "true"
            ).lower()
            not in ("0", "false", "no", "off")
        ),
        "agent_zero_container": (
            config.get("agent_zero_container")
            or os.getenv("ARC_AGENT_ZERO_CONTAINER")
            or DEFAULT_AGENT_ZERO_CONTAINER
        ),
        "agent_zero_prompt_host_path": (
            config.get("agent_zero_prompt_host_path")
            or os.getenv("ARC_AGENT_ZERO_PROMPT_HOST_PATH")
            or DEFAULT_PROMPT_HOST_PATH
        ),
        "agent_zero_prompt_container_path": (
            config.get("agent_zero_prompt_container_path")
            or os.getenv("ARC_AGENT_ZERO_PROMPT_CONTAINER_PATH")
            or DEFAULT_PROMPT_CONTAINER_PATH
        ),
        "agent_zero_auto_prompt_container_path": (
            config.get("agent_zero_auto_prompt_container_path")
            or os.getenv("ARC_AGENT_ZERO_AUTO_PROMPT_CONTAINER_PATH")
            or DEFAULT_AUTO_PROMPT_CONTAINER_PATH
        ),
        "hackathon_track": (
            config.get("hackathon_track")
            or os.getenv("ARC_HACKATHON_TRACK")
            or DEFAULT_HACKATHON_TRACK
        ),
        "promotion_criteria": (
            config.get("promotion_criteria")
            or DEFAULT_PROMOTION_CRITERIA
        ),
    }
    return runtime


def json_dumps(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def stable_hash(payload):
    return hashlib.sha256(json_dumps(payload).encode("utf-8")).hexdigest()


def safe_stringify(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def extract_report_summary(report):
    summary_keys = (
        "version",
        "status",
        "benchmark",
        "levels_completed",
        "zero_delta_rate",
        "score",
        "error",
        "exception",
        "failure_reason",
        "message",
        "notes",
        "promotion",
        "target",
        "result",
    )
    summary = {}
    for key in summary_keys:
        if key in report:
            summary[key] = report.get(key)
    return summary


def extract_metric_values(report, metric_name):
    values = []
    metrics = report.get("metrics")
    if isinstance(metrics, dict):
        for metric in metrics.values():
            if isinstance(metric, dict) and metric_name in metric:
                values.append(metric.get(metric_name))

    summary = report.get("summary")
    if isinstance(summary, dict) and metric_name in summary:
        values.append(summary.get(metric_name))

    if metric_name in report:
        values.append(report.get(metric_name))

    return [value for value in values if value is not None]


def values_are_zero(values):
    if not values:
        return False
    for value in values:
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                return False
        if isinstance(value, (int, float)) and float(value) != 0.0:
            return False
    return True


def derive_failure_family(report, rules):
    levels_completed_values = extract_metric_values(report, "levels_completed")
    zero_delta_rate_values = extract_metric_values(report, "zero_delta_rate")
    total_levels_completed_values = extract_metric_values(report, "total_levels_completed")
    diagnostic_values = [
        safe_stringify(report.get("error")),
        safe_stringify(report.get("exception")),
        safe_stringify(report.get("traceback")),
        safe_stringify(report.get("stacktrace")),
        safe_stringify(report.get("message")),
        safe_stringify(report.get("failure_reason")),
    ]
    summary = report.get("summary")
    if isinstance(summary, dict):
        diagnostic_values.extend(
            safe_stringify(summary.get(key))
            for key in ("status", "error", "exception", "traceback", "failure_reason", "message")
        )
    diagnostic_blob = " ".join(value for value in diagnostic_values if value).lower()
    report_blob = safe_stringify(extract_report_summary(report)).lower()
    rules_blob = safe_stringify(rules).lower()

    completed_zero = values_are_zero(levels_completed_values) or values_are_zero(total_levels_completed_values)
    delta_zero_or_missing = not zero_delta_rate_values or values_are_zero(zero_delta_rate_values)
    if any(token in diagnostic_blob for token in ("traceback", "exception", "crash", "segmentation", "importerror", "error")):
        return "runtime-error"
    if completed_zero:
        return "zero-progress"
    if any(isinstance(value, (int, float)) and float(value) > 0 for value in levels_completed_values + total_levels_completed_values):
        return "partial-progress"
    if "heuristic" in report_blob or "heuristica" in report_blob or "heuristic" in rules_blob or "heuristica" in rules_blob:
        return "heuristic-regression"
    if "harness" in report_blob or "benchmark" in report_blob:
        return "harness-regression"
    return "general-regression"


def build_run_signature(report):
    return stable_hash(report)


def build_failure_signature(report, rules, failure_family):
    payload = {
        "family": failure_family,
        "report": extract_report_summary(report),
        "rules": rules,
    }
    return stable_hash(payload)


def compute_next_version(version_text):
    if not version_text:
        return "v11"
    match = re.search(r"(\d+)", str(version_text))
    if not match:
        return "v11"
    return f"v{int(match.group(1)) + 1}"


def build_memory_context(similar_cases):
    if not similar_cases:
        return "Sem casos semelhantes encontrados no grafo do Neo4j."

    lines = ["Casos semelhantes recuperados do Neo4j:"]
    for index, case in enumerate(similar_cases[:SIMILAR_CASE_LIMIT], start=1):
        summary = case.get("failure_summary") or case.get("summary") or ""
        patch = case.get("patch_content") or case.get("analysis_text") or ""
        patch_excerpt = patch[:500].strip()
        lines.append(
            f"{index}. run={case.get('run_key')} | version={case.get('report_version')} | "
            f"outcome={case.get('outcome')} | family={case.get('failure_family')}"
        )
        if summary:
            lines.append(f"   resumo: {summary}")
        if patch_excerpt:
            lines.append(f"   patch/saida: {patch_excerpt}")
    return "\n".join(lines)


def build_hermes_prompt(report, rules, memory_context, runtime_context):
    report_json = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    rules_json = json.dumps(rules, indent=2, ensure_ascii=False, default=str)
    memory_context = memory_context or "Sem memoria recuperada."

    return f"""Voce e o Engenheiro Supervisor Cognitivo Chefe do projeto ARC-AGI-3 no ecossistema Metatron AgentOS.
Sua missao e analisar o relatorio do Agent Zero, reutilizar memoria de casos parecidos quando existir, e gerar uma instrucao cirurgica para a proxima rodada.

Contexto operacional:
- run_key: {runtime_context['run_key']}
- failure_family: {runtime_context['failure_family']}
- failure_signature: {runtime_context['failure_signature']}
- target_version: {runtime_context['target_version']}

Memoria recuperada do Neo4j:
{memory_context}

Relatorio bruto do Agent Zero:
{report_json}

Regras de benchmark e promocao:
{rules_json}

Instrucoes:
1. Compare o relatorio com as metas de promocao.
2. Se houver nivel 0 repetido, trate como platô e mude a estrategia, nao apenas o texto.
3. Se houver crash, import quebrado ou no-op, proponha a menor correcao que destrava a execucao.
4. Nao repita a mesma acao se a memoria indicar que ela ja falhou.
5. Gere uma resposta direta, tecnica e acionavel para o Agent Zero.

Formato de resposta:
1. Status de validacao
2. Diagnostico tecnico
3. Instrucoes corretivas
4. Patch de codigo sugerido
"""


def http_json(method, url, headers=None, payload=None, timeout=30):
    return http_request(method, url, headers=headers, payload=payload, timeout=timeout)


class SupabaseBackend:
    def __init__(self, base_url, service_role_key, transport="psql"):
        self.base_url = (base_url or "").rstrip("/")
        self.service_role_key = service_role_key or ""
        self.transport = (transport or "psql").lower()
        self.enabled = self.transport in ("psql", "rest") and (
            self.transport == "psql" or bool(self.base_url and self.service_role_key)
        )

    def _sql_literal(self, value):
        if value is None:
            return "NULL"
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False, default=str)
            return "'" + text.replace("'", "''") + "'::jsonb"
        text = str(value)
        return "'" + text.replace("'", "''") + "'"

    def _run_psql(self, sql_text):
        if not self.enabled:
            return 503, "Supabase disabled"
        command = ["bash", "-lc", "docker exec -i supabase-db psql -U postgres -d postgres"]
        try:
            result = subprocess.run(
                command,
                input=sql_text.encode("utf-8"),
                capture_output=True,
                timeout=30,
                check=False,
            )
            stdout = result.stdout.decode("utf-8", errors="replace")
            stderr = result.stderr.decode("utf-8", errors="replace")
            if result.returncode != 0:
                return result.returncode, stderr or stdout or "psql failed"
            return 200, stdout
        except Exception as error:
            return 500, str(error)

    def _headers(self, extra=None):
        headers = {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        if extra:
            headers.update(extra)
        return headers

    def _url(self, table, params=None):
        query = ""
        if params:
            query = "?" + urllib.parse.urlencode(params, doseq=True)
        return f"{self.base_url}/rest/v1/{table}{query}"

    def insert_event(self, event):
        if not self.enabled:
            return False
        if self.transport == "psql":
            sql = f"""
            INSERT INTO public.arc_orchestration_events (run_key, event_type, payload, created_at)
            VALUES (
                {self._sql_literal(event.get("run_key"))},
                {self._sql_literal(event.get("event_type"))},
                {self._sql_literal(event.get("payload", {}))},
                timezone('utc'::text, now())
            );
            """
            code, body = self._run_psql(sql)
        else:
            code, body = http_json("POST", self._url("arc_orchestration_events"), headers=self._headers(), payload=event)
        if code not in (0, 200, 201):
            print(f"-> Supabase event insert falhou: {code} - {body}")
            return False
        return True

    def upsert_run(self, run_record):
        if not self.enabled:
            return False
        if self.transport == "psql":
            sql = f"""
            INSERT INTO public.arc_orchestration_runs (
                run_key,
                benchmark_name,
                report_version,
                report_status,
                failure_family,
                failure_signature,
                report_json,
                rules_json,
                analysis_text,
                instruction_text,
                outcome,
                similar_case_count,
                memory_context,
                last_error,
                created_at,
                updated_at
            ) VALUES (
                {self._sql_literal(run_record.get("run_key"))},
                {self._sql_literal(run_record.get("benchmark_name"))},
                {self._sql_literal(run_record.get("report_version"))},
                {self._sql_literal(run_record.get("report_status"))},
                {self._sql_literal(run_record.get("failure_family"))},
                {self._sql_literal(run_record.get("failure_signature"))},
                {self._sql_literal(run_record.get("report_json", {}))},
                {self._sql_literal(run_record.get("rules_json", {}))},
                {self._sql_literal(run_record.get("analysis_text"))},
                {self._sql_literal(run_record.get("instruction_text"))},
                {self._sql_literal(run_record.get("outcome"))},
                {self._sql_literal(run_record.get("similar_case_count", 0))},
                {self._sql_literal(run_record.get("memory_context"))},
                {self._sql_literal(run_record.get("last_error", ""))},
                {self._sql_literal(run_record.get("created_at", utc_now_iso()))}::timestamptz,
                {self._sql_literal(run_record.get("updated_at", utc_now_iso()))}::timestamptz
            )
            ON CONFLICT (run_key) DO UPDATE SET
                benchmark_name = EXCLUDED.benchmark_name,
                report_version = EXCLUDED.report_version,
                report_status = EXCLUDED.report_status,
                failure_family = EXCLUDED.failure_family,
                failure_signature = EXCLUDED.failure_signature,
                report_json = EXCLUDED.report_json,
                rules_json = EXCLUDED.rules_json,
                analysis_text = EXCLUDED.analysis_text,
                instruction_text = EXCLUDED.instruction_text,
                outcome = EXCLUDED.outcome,
                similar_case_count = EXCLUDED.similar_case_count,
                memory_context = EXCLUDED.memory_context,
                last_error = EXCLUDED.last_error,
                updated_at = EXCLUDED.updated_at;
            """
            code, body = self._run_psql(sql)
        else:
            headers = self._headers({"Prefer": "resolution=merge-duplicates,return=representation"})
            code, body = http_json(
                "POST",
                self._url("arc_orchestration_runs", params={"on_conflict": "run_key"}),
                headers=headers,
                payload=run_record,
            )
        if code not in (0, 200, 201):
            print(f"-> Supabase upsert falhou: {code} - {body}")
            return False
        return True

    def patch_run(self, run_key, updates):
        if not self.enabled:
            return False
        if self.transport == "psql":
            assignments = []
            for key, value in updates.items():
                assignments.append(f"{key} = {self._sql_literal(value)}")
            if not assignments:
                return True
            sql = f"""
            UPDATE public.arc_orchestration_runs
            SET {', '.join(assignments)}
            WHERE run_key = {self._sql_literal(run_key)};
            """
            code, body = self._run_psql(sql)
        else:
            code, body = http_json(
                "PATCH",
                self._url("arc_orchestration_runs", params={"run_key": f"eq.{run_key}"}),
                headers=self._headers(),
                payload=updates,
            )
        if code not in (0, 200, 201):
            print(f"-> Supabase patch falhou: {code} - {body}")
            return False
        return True


class Neo4jBackend:
    def __init__(self, base_url, username, password, database=DEFAULT_NEO4J_DATABASE):
        self.base_url = (base_url or "").rstrip("/")
        self.username = username or ""
        self.password = password or ""
        self.database = database or DEFAULT_NEO4J_DATABASE
        self.enabled = bool(self.base_url and self.username and self.password)

    def _headers(self):
        token = base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode("ascii")
        return {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def execute(self, cypher, parameters=None):
        if not self.enabled:
            return False, []
        body = {
            "statements": [
                {
                    "statement": cypher,
                    "parameters": parameters or {},
                    "resultDataContents": ["row"],
                }
            ]
        }
        url = f"{self.base_url}/db/{self.database}/tx/commit"
        code, response_text = http_json("POST", url, headers=self._headers(), payload=body)
        if code not in (200, 201):
            print(f"-> Neo4j request falhou: {code} - {response_text}")
            return False, []

        try:
            response = json.loads(response_text)
        except Exception as error:
            print(f"-> Neo4j response invalida: {error}")
            return False, []

        errors = response.get("errors") or []
        if errors:
            print(f"-> Neo4j retornou erros: {errors[0].get('message')}")
            return False, []

        results = response.get("results") or []
        if not results:
            return True, []

        result = results[0]
        columns = result.get("columns") or []
        rows = []
        for item in result.get("data") or []:
            row = item.get("row") or []
            rows.append({columns[index]: row[index] for index in range(min(len(columns), len(row)))})
        return True, rows

    def record_run(self, runtime_context, report, rules, analysis_text, instruction_text, similar_cases):
        if not self.enabled:
            return False

        report_summary = extract_report_summary(report)
        failure_summary = json.dumps(report_summary, ensure_ascii=False, default=str)
        patch_hash = stable_hash({"analysis": analysis_text, "instruction": instruction_text})
        now_iso = utc_now_iso()

        run_params = {
            "run_key": runtime_context["run_key"],
            "benchmark_name": runtime_context.get("benchmark_name", "arc-agi-3"),
            "report_version": runtime_context.get("report_version"),
            "report_status": report.get("status"),
            "failure_family": runtime_context["failure_family"],
            "failure_signature": runtime_context["failure_signature"],
            "report_summary": failure_summary,
            "rules_summary": json.dumps(rules, ensure_ascii=False, default=str),
            "analysis_text": analysis_text,
            "instruction_text": instruction_text,
            "outcome": runtime_context.get("outcome"),
            "updated_at": now_iso,
            "created_at": now_iso,
            "last_error": runtime_context.get("last_error", ""),
        }

        run_cypher = """
        MERGE (r:ArcRun {run_key: $run_key})
        SET r.benchmark_name = $benchmark_name,
            r.report_version = $report_version,
            r.report_status = $report_status,
            r.failure_family = $failure_family,
            r.failure_signature = $failure_signature,
            r.report_summary = $report_summary,
            r.rules_summary = $rules_summary,
            r.analysis_text = $analysis_text,
            r.instruction_text = $instruction_text,
            r.outcome = $outcome,
            r.updated_at = datetime($updated_at),
            r.last_error = $last_error
        MERGE (f:ArcFailureCase {signature: $failure_signature})
        SET f.family = $failure_family,
            f.summary = $report_summary,
            f.updated_at = datetime($updated_at)
        MERGE (r)-[:HAS_FAILURE]->(f)
        """
        self.execute(run_cypher, run_params)

        if analysis_text:
            patch_cypher = """
            MATCH (r:ArcRun {run_key: $run_key})
            MATCH (f:ArcFailureCase {signature: $failure_signature})
            MERGE (p:ArcPatch {hash: $patch_hash})
            SET p.content = $analysis_text,
                p.instruction_text = $instruction_text,
                p.updated_at = datetime($updated_at)
            MERGE (r)-[:RECOMMENDS]->(p)
            MERGE (f)-[:RESOLVED_BY]->(p)
            """
            self.execute(
                patch_cypher,
                {
                    "run_key": runtime_context["run_key"],
                    "failure_signature": runtime_context["failure_signature"],
                    "patch_hash": patch_hash,
                    "analysis_text": analysis_text,
                    "instruction_text": instruction_text,
                    "updated_at": now_iso,
                },
            )

        for case in similar_cases[:SIMILAR_CASE_LIMIT]:
            other_signature = case.get("failure_signature")
            if not other_signature or other_signature == runtime_context["failure_signature"]:
                continue
            similar_cypher = """
            MATCH (current:ArcFailureCase {signature: $current_signature})
            MERGE (other:ArcFailureCase {signature: $other_signature})
            SET other.family = coalesce(other.family, $other_family),
                other.summary = coalesce(other.summary, $other_summary),
                other.updated_at = datetime($updated_at)
            MERGE (current)-[rel:SIMILAR_TO]->(other)
            SET rel.reason = $reason,
                rel.updated_at = datetime($updated_at)
            """
            self.execute(
                similar_cypher,
                {
                    "current_signature": runtime_context["failure_signature"],
                    "other_signature": other_signature,
                    "other_family": case.get("failure_family") or "",
                    "other_summary": case.get("failure_summary") or "",
                    "reason": "retrieved_for_orchestration",
                    "updated_at": now_iso,
                },
            )

        return True

    def find_similar_cases(self, failure_family, failure_signature, limit=SIMILAR_CASE_LIMIT):
        if not self.enabled:
            return []

        cypher = """
        MATCH (r:ArcRun)-[:HAS_FAILURE]->(f:ArcFailureCase)
        WHERE f.family = $failure_family OR f.signature = $failure_signature
        OPTIONAL MATCH (r)-[:RECOMMENDS]->(p:ArcPatch)
        RETURN r.run_key AS run_key,
               r.report_version AS report_version,
               r.outcome AS outcome,
               f.family AS failure_family,
               f.summary AS failure_summary,
               f.signature AS failure_signature,
               coalesce(p.content, '') AS patch_content,
               coalesce(r.analysis_text, '') AS analysis_text,
               coalesce(r.instruction_text, '') AS instruction_text,
               toString(r.updated_at) AS updated_at
        ORDER BY r.updated_at DESC
        LIMIT $limit
        """
        ok, rows = self.execute(
            cypher,
            {
                "failure_family": failure_family,
                "failure_signature": failure_signature,
                "limit": limit,
            },
        )
        if not ok:
            return []
        return rows


def consult_hermes(config, report, rules, memory_context, runtime_context):
    url = f"{config['hermes_api_url']}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {config['hermes_api_key']}",
        "Content-Type": "application/json",
    }

    prompt = build_hermes_prompt(report, rules, memory_context, runtime_context)
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": "Voce e o Supervisor Cognitivo do ARC-AGI-3. Responda em Portugues do Brasil com foco tecnico e cirurgico.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }

    print("-> Consultando o Hermes Gateway para analise cognitiva...")
    code, resp_text = http_json("POST", url, headers=headers, payload=payload)
    if code != 200:
        raise RuntimeError(f"Erro na API do Hermes: HTTP {code} - {resp_text}")

    response = json.loads(resp_text)
    return response["choices"][0]["message"]["content"]


def build_fallback_analysis(report, rules, memory_context, runtime_context, error):
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    total_levels_completed = summary.get("total_levels_completed", report.get("levels_completed", "desconhecido"))
    total_levels = summary.get("total_levels", "desconhecido")
    total_actions = summary.get("total_actions", "desconhecido")
    agent = report.get("agent") or summary.get("agent") or "desconhecido"
    games = report.get("games") or summary.get("games") or []
    games_text = ", ".join(str(game) for game in games) if isinstance(games, list) else str(games)
    return (
        "Fallback local usado porque o Hermes Gateway nao respondeu de forma confiavel.\n\n"
        f"Erro do Hermes: {error}\n"
        f"Run key: {runtime_context['run_key']}\n"
        f"Failure family: {runtime_context['failure_family']}\n"
        f"Versao analisada: {report.get('version')}\n"
        f"Agente: {agent}\n"
        f"Jogos: {games_text or 'nao informado'}\n"
        f"Progresso: {total_levels_completed}/{total_levels} niveis concluidos; acoes={total_actions}.\n\n"
        "Diagnostico: o harness oficial executou, mas nao houve progresso suficiente. "
        "Nao trate isso como crash quando nao houver traceback, exception ou erro explicito no relatorio.\n\n"
        "Instrucao operacional para a proxima rodada:\n"
        "1. Rodar o benchmark deterministico via arc_benchmark_runner.py usando o ambiente uv do repositorio oficial.\n"
        "2. Priorizar uma alteracao pequena no agente que aumente exploracao orientada por estado antes de mexer no stack.\n"
        "3. Publicar novo last_report.json com status WAITING_FOR_SUPERVISOR ao finalizar.\n\n"
        "Memoria recuperada:\n"
        f"{memory_context}\n"
    )


def build_agent_zero_prompt(instruction_data):
    target_version = instruction_data.get("target_version", "v13")
    failure_family = instruction_data.get("failure_family", "unknown")
    run_key = instruction_data.get("run_key", "unknown")
    track = instruction_data.get("hackathon_track", DEFAULT_HACKATHON_TRACK)
    promotion_criteria = instruction_data.get("promotion_criteria") or DEFAULT_PROMOTION_CRITERIA
    criteria_text = "\n".join(f"- {criterion}" for criterion in promotion_criteria)
    memory_context = instruction_data.get("memory_context") or "Sem memoria recuperada."
    hermes_feedback = instruction_data.get("hermes_feedback") or ""
    return (
        "Voce esta no loop autonomo Codex <-> Hermes <-> Agent Zero para o hackathon.\n"
        f"Track/projeto: {track}\n"
        f"Run key: {run_key}\n"
        f"Target version: {target_version}\n"
        f"Failure family: {failure_family}\n\n"
        "Criterios de promocao:\n"
        f"{criteria_text}\n\n"
        "Memoria operacional recuperada:\n"
        f"{memory_context}\n\n"
        "Modo de execucao:\n"
        "- Implementar o menor patch efetivo no agente ARC-AGI-3.\n"
        "- Rodar o benchmark deterministico ou o harness oficial no ambiente correto do repositorio.\n"
        "- Publicar um novo last_report.json com status WAITING_FOR_SUPERVISOR quando terminar.\n"
        "- Se encontrar erro, corrigir localmente e continuar sem pedir permissao, exceto para segredo externo ausente.\n"
        "- Reportar evidencias: scorecard, jogos, niveis concluidos, acoes, crash/error e arquivos alterados.\n\n"
        "Feedback do Hermes:\n\n"
        f"{hermes_feedback}"
    )


def trigger_agent_zero(runtime, instruction_data):
    if not runtime.get("agent_zero_trigger_enabled"):
        return False, "Agent Zero trigger disabled"

    prompt_text = build_agent_zero_prompt(instruction_data)
    prompt_host_path = runtime["agent_zero_prompt_host_path"]
    prompt_container_path = runtime["agent_zero_prompt_container_path"]
    auto_prompt_path = runtime["agent_zero_auto_prompt_container_path"]
    container = runtime["agent_zero_container"]

    os.makedirs(os.path.dirname(prompt_host_path), exist_ok=True)
    with open(prompt_host_path, "w", encoding="utf-8") as handle:
        handle.write(prompt_text)

    check_command = [
        "docker",
        "exec",
        container,
        "bash",
        "-lc",
        "ps aux | grep -F 'auto_prompt.py' | grep -v grep >/dev/null",
    ]
    check_result = subprocess.run(check_command, capture_output=True, timeout=15, check=False)
    if check_result.returncode == 0:
        return False, "Agent Zero auto_prompt already running"

    command = [
        "docker",
        "exec",
        "-d",
        container,
        "/opt/venv-a0/bin/python",
        auto_prompt_path,
        prompt_container_path,
        "--dockerized=true",
    ]
    result = subprocess.run(command, capture_output=True, timeout=30, check=False)
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace") or result.stdout.decode("utf-8", errors="replace")
        return False, error.strip() or "docker exec failed"
    return True, f"Agent Zero triggered with {prompt_container_path}"


def build_runtime_context(config, report, rules):
    report_version = report.get("version")
    run_signature = build_run_signature(report)
    failure_family = derive_failure_family(report, rules)
    failure_signature = build_failure_signature(report, rules, failure_family)
    target_version = compute_next_version(report_version)
    benchmark_name = report.get("benchmark") or report.get("benchmark_name") or "arc-agi-3"
    return {
        "run_key": f"{str(report_version or 'unknown').replace(' ', '_')}-{run_signature[:16]}",
        "report_version": report_version,
        "target_version": target_version,
        "benchmark_name": benchmark_name,
        "failure_family": failure_family,
        "failure_signature": failure_signature,
        "outcome": "plateau" if failure_family == "zero-progress" else "analysis_required",
    }


def process_report(config, rules, report, supabase_backend, neo4j_backend):
    runtime = merge_runtime_config(config)
    runtime_context = build_runtime_context(config, report, rules)
    similar_cases = neo4j_backend.find_similar_cases(
        runtime_context["failure_family"],
        runtime_context["failure_signature"],
        limit=SIMILAR_CASE_LIMIT,
    )
    memory_context = build_memory_context(similar_cases)

    operational_record = {
        "run_key": runtime_context["run_key"],
        "benchmark_name": runtime_context["benchmark_name"],
        "report_version": runtime_context["report_version"],
        "report_status": report.get("status"),
        "failure_family": runtime_context["failure_family"],
        "failure_signature": runtime_context["failure_signature"],
        "report_json": report,
        "rules_json": rules,
        "analysis_text": None,
        "instruction_text": None,
        "outcome": runtime_context["outcome"],
        "similar_case_count": len(similar_cases),
        "memory_context": memory_context,
        "updated_at": utc_now_iso(),
        "created_at": utc_now_iso(),
        "last_error": "",
    }
    supabase_backend.upsert_run(operational_record)
    supabase_backend.insert_event(
        {
            "run_key": runtime_context["run_key"],
            "event_type": "report_detected",
            "payload": {
                "version": report.get("version"),
                "status": report.get("status"),
                "failure_family": runtime_context["failure_family"],
                "similar_case_count": len(similar_cases),
            },
        }
    )

    send_whatsapp_notification(
        config,
        (
            f"🤖 *Metatron ARC:* Novo teste concluido ({report.get('version')}). "
            f"Iniciando auditoria cognitiva com o Hermes. Memoria recuperada: {len(similar_cases)} casos."
        ),
    )

    fallback_error = ""
    try:
        analysis = consult_hermes(config, report, rules, memory_context, runtime_context)
        print("-> Hermes gerou a analise com sucesso!")
    except Exception as error:
        fallback_error = str(error)
        analysis = build_fallback_analysis(report, rules, memory_context, runtime_context, fallback_error)
        print(f"-> Hermes falhou; usando fallback local: {fallback_error}")
        supabase_backend.insert_event(
            {
                "run_key": runtime_context["run_key"],
                "event_type": "hermes_fallback_used",
                "payload": {
                    "error": fallback_error,
                    "target_version": runtime_context["target_version"],
                    "failure_family": runtime_context["failure_family"],
                },
            }
        )

    print("-" * 60)
    print(analysis[:500] + "...\n[Conteudo truncado para o console]")
    print("-" * 60)

    instruction_data = {
        "status": "READY_TO_RUN",
        "timestamp": time.time(),
        "run_key": runtime_context["run_key"],
        "hackathon_track": runtime["hackathon_track"],
        "promotion_criteria": runtime["promotion_criteria"],
        "failure_family": runtime_context["failure_family"],
        "failure_signature": runtime_context["failure_signature"],
        "memory_context": memory_context,
        "similar_cases": similar_cases,
        "target_version": runtime_context["target_version"],
        "hermes_feedback": analysis,
    }

    write_json_file(INSTRUCTION_FILE, instruction_data)

    report_to_store = copy.deepcopy(report)
    report_to_store["status"] = "PROCESSED_BY_SUPERVISOR"
    report_to_store["orchestration"] = {
        "run_key": runtime_context["run_key"],
        "failure_family": runtime_context["failure_family"],
        "failure_signature": runtime_context["failure_signature"],
        "similar_case_count": len(similar_cases),
        "processed_at": utc_now_iso(),
    }
    write_json_file(REPORT_FILE, report_to_store)

    supabase_backend.upsert_run(
        {
            "run_key": runtime_context["run_key"],
            "benchmark_name": runtime_context["benchmark_name"],
            "report_version": runtime_context["report_version"],
            "report_status": "PROCESSED_BY_SUPERVISOR",
            "failure_family": runtime_context["failure_family"],
            "failure_signature": runtime_context["failure_signature"],
            "report_json": report_to_store,
            "rules_json": rules,
            "analysis_text": analysis,
            "instruction_text": json.dumps(instruction_data, ensure_ascii=False, default=str),
            "outcome": "processed",
            "similar_case_count": len(similar_cases),
            "memory_context": memory_context,
            "updated_at": utc_now_iso(),
            "created_at": utc_now_iso(),
            "last_error": fallback_error,
        }
    )
    supabase_backend.insert_event(
        {
            "run_key": runtime_context["run_key"],
            "event_type": "instruction_written",
            "payload": {
                "target_version": runtime_context["target_version"],
                "status": "READY_TO_RUN",
                "hackathon_track": runtime["hackathon_track"],
                "promotion_criteria": runtime["promotion_criteria"],
            },
        }
    )

    neo4j_backend.record_run(
        runtime_context,
        report_to_store,
        rules,
        analysis,
        json.dumps(instruction_data, ensure_ascii=False, default=str),
        similar_cases,
    )

    print("-> Arquivo next_instruction.json gerado e liberado para o Agent Zero.")
    triggered, trigger_message = trigger_agent_zero(runtime, instruction_data)
    print(f"-> Agent Zero trigger: {trigger_message}")
    supabase_backend.insert_event(
        {
            "run_key": runtime_context["run_key"],
            "event_type": "agent_zero_triggered" if triggered else "agent_zero_trigger_skipped",
            "payload": {
                "triggered": triggered,
                "message": trigger_message,
                "target_version": runtime_context["target_version"],
            },
        }
    )

    whatsapp_summary = f"""✅ *Auditoria ARC Concluida!*
*Versao:* {report.get('version')}
*Target da proxima rodada:* {instruction_data['target_version']}
*Casos semelhantes recuperados:* {len(similar_cases)}

*Resumo da Auditoria do Hermes:*
{analysis[:1200]}...

_(O Agent Zero ja foi notificado via canal de intercambio e iniciara a proxima rodada com os novos patches autonomos!)_"""
    send_whatsapp_notification(config, whatsapp_summary)
    return runtime_context


def main_loop():
    print("=== METATRON ARC-AGI-3 COGNITIVE LOOP ORCHESTRATOR ===")
    print("Iniciando monitoramento de comunicacao de agentes...")

    while True:
        try:
            if not os.path.exists(CONFIG_FILE) or not os.path.exists(RULES_FILE):
                print("Aguardando inicializacao dos arquivos de config.json e user_rules.json...")
                time.sleep(IDLE_SLEEP_SECONDS)
                continue

            config = read_json_file(CONFIG_FILE, default={}) or {}
            rules = read_json_file(RULES_FILE, default={}) or {}
            runtime = merge_runtime_config(config)
            supabase_backend = SupabaseBackend(runtime["supabase_url"], runtime["supabase_service_role_key"])
            neo4j_backend = Neo4jBackend(
                runtime["neo4j_url"],
                runtime["neo4j_user"],
                runtime["neo4j_password"],
                runtime["neo4j_database"],
            )

            report = read_json_file(REPORT_FILE, default=None)
            if report and report.get("status") == "WAITING_FOR_SUPERVISOR":
                print(f"\n[!] Novo relatorio detectado para a versao: {report.get('version', 'unknown')}")
                process_report(config, rules, report, supabase_backend, neo4j_backend)

            time.sleep(IDLE_SLEEP_SECONDS)

        except KeyboardInterrupt:
            print("\nFinalizando orquestrador do loop cognitivo...")
            break
        except Exception as error:
            print(f"Erro inesperado no loop principal: {error}")
            time.sleep(ERROR_SLEEP_SECONDS)


if __name__ == "__main__":
    main_loop()
