-- ARC Orchestration: estado operacional no Supabase
-- Supabase fica como truth operacional; Neo4j fica com a memoria relacional.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS public.arc_orchestration_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_key TEXT NOT NULL UNIQUE,
    benchmark_name TEXT NOT NULL DEFAULT 'arc-agi-3',
    report_version TEXT,
    report_status TEXT,
    failure_family TEXT,
    failure_signature TEXT,
    report_json JSONB DEFAULT '{}'::jsonb,
    rules_json JSONB DEFAULT '{}'::jsonb,
    analysis_text TEXT,
    instruction_text TEXT,
    outcome TEXT,
    similar_case_count INTEGER NOT NULL DEFAULT 0,
    memory_context TEXT,
    last_error TEXT DEFAULT '',
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT timezone('utc'::text, now()),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT timezone('utc'::text, now())
);

CREATE TABLE IF NOT EXISTS public.arc_orchestration_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_key TEXT NOT NULL REFERENCES public.arc_orchestration_runs(run_key) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT timezone('utc'::text, now())
);

CREATE INDEX IF NOT EXISTS idx_arc_orchestration_runs_status
    ON public.arc_orchestration_runs (report_status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_arc_orchestration_runs_family
    ON public.arc_orchestration_runs (failure_family, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_arc_orchestration_runs_signature
    ON public.arc_orchestration_runs (failure_signature);

CREATE INDEX IF NOT EXISTS idx_arc_orchestration_events_run_key
    ON public.arc_orchestration_events (run_key, created_at DESC);

CREATE OR REPLACE FUNCTION public.arc_orchestration_touch_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = timezone('utc'::text, now());
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_arc_orchestration_runs_updated_at ON public.arc_orchestration_runs;
CREATE TRIGGER trg_arc_orchestration_runs_updated_at
BEFORE UPDATE ON public.arc_orchestration_runs
FOR EACH ROW EXECUTE PROCEDURE public.arc_orchestration_touch_updated_at();

ALTER TABLE public.arc_orchestration_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.arc_orchestration_events ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.arc_orchestration_runs FROM anon, authenticated;
REVOKE ALL ON TABLE public.arc_orchestration_events FROM anon, authenticated;

GRANT ALL ON TABLE public.arc_orchestration_runs TO service_role;
GRANT ALL ON TABLE public.arc_orchestration_events TO service_role;

GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO service_role;

