CREATE TABLE IF NOT EXISTS workflow_designs (
    design_id TEXT PRIMARY KEY,
    revision TEXT NOT NULL,
    definition JSONB NOT NULL,
    defaults JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS workflow_design_versions (
    design_id TEXT NOT NULL,
    revision TEXT NOT NULL,
    definition JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (design_id, revision)
);
CREATE TABLE IF NOT EXISTS workflow_design_runs (
    run_id TEXT PRIMARY KEY,
    snapshot JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
