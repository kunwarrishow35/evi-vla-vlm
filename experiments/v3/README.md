# Experiment v3 (Planned)

Placeholder for v3 QLoRA config, training/evaluation notebooks, and results.

**Focus from v2:**
- Improve `contradicts` vs. `not_visible` separation and `incident_type` discrimination (`no_incident`, `collision`, `near_miss`, `pedestrian_vehicle_conflict`).
- Select checkpoints by downstream `stance` + `incident_type` Macro-F1 rather than `eval_loss` alone.
