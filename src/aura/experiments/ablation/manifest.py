"""Ablation manifest for independent and combined research extensions."""
COMPONENTS=("temporal_forecast","hcp_uncertainty","few_shot_calibration","input_difficulty","thermal_cost","multiobjective_safety","explanations")

def ablation_manifest():
    rows=[{"name":"baseline","enabled":[]}]
    rows.extend({"name":f"only_{component}","enabled":[component]} for component in COMPONENTS)
    rows.append({"name":"full_aura_2","enabled":list(COMPONENTS)})
    return {"components":list(COMPONENTS),"experiments":rows,"status":"definitions_only_until_real_multi-device_data_is_collected"}
