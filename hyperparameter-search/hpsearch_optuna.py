# hyperparameter_optuna.py
# The following script performs a hyperparamter search via Optuna Search

# NOTE: for hyperparameter search, add in main.py after the last line of "def main()" the following lines:

    # hpsearch_path = os.path.join(base_output_dir, "hpsearch_val_scores.csv")
    # write_header = not os.path.exists(hpsearch_path)

    # with open(hpsearch_path, "a") as f:
    #     if write_header:
    #         f.write("trial_id;val_f1_mean;training_duration_min;lr;vit_freeze_layers;loss;decoder_type;fusion_strategy\n")

    #     trial_id = config.get("trial_id", -1)
    #     val_f1 = round(full_val_scores["f1_mean"], 6) 
    #     duration = round(training_duration / 60, 2)

    #     # Extract relevant hyperparameters
    #     lr = train_cfg.get("learning_rate", "NA")
    #     freeze_layers = mdl_cfg.get("vit_freeze_layers", "NA")
    #     loss_type = train_cfg.get("loss", "NA")
    #     decoder_type = mdl_cfg.get("decoder_type", "NA")
    #     fusion_strategy = mdl_cfg.get("fusion_strategy", "NA")

    #     f.write(f"{trial_id};{val_f1};{duration};{lr};{freeze_layers};{loss_type};{decoder_type};{fusion_strategy}\n")

# NOTE: for hyperparameter search, replace the line "main()" in main.py with the following lines:
    # try:    
    #     main()
    # except Exception as e:
    #     (f"[FATAL ERROR in main.py] {e}")
    #     sys.exit(1)

# NOTE: move hyperparameter_optuna.py and config_hps.yaml on the same folder level as main.py
# NOTE: set configurations in config_hps.yaml
# NOTE: run script for search in Terminal powershell with: $env:CUDA_VISIBLE_DEVICES="0"; Start-Process -NoNewWindow -FilePath python -ArgumentList "hyperparameter_optuna.py"

import optuna
import subprocess
import yaml
import gc
import torch
import sys

from datetime import datetime
from utils.logging import log_experiment

BASE_CONFIG = "config_hps.yaml"
LOG_PATH = "outputs/experiment_log.csv"

search_space = {
    "max_lr": [1e-5, 5e-5, 1e-4, 5e-4],
    "div_factor": [5, 10, 25, 50],
    "final_div_factor": [30, 50, 200, 500],
    "pct_start": [0.1, 0.3, 0.5, 0.7],
}


print("Hyperparameter Search Space")
for param, values in search_space.items():
    print(f"{param}: {values}")
print("__________________________")
def ensure_float_config(config):
    sched = config.get("scheduler", {})
    float_keys = [
        "max_lr", "pct_start", "div_factor", "final_div_factor"
    ]
    for key in float_keys:
        if key in sched and sched[key] is not None:
            try:
                sched[key] = float(sched[key])
            except Exception:
                sched[key] = float(0.0)
    config["scheduler"] = sched
        
def objective(trial):
    with open(BASE_CONFIG, "r") as f:
        config = yaml.safe_load(f)

    config["scheduler"]["max_lr"] = trial.suggest_categorical("max_lr", search_space["max_lr"])
    config["scheduler"]["div_factor"] = trial.suggest_categorical("div_factor", search_space["div_factor"])
    config["scheduler"]["final_div_factor"] = trial.suggest_categorical("final_div_factor", search_space["final_div_factor"])
    config["scheduler"]["pct_start"] = trial.suggest_categorical("pct_start", search_space["pct_start"])
    
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")     
    config["trial_id"] = trial.number 
    config["training"]["modelname"] = f"trial_{trial.number}"

    # Set fixed values (not part of search space)
    config["training"]["gamma"] = 2.0
   
    ensure_float_config(config)
    trial_config = f"trial_config_{trial.number}.yaml"
    with open(trial_config, "w") as f:
        yaml.safe_dump(config, f)

    val_f1 = 0.0
    error_msg = "False"

    try:
        result = subprocess.run(["python", "main.py", "--config", trial_config],
                                 text=True)
        if result.returncode != 0:
            error_msg = f"[SubprocessError] Code {result.returncode}: {result.stderr.strip()[:300]}"
            print(f"\nTrial {trial.number} failed: {error_msg}\n")
        else:
            hpsearch_path = "outputs/hpsearch_val_scores.csv"
            try:
                with open(hpsearch_path, "r") as f:
                    lines = f.readlines()[1:]
                    for line in reversed(lines):
                        cols = line.strip().split(";")
                        if int(cols[0]) == trial.number:
                            val_f1 = float(cols[1])
                            break
                    else:
                        error_msg = f"[WARN] No entry found for trial {trial.number} in hpsearch_val_scores.csv"
            except Exception as e:
                error_msg = f"[CSVReadError] {e}"
    except Exception as e:
        error_msg = f"[RunFailure] {e}"
        print(f"\nTrial {trial.number} failed to execute subprocess: {e}\n")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log_experiment(
        csv_path="outputs/hyperparameter_search.csv",
        values={
            "trial_id": trial.number,
            "run_id": run_id,
            "val_f1": round(val_f1, 6),
            **trial.params,
            "error": error_msg,
        },
        delimiter=";"
    )

    return val_f1




if __name__ == "__main__":
    # Create a timestamped log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = f"outputs/log_hpsearch_{timestamp}.txt"
    log_file = open(log_file_path, "w")
    sys.stdout = sys.stderr = log_file  
    sampler = optuna.samplers.TPESampler(seed=42)  # Standard-Sampler für Random/TPE Search
    study = optuna.create_study(direction="maximize", sampler=sampler)
    n_trials = 15

    def wrapped_objective(trial):
        val_f1 = objective(trial)
        print(f"\nTrial {trial.number + 1}/{n_trials} finished with val_f1={val_f1:.4f} and params: {trial.params}")
        return val_f1

    study.optimize(wrapped_objective, n_trials=n_trials)

    print("Best trial:")
    print(study.best_trial)

    fig = optuna.visualization.plot_param_importances(study)
    fig.write_html("param_importances.html")

    best_params = study.best_trial.params
    with open(BASE_CONFIG, "r") as f:
        base_config = yaml.safe_load(f)

    for key, value in best_params.items():
        for section in ["training", "scheduler", "model"]:
            if key in base_config.get(section, {}):
                base_config[section][key] = value

    importances = optuna.importance.get_param_importances(study)
    base_config["best_param_by_importance"] = max(importances, key=importances.get)

    with open("best_config.yaml", "w") as f:
        yaml.safe_dump(base_config, f)
        
    # Save all trials, sorted by val_f1 (descending), to a txt file
    trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else float('-inf'), reverse=True)
    with open("outputs/optuna_trials_sorted.txt", "w") as f:
        for t in trials:
            f.write(f"Trial {t.number}: val_f1={t.value}, params={t.params}\n")

    log_experiment(
        csv_path="outputs/hyperparameter_search.csv",
        values={
            "trial_id": f"Best trial: {study.best_trial.number}",
            "val_f1": round(study.best_value, 6),
            **study.best_trial.params,
            "error": "False"
        },
        delimiter=";"
    )
