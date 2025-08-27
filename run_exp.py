# Run this script to do a series of experiments set in experiment_settings

import yaml
import subprocess
import copy
import traceback
import datetime
import sys

# Define the explicit experiment settings you want to run
experiment_settings = [
    {
        "fusion_strategy": "concat",
        "decoder_type": "highres",
        "oversample_rare": True,
        "modelname": "1_concat_highres",
        "save_path": "C:/path/to/save_folder/1_concat_highres"
    },
    {
        "fusion_strategy": "concat",
        "decoder_type": "aspp",
        "oversample_rare": True,
        "modelname": "2_concat_aspp",
        "save_path": "C:/path/to/save_folder/2_concat_aspp"
    },
    {
        "fusion_strategy": "attention",
        "decoder_type": "highres",
        "oversample_rare": True,
        "modelname": "3_attention_highres",
        "save_path": "C:/path/to/save_folder/3_attention_highres"
    },
    {
        "fusion_strategy": "weighted_multiscale_zhang2020",
        "decoder_type": "highres",
        "oversample_rare": True,
        "modelname": "4_weighted_multiscale_zhang2020_highres",
        "save_path": "C:/path/to/save_folder/4_weighted_multiscale_zhang2020_highres"
    },
    {
        "fusion_strategy": "branch_specific_remotenet_kumar2023",
        "decoder_type": "highres",
        "oversample_rare": True,
        "modelname": "5_branch_specific_remotenet_kumar2023_highres",
        "save_path": "C:/path/to/save_folder/5_branch_specific_remotenet_kumar2023_highres"
    },
    {
        "fusion_strategy": "multiscale_gated_liu2022",
        "decoder_type": "highres",
        "oversample_rare": True,
        "modelname": "6_multiscale_gated_liu2022_highres",
        "save_path": "C:/path/to/save_folder/6_multiscale_gated_liu2022_highres"
    },
    {
        "fusion_strategy": "asymmetricgated",
        "decoder_type": "highres",
        "oversample_rare": True,
        "modelname": "7_asymmetricgated_highres",
        "save_path": "C:/path/to/save_folder/7_asymmetricgated_highres"
    },
    {
        "fusion_strategy": "concat",
        "decoder_type": "multihead",
        "oversample_rare": True,
        "modelname": "8_concat_multihead",
        "save_path": "C:/path/to/save_folder/8_concat_multihead"
    },
    {
        "fusion_strategy": "remotenet_kumar2023",
        "decoder_type": "remotenet_dec_kumar2023",
        "oversample_rare": True,
        "modelname": "9_remotenet_remotenet_dec_kumar2023",
        "save_path": "C:/path/to/save_folder/9_remotenet_remotenet_dec_kumar2023"
    },
    {
        "fusion_strategy": "concat",
        "decoder_type": "highres",
        "oversample_rare": False,
        "modelname": "10_concat_highres_no_oversampling",
        "save_path": "C:/path/to/save_folder/10_concat_highres_no_oversampling"
    }
]


runs_per_config = 1                 # Repeat each config this many times

config_path = "config.yaml"
config_backup = "config_backup.yaml"
main_script = "main.py"
logfile = "exp_run_log.txt"

# Optional: Define parameters that should always be kept constant
constant_config = {
    'data': {
        'image_dir': 'C:/Users/yourname/path/to/image_tiles_folder',
        'label_dir': 'C:/Users/yourname/path/to/label_tiles_folder',
        'ser_data_path': 'C:/Users/yourname/path/to/serialized_data_folder',
    },
    'training': {
        'batch_size': 32,
        'epochs': 150,
        'num_workers': 8,
        'data_augmentation': True,
        'oversample_factors': [
            {'threshold': 0.10, 'factor': 2},
            {'threshold': 0.05, 'factor': 4},
            {'threshold': 0.01, 'factor': 8},
        ],
        'loss': 'focalloss',
        'gamma': 2.0,
        'use_tensorboard': False
    },
    'scheduler': {
        'anneal_strategy': 'cos',
        'div_factor': 10,
        'final_div_factor': 30,
        'max_lr': 2e-5,
        'pct_start': 0.1,
        'type': 'onecycle'
    },
    'split': {
        'ratios': [0.8 , 0.1, 0.1]
    },
    'model': {
        'decoder_dropout': 0.1,
        'load_stored_weights': False,
        'weight_path': 'outputs/best_model.pth',
        'vit_freeze_before_fusion': False,
        'vit_freeze_layers': 8,
        'vit_use_finetuned_vitweights': False,
        'use_s1': True,
        'use_s2': True,  
    },
    'evaluation': {
        'visualize_outputs': True,
        'visualize_k_samples': 20,   

    },
}

def load_yaml(path):
    with open(path, 'r', encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_yaml(config, path):
    with open(path, 'w', encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False, allow_unicode=True) 


def run_main_py():
    result = subprocess.run(
        ['python', main_script],
        stdout=sys.stdout,
        stderr=sys.stderr,
        text=True,
        encoding='utf-8',
        errors='replace'
    )
    return result

# Logging experiment runs
def log_experiment_runs(status, config, output, error=None):
    timestamp = datetime.datetime.now().isoformat()
    with open(logfile, "a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n----- {timestamp} -----\n")
        f.write(f"Status: {status}\n")
        f.write(f"Experiment config:\n{yaml.dump(config)}\n")
        f.write("Output:\n")
        f.write((output or "(no output)") + "\n")
        if error:
            f.write("Error:\n")
            f.write(error + "\n")
        f.write("-----\n")

def main():
    # Backup original config
    orig_config = load_yaml(config_path)
    save_yaml(orig_config, config_backup)

    try:
        for exp_idx, exp in enumerate(experiment_settings):
            for run_id in range(runs_per_config):
                # Deep copy the original config each time
                config = copy.deepcopy(orig_config)

                # Apply constant settings
                for section, vals in constant_config.items():
                    if section in config:
                        config[section].update(vals)
                    else:
                        config[section] = vals

                # Apply experiment-specific values
                config['model']['fusion_strategy'] = exp["fusion_strategy"]
                config['model']['decoder_type'] = exp["decoder_type"]
                config['data']['save_path'] = exp['save_path'].strip()
                config['training']['modelname'] = exp['modelname']
                config['training']['oversample_rare'] = exp['oversample_rare']

                # Add note for tracking
                config['training']['notes'] = (
                    f"Auto run exp_idx={exp_idx+1} fusion={exp['fusion_strategy']} "
                    f"decoder={exp['decoder_type']} run={run_id+1}"
                )

                # Save current config
                save_yaml(config, config_path)

                print(f"Running experiment {exp_idx+1}: fusion={exp['fusion_strategy']}, decoder={exp['decoder_type']}, run={run_id+1}")
                
                # Run the main script
                try:
                    result = run_main_py()
                    if result.returncode == 0:
                        log_experiment_runs("SUCCESS", config, result.stdout)
                    else:
                        log_experiment_runs("FAIL", config, result.stdout, error=result.stderr)
                except Exception as e:
                    log_experiment_runs("CRASH", config, "", error=traceback.format_exc())
                    print(f"Error in experiment {exp_idx+1}: {e}")
    finally:
        # Restore original config at the end
        save_yaml(orig_config, config_path)
        print("Restored original config.yaml")

if __name__ == "__main__":
    main()
