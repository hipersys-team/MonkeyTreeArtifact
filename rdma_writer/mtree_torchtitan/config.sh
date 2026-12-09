# This is the config file for navi

export NGPU=1
export LOG_RANK=0
export CONFIG_FILE="./train_configs/llama3-8b.toml"
export TRAIN_FILE="torchtitan.train"
export COMM_NODE=""
export TORCHFT_LIGHTHOUSE="http://localhost:29510"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
