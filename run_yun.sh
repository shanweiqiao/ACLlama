#!/bin/bash
source ~/.bashrc
source /usr/local/Ascend/ascend-toolkit/set_env.sh

conda deactivate
conda activate audiopre

queue_size=${QUEUE_SIZE} #16384
share_path=$SHARE_PATH
train_batch_size=${TRAIN_BS}
gradient_accumulation_steps=${SCC_STEPS}
lr=${LR}
logging_steps=${LOG_STEPS}
train_epochs=${EPOCHS}
save_steps=${SAVE_STEPS}
output_tag="${OUTPUT_TAG}"

# 解析命令行参数
for arg in "$@"; do
  case $arg in
    --pretrain_model_url=*)
      pretrain_model_url="${arg#*=}"
      shift
      ;;
    --data_url=*)
      data_url="${arg#*=}"
      shift
      ;;
    --hf_model_url=*)
      hf_model_url="${arg#*=}"
      shift
      ;;
    --output_url=*)
      output_url="${arg#*=}"
      shift
      ;;
    *)
      echo "Unknown argument: $arg"
      ;;
  esac
done

# 打印检查
echo "pretrain_model_url: $pretrain_model_url"
echo "data_url: $data_url"
echo "hf_model_url: $hf_model_url"
echo "output_url: $output_url"

asr_prompt_file="${data_url}/question_answer_pairs_deduplicated.json"
output_url=${output_url}${output_tag}

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_COMPILE=0
export DISABLE_TORCH_COMPILE=1
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"


device=(0,1,2,3,4,5,6,7)
gpu_num=8

if [[ ! -e ${output_url} ]]; then
    mkdir -p ${output_url}
fi
code_save_path=$output_url"/code_save/"
if [[ ! -e ${code_save_path} ]]; then
    mkdir -p ${save_dir}
fi
if [[ ! -e ${share_path} ]]; then
    mkdir -p ${share_path}
fi

# 获取主节点信息（来自平台环境变量）
MASTER_ADDR=$(echo $VC_WORKER_HOSTS | cut -d ',' -f 1)
MASTER_IP=$(getent hosts $MASTER_ADDR | awk '{print $1}')
NPUS_PER_NODE=8
echo "Launching torchrun..."

export ASCEND_VISIBLE_DEVICES=${device}
export ASCEND_RT_VISIBLE_DEVICES=${device}
export ASCEND_DEVICE_ID=${device}

python3 dump_model.py \
--audio_model_name_or_path "${hf_model_url}/whisper-large-v3" \
--text_model_name_or_path "${hf_model_url}/Llama-3.2-3B-Instruct" \
--data_path "${data_url}/libri_train_update.json" \
--bf16 True \
--output_dir "${share_path}/ACLlama_output/ACLlama_model_ori_zhang_chatllm_contrastive_qformer" \
--num_train_epochs 40 \
--per_device_train_batch_size ${train_batch_size} \
--per_device_eval_batch_size 1 \
--gradient_accumulation_steps ${gradient_accumulation_steps} \
--evaluation_strategy "no" \
--queue_size 32768 \
--save_strategy "steps" \
--save_steps 100 \
--save_total_limit 1 \
--learning_rate 1e-5 \
--weight_decay 0.1 \
--adam_beta2 0.95 \
--warmup_ratio 0.01 \
--lr_scheduler_type "cosine" \
--logging_steps 1 \
--report_to "none" \
--model_max_length 512 \
--gradient_checkpointing True \
--deepspeed "./config/ds_config_zero2.json" \
--use_lora

sleep 5m

cmd="torchrun
    --nproc_per_node=${NPUS_PER_NODE}
    --nnodes=${VC_WORKER_NUM}
    --node_rank=${VC_TASK_INDEX}
    --master_addr=${MASTER_IP}
    --master_port=${MASTER_PORT}
    finetune_acllama_yun.py
    --audio_model_name_or_path "${hf_model_url}/whisper-large-v3"
    --text_model_name_or_path "${share_path}/ACLlama_output/ACLlama_model_ori_zhang_chatllm_contrastive_qformer"
    --data_path "${data_url}/libri_train_update.json"
    --output_dir ${output_url}
    --asr_prompt_file ${asr_prompt_file}
    --num_train_epochs ${train_epochs}
    --fp16 True
    --queue_size ${queue_size}
    --per_device_train_batch_size ${train_batch_size}
    --per_device_eval_batch_size 1
    --gradient_accumulation_steps ${gradient_accumulation_steps}
    --evaluation_strategy "no"
    --save_strategy "steps"
    --save_steps ${save_steps}
    --save_total_limit 100
    --learning_rate ${lr}
    --weight_decay 0.1
    --adam_beta2 0.95
    --warmup_ratio 0.01
    --lr_scheduler_type "cosine"
    --logging_steps ${logging_steps}
    --report_to "none"
    --model_max_length 512
    --gradient_checkpointing True
    --pt_model_path ${pretrain_model_url}
    --hf_model_url ${hf_model_url}
    --deepspeed "./config/ds_config_zero2.json"
    --use_lora"

cp -r ../ACLlama_Age_blip ${code_save_path}

timestamp=$(date +"%Y%m%d_%H%M%S")
save_cmd="${output_url}/train_${timestamp}.log"

if [[ $(( ${RANK_ID} % 8 )) -eq 0 ]]; then
    echo $cmd
    sleep 5s
    eval $cmd 2>&1 | tee $save_cmd
fi
