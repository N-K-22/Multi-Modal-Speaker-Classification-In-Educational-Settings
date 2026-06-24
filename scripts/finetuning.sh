#!/bin/bash

CONDA_ENV=$(jq -r '.conda_env' config.json)
PROJECT_DIR=$(jq -r '.project_dir' config.json)
CONDA_LOCATION=$(jq -r '.conda_location' config.json)

echo 'Conda Environment: $CONDA_ENV'
echo 'Conda Location: $CONDA_LOCATION'
echo 'Project Directory: $PROJECT_DIR'


source ${CONDA_LOCATION}
conda activate ${CONDA_ENV}
export PATH="${CONDA_LOCATION}/${CONDA_ENV}/bin:$PATH"

cd ${PROJECT_DIR}


echo ' ------- Running Text Finetuning ------- '
python3 /src/finetuning_text.py --file "text_finetuning_logging.txt" --model-iteration 0 

echo ' ------- Running Audio Finetuning ------- '
python3 /src/finetuning_audio.py --file "audio_finetuning_logging.txt" --model-iteration 0 --dataset-directory ""


echo ' ------- Multi-Modal Training ------- '
python3 /src/multimodal_training.py --file "Logging_MM.txt" --debug-status 0 --model-iteration 0 --dataset-directory "" --audio-feature-extractor "facebook/wav2vec2-base-960h" --text-feature-extractor "google-bert/bert-base-uncased" --audio-model-name "wav2vec2_audio_model_17/checkpoint-14310" --text-model-name "trained_model_4"

